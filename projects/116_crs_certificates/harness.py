"""[IMMUTABLE] Evaluation harness for 116_crs_certificates (CRS randomised certificates)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from crs_certificates import (  # noqa: E402
    adaptive_partition,
    eligibility,
    make_eight_schools_core,
    make_smooth_quadratic,
    make_wiener_block,
    rejection_draws,
    stratified_estimate,
    uniform_importance_estimate,
    uniform_partition,
    hoeffding_radius,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    gate_t1_certified_bounds,
    run_with_timeout,
)
from shared.metrics import pareto_khat  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 480.0
MAX_WALL_SEC = 420.0
N_DRAWS = 10_000
N_SEEDS = 12
N_MIMAX_SEEDS = 16

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "held_in_score",
    "held_out_score",
    "gate_pass",
    "wall_sec",
    "notes",
]

CHECKS: list[bool] = []


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": (
                    f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def check(name: str, ok: bool, detail: str) -> bool:
    ok = bool(ok)
    CHECKS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


# ---------------------------------------------------------------------------
# Independent ground truth (dense Gauss-Legendre quadrature, analytic formulas)
# ---------------------------------------------------------------------------

Y_SCHOOLS = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
S2_SCHOOLS = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64) ** 2


def eight_schools_truth(n_nodes: int = 400) -> tuple[float, np.ndarray, np.ndarray]:
    """Dense 2D quadrature of the collapsed Eight Schools core on the PoC box."""
    x, w = leggauss(n_nodes)
    mu, lam = 10.0 + 25.0 * x[:, None], -1.0 + 5.0 * x[None, :]
    q = np.exp(2.0 * lam)
    v = S2_SCHOOLS[None, None, :] + q[..., None]
    lp = (
        -(mu**2) / 50.0
        - np.log1p(q / 25.0)
        + lam
        - 0.5 * np.sum(np.log(2.0 * np.pi * v) + (Y_SCHOOLS[None, None, :] - mu[..., None]) ** 2 / v, axis=-1)
    )
    dens = np.exp(lp)
    ww = 125.0 * w[:, None] * w[None, :]
    z = float(np.sum(ww * dens))
    mean = np.array([np.sum(ww * dens * mu) / z, np.sum(ww * dens * lam) / z])
    var = np.array([np.sum(ww * dens * (mu - mean[0]) ** 2) / z, np.sum(ww * dens * (lam - mean[1]) ** 2) / z])
    return z, mean, var


def wiener_truth(n_nodes: int = 56, n_series: int = 16) -> tuple[float, np.ndarray, np.ndarray]:
    """Dense 3D Gauss-Legendre quadrature of the Wiener block (series to N=16)."""
    x, w = leggauss(n_nodes)
    xv, wv = 2.0 * x, 2.0 * w
    v = np.stack(np.meshgrid(xv, xv, xv, indexing="ij"), axis=-1).reshape(-1, 3)
    wt = np.prod(np.stack(np.meshgrid(wv, wv, wv, indexing="ij"), axis=-1).reshape(-1, 3), axis=1)
    series = np.zeros(len(v))
    for n in range(1, n_series + 1):
        series += 0.2 ** (n - 1) * np.prod(np.cos(n * v), axis=1)
    dens = np.exp(-0.5 * np.sum((v / np.array([1.0, 0.8, 1.2])) ** 2, axis=1) + np.log1p(series))
    z = float(np.dot(wt, dens))
    mean = np.array([np.dot(wt, dens * v[:, j]) / z for j in range(3)])
    var = np.array([np.dot(wt, dens * (v[:, j] - mean[j]) ** 2) / z for j in range(3)])
    return z, mean, var


def probe_enclosure(part, n_cells: int, n_pts: int, seed: int) -> int:
    """Dense independent soundness probe: r(u) must lie in [r_lo, r_hi] on every cell."""
    rng = np.random.default_rng(seed)
    ids_all = np.arange(part.n_cells)
    pick = rng.choice(ids_all, size=min(n_cells, part.n_cells), replace=False)
    pts, owners = [], []
    for k in pick:
        lo, hi = part.lo[k], part.hi[k]
        pts.append(rng.uniform(lo, hi, size=(n_pts, part.target.dim)))
        pts.append(0.5 * (lo + hi)[None, :])
        for mask in np.ndindex(*(2,) * part.target.dim):
            pts.append(np.where(np.asarray(mask, dtype=int)[None, :] == 0, lo[None, :], hi[None, :]))
        owners.append(np.full(n_pts + 1 + 2**part.target.dim, k, dtype=np.int64))
    u = np.concatenate(pts, axis=0)
    owners = np.concatenate(owners)
    r = part.cell_residual(u, owners)
    return int(np.sum((r < part.r_lo[owners] - 1e-8) | (r > part.r_hi[owners] + 1e-8)))


def _rel_rmse(estimates: list[float] | np.ndarray, truth: float) -> float:
    e = np.asarray(estimates, dtype=np.float64)
    return float(np.sqrt(np.mean((e - truth) ** 2)) / truth)


def evaluate_eight_schools() -> dict[str, float | bool]:
    z_true, mean_true, var_true = eight_schools_truth()
    target = make_eight_schools_core(z_true, mean_true, var_true)
    t0 = time.perf_counter()
    part = adaptive_partition(target, max_cells=4096, ratio_goal=1.5)
    build_wall = time.perf_counter() - t0

    ok1 = check(
        "C1a eight-schools ratio <= 1.5 in <= 4096 cells",
        part.ratio <= 1.5 and part.n_cells <= 4096,
        f"Zhi/Zlo={part.ratio:.4f}, cells={part.n_cells}, Zlo/Z={part.z_lo / z_true:.4f}, Zhi/Z={part.z_hi / z_true:.4f}",
    )
    t1 = gate_t1_certified_bounds([(part.z_lo, part.z_hi)], [z_true])
    ok2 = check("C1b T1 enclosure contains Z", t1.passed, f"Z_true={z_true:.6e} in [{part.z_lo:.6e}, {part.z_hi:.6e}]")
    violations = probe_enclosure(part, n_cells=64, n_pts=16, seed=7)
    ok3 = check("C1c enclosure soundness probe", violations == 0, f"{violations} violations over 64 cells x (16 random + corners + mid)")

    ests, radius, sd_bounds = [], [], []
    for s in range(N_SEEDS):
        res = stratified_estimate(part, jax.random.PRNGKey(1000 + s), N_DRAWS)
        z_hat = float(res["z_hat"])
        check_no_nans(np.asarray([z_hat]), name="eight_schools_Zhat")
        ests.append(z_hat)
        radius.append(hoeffding_radius(part, N_DRAWS, alpha=0.01))
        sd_bounds.append(float(res["sd_bound"]))
    ests_arr = np.asarray(ests, dtype=np.float64)
    rad = float(radius[0])
    t0_gate = gate_t0_finite_unbiased(ests_arr, z_true, tol_sigma=3.0)
    rel_err = float(np.mean(ests_arr) / z_true - 1.0)
    ok4 = check(
        "C1d T0 finite-sample unbiasedness",
        t0_gate.passed,
        f"mean_rel_err={rel_err:+.5f}, z_score={t0_gate.metrics.get('z_score', float('nan')):.3f}",
    )
    within = bool(np.all(np.abs(ests_arr - z_true) <= rad))
    rel_radius = rad / z_true
    ok5 = check(
        "C1e Hoeffding 1% certificate from 1e4 draws",
        within and rel_radius <= 0.01,
        f"all {N_SEEDS} seeds within radius={rad / z_true:.5f}*Z (<=1%); sd_bound/Z={sd_bounds[0] / z_true:.5f}",
    )

    # Exact rejection draws from envelope phi_k * exp(r_hi_k)
    rej = rejection_draws(part, 20_000, jax.random.PRNGKey(77))
    draws = np.asarray(rej["draws"], dtype=np.float64)
    check_no_nans(draws, name="rejection_draws")
    mean_err = float(np.max(np.abs(draws.mean(axis=0) - mean_true) / np.sqrt(var_true)))
    var_err = float(np.max(np.abs(draws.var(axis=0) / var_true - 1.0)))
    ok6 = check(
        "C1f exact rejection draws match quadrature moments",
        rej["violations"] == 0 and mean_err <= 0.12 and var_err <= 0.25,
        f"accept={rej['accept_rate']:.3f} >= Z/Zhi={z_true / part.z_hi:.3f}, mean_err={mean_err:.3f} sd, var_err={var_err:.3f}",
    )

    # Named baseline: unstratified uniform importance sampling at equal draws
    base = [float(uniform_importance_estimate(target, N_DRAWS, jax.random.PRNGKey(500 + s))["z_hat"]) for s in range(N_SEEDS)]
    base_rmse = _rel_rmse(base, z_true)
    crs_rmse = _rel_rmse(ests, z_true)
    lw = np.asarray(uniform_importance_estimate(target, N_DRAWS, jax.random.PRNGKey(999))["log_w"], dtype=np.float64)
    khat = float(pareto_khat(lw))
    ok7 = check(
        "C1g beats uniform-IS baseline at equal draws",
        crs_rmse <= base_rmse,
        f"CRS relRMSE={crs_rmse:.5f} vs uniform-IS={base_rmse:.5f}, baseline Pareto k_hat={khat:.3f}",
    )

    score = -float(np.log(part.ratio)) - crs_rmse - 0.01 * build_wall
    return {
        "score": score,
        "ratio": float(part.ratio),
        "cells": float(part.n_cells),
        "z_lo": float(part.z_lo),
        "z_hi": float(part.z_hi),
        "z_true": float(z_true),
        "crs_rmse": crs_rmse,
        "base_rmse": base_rmse,
        "khat": khat,
        "rel_radius": float(rel_radius),
        "accept_rate": float(rej["accept_rate"]),
        "wall_sec": float(build_wall),
        "gate_pass": bool(all([ok1, ok2, ok3, ok4, ok5, ok6, ok7])),
    }


def evaluate_wiener() -> dict[str, float | bool]:
    z_true, mean_true, var_true = wiener_truth()
    target = make_wiener_block(z_true, mean_true, var_true, n_terms=8)
    t0 = time.perf_counter()
    part = uniform_partition(target, (10, 10, 10))
    violations = probe_enclosure(part, n_cells=64, n_pts=8, seed=11)
    ok1 = check(
        "C2a 3D Wiener enclosure sound (series remainder budgeted)",
        violations == 0,
        f"{violations} violations; series truncation tail <= {target.series_tail:.2e}",
    )
    t1 = gate_t1_certified_bounds([(part.z_lo, part.z_hi)], [z_true])
    ok2 = check(
        "C2b T1 block enclosure contains dense-quadrature Z",
        t1.passed,
        f"[{part.z_lo:.4f}, {part.z_hi:.4f}] contains Z={z_true:.4f}, ratio={part.ratio:.3f}",
    )
    rej = rejection_draws(part, 30_000, jax.random.PRNGKey(31))
    draws = np.asarray(rej["draws"], dtype=np.float64)
    mean_err = float(np.max(np.abs(draws.mean(axis=0) - mean_true) / np.sqrt(var_true)))
    var_err = float(np.max(np.abs(draws.var(axis=0) / var_true - 1.0)))
    ok3 = check(
        "C2c exact block rejection draws vs dense quadrature",
        rej["violations"] == 0 and mean_err <= 0.15 and var_err <= 0.30,
        f"accept={rej['accept_rate']:.3f} >= Z/Zhi={z_true / part.z_hi:.3f}, mean_err={mean_err:.3f} sd, var_err={var_err:.3f}",
    )
    ests = [float(stratified_estimate(part, jax.random.PRNGKey(200 + s), 4 * part.n_cells)["z_hat"]) for s in range(8)]
    rmse = _rel_rmse(ests, z_true)
    ok4 = check(
        "C2d block Zhat accuracy",
        rmse <= 0.05,
        f"relRMSE={rmse:.5f} over 8 seeds, {part.n_cells} cells",
    )
    score = -float(np.log(part.ratio)) - rmse - 0.01 * (time.perf_counter() - t0)
    return {
        "score": score,
        "ratio": float(part.ratio),
        "z_true": float(z_true),
        "rmse": rmse,
        "accept_rate": float(rej["accept_rate"]),
        "gate_pass": bool(all([ok1, ok2, ok3, ok4])),
    }


def evaluate_cost_rule() -> dict[str, float | bool]:
    smooth = eligibility(dim=2, radius=1.0, remainder=1.0, order=2, epsilon=0.01, budget=100.0)
    rough = eligibility(dim=12, radius=1.0, remainder=50.0, order=2, epsilon=0.01, budget=100.0)
    ok1 = check(
        "C3a admit smooth well-transported core",
        bool(smooth["admit"]),
        f"C*={smooth['cost']:.2f} <= B=100, h*={smooth['h']:.4f}",
    )
    ok2 = check(
        "C3b refuse rough d_c=12 core",
        not bool(rough["admit"]),
        f"C*={rough['cost']:.2f} > B=100, h*={rough['h']:.4f}",
    )
    expected_ratio = 2.0 * 2 / 2.0
    ok3 = check(
        "C3c optimal enclosure-to-sampling work ratio = 2p/d_c",
        abs(float(smooth["work_ratio"]) - expected_ratio) < 0.05,
        f"measured={smooth['work_ratio']:.4f}, theory={expected_ratio:.4f}",
    )
    return {
        "smooth_cost": float(smooth["cost"]),
        "rough_cost": float(rough["cost"]),
        "work_ratio": float(smooth["work_ratio"]),
        "gate_pass": bool(all([ok1, ok2, ok3])),
    }


def evaluate_minimax() -> dict[str, float | bool]:
    slopes: dict[int, float] = {}
    k_grid = {2: (5, 7, 9), 4: (4, 5, 6), 6: (4, 5, 6)}
    for d in (2, 4, 6):
        target = make_smooth_quadratic(d, curv=1.0)
        ns, rmse = [], []
        for k in k_grid[d]:
            part = uniform_partition(target, (k,) * d)
            n_total = 4 * part.n_cells
            ests = [
                float(stratified_estimate(part, jax.random.PRNGKey(3000 + d * 100 + s), n_total)["z_hat"])
                for s in range(N_MIMAX_SEEDS)
            ]
            ns.append(float(n_total))
            rmse.append(_rel_rmse(ests, target.true_z))
        slope = float(np.polyfit(np.log(ns), np.log(rmse), 1)[0])
        slopes[d] = slope
        expected = -(2.0 / d + 0.5)
        check(
            f"C4 randomized minimax rate d={d}",
            abs(slope - expected) <= 0.30,
            f"fitted exponent={slope:.3f}, theory n^({expected:.3f}), relRMSE={['%.5f' % r for r in rmse]}",
        )
    return {"slopes": slopes, "gate_pass": bool(all(abs(slopes[d] + 2.0 / d + 0.5) <= 0.30 for d in slopes))}


def run_crs() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_eight_schools()
    ho = evaluate_wiener()
    cost = evaluate_cost_rule()
    rate = evaluate_minimax()
    gate = bool(hi["gate_pass"] and ho["gate_pass"] and cost["gate_pass"] and rate["gate_pass"])
    return {
        "held_in": hi,
        "held_out": ho,
        "extras": {"cost": cost, "rate": rate},
        "gate_pass": gate,
        "held_out_score": float(ho["score"]),
    }


def run_baseline() -> dict[str, dict[str, float | bool]]:
    """Named baseline only: unstratified uniform importance sampling, equal draws."""
    z_hi, mean_hi, var_hi = eight_schools_truth()
    z_ho, mean_ho, var_ho = wiener_truth()
    t_hi = make_eight_schools_core(z_hi, mean_hi, var_hi)
    t_ho = make_wiener_block(z_ho, mean_ho, var_ho)
    out: dict[str, dict[str, float | bool]] = {}
    for split, target, z_true in (("held_in", t_hi, z_hi), ("held_out", t_ho, z_ho)):
        t0 = time.perf_counter()
        ests = [
            float(uniform_importance_estimate(target, N_DRAWS, jax.random.PRNGKey(9000 + s))["z_hat"])
            for s in range(N_SEEDS)
        ]
        rmse = _rel_rmse(ests, z_true)
        lw = np.asarray(uniform_importance_estimate(target, N_DRAWS, jax.random.PRNGKey(9999))["log_w"], dtype=np.float64)
        khat = float(pareto_khat(lw))
        ok = check(f"baseline {split}: finite estimates", bool(np.all(np.isfinite(ests))), f"relRMSE={rmse:.5f}, k_hat={khat:.3f}")
        out[split] = {
            "score": -rmse - 0.01 * (time.perf_counter() - t0),
            "rmse": rmse,
            "khat": khat,
            "gate_pass": ok,
        }
    out["gate_pass"] = bool(out["held_in"]["gate_pass"] and out["held_out"]["gate_pass"])
    return out


def run_experiment(method: str = "crs") -> dict[str, object]:
    return run_crs() if method == "crs" else run_baseline()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 116_crs_certificates")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--method", choices=["crs", "baseline"], default="crs", help="Solver variant")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(lambda: run_experiment(args.method), DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(res["gate_pass"]) and wall <= MAX_WALL_SEC
        if args.method == "crs":
            extras = res["extras"]
            summary = (
                f"ratio={hi['ratio']:.3f} cells={int(hi['cells'])} "
                f"crs_relRMSE={hi['crs_rmse']:.5f} baseline_relRMSE={hi['base_rmse']:.5f} "
                f"radius={hi['rel_radius']:.5f}Z wiener_ratio={ho['ratio']:.3f} "
                f"cost={extras['cost']['smooth_cost']:.1f}/{extras['cost']['rough_cost']:.1f} "
                f"slopes={extras['rate']['slopes']}"
            )
            hi_score, ho_score = float(hi["score"]), float(res["held_out_score"])
        else:
            summary = f"baseline_relRMSE={hi['rmse']:.5f}/{ho['rmse']:.5f} khat={hi['khat']:.3f}/{ho['khat']:.3f}"
            hi_score, ho_score = float(hi["score"]), float(ho["score"])
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", hi_score, ho_score, gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi_score:.6f} held_out_score={ho_score:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
