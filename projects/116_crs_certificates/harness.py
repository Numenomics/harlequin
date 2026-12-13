"""[IMMUTABLE] Evaluation harness for 116_crs_certificates (CRS randomised certificates)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from crs_certificates import (  # noqa: E402
    adaptive_partition,
    eligibility,
    make_eight_schools_core,
    make_quadratic_core,
    make_wiener_block,
    rejection_draws,
    stratified_estimate,
    uniform_importance_estimate,
    uniform_partition,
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


def eight_schools_lp(mu: np.ndarray, lam: np.ndarray) -> np.ndarray:
    q = np.exp(2.0 * lam)
    v = S2_SCHOOLS + q[..., None]
    return (
        -(mu**2) / 50.0
        - np.log1p(q / 25.0)
        + lam
        - 0.5 * np.sum(np.log(2.0 * np.pi * v) + (Y_SCHOOLS - mu[..., None]) ** 2 / v, axis=-1)
    )


def wiener_lp(v: np.ndarray, n_series: int = 16) -> np.ndarray:
    """Wiener block log density with the series to N=16 (remainder < 1e-11)."""
    series = sum(0.2 ** (n - 1) * np.prod(np.cos(n * v), axis=-1) for n in range(1, n_series + 1))
    return -0.5 * np.sum((v / np.array([1.0, 0.8, 1.2])) ** 2, axis=-1) + np.log1p(series)


def eight_schools_truth(n_nodes: int = 400) -> tuple[float, np.ndarray, np.ndarray]:
    """Dense 2D quadrature of the collapsed Eight Schools core on the PoC box."""
    x, w = leggauss(n_nodes)
    mu, lam = np.meshgrid(10.0 + 25.0 * x, -1.0 + 5.0 * x, indexing="ij")
    dens = np.exp(eight_schools_lp(mu, lam))
    ww = 125.0 * w[:, None] * w[None, :]
    z = float(np.sum(ww * dens))
    mean = np.array([np.sum(ww * dens * mu) / z, np.sum(ww * dens * lam) / z])
    var = np.array([np.sum(ww * dens * (mu - mean[0]) ** 2) / z, np.sum(ww * dens * (lam - mean[1]) ** 2) / z])
    return z, mean, var


def wiener_truth(n_nodes: int = 56) -> tuple[float, np.ndarray, np.ndarray]:
    """Dense 3D Gauss-Legendre quadrature of the full-series Wiener block."""
    x, w = leggauss(n_nodes)
    v = np.stack(np.meshgrid(2.0 * x, 2.0 * x, 2.0 * x, indexing="ij"), axis=-1).reshape(-1, 3)
    wt = np.prod(np.stack(np.meshgrid(2.0 * w, 2.0 * w, 2.0 * w, indexing="ij"), axis=-1).reshape(-1, 3), axis=1)
    dens = np.exp(wiener_lp(v))
    z = float(np.dot(wt, dens))
    mean = np.array([np.dot(wt, dens * v[:, j]) / z for j in range(3)])
    var = np.array([np.dot(wt, dens * (v[:, j] - mean[j]) ** 2) / z for j in range(3)])
    return z, mean, var


def probe_enclosure(part, ref_lp, n_cells: int, n_pts: int, seed: int) -> int:
    """Independent soundness probe: the cell weight under the harness's own density
    (full series for the Wiener block) must lie in [a_k, b_k] at random points,
    corners and midpoints of randomly chosen cells."""
    rng = np.random.default_rng(seed)
    d = part.target.dim
    pick = rng.choice(part.n_cells, size=min(n_cells, part.n_cells), replace=False)
    pts, owners = [], []
    for k in pick:
        lo, hi = part.lo[k], part.hi[k]
        corners = np.array([np.where(np.asarray(m) == 0, lo, hi) for m in np.ndindex(*(2,) * d)])
        pts.extend([rng.uniform(lo, hi, size=(n_pts, d)), 0.5 * (lo + hi)[None, :], corners])
        owners.append(np.full(n_pts + 1 + 2**d, k, dtype=np.int64))
    u, owners = np.concatenate(pts), np.concatenate(owners)
    lw = part.log_weight(u, owners, log_p=ref_lp(u))
    return int(np.sum((lw < part.log_a[owners] - 1e-9) | (lw > part.log_b[owners] + 1e-9)))


def check_rejection(name: str, part, rej: dict, z_true: float, mean_true: np.ndarray, var_true: np.ndarray) -> bool:
    """Exact draws: moments within 5 Monte Carlo SE of quadrature, and the
    acceptance rate within 5 binomial SE of its exact value Z / Z_hi."""
    draws = np.asarray(rej["draws"], dtype=np.float64)
    check_no_nans(draws, name=f"{name}_rejection_draws")
    n = len(draws)
    mean_z = float(np.max(np.abs(draws.mean(axis=0) - mean_true) / np.sqrt(var_true / n)))
    c2 = (draws - draws.mean(axis=0)) ** 2
    var_z = float(np.max(np.abs(draws.var(axis=0) - var_true) / (c2.std(axis=0) / np.sqrt(n))))
    n_prop = n / max(rej["accept_rate"], 1e-300)
    p = z_true / part.z_hi
    acc_z = abs(rej["accept_rate"] - p) / np.sqrt(p * (1.0 - p) / n_prop)
    return check(
        f"{name} exact rejection draws vs quadrature",
        rej["violations"] == 0 and mean_z <= 5.0 and var_z <= 5.0 and acc_z <= 5.0,
        f"accept={rej['accept_rate']:.4f} vs Z/Zhi={p:.4f} ({acc_z:.2f} SE), "
        f"mean err={mean_z:.2f} SE, var err={var_z:.2f} SE, envelope violations={rej['violations']}",
    )


def _rel_rmse(estimates: list[float] | np.ndarray, truth: float) -> float:
    e = np.asarray(estimates, dtype=np.float64)
    return float(np.sqrt(np.mean((e - truth) ** 2)) / truth)


def evaluate_eight_schools() -> dict[str, float | bool]:
    z_true, mean_true, var_true = eight_schools_truth()
    target = make_eight_schools_core()
    t0 = time.perf_counter()
    part = adaptive_partition(target, max_cells=4096, ratio_goal=1.5)
    build_wall = time.perf_counter() - t0

    ok = [check(
        "C1a eight-schools ratio <= 1.5 in <= 4096 cells",
        part.ratio <= 1.5 and part.n_cells <= 4096,
        f"Zhi/Zlo={part.ratio:.4f}, cells={part.n_cells}, Zlo/Z={part.z_lo / z_true:.4f}, Zhi/Z={part.z_hi / z_true:.4f}",
    )]
    t1 = gate_t1_certified_bounds([(part.z_lo, part.z_hi)], [z_true])
    ok.append(check("C1b T1 enclosure contains Z", t1.passed, f"Z_true={z_true:.6e} in [{part.z_lo:.6e}, {part.z_hi:.6e}]"))
    violations = probe_enclosure(part, lambda u: eight_schools_lp(u[:, 0], u[:, 1]), n_cells=256, n_pts=16, seed=7)
    ok.append(check("C1c enclosure soundness probe", violations == 0, f"{violations} violations over 256 cells x (16 random + corners + mid)"))

    runs = [stratified_estimate(part, 1000 + s, N_DRAWS, alpha=0.01) for s in range(N_SEEDS)]
    ests = np.asarray([r["z_hat"] for r in runs])
    check_no_nans(ests, name="eight_schools_Zhat")
    # Gate on Z_hat / Z: the shared gate's absolute fallback (se < 1e-15) would
    # otherwise pass any estimate at Z ~ 1e-12.
    t0_gate = gate_t0_finite_unbiased(ests / z_true, 1.0, tol_sigma=3.0)
    ok.append(check(
        "C1d T0 finite-sample unbiasedness (relative scale)",
        t0_gate.passed,
        f"mean_rel_err={np.mean(ests) / z_true - 1.0:+.6f}, rel_se={t0_gate.metrics['se']:.2e}, z_score={t0_gate.metrics['z_score']:.3f}",
    ))
    rad = float(runs[0]["radius"])
    within = int(np.sum(np.abs(ests - z_true) <= rad))
    ok.append(check(
        "C1e Hoeffding 1% certificate from 1e4 draws",
        within == N_SEEDS and rad / z_true <= 0.01,
        f"radius={rad / z_true:.5f}*Z (Theorem B form {runs[0]['theorem_b_radius'] / z_true:.5f}*Z), "
        f"{within}/{N_SEEDS} seeds within, sd_bound/Z={runs[0]['sd_bound'] / z_true:.5f}",
    ))
    rej = rejection_draws(part, 20_000, seed=77)
    ok.append(check_rejection("C1f eight-schools", part, rej, z_true, mean_true, var_true))

    # Named baseline: unstratified uniform importance sampling at equal draws
    base = [uniform_importance_estimate(target, N_DRAWS, 500 + s)["z_hat"] for s in range(N_SEEDS)]
    base_rmse, crs_rmse = _rel_rmse(base, z_true), _rel_rmse(ests, z_true)
    khat = float(pareto_khat(uniform_importance_estimate(target, N_DRAWS, 999)["log_w"]))
    ok.append(check(
        "C1g beats uniform-IS baseline at equal draws",
        crs_rmse <= base_rmse,
        f"CRS relRMSE={crs_rmse:.5f} vs uniform-IS={base_rmse:.5f}, baseline Pareto k_hat={khat:.3f} "
        f"(CRS also spent {part.n_cells} gradient evals building the partition)",
    ))

    return {
        "score": -float(np.log(part.ratio)) - crs_rmse - 0.01 * build_wall,
        "ratio": float(part.ratio),
        "cells": float(part.n_cells),
        "crs_rmse": crs_rmse,
        "base_rmse": base_rmse,
        "rel_radius": rad / z_true,
        "t0_z": float(t0_gate.metrics["z_score"]),
        "gate_pass": all(ok),
    }


def evaluate_wiener() -> dict[str, float | bool]:
    z_true, mean_true, var_true = wiener_truth()
    target = make_wiener_block(n_terms=8)
    t0 = time.perf_counter()
    part = uniform_partition(target, (10, 10, 10))
    tail = float(np.max(target.log_tail_bound(part.lo, part.hi)))
    violations = probe_enclosure(part, wiener_lp, n_cells=256, n_pts=8, seed=11)
    ok = [check(
        "C2a 3D Wiener enclosure sound vs full series (N=8 remainder budgeted)",
        violations == 0,
        f"{violations} violations over 256 cells; max log remainder budget {tail:.2e}",
    )]
    t1 = gate_t1_certified_bounds([(part.z_lo, part.z_hi)], [z_true])
    ok.append(check(
        "C2b T1 block enclosure contains dense-quadrature Z",
        t1.passed,
        f"[{part.z_lo:.4f}, {part.z_hi:.4f}] contains Z={z_true:.4f}, ratio={part.ratio:.3f}",
    ))
    rej = rejection_draws(part, 30_000, seed=31)
    ok.append(check_rejection("C2c wiener block", part, rej, z_true, mean_true, var_true))
    ests = [stratified_estimate(part, 200 + s, 4 * part.n_cells)["z_hat"] for s in range(8)]
    rmse = _rel_rmse(ests, z_true)
    ok.append(check("C2d block Zhat accuracy", rmse <= 0.05, f"relRMSE={rmse:.5f} over 8 seeds, {part.n_cells} cells"))
    return {
        "score": -float(np.log(part.ratio)) - rmse - 0.01 * (time.perf_counter() - t0),
        "ratio": float(part.ratio),
        "rmse": rmse,
        "gate_pass": all(ok),
    }


def evaluate_cost_rule() -> dict[str, float | bool]:
    """M_2 is read off each core's root-cell interval Hessian bound, not hand-set."""
    smooth = eligibility(make_quadratic_core(2, 1.0), epsilon=0.01, budget=100.0)
    stiff = eligibility(make_quadratic_core(12, 4.0), epsilon=0.01, budget=100.0)
    ok = [
        check("C3a admit smooth 2D core", bool(smooth["admit"]),
              f"M_2={smooth['remainder']:.1f}, C*={smooth['cost']:.2f} <= B=100, h*={smooth['h']:.4f}"),
        check("C3b refuse stiff d_c=12 core", not bool(stiff["admit"]),
              f"M_2={stiff['remainder']:.1f}, C*={stiff['cost']:.1f} > B=100, h*={stiff['h']:.4f}"),
    ]
    grid = np.logspace(-4.0, 1.0, 200_001)
    grid_min = float(np.min(smooth["cost_fn"](grid))) / smooth["cost"]
    grid_min_stiff = float(np.min(stiff["cost_fn"](grid))) / stiff["cost"]
    ok.append(check(
        "C3c closed-form h* minimises C(h); work ratio = 2p/d_c",
        min(grid_min, grid_min_stiff) >= 1.0 - 1e-9,
        f"grid min / C* = {grid_min:.9f} (2D), {grid_min_stiff:.9f} (12D); "
        f"work ratio {smooth['work_ratio']:.4f} (2p/d=2), {stiff['work_ratio']:.4f} (2p/d=0.3333)",
    ))
    return {"smooth_cost": float(smooth["cost"]), "rough_cost": float(stiff["cost"]), "gate_pass": all(ok)}


def evaluate_minimax() -> dict[str, float | bool]:
    slopes: dict[int, float] = {}
    k_grid = {2: (5, 7, 9), 4: (4, 5, 6), 6: (4, 5, 6)}
    ok = []
    for d in (2, 4, 6):
        target = make_quadratic_core(d, curv=1.0)
        ns, rmse = [], []
        for k in k_grid[d]:
            part = uniform_partition(target, (k,) * d)
            n_total = 4 * part.n_cells
            ests = [stratified_estimate(part, 3000 + d * 100 + s, n_total)["z_hat"] for s in range(N_MIMAX_SEEDS)]
            ns.append(float(n_total))
            rmse.append(_rel_rmse(ests, target.true_z))
        slopes[d] = float(np.polyfit(np.log(ns), np.log(rmse), 1)[0])
        expected = -(2.0 / d + 0.5)
        ok.append(check(
            f"C4 randomized minimax rate d={d}",
            abs(slopes[d] - expected) <= 0.30,
            f"fitted exponent={slopes[d]:.3f}, theory n^({expected:.3f}), relRMSE={['%.5f' % r for r in rmse]}",
        ))
    return {"slopes": {d: round(v, 3) for d, v in slopes.items()}, "gate_pass": all(ok)}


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
    z_hi, _, _ = eight_schools_truth()
    z_ho, _, _ = wiener_truth()
    out: dict[str, dict[str, float | bool]] = {}
    for split, target, z_true in (("held_in", make_eight_schools_core(), z_hi), ("held_out", make_wiener_block(), z_ho)):
        t0 = time.perf_counter()
        ests = [uniform_importance_estimate(target, N_DRAWS, 9000 + s)["z_hat"] for s in range(N_SEEDS)]
        rmse = _rel_rmse(ests, z_true)
        khat = float(pareto_khat(uniform_importance_estimate(target, N_DRAWS, 9999)["log_w"]))
        ok = check(f"baseline {split}: finite estimates", bool(np.all(np.isfinite(ests))), f"relRMSE={rmse:.5f}, k_hat={khat:.3f}")
        out[split] = {"score": -rmse - 0.01 * (time.perf_counter() - t0), "rmse": rmse, "khat": khat, "gate_pass": ok}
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
                f"t0_z={hi['t0_z']:.2f} radius={hi['rel_radius']:.5f}Z wiener_ratio={ho['ratio']:.3f} "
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
