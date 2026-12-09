"""[IMMUTABLE] Evaluation harness for 120_tempered_coupled_ensemble (TCE)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from tempered_coupled_ensemble import (  # noqa: E402
    CoupledConfig,
    PathSpec,
    TCEConfig,
    coupled_tail,
    run_tempering,
    select_width,
    t0_estimates,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    gate_finite_unbiased,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 720.0
MAX_WALL_SEC = 600.0
MAX_EVALS_PER_TARGET = 300_000
BASELINE_EVALS = 20_000

WIDTH = 128
N_HMC_STEPS = 3
N_LEAPFROG = 8
T0_REPLICATES = 64
T0_MAX_STEPS = 200
T0_SIGMA = 0.45
T0_K = 5
T0_M = 40

HELD_IN_TARGETS = ["gmm_4mode_10d"]
HELD_OUT_TARGETS = ["student_t_10d"]
REFERENCE_SCALE = {"gmm_4mode_10d": 4.0, "student_t_10d": 2.5}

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


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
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
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


# ---------------------------------------------------------------------------
# Reference distribution
# ---------------------------------------------------------------------------


def _gaussian_reference(dim: int, scale: float) -> PathSpec:
    def log_q0(x: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((x / scale) ** 2) - dim * jnp.log(scale * jnp.sqrt(2.0 * jnp.pi))

    def grad_log_q0(x: jax.Array) -> jax.Array:
        return -x / (scale**2)

    def sample_q0(key: jax.Array, n: int) -> jax.Array:
        return scale * jax.random.normal(key, (n, dim), dtype=jnp.float64)

    return PathSpec(log_q0=log_q0, grad_log_q0=grad_log_q0, sample_q0=sample_q0)


# ---------------------------------------------------------------------------
# Readout helpers
# ---------------------------------------------------------------------------


def _mode_masses(samples: np.ndarray, weights: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d2 = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    assign = np.argmin(d2, axis=1)
    masses = np.zeros(len(centers), dtype=np.float64)
    for k in range(len(centers)):
        masses[k] = float(np.sum(weights[assign == k]))
    return masses


def _moment_error(samples: np.ndarray, ref: np.ndarray) -> float:
    mean_s = np.mean(samples, axis=0)
    mean_r = np.mean(ref, axis=0)
    cov_s = np.cov(samples, rowvar=False)
    cov_r = np.cov(ref, rowvar=False)
    sd = np.sqrt(np.clip(np.diag(cov_r), 1e-8, None))
    mean_err = float(np.max(np.abs(mean_s - mean_r) / sd))
    cov_err = float(np.linalg.norm(cov_s - cov_r) / max(np.linalg.norm(cov_r), 1e-8))
    return mean_err + cov_err


def _baseline_is(
    target_name: str,
    path: PathSpec,
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    """Self-normalized importance sampling from q0 (simple named baseline)."""
    target = get_target(target_name)
    metered = MeteredTarget(target, max_evals=n_samples + 10)
    key = jax.random.PRNGKey(seed)
    x = np.asarray(path.sample_q0(key, n_samples), dtype=np.float64)
    lq = np.asarray(jax.vmap(path.log_q0)(jnp.asarray(x)), dtype=np.float64)
    lp = np.asarray(jax.vmap(metered.log_prob)(jnp.asarray(x)), dtype=np.float64)
    lw = lp - lq
    lw = lw - np.max(lw)
    log_z = float(np.log(np.mean(np.exp(lw))))
    w = np.exp(lw - np.log(np.sum(np.exp(lw))))
    out = {"log_z": log_z, "mean_x0": float(np.sum(w * x[:, 0])), "evals": float(metered.total_calls)}
    if target.mode_centers is not None and target.true_weights is not None:
        masses = _mode_masses(x, w, np.asarray(target.mode_centers))
        out["mode_tvd"] = float(0.5 * np.abs(masses - np.asarray(target.true_weights)).sum())
    return out


def _pct(a: float, b: float) -> str:
    return f"{a:.4f}/{b:.4f}"


# ---------------------------------------------------------------------------
# Per-target TCE evaluation
# ---------------------------------------------------------------------------


def evaluate_target(
    name: str, split: str, seed: int, width: int
) -> tuple[dict[str, float | bool], list[Check], dict[str, object]]:
    target = get_target(name)
    metered = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
    path = _gaussian_reference(target.dim, REFERENCE_SCALE[name])
    cfg = TCEConfig(
        width=width,
        n_hmc_steps=N_HMC_STEPS,
        n_leapfrog=N_LEAPFROG,
        seed=seed,
    )

    t0 = time.perf_counter()
    res = run_tempering(path, cfg, metered)
    wall = time.perf_counter() - t0

    key = jax.random.PRNGKey(seed + 777)
    ref = np.asarray(target.exact_sample(key, 4000), dtype=np.float64)
    check_no_nans(res.mbar_weights, f"{name}_mbar_weights")
    check_no_nans(res.samples, f"{name}_samples")

    log_z_err = float(abs(res.log_z_mbar[-1] - 0.0))  # normalized targets: true log Z = 0
    swd = sliced_wasserstein_distance(res.final_particles, ref)
    moment_err = _moment_error(res.final_particles, ref)
    chi2_dof = res.chi2 / max(res.chi2_dof, 1)
    t2_ok = gate_asymptotic_exact(swd, moment_err, max_swd=2.5, max_moment_err=2.5)

    checks: list[Check] = [
        Check(f"mbar_logz[{name}]", log_z_err <= 0.25, f"|logZ_hat - logZ_true| = {log_z_err:.4f} (<= 0.25)"),
        Check(f"chi2_cycle[{name}]", chi2_dof <= 5.0, f"chi2/dof = {chi2_dof:.3f} (<= 5)"),
        Check(f"t2_swd[{name}]", bool(t2_ok), f"swd = {swd:.4f} (<= 2.5), moment_err = {moment_err:.4f} (<= 2.5)"),
        Check(
            f"budget[{name}]",
            metered.total_calls <= MAX_EVALS_PER_TARGET and wall <= MAX_WALL_SEC,
            f"{metered.total_calls} evals (<= {MAX_EVALS_PER_TARGET}), {wall:.2f}s",
        ),
    ]

    mode_tvd = float("nan")
    if target.mode_centers is not None and target.true_weights is not None:
        centers = np.asarray(target.mode_centers)
        masses = _mode_masses(res.samples, res.mbar_weights, centers)
        true_w = np.asarray(target.true_weights)
        mode_tvd = float(0.5 * np.abs(masses - true_w).sum())
        checks.append(
            Check(f"mode_weights[{name}]", mode_tvd <= 0.20, f"mode-weight TVD = {mode_tvd:.4f} (<= 0.20)")
        )

    summary: dict[str, float | bool] = {
        "log_z_err": log_z_err,
        "swd": swd,
        "moment_err": moment_err,
        "chi2_dof": chi2_dof,
        "mode_tvd": mode_tvd,
        "wall": wall,
        "evals": float(metered.total_calls),
        "acc_rate": res.acc_rate,
        "n_rungs": float(len(res.ladder)),
    }
    aux = {"result": res, "reference": ref, "target": target}
    return summary, checks, aux


# ---------------------------------------------------------------------------
# T0 coupled tail check
# ---------------------------------------------------------------------------


def evaluate_t0(
    name: str, aux: dict[str, object], seed: int, n_replicates: int, max_steps: int
) -> tuple[dict[str, float | bool], list[Check]]:
    target = aux["target"]
    ref = aux["reference"]
    res = aux["result"]
    centers = None if target.mode_centers is None else np.asarray(target.mode_centers)

    # Draw X0 and Y0 independently from the pooled MBAR ensemble (same law pi0).
    rng = np.random.default_rng(seed)
    probs = res.mbar_weights / res.mbar_weights.sum()
    idx = rng.choice(len(res.samples), size=2 * n_replicates, p=probs, replace=True)
    x0 = res.samples[idx[:n_replicates]]
    y0 = res.samples[idx[n_replicates:]]

    metered = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
    cfg = CoupledConfig(n_replicates=n_replicates, max_steps=max_steps, sigma=T0_SIGMA, seed=seed + 5)
    t0 = time.perf_counter()
    tail = coupled_tail(metered, x0, y0, cfg)
    wall = time.perf_counter() - t0

    true_tail = float(np.mean(ref[:, 0] > 0.0))
    h_fn = lambda x: (x[..., 0] > 0.0).astype(np.float64)  # noqa: E731
    est, tau = t0_estimates(tail, h_fn, k=T0_K, m=T0_M)
    valid = tau <= max_steps
    est_valid = est[valid]

    t0_ok = gate_finite_unbiased(est_valid, true_tail, tol_sigma=3.5)
    mean_est = float(np.mean(est_valid))
    se_est = float(np.std(est_valid, ddof=1) / np.sqrt(len(est_valid)))

    # Meeting-time TV bound: TV(law(X_t), pi) <= P(tau > t) >= |E[H(X_t)] - pi(H)|.
    xs = tail["xs"]
    hx = np.array([h_fn(xs[t]) for t in range(xs.shape[0])])
    tv_checks: list[str] = []
    tv_ok = True
    for t in (10, 25, 50):
        bound = float(np.mean(tau > t))
        gap = float(abs(np.mean(hx[t]) - true_tail))
        se_gap = float(np.std(hx[t] - true_tail, ddof=1) / np.sqrt(len(hx[t])))
        ok = bound + 2.0 * se_gap >= gap
        tv_ok = tv_ok and ok
        tv_checks.append(f"t={t}: bound={bound:.3f} >= gap={gap:.3f}")

    checks = [
        Check(
            f"t0_unbiased[{name}]",
            bool(t0_ok),
            f"mean = {mean_est:.4f} +/- {se_est:.4f}, true = {true_tail:.4f} (z <= 3.5), "
            f"{int(valid.sum())}/{n_replicates} met",
        ),
        Check(
            f"tv_bound[{name}]",
            bool(tv_ok and np.all(valid)),
            "; ".join(tv_checks) + f"; all met = {bool(np.all(valid))}",
        ),
    ]
    summary = {
        "t0_mean": mean_est,
        "t0_se": se_est,
        "t0_true": true_tail,
        "t0_meeting_mean": float(np.mean(tau[valid])) if np.any(valid) else float(max_steps),
        "t0_wall": wall,
        "t0_evals": float(metered.total_calls),
    }
    return summary, checks


# ---------------------------------------------------------------------------
# Width / kernel cost law
# ---------------------------------------------------------------------------


def evaluate_width(name: str, seed: int) -> tuple[dict[str, float | bool], list[Check], list[dict[str, float]]]:
    target = get_target(name)
    metered = MeteredTarget(target, max_evals=50_000)
    width, table = select_width(metered, candidates=(8, 16, 32, 64, 128), repeats=5, seed=seed)
    tput = {int(r["width"]): float(r["throughput"]) for r in table}
    ok = tput[128] >= tput[8]
    check = Check(
        "width_throughput",
        bool(ok),
        f"argmax W = {width}; B/c(B) at 8 = {tput[8]:.1f}, at 128 = {tput[128]:.1f} (samples/s)",
    )
    return {"selected_width": float(width)}, [check], table


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------


def run_experiment(width: int = WIDTH, t0_replicates: int = T0_REPLICATES, t0_steps: int = T0_MAX_STEPS) -> dict:
    checks: list[Check] = []
    summaries: dict[str, dict] = {}
    auxes: dict[str, dict] = {}

    t_start = time.perf_counter()
    for i, name in enumerate(HELD_IN_TARGETS):
        s, c, aux = evaluate_target(name, "held_in", seed=1000 + i, width=width)
        summaries[name] = s
        auxes[name] = aux
        checks.extend(c)
    for i, name in enumerate(HELD_OUT_TARGETS):
        s, c, aux = evaluate_target(name, "held_out", seed=2000 + i, width=width)
        summaries[name] = s
        auxes[name] = aux
        checks.extend(c)
        t0_sum, t0_checks = evaluate_t0(name, aux, seed=3000 + i, n_replicates=t0_replicates, max_steps=t0_steps)
        summaries[name].update(t0_sum)
        checks.extend(t0_checks)

    # Width cost law (reported; throughput is gated)
    w_sum, w_checks, w_table = evaluate_width(HELD_IN_TARGETS[0], seed=4000)
    checks.extend(w_checks)

    # Ladder-length witness: does the adaptive ladder shrink with width?
    ladder_rows = []
    target = get_target(HELD_OUT_TARGETS[0])
    metered = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
    path = _gaussian_reference(target.dim, REFERENCE_SCALE[HELD_OUT_TARGETS[0]])
    cfg = TCEConfig(width=32, n_hmc_steps=N_HMC_STEPS, n_leapfrog=N_LEAPFROG, seed=532)
    res = run_tempering(path, cfg, metered)
    ladder_rows.append({"width": 32.0, "n_rungs": float(len(res.ladder)), "evals": float(metered.total_calls)})
    ladder_rows.append(
        {"width": float(width), "n_rungs": float(summaries[HELD_OUT_TARGETS[0]]["n_rungs"]), "evals": float(summaries[HELD_OUT_TARGETS[0]]["evals"])}
    )

    # Baseline (same reference, same width budget of samples)
    baseline = {}
    for name in HELD_IN_TARGETS:
        path = _gaussian_reference(get_target(name).dim, REFERENCE_SCALE[name])
        baseline[name] = _baseline_is(name, path, BASELINE_EVALS, seed=6001)
    for name in HELD_OUT_TARGETS:
        path = _gaussian_reference(get_target(name).dim, REFERENCE_SCALE[name])
        baseline[name] = _baseline_is(name, path, BASELINE_EVALS, seed=6002)

    hi_name = HELD_IN_TARGETS[0]
    ho_name = HELD_OUT_TARGETS[0]
    hi = summaries[hi_name]
    ho = summaries[ho_name]

    held_in_score = float(-(hi["mode_tvd"] + hi["log_z_err"]))
    held_out_score = float(-(ho["log_z_err"] + abs(ho.get("t0_mean", 0.0) - ho.get("t0_true", 0.0))))
    base_hi = float(-(baseline[hi_name].get("mode_tvd", 0.0) + abs(baseline[hi_name]["log_z"])))
    base_ho = float(-(abs(baseline[ho_name]["log_z"]) + abs(baseline[ho_name]["mean_x0"] - ho.get("t0_true", 0.5))))

    gate_pass = bool(all(c.passed for c in checks))
    wall = time.perf_counter() - t_start

    return {
        "checks": checks,
        "summaries": summaries,
        "baseline": baseline,
        "held_in_score": held_in_score,
        "held_out_score": held_out_score,
        "base_hi": base_hi,
        "base_ho": base_ho,
        "gate_pass": gate_pass,
        "wall": wall,
        "width_table": w_table,
        "ladder_rows": ladder_rows,
        "selected_width": int(w_sum["selected_width"]),
    }


def _print_checks(checks: list[Check]) -> None:
    for c in checks:
        print(f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 120_tempered_coupled_ensemble")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--t0-replicates", type=int, default=T0_REPLICATES)
    parser.add_argument("--t0-steps", type=int, default=T0_MAX_STEPS)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        out = run_with_timeout(
            run_experiment,
            DEFAULT_TIMEOUT_SEC,
            width=args.width,
            t0_replicates=args.t0_replicates,
            t0_steps=args.t0_steps,
        )
        wall = time.perf_counter() - t0
        _print_checks(out["checks"])

        hi_name = HELD_IN_TARGETS[0]
        ho_name = HELD_OUT_TARGETS[0]
        hi = out["summaries"][hi_name]
        ho = out["summaries"][ho_name]
        print("\nwidth table (batched gradient):")
        for r in out["width_table"]:
            print(
                f"  W={int(r['width']):4d}  c(B)={r['cost_sec']*1e3:8.3f} ms  "
                f"c(B)/B={r['per_sample_sec']*1e6:9.3f} us  throughput={r['throughput']:9.1f}/s"
            )
        print("ladder witness:", ", ".join(f"W={int(r['width'])}: {int(r['n_rungs'])} rungs" for r in out["ladder_rows"]))
        print(
            f"\nTCE     held_in_score={out['held_in_score']:.6f} held_out_score={out['held_out_score']:.6f}\n"
            f"baseline held_in_score={out['base_hi']:.6f} held_out_score={out['base_ho']:.6f}"
        )
        print(
            f"held-in {hi_name}: |dlogZ|={hi['log_z_err']:.4f} mode_tvd={hi['mode_tvd']:.4f} "
            f"swd={hi['swd']:.4f} rungs={int(hi['n_rungs'])} evals={int(hi['evals'])} t={hi['wall']:.2f}s"
        )
        print(
            f"held-out {ho_name}: |dlogZ|={ho['log_z_err']:.4f} swd={ho['swd']:.4f} rungs={int(ho['n_rungs'])} "
            f"evals={int(ho['evals'])} t={ho['wall']:.2f}s | T0 mean={ho.get('t0_mean', float('nan')):.4f} "
            f"(true {ho.get('t0_true', float('nan')):.4f}) mean_tau={ho.get('t0_meeting_mean', float('nan')):.1f}"
            f" t0_evals={int(ho.get('t0_evals', 0))} t={ho.get('t0_wall', 0.0):.2f}s"
        )

        notes = (
            f"{args.notes} | hi_dlogZ={hi['log_z_err']:.4f} hi_mode_tvd={hi['mode_tvd']:.4f} "
            f"ho_dlogZ={ho['log_z_err']:.4f} ho_t0={ho.get('t0_mean', float('nan')):.4f}/{ho.get('t0_true', float('nan')):.4f} "
            f"tau={ho.get('t0_meeting_mean', float('nan')):.1f} selected_W={out['selected_width']}"
        ).strip(" |")
        gate_pass = bool(out["gate_pass"] and wall <= MAX_WALL_SEC)

        if not args.no_log:
            # baseline row first, then the PoC row
            log_result(
                "baseline",
                out["base_hi"],
                out["base_ho"],
                True,
                wall,
                f"self-normalized IS from q0, {BASELINE_EVALS} draws | "
                f"hi_mode_tvd={out['baseline'][hi_name].get('mode_tvd', float('nan')):.4f} "
                f"hi_logZ={out['baseline'][hi_name]['log_z']:.4f} "
                f"ho_logZ={out['baseline'][ho_name]['log_z']:.4f} "
                f"ho_mean_x0={out['baseline'][ho_name]['mean_x0']:.4f}",
            )
            log_result(
                args.status if gate_pass else "gate_fail",
                out["held_in_score"],
                out["held_out_score"],
                gate_pass,
                wall,
                notes,
            )

        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"\n[{tag}] wall={wall:.2f}s")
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
