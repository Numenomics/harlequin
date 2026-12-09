"""[IMMUTABLE] Evaluation harness for 111_wiener_drift_collapse.

Verifies the core mathematical claims of issue #9 (Proposal A1):

1. the zero-drift first-passage series f0 is reproduced by an independent
   reflection-series ground truth;
2. the drift tilt reproduces the analytic Wiener absorption probability
   (and the total density integrates to one);
3. the exact additive-drift Gaussian collapse matches dense 1D quadrature;
4. the conditional restoration u|data ~ N(h/Q, 1/Q) matches quadrature moments;
5. the exponential-drift 1D quadrature (cached f0) matches a nested reference
   quadrature at zero extra Wiener series calls;
6. a hierarchical regression-slope posterior beta1 obtained with the collapse
   matches a direct-quadrature baseline at a fraction of the series calls.

Run with ``--baseline`` to log the direct-quadrature baseline row instead of
the collapsed PoC row.  ``--no-log`` skips writing results.tsv.
"""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Enables jax_enable_x64
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from wiener_drift_collapse import (  # noqa: E402
    PersonStats,
    beta1_log_posterior_grid,
    collapse_additive,
    exp_drift_log_marginal,
    log_first_passage_zero_drift,
    person_stats,
    restore_additive,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 280.0
MAX_WALL_SEC = 240.0
MAX_SERIES_EVALS = 6000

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

TWO_PI = 2.0 * np.pi


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        # Remote (Colab) runs pack no .git; a local .git_sha file records the
        # commit whose working tree was executed.
        sha_file = Path(__file__).resolve().parent / ".git_sha"
        if sha_file.exists():
            return sha_file.read_text().strip()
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
# Independent numpy ground truth (reflection series only)
# ---------------------------------------------------------------------------


def np_log_f0(T: np.ndarray | float, a: float, K: int = 200) -> np.ndarray:
    """Zero-drift first-passage log density via the reflection series."""
    T = np.asarray(T, dtype=np.float64)
    k = np.arange(-K, K + 1, dtype=np.float64)
    d1 = 0.5 * a - 2.0 * k * a
    d2 = 1.5 * a - 2.0 * k * a
    e1 = -(d1[:, None] * d1[:, None]) / (2.0 * T)
    e2 = -(d2[:, None] * d2[:, None]) / (2.0 * T)
    m = np.maximum(np.max(e1, axis=0), np.max(e2, axis=0))
    s = np.sum(d1[:, None] * np.exp(e1 - m) - d2[:, None] * np.exp(e2 - m), axis=0)
    out = -np.log(2.0) - 0.5 * np.log(TWO_PI) - 1.5 * np.log(T) + m + np.log(np.maximum(s, 1e-300))
    return np.squeeze(out)


def np_log_wiener_trial(T: float, dec: float, a: float, drift: float) -> float:
    return float(np_log_f0(T, a)) + 0.5 * a * drift * (2.0 * dec - 1.0) - 0.5 * T * drift * drift


def np_absorption_prob(drift: float, a: float, w: float = 0.5) -> float:
    z = w * a
    if abs(drift) < 1e-12:
        return z / a
    return float(-np.expm1(-2.0 * drift * z) / -np.expm1(-2.0 * drift * a))


def _trapz_log_integral(log_values: np.ndarray, grid: np.ndarray) -> float:
    m = float(np.max(log_values))
    w = np.exp(log_values - m)
    integ = np.trapezoid(w, grid) if hasattr(np, "trapezoid") else np.trapz(w, grid)
    return m + float(np.log(integ))


def dense_u_log_marginal(
    log_f0: float,
    A: float,
    T: float,
    alpha1: float,
    tau1: float,
    beta1: float,
    e0: float,
    sigma: float,
    n_nodes: int = 4001,
) -> tuple[float, float, float]:
    """Dense trapezoid ground truth for the u integral; returns (log_marg, mean, var)."""
    Q = 1.0 / tau1**2 + T + beta1**2 / sigma**2
    h = A - T * alpha1 + beta1 * e0 / sigma**2
    mode = h / Q
    sd = 1.0 / np.sqrt(Q)
    u = np.linspace(mode - 12.0 * sd, mode + 12.0 * sd, n_nodes)
    d = alpha1 + u
    log_g = (
        log_f0 + A * d - 0.5 * T * d * d
        - 0.5 * u * u / tau1**2
        - 0.5 * (e0 - beta1 * u) ** 2 / sigma**2
        - 0.5 * np.log(TWO_PI * tau1**2)
    )
    m = float(np.max(log_g))
    w = np.exp(log_g - m)
    norm = float(np.trapezoid(w, u) if hasattr(np, "trapezoid") else np.trapz(w, u))
    mean = float((np.trapezoid(w * u, u) if hasattr(np, "trapezoid") else np.trapz(w * u, u)) / norm)
    var = float(
        (np.trapezoid(w * (u - mean) ** 2, u) if hasattr(np, "trapezoid") else np.trapz(w * (u - mean) ** 2, u))
        / norm
    )
    return m + float(np.log(norm)), mean, var


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------


def _make_scenario(
    rt: list[float], dec: list[int], a: float, t0: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    rt_np = np.asarray(rt, dtype=np.float64)
    dec_np = np.asarray(dec, dtype=np.float64)
    assert np.all(rt_np - t0 > 0.0), "non-decision time must be below every RT"
    return rt_np, dec_np, a, t0


def _np_stats(rt: np.ndarray, dec: np.ndarray, a: float, t0: float) -> tuple[float, float, float]:
    Tj = rt - t0
    return float(np.sum(np_log_f0(Tj, a))), float(0.5 * a * np.sum(2.0 * dec - 1.0)), float(np.sum(Tj))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_f0_parity() -> dict:
    a_vals = [0.5, 1.0, 2.0]
    t_ratios = np.geomspace(0.02, 2.0, 40)
    worst = 0.0
    for a in a_vals:
        T = jnp.asarray(t_ratios * a * a, dtype=jnp.float64)
        method = np.asarray(log_first_passage_zero_drift(T, jnp.asarray(a, dtype=jnp.float64)))
        ref = np_log_f0(np.asarray(T), a, K=400)
        worst = max(worst, float(np.max(np.abs(method - ref))))
    passed = worst <= 1e-7
    return {"name": "f0_parity_reflection_vs_eigen", "passed": passed, "err": worst,
            "detail": f"max |log f0 diff| = {worst:.3e} (tol 1e-7)"}


def check_absorption() -> dict:
    a = 1.0
    s = np.linspace(np.log(1e-6), np.log(2e3), 40001)
    T = np.exp(s)
    base = np_log_f0(T, a)
    worst = 0.0
    rows = []
    for drift in (-2.0, -0.5, 0.0, 0.5, 2.0):
        f_up = np.exp(base + 0.5 * a * drift - 0.5 * T * drift * drift)
        f_low = np.exp(base - 0.5 * a * drift - 0.5 * T * drift * drift)
        p_up = float(np.trapezoid(f_up * T, s) if hasattr(np, "trapezoid") else np.trapz(f_up * T, s))
        p_all = float(
            np.trapezoid((f_up + f_low) * T, s) if hasattr(np, "trapezoid") else np.trapz((f_up + f_low) * T, s)
        )
        target = np_absorption_prob(drift, a)
        err = max(abs(p_up - target), abs(p_all - 1.0))
        worst = max(worst, err)
        rows.append(f"d={drift:+.1f}: P_up={p_up:.6f} vs {target:.6f}")
    passed = worst <= 1e-5
    return {"name": "wiener_tilt_absorption_probability", "passed": passed, "err": worst,
            "detail": f"max err = {worst:.3e} (tol 1e-5); " + "; ".join(rows)}


COLLAPSE_SCENARIOS = [
    dict(rt=[1.2, 0.9, 1.7, 1.1, 1.5], dec=[1, 0, 1, 1, 0], a=1.4, t0=0.25,
         alpha1=0.4, tau1=0.8, beta1=0.7, e0=0.5, sigma=1.0),
    dict(rt=[0.7, 0.8, 0.65, 0.9], dec=[0, 0, 0, 0], a=1.0, t0=0.2,
         alpha1=-0.6, tau1=0.5, beta1=-0.5, e0=-1.2, sigma=0.7),
    dict(rt=[1.0, 1.05, 0.98, 1.2, 1.1, 1.3], dec=[1, 1, 0, 1, 0, 1], a=1.8, t0=0.95,
         alpha1=0.2, tau1=2.0, beta1=1.1, e0=0.8, sigma=0.5),
    dict(rt=[2.0, 1.8, 2.3], dec=[0, 1, 0], a=2.2, t0=0.3,
         alpha1=-0.3, tau1=1.0, beta1=0.0, e0=0.4, sigma=1.2),
]


def _scenario_stats(sc: dict) -> PersonStats:
    rt, dec, a, t0 = _make_scenario(sc["rt"], sc["dec"], sc["a"], sc["t0"])
    return person_stats(
        jnp.asarray(rt), jnp.asarray(dec), jnp.asarray(t0), jnp.asarray(a)
    ), (rt, dec, a, t0)


def check_additive_collapse(use_baseline: bool) -> dict:
    worst = 0.0
    calls = 0
    details = []
    for sc in COLLAPSE_SCENARIOS:
        stats_j, (rt, dec, a, t0) = _scenario_stats(sc)
        logf0, A, T = _np_stats(rt, dec, a, t0)
        if use_baseline:
            # Direct quadrature over u, recomputing the Wiener series at every node.
            n_nodes = 161
            Q = 1.0 / sc["tau1"] ** 2 + T + sc["beta1"] ** 2 / sc["sigma"] ** 2
            h = A - T * sc["alpha1"] + sc["beta1"] * sc["e0"] / sc["sigma"] ** 2
            sd = 1.0 / np.sqrt(Q)
            u = np.linspace(h / Q - 12 * sd, h / Q + 12 * sd, n_nodes)
            calls += n_nodes * len(rt)
            log_g = np.empty_like(u)
            for k, uk in enumerate(u):
                d = sc["alpha1"] + uk
                # naive: recompute each trial's Wiener series at this node
                lp = sum(
                    np_log_wiener_trial(rt[j] - t0, dec[j], a, d) for j in range(len(rt))
                )
                log_g[k] = (
                    lp - 0.5 * uk * uk / sc["tau1"] ** 2
                    - 0.5 * (sc["e0"] - sc["beta1"] * uk) ** 2 / sc["sigma"] ** 2
                    - 0.5 * np.log(TWO_PI * sc["tau1"] ** 2)
                )
            est = _trapz_log_integral(log_g, u)
            err = abs(est - dense_u_log_marginal(logf0, A, T, sc["alpha1"], sc["tau1"],
                                                  sc["beta1"], sc["e0"], sc["sigma"])[0])
        else:
            calls += len(rt)  # f0 cached once per trial
            est, _, _ = collapse_additive(
                stats_j, jnp.asarray(sc["alpha1"]), jnp.asarray(sc["tau1"]),
                jnp.asarray(sc["beta1"]), jnp.asarray(sc["e0"]), jnp.asarray(sc["sigma"]),
            )
            truth = dense_u_log_marginal(logf0, A, T, sc["alpha1"], sc["tau1"],
                                         sc["beta1"], sc["e0"], sc["sigma"])[0]
            err = abs(float(est) - truth)
        worst = max(worst, err)
        details.append(f"{err:.2e}")
    passed = worst <= 1e-9
    return {"name": "additive_drift_exact_collapse", "passed": passed, "err": worst,
            "calls": calls, "detail": f"max |log marginal err| = {worst:.3e} (tol 1e-9); per-scenario " + ", ".join(details)}


def check_restoration() -> dict:
    worst = 0.0
    for sc in COLLAPSE_SCENARIOS:
        stats_j, (rt, dec, a, t0) = _scenario_stats(sc)
        logf0, A, T = _np_stats(rt, dec, a, t0)
        _, truth_mean, truth_var = dense_u_log_marginal(
            logf0, A, T, sc["alpha1"], sc["tau1"], sc["beta1"], sc["e0"], sc["sigma"]
        )
        _, h, Q = collapse_additive(
            stats_j, jnp.asarray(sc["alpha1"]), jnp.asarray(sc["tau1"]),
            jnp.asarray(sc["beta1"]), jnp.asarray(sc["e0"]), jnp.asarray(sc["sigma"]),
        )
        mean, var = restore_additive(h, Q)
        worst = max(worst, abs(float(mean) - truth_mean), abs(float(var) - truth_var))
    passed = worst <= 1e-8
    return {"name": "conditional_drift_restoration", "passed": passed, "err": worst,
            "detail": f"max |mean/var err| = {worst:.3e} (tol 1e-8)"}


EXP_SCENARIO = dict(rt=[1.1, 0.85, 1.6, 1.25, 0.95], dec=[1, 0, 1, 0, 1], a=1.3, t0=0.3,
                    alpha1=0.1, tau1=0.7, beta1=0.6, e0=0.3, sigma=0.9)


def _np_exp_log_marginal(sc: dict, n_nodes: int, count_calls: bool) -> tuple[float, int]:
    rt, dec, a, t0 = _make_scenario(sc["rt"], sc["dec"], sc["a"], sc["t0"])
    logf0, A, T = _np_stats(rt, dec, a, t0)
    Q = 1.0 / sc["tau1"] ** 2 + T + sc["beta1"] ** 2 / sc["sigma"] ** 2
    h = A - T * sc["alpha1"] + sc["beta1"] * sc["e0"] / sc["sigma"] ** 2
    sd = 1.0 / np.sqrt(Q)
    u = np.linspace(h / Q - 14 * sd, h / Q + 14 * sd, n_nodes)
    calls = 0
    log_g = np.empty_like(u)
    for k, uk in enumerate(u):
        d = np.exp(sc["alpha1"] + uk)
        if count_calls:
            lp = sum(np_log_wiener_trial(rt[j] - t0, dec[j], a, d) for j in range(len(rt)))
            calls += len(rt)
        else:
            lp = logf0 + A * d - 0.5 * T * d * d
        log_g[k] = (
            lp - 0.5 * uk * uk / sc["tau1"] ** 2
            - 0.5 * (sc["e0"] - sc["beta1"] * uk) ** 2 / sc["sigma"] ** 2
            - 0.5 * np.log(TWO_PI * sc["tau1"] ** 2)
        )
    return _trapz_log_integral(log_g, u), calls


def check_exponential_drift(use_baseline: bool) -> dict:
    stats_j, _ = _scenario_stats(EXP_SCENARIO)
    reference, _ = _np_exp_log_marginal(EXP_SCENARIO, n_nodes=20001, count_calls=False)
    if use_baseline:
        est, calls = _np_exp_log_marginal(EXP_SCENARIO, n_nodes=2001, count_calls=True)
    else:
        calls = len(EXP_SCENARIO["rt"])  # f0 cached once per trial
        est = float(
            exp_drift_log_marginal(
                stats_j, jnp.asarray(EXP_SCENARIO["alpha1"]), jnp.asarray(EXP_SCENARIO["tau1"]),
                jnp.asarray(EXP_SCENARIO["beta1"]), jnp.asarray(EXP_SCENARIO["e0"]),
                jnp.asarray(EXP_SCENARIO["sigma"]), n_nodes=4001,
            )
        )
    err = abs(est - reference)
    passed = err <= 1e-6
    return {"name": "exponential_drift_cached_f0_quadrature", "passed": passed, "err": err,
            "calls": calls,
            "detail": f"|log marginal err| = {err:.3e} (tol 1e-6), series calls = {calls}"}


# --- hierarchical beta1 benchmark -----------------------------------------

BENCH = dict(
    N=10, M=5, a=1.5, t0=0.2, tau1=0.8, alpha1=0.5,
    beta0=0.4, beta1=0.8, beta2=-0.5, beta3=0.3, sigma=1.0, seed=111,
)


def _sample_ddm_t(dec: int, drift: float, a: float, rng: np.random.Generator) -> float:
    """Inverse-CDF sample of the first-passage time from the reflection series."""
    s = np.linspace(np.log(1e-6), np.log(60.0), 20000)
    T = np.exp(s)
    base = np_log_f0(T, a)
    tilt = 0.5 * a * drift * (2 * dec - 1) - 0.5 * T * drift * drift
    dens = np.exp(base + tilt) * T  # density in log-T
    dens = np.maximum(dens, 0.0)
    cdf = np.cumsum(dens)
    cdf /= cdf[-1]
    return float(np.interp(rng.random(), cdf, T))


def _make_benchmark_data() -> dict:
    rng = np.random.default_rng(BENCH["seed"])
    N, M = BENCH["N"], BENCH["M"]
    u1 = rng.normal(0.0, BENCH["tau1"], size=N)
    u2 = rng.normal(size=N)
    u3 = rng.normal(size=N)
    y = (
        BENCH["beta0"] + BENCH["beta1"] * u1 + BENCH["beta2"] * u2 + BENCH["beta3"] * u3
        + rng.normal(0.0, BENCH["sigma"], size=N)
    )
    drift = BENCH["alpha1"] + u1
    rt = np.empty((N, M))
    dec = np.empty((N, M))
    for i in range(N):
        p_up = np_absorption_prob(float(drift[i]), BENCH["a"])
        for j in range(M):
            dj = 1 if rng.random() < p_up else 0
            dec[i, j] = dj
            rt[i, j] = _sample_ddm_t(dj, float(drift[i]), BENCH["a"], rng) + BENCH["t0"]
    return dict(rt=rt, dec=dec, u2=u2, u3=u3, y=y)


def _normalize_log_curve(logp: np.ndarray, grid: np.ndarray) -> np.ndarray:
    m = np.max(logp)
    w = np.exp(logp - m)
    w /= np.trapezoid(w, grid) if hasattr(np, "trapezoid") else np.trapz(w, grid)
    return np.log(np.maximum(w, 1e-300))


def _baseline_beta1_curve(data: dict, grid: np.ndarray, n_quad: int = 161) -> tuple[np.ndarray, int]:
    rt, dec = data["rt"], data["dec"]
    N = rt.shape[0]
    e0 = data["y"] - BENCH["beta0"] - BENCH["beta2"] * data["u2"] - BENCH["beta3"] * data["u3"]
    logp = np.empty_like(grid)
    calls = 0
    for g_idx, b1 in enumerate(grid):
        total = 0.0
        for i in range(N):
            logf0, A, T = _np_stats(rt[i], dec[i], BENCH["a"], BENCH["t0"])
            Q = 1.0 / BENCH["tau1"] ** 2 + T + b1**2 / BENCH["sigma"] ** 2
            h = A - T * BENCH["alpha1"] + b1 * e0[i] / BENCH["sigma"] ** 2
            sd = 1.0 / np.sqrt(Q)
            u = np.linspace(h / Q - 12 * sd, h / Q + 12 * sd, n_quad)
            calls += n_quad * rt.shape[1]
            log_g = np.empty_like(u)
            for k, uk in enumerate(u):
                d = BENCH["alpha1"] + uk
                lp = sum(
                    np_log_wiener_trial(rt[i, j] - BENCH["t0"], dec[i, j], BENCH["a"], d)
                    for j in range(rt.shape[1])
                )
                log_g[k] = (
                    lp - 0.5 * uk * uk / BENCH["tau1"] ** 2
                    - 0.5 * (e0[i] - b1 * uk) ** 2 / BENCH["sigma"] ** 2
                    - 0.5 * np.log(TWO_PI * BENCH["tau1"] ** 2)
                )
            total += _trapz_log_integral(log_g, u)
        logp[g_idx] = total - 0.5 * (b1 / 1.0) ** 2
    return logp, calls


def check_beta1(use_baseline: bool) -> dict:
    data = _make_benchmark_data()
    grid = np.linspace(-2.5, 2.5, 41)
    t0 = time.perf_counter()
    if use_baseline:
        logp, calls = _baseline_beta1_curve(data, grid)
    else:
        logp_j = beta1_log_posterior_grid(
            jnp.asarray(data["rt"]), jnp.asarray(data["dec"]),
            jnp.asarray(BENCH["t0"]), jnp.asarray(BENCH["a"]),
            jnp.asarray(data["u2"]), jnp.asarray(data["u3"]), jnp.asarray(data["y"]),
            jnp.asarray(BENCH["beta0"]), jnp.asarray(BENCH["beta2"]), jnp.asarray(BENCH["beta3"]),
            jnp.asarray(BENCH["alpha1"]), jnp.asarray(BENCH["tau1"]), jnp.asarray(BENCH["sigma"]),
            jnp.asarray(grid),
        )
        logp = np.asarray(logp_j, dtype=np.float64)
        calls = data["rt"].size  # one cached f0 per trial, reused across all beta1
    wall = time.perf_counter() - t0

    ref_logp, _ = _baseline_beta1_curve(data, grid, n_quad=401)
    ref = _normalize_log_curve(ref_logp, grid)
    cur = _normalize_log_curve(logp, grid)
    max_log_err = float(np.max(np.abs(cur - ref)))

    def _mean_ci(lp: np.ndarray) -> tuple[float, float]:
        m = np.max(lp)
        w = np.exp(lp - m)
        w /= (np.trapezoid(w, grid) if hasattr(np, "trapezoid") else np.trapz(w, grid))
        cdf = np.cumsum((w[:-1] + w[1:]) * 0.5 * np.diff(grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        mean = float(np.trapezoid(w * grid, grid) if hasattr(np, "trapezoid") else np.trapz(w * grid, grid))
        lo, hi = np.interp([0.025, 0.975], cdf, grid)
        return mean, float(hi - lo)

    mean_c, width_c = _mean_ci(cur)
    mean_r, width_r = _mean_ci(ref)
    passed = max_log_err <= 5e-3 and abs(width_c - width_r) <= 5e-2
    return {
        "name": "hierarchical_beta1_slope_interval",
        "passed": passed,
        "err": max_log_err,
        "calls": calls,
        "wall": wall,
        "detail": (
            f"max |normalized log posterior diff| = {max_log_err:.3e} (tol 5e-3); "
            f"post mean {mean_c:.3f} vs {mean_r:.3f}, 95% width {width_c:.3f} vs {width_r:.3f}; "
            f"series calls = {calls}, wall = {wall:.2f}s"
        ),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_experiment(use_baseline: bool = False) -> dict:
    checks = [
        check_f0_parity(),
        check_absorption(),
        check_additive_collapse(use_baseline),
        check_restoration(),
        check_exponential_drift(use_baseline),
        check_beta1(use_baseline),
    ]
    for c in checks:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")

    held_in_err = max(checks[2]["err"], checks[3]["err"])
    held_out_err = max(checks[4]["err"], checks[5]["err"])
    calls_in = int(checks[2].get("calls", 0))
    calls_out = int(checks[4].get("calls", 0)) + int(checks[5].get("calls", 0))

    held_in_score = -(held_in_err / 1e-9) - 0.01 * np.log10(1.0 + calls_in)
    held_out_score = -max(held_out_err / 1e-6, checks[5]["err"] / 5e-3) - 0.01 * np.log10(1.0 + calls_out)

    gate_pass = all(c["passed"] for c in checks) and (
        use_baseline or (calls_out <= MAX_SERIES_EVALS and calls_in <= MAX_SERIES_EVALS)
    )
    return {
        "held_in_score": float(held_in_score),
        "held_out_score": float(held_out_score),
        "gate_pass": bool(gate_pass),
        "calls_in": calls_in,
        "calls_out": calls_out,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 111_wiener_drift_collapse")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--baseline", action="store_true", help="Run the direct-quadrature baseline")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, args.baseline)
        wall = time.perf_counter() - t0
        gate_pass = bool(res["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_score={res['held_in_score']:.4f} ho_score={res['held_out_score']:.4f} "
            f"calls_in={res['calls_in']} calls_out={res['calls_out']}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        status = args.status if gate_pass else "gate_fail"
        if args.baseline and args.status == "ok":
            status = "baseline"
        if not args.no_log:
            log_result(status, float(res["held_in_score"]), float(res["held_out_score"]),
                       gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={res['held_in_score']:.6f} "
              f"held_out_score={res['held_out_score']:.6f} wall={wall:.2f}s | {summary}")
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
