"""Evaluation harness for 111_wiener_drift_collapse.

Verifies the core mathematical claims of issue #9 (Proposal A1):

1. the method's zero-drift series f0 matches two independent numpy
   representations (method-of-images and eigenfunction series) at every T;
2. the method's drifted trial density (f0 times the Girsanov tilt) and the
   harness's reference density both reproduce the closed-form first-passage
   Laplace transform E[exp(-s tau); boundary], which is derived from the
   backward ODE without Girsanov, for both boundaries and several drifts;
3. the exact additive-drift collapse matches brute-force quadrature over u of
   the product of per-trial reference densities (no sufficient statistics, no
   h/Q algebra);
4. the conditional restoration u|data ~ N(h/Q, 1/Q) matches the moments of
   that same quadrature;
5. the exponential-drift 1D quadrature (cached f0) matches a fine reference;
6. a hierarchical regression-slope posterior beta1 obtained with the collapse
   matches direct quadrature.
Wiener series calls are counted where the series is evaluated: the method's
``SERIES`` counter and the harness's ``NP_SERIES`` counter for the baseline.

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
    run_with_timeout,
)
from wiener_drift_collapse import (  # noqa: E402
    SERIES,
    beta1_log_posterior_grid,
    collapse_additive,
    exp_drift_log_marginal,
    log_first_passage_zero_drift,
    person_stats,
    restore_additive,
    wiener_logpdf_trial,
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
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t", lineterminator="\n")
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
# Independent numpy reference densities
# ---------------------------------------------------------------------------

NP_SERIES = {"calls": 0}  # baseline/reference series evaluations, one per trial value


def np_log_f0_images(T: np.ndarray | float, a: float, K: int = 200) -> np.ndarray:
    """Zero-drift (w = 1/2) first-passage log density, method-of-images series (small T)."""
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    k = np.arange(-K, K + 1, dtype=np.float64)[:, None]
    d = 0.5 * a + 2.0 * k * a  # image positions
    e = -(d * d) / (2.0 * T)
    m = np.max(e, axis=0)
    s = np.sum(d * np.exp(e - m), axis=0)
    return np.squeeze(-0.5 * np.log(TWO_PI) - 1.5 * np.log(T) + m + np.log(s))


def np_log_f0_eigen(T: np.ndarray | float, a: float, K: int = 4000) -> np.ndarray:
    """Zero-drift (w = 1/2) first-passage log density, eigenfunction series (large T):
    (pi / a^2) sum_n n sin(n pi / 2) exp(-n^2 pi^2 T / (2 a^2)), first term factored out."""
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    n = np.arange(1, K + 1, dtype=np.float64)[:, None]
    c = np.pi**2 * T / (2.0 * a * a)
    s = np.sum(n * np.sin(0.5 * np.pi * n) * np.exp(-(n * n - 1.0) * c), axis=0)
    return np.squeeze(np.log(np.pi / a**2) - c + np.log(s))


def np_log_f0(T: np.ndarray | float, a: float) -> np.ndarray:
    """Reference zero-drift log density: images below T = a^2, eigenfunctions above."""
    T = np.asarray(T, dtype=np.float64)
    return np.where(T < a * a, np_log_f0_images(np.minimum(T, a * a), a), np_log_f0_eigen(np.maximum(T, a * a), a, K=60))


def np_log_wiener_trial(T: float | np.ndarray, dec: float, a: float, drift: float | np.ndarray) -> np.ndarray:
    """Reference Wiener trial log density (w = 1/2), checked by ``check_laplace_transform``."""
    NP_SERIES["calls"] += 1
    return np_log_f0(T, a) + 0.5 * a * drift * (2.0 * dec - 1.0) - 0.5 * T * drift * drift


def laplace_transform_closed_form(s: float, drift: float, a: float, upper: bool) -> float:
    """E[exp(-s tau); exit at the upper/lower boundary] for start a/2 (backward-ODE solution)."""
    kappa = np.sqrt(drift * drift + 2.0 * s)
    return float(np.exp((0.5 if upper else -0.5) * a * drift) / (2.0 * np.cosh(0.5 * a * kappa)))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


def _trapz_log_integral(log_values: np.ndarray, grid: np.ndarray) -> float:
    m = float(np.max(log_values))
    return m + float(np.log(_trapz(np.exp(log_values - m), grid)))


def _log_g_reference(sc: dict, u: np.ndarray, drift_of_u) -> np.ndarray:
    """log of prior(u) * regression(y | u) * prod_j f(rt_j, dec_j | drift(u)), trial by trial."""
    rt, dec, a, t0 = _make_scenario(sc["rt"], sc["dec"], sc["a"], sc["t0"])
    d = drift_of_u(u)
    lp = sum(np_log_wiener_trial(rt[j] - t0, dec[j], a, d) for j in range(len(rt)))
    return (
        lp - 0.5 * u * u / sc["tau1"] ** 2
        - 0.5 * (sc["e0"] - sc["beta1"] * u) ** 2 / sc["sigma"] ** 2
        - 0.5 * np.log(TWO_PI * sc["sigma"] ** 2)
        - 0.5 * np.log(TWO_PI * sc["tau1"] ** 2)
    )


def dense_u_reference(sc: dict, n_nodes: int = 40001, span: float = 10.0) -> tuple[float, float, float]:
    """Brute-force trapezoid over a wide fixed u grid of the per-trial reference densities.

    Uses no person-level sufficient statistics and no h/Q algebra.
    Returns (log marginal, conditional mean, conditional variance) for additive drift.
    """
    u = np.linspace(-span, span, n_nodes)
    log_g = _log_g_reference(sc, u, lambda uu: sc["alpha1"] + uu)
    m = float(np.max(log_g))
    w = np.exp(log_g - m)
    norm = _trapz(w, u)
    mean = _trapz(w * u, u) / norm
    var = _trapz(w * (u - mean) ** 2, u) / norm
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


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_f0_parity() -> dict:
    """Method f0 vs both numpy representations, so each method branch meets the other series."""
    worst = 0.0
    for a in (0.5, 1.0, 2.0):
        T = np.geomspace(0.02, 2.0, 40) * a * a
        method = np.asarray(log_first_passage_zero_drift(jnp.asarray(T), jnp.asarray(a)))
        for ref in (np_log_f0_images(T, a, K=400), np_log_f0_eigen(T, a)):
            worst = max(worst, float(np.max(np.abs(method - ref))))
    return {"name": "f0_parity_images_and_eigen", "passed": worst <= 1e-7, "err": worst,
            "detail": f"max |log f0 diff| vs both series = {worst:.3e} (tol 1e-7)"}


def check_laplace_transform() -> dict:
    """Drifted trial densities vs the closed-form Laplace transform of the exit time."""
    s_log = np.linspace(np.log(1e-6), np.log(2e3), 40001)
    T = np.exp(s_log)
    worst = 0.0
    for a in (1.0, 1.7):
        for drift in (-2.0, -0.5, 0.0, 0.5, 2.0):
            for dec in (0, 1):
                densities = {
                    "method": np.asarray(wiener_logpdf_trial(jnp.asarray(T), dec, 0.0, a, drift)),
                    "reference": np_log_wiener_trial(T, dec, a, drift),
                }
                for s in (0.0, 0.5, 2.0, 8.0):
                    target = laplace_transform_closed_form(s, drift, a, upper=bool(dec))
                    for log_f in densities.values():
                        est = _trapz(np.exp(log_f - s * T) * T, s_log)
                        worst = max(worst, abs(est - target))
    return {"name": "wiener_density_laplace_transform", "passed": worst <= 1e-6, "err": worst,
            "detail": f"max |E[exp(-s tau); boundary] err| = {worst:.3e} over a in {{1,1.7}}, "
                      "5 drifts, s in {0,0.5,2,8}, both boundaries, method and reference (tol 1e-6)"}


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


def _collapse(sc: dict) -> tuple[jax.Array, jax.Array, jax.Array]:
    rt, dec, a, t0 = _make_scenario(sc["rt"], sc["dec"], sc["a"], sc["t0"])
    stats = person_stats(jnp.asarray(rt), jnp.asarray(dec), jnp.asarray(t0), jnp.asarray(a))
    return collapse_additive(
        stats, jnp.asarray(sc["alpha1"]), jnp.asarray(sc["tau1"]),
        jnp.asarray(sc["beta1"]), jnp.asarray(sc["e0"]), jnp.asarray(sc["sigma"]),
    )


def check_additive_collapse(use_baseline: bool) -> dict:
    worst = 0.0
    calls = 0
    details = []
    for sc in COLLAPSE_SCENARIOS:
        truth = dense_u_reference(sc)[0]
        if use_baseline:
            # Direct 161-node quadrature over u, recomputing every trial's series at every node.
            n_nodes = 161
            u = np.linspace(-6.0 * sc["tau1"], 6.0 * sc["tau1"], n_nodes)
            NP_SERIES["calls"] = 0
            log_g = np.array([_log_g_reference(sc, uk, lambda uu: sc["alpha1"] + uu) for uk in u])
            calls += NP_SERIES["calls"]
            est = _trapz_log_integral(log_g, u)
        else:
            SERIES.reset()
            est = float(_collapse(sc)[0])
            calls += SERIES.calls
        err = abs(est - truth)
        worst = max(worst, err)
        details.append(f"{err:.2e}")
    passed = worst <= 1e-9
    return {"name": "additive_drift_exact_collapse", "passed": passed, "err": worst,
            "calls": calls, "detail": f"max |log marginal err| = {worst:.3e} (tol 1e-9); per-scenario "
                                      + ", ".join(details) + f"; series calls = {calls}"}


def check_restoration() -> dict:
    worst = 0.0
    for sc in COLLAPSE_SCENARIOS:
        _, truth_mean, truth_var = dense_u_reference(sc)
        _, h, Q = _collapse(sc)
        mean, var = restore_additive(h, Q)
        worst = max(worst, abs(float(mean) - truth_mean), abs(float(var) - truth_var))
    passed = worst <= 1e-8
    return {"name": "conditional_drift_restoration", "passed": passed, "err": worst,
            "detail": f"max |mean/var err| = {worst:.3e} (tol 1e-8)"}


EXP_SCENARIO = dict(rt=[1.1, 0.85, 1.6, 1.25, 0.95], dec=[1, 0, 1, 0, 1], a=1.3, t0=0.3,
                    alpha1=0.1, tau1=0.7, beta1=0.6, e0=0.3, sigma=0.9)


def check_exponential_drift(use_baseline: bool) -> dict:
    sc = EXP_SCENARIO
    drift = lambda uu: np.exp(sc["alpha1"] + uu)  # noqa: E731
    u_ref = np.linspace(-10.0, 10.0, 40001)
    reference = _trapz_log_integral(_log_g_reference(sc, u_ref, drift), u_ref)
    if use_baseline:
        # Direct 2001-node quadrature, recomputing every trial's series at every node.
        u = np.linspace(-12.0 * sc["tau1"], 12.0 * sc["tau1"], 2001)
        NP_SERIES["calls"] = 0
        est = _trapz_log_integral(np.array([_log_g_reference(sc, uk, drift) for uk in u]), u)
        calls = NP_SERIES["calls"]
    else:
        rt, dec, a, t0 = _make_scenario(sc["rt"], sc["dec"], sc["a"], sc["t0"])
        SERIES.reset()
        stats = person_stats(jnp.asarray(rt), jnp.asarray(dec), jnp.asarray(t0), jnp.asarray(a))
        est = float(exp_drift_log_marginal(
            stats, jnp.asarray(sc["alpha1"]), jnp.asarray(sc["tau1"]), jnp.asarray(sc["beta1"]),
            jnp.asarray(sc["e0"]), jnp.asarray(sc["sigma"]), n_nodes=4001,
        ))
        calls = SERIES.calls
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
    """Inverse-CDF sample of the first-passage time from the reference density."""
    s = np.linspace(np.log(1e-6), np.log(60.0), 20000)
    T = np.exp(s)
    dens = np.exp(np_log_wiener_trial(T, dec, a, drift)) * T  # density in log-T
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
        p_up = laplace_transform_closed_form(0.0, float(drift[i]), BENCH["a"], upper=True)
        for j in range(M):
            dj = 1 if rng.random() < p_up else 0
            dec[i, j] = dj
            rt[i, j] = _sample_ddm_t(dj, float(drift[i]), BENCH["a"], rng) + BENCH["t0"]
    return dict(rt=rt, dec=dec, u2=u2, u3=u3, y=y)


def _normalize_log_curve(logp: np.ndarray, grid: np.ndarray) -> np.ndarray:
    w = np.exp(logp - np.max(logp))
    return np.log(np.maximum(w / _trapz(w, grid), 1e-300))


def _quadrature_beta1_curve(data: dict, grid: np.ndarray, n_quad: int, per_node: bool) -> np.ndarray:
    """Unnormalized log posterior of beta1 by direct quadrature over every person's u.

    ``per_node=True`` recomputes every trial's series at every node (the baseline);
    otherwise each trial density is evaluated once, vectorized over the nodes (reference).
    """
    rt, dec = data["rt"], data["dec"]
    e0 = data["y"] - BENCH["beta0"] - BENCH["beta2"] * data["u2"] - BENCH["beta3"] * data["u3"]
    u = np.linspace(-6.0 * BENCH["tau1"], 6.0 * BENCH["tau1"], n_quad)
    drift = lambda uu: BENCH["alpha1"] + uu  # noqa: E731
    logp = np.empty_like(grid)
    for g_idx, b1 in enumerate(grid):
        total = 0.0
        for i in range(rt.shape[0]):
            sc = dict(rt=rt[i], dec=dec[i], a=BENCH["a"], t0=BENCH["t0"], tau1=BENCH["tau1"],
                      beta1=b1, e0=e0[i], sigma=BENCH["sigma"])
            if per_node:
                log_g = np.array([_log_g_reference(sc, uk, drift) for uk in u])
            else:
                log_g = _log_g_reference(sc, u, drift)
            total += _trapz_log_integral(log_g, u)
        logp[g_idx] = total - 0.5 * b1**2
    return logp


def check_beta1(use_baseline: bool) -> dict:
    data = _make_benchmark_data()
    grid = np.linspace(-2.5, 2.5, 41)
    t0 = time.perf_counter()
    if use_baseline:
        NP_SERIES["calls"] = 0
        logp = _quadrature_beta1_curve(data, grid, n_quad=161, per_node=True)
        calls = NP_SERIES["calls"]
    else:
        SERIES.reset()
        logp_j = beta1_log_posterior_grid(
            jnp.asarray(data["rt"]), jnp.asarray(data["dec"]),
            jnp.asarray(BENCH["t0"]), jnp.asarray(BENCH["a"]),
            jnp.asarray(data["u2"]), jnp.asarray(data["u3"]), jnp.asarray(data["y"]),
            jnp.asarray(BENCH["beta0"]), jnp.asarray(BENCH["beta2"]), jnp.asarray(BENCH["beta3"]),
            jnp.asarray(BENCH["alpha1"]), jnp.asarray(BENCH["tau1"]), jnp.asarray(BENCH["sigma"]),
            jnp.asarray(grid),
        )
        logp = np.asarray(logp_j, dtype=np.float64)
        calls = SERIES.calls
    wall = time.perf_counter() - t0

    ref_logp = _quadrature_beta1_curve(data, grid, n_quad=401, per_node=False)
    ref = _normalize_log_curve(ref_logp, grid)
    cur = _normalize_log_curve(logp, grid)
    max_log_err = float(np.max(np.abs(cur - ref)))

    def _mean_ci(lp: np.ndarray) -> tuple[float, float]:
        w = np.exp(lp)
        cdf = np.cumsum((w[:-1] + w[1:]) * 0.5 * np.diff(grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        mean = _trapz(w * grid, grid)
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
        check_laplace_transform(),
        check_additive_collapse(use_baseline),
        check_restoration(),
        check_exponential_drift(use_baseline),
        check_beta1(use_baseline),
    ]
    for c in checks:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")

    # Each error is scaled by its own check's tolerance.
    calls_in = int(checks[2]["calls"])
    calls_out = int(checks[4]["calls"]) + int(checks[5]["calls"])
    held_in_score = -max(checks[2]["err"] / 1e-9, checks[3]["err"] / 1e-8) - 0.01 * np.log10(1.0 + calls_in)
    held_out_score = -max(checks[4]["err"] / 1e-6, checks[5]["err"] / 5e-3) - 0.01 * np.log10(1.0 + calls_out)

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
