"""[IMMUTABLE] Evaluation harness for 114_randomized_bracket_unbias.

Checks the central claims of GitHub issue #12:

1. Deterministic ratio brackets enclose mu = int h f / int f with a positive
   denominator lower bound, and their midpoints converge geometrically.
2. The measured convergence exponent s and work exponent r satisfy 2s > r for a
   smooth family, and the single-term Rhee-Glynn estimator H = a_0 + Delta_L/p_L
   is finite-sample unbiased there (T0 gate).
3. In the valid regime r < gamma < 2s the terms of both the E[work] and the
   Var(H) series decay geometrically; in a negative-control sequence with
   2s <= r no gamma on a grid makes both decay.
4. The Bernoulli-factory event variant (draw U once, refine until U leaves the
   bracket, return 1[U < mu]) is unbiased with the predicted finite E[work]
   when s > r, and its empirical work keeps growing with the cap when s < r.
5. The replicate logger resumes an interrupted run into a log identical to an
   uninterrupted one, keeping censored replicates.

Baselines at matched work: SNIS and deterministic midpoint-rule quadrature
with as many target evaluations as the randomized estimator's mean work.

Results are appended to results.tsv unless --no-log is given.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from randomized_bracket_unbias import (  # noqa: E402
    BracketLevel,
    Interval,
    Jet,
    ReplicateLogger,
    TargetFamily,
    build_levels,
    convergence_exponent,
    event_replicates,
    expected_event_work,
    geometric_probs,
    single_term_replicates,
    term_slopes,
    work_exponent,
)
from shared.gates import (  # noqa: E402
    TimeoutError,
    gate_t0_finite_unbiased,
    gate_t1_certified_bounds,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 240.0
MAX_WALL_SEC = 300.0
N_REPLICATES = 4000

TWO_PI = 2.0 * np.pi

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


# ---------------------------------------------------------------------------
# Test families on [0, 1]
# ---------------------------------------------------------------------------


def _smooth_f(x: Jet) -> Jet:
    # 1 + 0.5 cos(2 pi x): smooth, positive (min 0.5)
    return 1.0 + 0.5 * (x * TWO_PI).cos()


def _smooth_h(x: Jet) -> Jet:
    return x * x


KINK = 1.0 / 3.0  # not a dyadic point, and breaks the symmetry that would make mu = 1/2 trivial


def _rough_f(x: Jet) -> Jet:
    # 1 + 0.5 sqrt|x - 1/3|: a square-root kink inside a panel at every level
    return 1.0 + 0.5 * ((x - KINK).abs()).sqrt()


def _rough_h(x: Jet) -> Jet:
    return x


# mu_smooth = int x^2 f / int f with int cos = 0, int x^2 cos(2 pi x) = 1/(2 pi^2)
MU_SMOOTH = 1.0 / 3.0 + 1.0 / (4.0 * np.pi**2)  # = 0.358657...
def _rough_mu(c):
    """int x f / int f for f = 1 + 0.5 |x - c|^(1/2) on [0, 1]; c may be float or Decimal.

    s0 = int |x-c|^(1/2) = (2/3)(c^(3/2) + (1-c)^(3/2)),
    s1 = int (x-c)|x-c|^(1/2) = (2/5)((1-c)^(5/2) - c^(5/2)),
    int x f = 1/2 + (s1 + c s0)/2,  int f = 1 + s0/2.
    """
    def pw(v, k):  # v^(k/2)
        return (v**k).sqrt() if hasattr(v, "sqrt") else float(v) ** (k / 2.0)

    s0 = 2 * (pw(c, 3) + pw(1 - c, 3)) / 3
    s1 = 2 * (pw(1 - c, 5) - pw(c, 5)) / 5
    return (1 + (s1 + c * s0)) / 2 / (1 + s0 / 2)


MU_ROUGH = _rough_mu(KINK)

# Near-singular family: f = (x + eps)^(-alpha) on [0, 1].  Until the grid resolves
# eps the bracket error decays only like h^(1 - alpha); with alpha = 0.8 that is
# s0 = 0.2, so 2s <= r and the sufficient condition of the proposal fails.
SING_EPS = 2.0**-8
SING_ALPHA = 0.8
_I0 = ((1.0 + SING_EPS) ** (1.0 - SING_ALPHA) - SING_EPS ** (1.0 - SING_ALPHA)) / (1.0 - SING_ALPHA)
_I1 = ((1.0 + SING_EPS) ** (2.0 - SING_ALPHA) - SING_EPS ** (2.0 - SING_ALPHA)) / (2.0 - SING_ALPHA)
MU_SING = _I1 / _I0


def _sing_f(x: Jet) -> Jet:
    return (x + SING_EPS) ** (-SING_ALPHA)


def _sing_h(x: Jet) -> Jet:
    return x + SING_EPS


SMOOTH = TargetFamily(
    name="smooth_cosine",
    f=_smooth_f,
    h=_smooth_h,
    true_mu=float(MU_SMOOTH),
    analytic_s=2.0,
    description="f = 1 + 0.5 cos(2 pi x), h = x^2 on [0,1]",
)
ROUGH = TargetFamily(
    name="rough_sqrt_kink",
    f=_rough_f,
    h=_rough_h,
    true_mu=float(MU_ROUGH),
    analytic_s=1.5,
    description="f = 1 + 0.5 sqrt|x-1/3|, h = x on [0,1]",
)
SINGULAR = TargetFamily(
    name="near_singular",
    f=_sing_f,
    h=_sing_h,
    true_mu=float(MU_SING),
    analytic_s=0.2,
    description=f"f = (x+{SING_EPS:g})^-{SING_ALPHA:g}, h = x+eps on [0,1]",
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# References and baselines
# ---------------------------------------------------------------------------


def _eval_np(fn, x: np.ndarray) -> np.ndarray:
    zero = Interval.point(0.0)
    return fn(Jet(Interval.point(x), zero, zero)).val.lo


def _dense_quadrature(family: TargetFamily, n: int = 1 << 20) -> float:
    if family.name == "near_singular":
        # Graded grid x = t^p clusters points near the near-singularity at 0,
        # so the transformed integrand is smooth and midpoint error is O(n^-2).
        p = 10.0
        t = (np.arange(n, dtype=np.float64) + 0.5) / n
        x = t**p
        jac = p * t ** (p - 1.0)
        fx = _eval_np(family.f, x) * jac
        hx = _eval_np(family.h, x)
        return float(np.sum(fx * hx) / np.sum(fx))
    x = (np.arange(n, dtype=np.float64) + 0.5) / n
    fx = _eval_np(family.f, x)
    hx = _eval_np(family.h, x)
    return float(np.sum(fx * hx) / np.sum(fx))


def _high_precision_mu(family: TargetFamily) -> float:
    """Arbitrary-precision reference for the closed-form mu (decimal for the pi term)."""
    if family.name == "smooth_cosine":
        getcontext().prec = 50
        # pi to 50 digits, used only as a reference value.
        pi = Decimal("3.14159265358979323846264338327950288419716939937510")
        return float(Decimal(1) / Decimal(3) + Decimal(1) / (Decimal(4) * pi * pi))
    if family.name == "near_singular":
        getcontext().prec = 50
        eps = Decimal(SING_EPS)
        alpha = Decimal(SING_ALPHA)
        i0 = ((1 + eps) ** (1 - alpha) - eps ** (1 - alpha)) / (1 - alpha)
        i1 = ((1 + eps) ** (2 - alpha) - eps ** (2 - alpha)) / (2 - alpha)
        return float(i1 / i0)
    getcontext().prec = 50
    return float(_rough_mu(Decimal(1) / Decimal(3)))


IDEAL_EPS = 2.0**-40


def _ideal_singular_levels(lmax: int) -> list[BracketLevel]:
    """Idealized nested bracket sequence for mu = int x f / int f, f = (x + eps)^-alpha.

    eps = 2^-40 (much smaller than the interval-certified family) so the
    asymptotic power-law regime is visible.  Level l takes midpoint-rule sums of
    numerator and denominator on 2^l panels, a_l = N_l / D_l, and the bracket
    a_l +/- |a_l - mu| (exact mu from the closed-form primitive), intersected with
    the previous level so the sequence is nested.  This is the sequence an engine
    with exact local primitives would produce; it exposes the true h^(1-alpha)
    convergence that interval enclosures of a bounded density mask.
    """
    eps, alpha = IDEAL_EPS, SING_ALPHA
    i0 = ((1.0 + eps) ** (1.0 - alpha) - eps ** (1.0 - alpha)) / (1.0 - alpha)
    i1 = ((1.0 + eps) ** (2.0 - alpha) - eps ** (2.0 - alpha)) / (2.0 - alpha)
    mu = i1 / i0 - eps  # int x f = int (x + eps) f - eps int f
    out: list[BracketLevel] = []
    lo_prev, hi_prev = -np.inf, np.inf
    for ell in range(lmax + 1):
        n = 1 << ell
        x = (np.arange(n, dtype=np.float64) + 0.5) / n
        fx = (x + eps) ** (-alpha)
        a = float(np.sum(x * fx) / np.sum(fx))
        err = abs(a - mu)
        lo, hi = max(a - err, lo_prev), min(a + err, hi_prev)
        lo_prev, hi_prev = lo, hi
        out.append(BracketLevel(ell, n, lo, hi, 0.5 * (lo + hi), hi - lo, 1.0, 2 * n))
    return out


IDEAL_MU = (
    ((1.0 + IDEAL_EPS) ** (2.0 - SING_ALPHA) - IDEAL_EPS ** (2.0 - SING_ALPHA)) / (2.0 - SING_ALPHA)
    / (((1.0 + IDEAL_EPS) ** (1.0 - SING_ALPHA) - IDEAL_EPS ** (1.0 - SING_ALPHA)) / (1.0 - SING_ALPHA))
    - IDEAL_EPS
)


def _midpoint_ratio(family: TargetFamily, n: int) -> float:
    x = (np.arange(n, dtype=np.float64) + 0.5) / n
    fx = _eval_np(family.f, x)
    return float(np.sum(fx * _eval_np(family.h, x)) / np.sum(fx))


def _snis_replicates(
    family: TargetFamily, n_samples: int, n_rep: int, seed: int
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n_rep, n_samples))
    fx = _eval_np(family.f, x)
    hx = _eval_np(family.h, x)
    est = np.sum(fx * hx, axis=1) / np.sum(fx, axis=1)
    return est, float(n_samples)


# ---------------------------------------------------------------------------
# One experiment: levels, replicates, diagnostics
# ---------------------------------------------------------------------------


@dataclass
class Experiment:
    family: TargetFamily
    rho: int
    lmax: int
    gamma: float
    panel_offset: int = 0


@dataclass
class ExperimentResult:
    name: str
    s_meas: float
    r_meas: float
    levels: list[BracketLevel]
    reps: object
    t0_passed: bool
    t0_z: float
    mse: float
    mean_work: float
    variance: float
    score: float


def run_experiment(
    exp: Experiment,
    n_rep: int,
    seed: int,
    key_offset: int = 0,
) -> ExperimentResult:
    import jax

    levels = build_levels(exp.family, rho=exp.rho, lmax=exp.lmax, panel_offset=exp.panel_offset)
    s = convergence_exponent(levels)
    r = work_exponent(levels)
    p = geometric_probs(exp.gamma, exp.lmax)
    key = jax.random.PRNGKey(seed + key_offset)
    reps = single_term_replicates(key, levels, p, n_rep)
    t0 = gate_t0_finite_unbiased(reps.values, exp.family.true_mu)
    mse = float(np.mean((reps.values - exp.family.true_mu) ** 2))
    mean_work = float(np.mean(reps.work))
    variance = float(np.var(reps.values, ddof=1))
    score = float(-np.log10(max(mse * mean_work, 1e-30)))
    return ExperimentResult(
        name=exp.family.name,
        s_meas=s,
        r_meas=r,
        levels=levels,
        reps=reps,
        t0_passed=bool(t0.passed),
        t0_z=float(t0.metrics.get("z_score", float("nan"))),
        mse=mse,
        mean_work=mean_work,
        variance=variance,
        score=score,
    )


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _check(name: str, ok: bool, detail: str) -> tuple[str, bool, str]:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    return name, bool(ok), detail


def run_checks(n_rep: int, seed: int) -> dict:
    checks: list[tuple[str, bool, str]] = []
    import jax

    # --- references ------------------------------------------------------
    for fam in (SMOOTH, ROUGH, SINGULAR):
        hp = _high_precision_mu(fam)
        dq = _dense_quadrature(fam)
        err = abs(hp - fam.true_mu) + abs(dq - fam.true_mu)
        checks.append(
            _check(
                f"reference_{fam.name}",
                err < 1e-8,
                f"analytic mu={fam.true_mu:.12f}, decimal={hp:.12f}, dense_quad={dq:.12f}, err={err:.2e}",
            )
        )

    # --- bracket containment and positive denominator ---------------------
    containment_bounds: list[tuple[float, float]] = []
    containment_truth: list[float] = []
    min_den_lo = np.inf
    for fam, rho, lmax, offset in ((SMOOTH, 1, 12, 4), (ROUGH, 1, 10, 0), (SINGULAR, 1, 8, 0)):
        levels = build_levels(fam, rho=rho, lmax=lmax, panel_offset=offset)
        for lv in levels:
            containment_bounds.append((lv.lo, lv.hi))
            containment_truth.append(fam.true_mu)
            min_den_lo = min(min_den_lo, lv.den_lo)
    t1 = gate_t1_certified_bounds(containment_bounds, containment_truth)
    checks.append(
        _check(
            "bracket_containment",
            bool(t1.passed),
            f"{len(containment_bounds)} brackets contain mu ({t1.metrics}), violations={t1.metrics.get('n_violations')}",
        )
    )
    checks.append(
        _check(
            "denominator_positive",
            bool(min_den_lo > 0.0),
            f"min denominator lower bound = {min_den_lo:.6f} > 0",
        )
    )

    # --- valid regime: smooth family, rho=1, gamma=2.5 --------------------
    gamma = 2.5
    smooth_valid = run_experiment(Experiment(SMOOTH, rho=1, lmax=12, gamma=gamma, panel_offset=4), n_rep, seed)
    sm = smooth_valid
    checks.append(_check(
        "smooth_exponents",
        sm.s_meas > 1.5 and sm.r_meas < 1.5 and 2 * sm.s_meas > sm.r_meas,
        f"s={sm.s_meas:.3f} (analytic 2.0), r={sm.r_meas:.3f}, 2s={2 * sm.s_meas:.3f} > r",
    ))
    checks.append(_check(
        "smooth_T0_unbiased", sm.t0_passed,
        f"z={sm.t0_z:.3f} <= 3, mean={np.mean(sm.reps.values):.8f} vs mu={SMOOTH.true_mu:.8f}",
    ))
    ws, vs = term_slopes(sm.levels, gamma)
    checks.append(_check(
        "smooth_series_summable",
        ws < 0 and vs < 0,
        f"gamma={gamma}: log2 slope of p_l W_l = {ws:.2f} (theory r-gamma={sm.r_meas - gamma:.2f}), "
        f"of Delta_l^2/p_l = {vs:.2f} (theory gamma-2s={gamma - 2 * sm.s_meas:.2f}); both < 0",
    ))

    # --- held-out valid regime: rough family, rho=1, gamma=2.5 ------------
    rough_valid = run_experiment(Experiment(ROUGH, rho=1, lmax=10, gamma=gamma), n_rep, seed, key_offset=1)
    ro = rough_valid
    checks.append(_check(
        "rough_exponents",
        ro.s_meas > 1.0 and 2 * ro.s_meas > ro.r_meas,
        f"s={ro.s_meas:.3f} (analytic 1.5), r={ro.r_meas:.3f}, 2s={2 * ro.s_meas:.3f} > r",
    ))
    checks.append(_check(
        "rough_T0_unbiased", ro.t0_passed,
        f"z={ro.t0_z:.3f} <= 3, mean={np.mean(ro.reps.values):.6f} vs mu={ROUGH.true_mu:.6f}",
    ))

    # --- negative control: idealized near-singular bracket, 2s <= r -------
    # Interval arithmetic cannot certify s < 1 for a bounded density (a panel's
    # value enclosure is O(h) however singular the integrand), so the failure
    # regime is studied on the idealized nested sequence of _ideal_singular_levels.
    neg = _ideal_singular_levels(lmax=16)
    s_neg, r_neg = convergence_exponent(neg, floor=0.0), work_exponent(neg)
    s_neg_interval = convergence_exponent(build_levels(SINGULAR, rho=1, lmax=8))
    checks.append(_check(
        "negative_control_regime",
        2 * s_neg <= r_neg,
        f"idealized s={s_neg:.3f} (analytic 1-alpha=0.2), r={r_neg:.3f}, 2s={2 * s_neg:.3f} <= r "
        f"(interval-certified bracket measures s={s_neg_interval:.2f}, masking the failure)",
    ))
    gammas = np.round(np.arange(0.0, 3.01, 0.1), 2)
    slopes = np.array([term_slopes(neg, g) for g in gammas])
    both = [float(g) for g, (w, v) in zip(gammas, slopes) if w < 0 and v < 0]
    i07 = int(np.argmin(np.abs(gammas - 0.7)))
    checks.append(_check(
        "negative_control_no_valid_gamma",
        not both,
        f"gamma grid 0..3: gammas with both series summable={both or 'none'}; at gamma=0.7 slopes "
        f"work={slopes[i07, 0]:.2f}, var={slopes[i07, 1]:.2f}",
    ))
    smooth_ok = [float(g) for g, (w, v) in zip(gammas, np.array([term_slopes(sm.levels, g) for g in gammas])) if w < 0 and v < 0]
    print(f"    [info] smooth family: gammas with both series summable: {smooth_ok[0]:.1f}..{smooth_ok[-1]:.1f}" if smooth_ok else
          "    [info] smooth family: no gamma with both series summable")

    # --- Bernoulli-factory event variant -----------------------------------
    ev_results = {}
    for fam, res, off in ((SMOOTH, sm, 2), (ROUGH, ro, 3)):
        ev = event_replicates(jax.random.PRNGKey(seed + 100 + off), res.levels, n_rep)
        t0_ev = gate_t0_finite_unbiased(ev.values, fam.true_mu)
        ew = expected_event_work(res.levels)[-1]
        se_w = float(np.std(ev.work, ddof=1) / np.sqrt(n_rep))
        ev_results[fam.name] = ev
        checks.append(_check(
            f"event_{fam.name}",
            t0_ev.passed and abs(np.mean(ev.work) - ew) <= 4 * se_w + 1e-9,
            f"T0 z={t0_ev.metrics['z_score']:.3f}, mean={np.mean(ev.values):.4f} vs mu={fam.true_mu:.4f}; "
            f"mean work={np.mean(ev.work):.1f} vs E[work]={ew:.1f} (+-{se_w:.1f}); censored={np.mean(ev.censored):.4f}",
        ))
    # Negative control: the empirical mean work keeps growing with the cap (E[work] = inf when s < r).
    ew_neg = expected_event_work(neg)
    ev_caps = {cap: event_replicates(jax.random.PRNGKey(seed + 200), neg[: cap + 1], n_rep) for cap in (8, 12, 16)}
    mw = {cap: float(np.mean(ev.work)) for cap, ev in ev_caps.items()}
    t0_neg = gate_t0_finite_unbiased(ev_caps[16].values, IDEAL_MU)
    checks.append(_check(
        "event_negative_work_diverges",
        mw[12] > 2.0 * mw[8] and mw[16] > 2.0 * mw[12],
        f"s={s_neg:.2f} < r={r_neg:.2f}: empirical mean work at cap 8/12/16 = {mw[8]:.0f}/{mw[12]:.0f}/{mw[16]:.0f} "
        f"(theory {ew_neg[8]:.0f}/{ew_neg[12]:.0f}/{ew_neg[16]:.0f}); censored at cap 16={np.mean(ev_caps[16].censored):.3f}; "
        f"values still unbiased (z={t0_neg.metrics['z_score']:.2f})",
    ))

    # --- resumable censoring-safe logger ----------------------------------
    # Interrupt after 300 replicates, resume in a fresh logger from completed(), and
    # compare with an uninterrupted log; the run must contain censored replicates.
    ev_ref = ev_caps[8]
    with tempfile.TemporaryDirectory() as tmp:
        full = ReplicateLogger(Path(tmp) / "full.jsonl")
        full.append_many("event", ev_ref.values, ev_ref.work, ev_ref.level, ev_ref.censored)
        part = ReplicateLogger(Path(tmp) / "part.jsonl")
        part.append_many("event", ev_ref.values[:300], ev_ref.work[:300], ev_ref.level[:300], ev_ref.censored[:300])
        resumed = ReplicateLogger(Path(tmp) / "part.jsonl")
        k = resumed.completed()
        resumed.append_many("event", ev_ref.values[k:], ev_ref.work[k:], ev_ref.level[k:], ev_ref.censored[k:])
        same = resumed.load() == full.load()
        n_cens = resumed.censored_count()
    checks.append(_check(
        "resumable_censoring_logger",
        same and k == 300 and n_cens == int(np.sum(ev_ref.censored)) > 0,
        f"resumed at {k}, log identical to uninterrupted run={same}, censored rows kept={n_cens}",
    ))

    # --- baselines at matched work -----------------------------------------
    baseline = {}
    for fam, res in ((SMOOTH, sm), (ROUGH, ro)):
        n_samples = max(4, int(round(res.mean_work)))
        est, n = _snis_replicates(fam, n_samples, n_rep, seed)
        snis_mse = float(np.mean((est - fam.true_mu) ** 2))
        # deterministic quadrature: midpoint-rule ratio with the same number of target evaluations
        n_quad = int(res.mean_work)
        quad_mse = (_midpoint_ratio(fam, n_quad) - fam.true_mu) ** 2
        baseline[fam.name] = {
            "snis_mse": snis_mse, "snis_n": n, "snis_score": float(-np.log10(max(snis_mse * n, 1e-30))),
            "quad_mse": quad_mse, "quad_work": n_quad, "quad_score": float(-np.log10(max(quad_mse * n_quad, 1e-30))),
        }
        print(f"    [baseline] {fam.name}: randomized MSE={res.mse:.3e} at mean work {res.mean_work:.1f} "
              f"(p99 work {np.percentile(res.reps.work, 99):.0f}); SNIS MSE={snis_mse:.3e} (n={n}); "
              f"midpoint-rule quadrature MSE={quad_mse:.3e} (n={n_quad})")

    return {
        "checks": checks,
        "gate_pass": bool(all(ok for _, ok, _ in checks)),
        "held_in_score": sm.score,
        "held_out_score": ro.score,
        "baseline": baseline,
        "smooth": sm,
        "rough": ro,
        "negative_s": s_neg,
        "negative_r": r_neg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 114_randomized_bracket_unbias")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=N_REPLICATES)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_checks, DEFAULT_TIMEOUT_SEC, args.replicates, args.seed)
        wall = time.perf_counter() - t0
        gate_pass = bool(res["gate_pass"] and wall <= MAX_WALL_SEC)
        n_pass = sum(1 for _, ok, _ in res["checks"] if ok)
        n_total = len(res["checks"])
        sm, ro = res["smooth"], res["rough"]
        summary = (
            f"checks={n_pass}/{n_total} hi_s={sm.s_meas:.2f} hi_r={sm.r_meas:.2f} "
            f"hi_mse={sm.mse:.2e} hi_work={sm.mean_work:.1f} hi_p99_work={np.percentile(sm.reps.work, 99):.0f} "
            f"ho_s={ro.s_meas:.2f} ho_r={ro.r_meas:.2f} ho_mse={ro.mse:.2e} ho_work={ro.mean_work:.1f} "
            f"ho_p99_work={np.percentile(ro.reps.work, 99):.0f} "
            f"neg_s={res['negative_s']:.2f} neg_r={res['negative_r']:.2f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            b_hi, b_ho = res["baseline"][SMOOTH.name], res["baseline"][ROUGH.name]
            log_result(
                "baseline", b_hi["quad_score"], b_ho["quad_score"], True, wall,
                f"midpoint-rule quadrature at matched work: hi_mse={b_hi['quad_mse']:.2e} (work {b_hi['quad_work']}) "
                f"ho_mse={b_ho['quad_mse']:.2e} (work {b_ho['quad_work']}) | SNIS at matched work: "
                f"hi_mse={b_hi['snis_mse']:.2e} score={b_hi['snis_score']:.3f} ho_mse={b_ho['snis_mse']:.2e} score={b_ho['snis_score']:.3f}",
            )
            log_result(
                args.status if gate_pass else "gate_fail",
                float(res["held_in_score"]),
                float(res["held_out_score"]),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"\n[{tag}] held_in_score={res['held_in_score']:.6f} held_out_score={res['held_out_score']:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
