"""[IMMUTABLE] Evaluation harness for 114_randomized_bracket_unbias.

Checks the central claims of GitHub issue #12:

1. Deterministic ratio brackets enclose mu = int h f / int f with a positive
   denominator lower bound, and their midpoints converge geometrically.
2. The measured convergence exponent s and work exponent r satisfy 2s > r for a
   smooth family, and the single-term Rhee-Glynn estimator H = a_0 + Delta_L/p_L
   is finite-sample unbiased there (T0 gate).
3. In the valid regime r < gamma < 2s both E[work] and Var(H) are summable;
   in a negative-control configuration with 2s <= r no gamma can make both
   summable (one tail grows geometrically).
4. The event-probability (uniform-U) variant has finite expected work iff s > r,
   and diverges in the negative-control configuration.
5. The floating-point cap leaves only a residual bias bounded by the cap width,
   and the replicate logger preserves censored replicates across resumption.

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
from fractions import Fraction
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
    tail_sums,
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


def _rough_f(x: Jet) -> Jet:
    # 1 + 0.5 sqrt|x - 0.5|: a square-root kink at 0.5
    return 1.0 + 0.5 * ((x - 0.5).abs()).sqrt()


def _rough_h(x: Jet) -> Jet:
    return x


# mu_smooth = int x^2 f / int f with int cos = 0, int x^2 cos(2 pi x) = 1/(2 pi^2)
MU_SMOOTH = 1.0 / 3.0 + 1.0 / (4.0 * np.pi**2)  # = 0.358657...
MU_ROUGH = 0.5  # symmetric density about 0.5, h(x) = x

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
    description="f = 1 + 0.5 sqrt|x-0.5|, h = x on [0,1]",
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
    return float(Fraction(1, 2))


def _ideal_singular_levels(lmax: int) -> list[BracketLevel]:
    """Idealized bracket sequence for the near-singular family.

    Uses a much smaller epsilon (2^-40) than the interval-certified target so
    the asymptotic power-law regime is visible, with exact residual widths from
    the closed-form primitive.  Midpoints are midpoint-rule sums.  This isolates
    the true convergence exponent (1 - alpha) that interval arithmetic
    overestimates.
    """
    eps = 2.0**-40
    alpha = SING_ALPHA
    total = ((1.0 + eps) ** (1.0 - alpha) - eps ** (1.0 - alpha)) / (1.0 - alpha)
    out: list[BracketLevel] = []
    for ell in range(lmax + 1):
        n = 1 << ell
        centers = (np.arange(n, dtype=np.float64) + 0.5) / n
        mid = float(np.mean((centers + eps) ** (-alpha)))
        err = abs(mid - total)
        out.append(
            BracketLevel(
                level=ell,
                n_panels=n,
                lo=mid - err,
                hi=mid + err,
                mid=mid,
                width=2.0 * err,
                den_lo=1.0,
                work=2 * n,
            )
        )
    return out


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
    censoring_rate: float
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
        censoring_rate=float(np.mean(reps.censored)),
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
    smooth_valid = run_experiment(
        Experiment(SMOOTH, rho=1, lmax=12, gamma=2.5, panel_offset=4), n_rep, seed
    )
    checks.append(
        _check(
            "smooth_exponents",
            smooth_valid.s_meas > 1.5 and smooth_valid.r_meas < 1.5 and 2 * smooth_valid.s_meas > smooth_valid.r_meas,
            f"s={smooth_valid.s_meas:.3f} (analytic 2.0), r={smooth_valid.r_meas:.3f}, 2s={2 * smooth_valid.s_meas:.3f} > r",
        )
    )
    checks.append(
        _check(
            "smooth_T0_unbiased",
            smooth_valid.t0_passed,
            f"z={smooth_valid.t0_z:.3f} <= 3, mean={np.mean(smooth_valid.reps.values):.6f} vs mu={SMOOTH.true_mu:.6f}",
        )
    )
    wt, vt = tail_sums(smooth_valid.levels, gamma=2.5)
    checks.append(
        _check(
            "smooth_summable",
            wt[-1] < wt[0] and vt[-1] < vt[0],
            f"work tail {wt[0]:.3e}->{wt[-1]:.3e}, var tail {vt[0]:.3e}->{vt[-1]:.3e} (both decreasing)",
        )
    )
    checks.append(
        _check(
            "smooth_censoring",
            smooth_valid.censoring_rate < 0.02,
            f"censoring rate={smooth_valid.censoring_rate:.4f}, mean work={smooth_valid.mean_work:.1f}",
        )
    )

    # --- held-out valid regime: rough family, rho=1, gamma=2.5 ------------
    rough_valid = run_experiment(Experiment(ROUGH, rho=1, lmax=10, gamma=2.5), n_rep, seed, key_offset=1)
    checks.append(
        _check(
            "rough_exponents",
            rough_valid.s_meas > 1.0 and 2 * rough_valid.s_meas > rough_valid.r_meas,
            f"s={rough_valid.s_meas:.3f} (analytic 1.5), r={rough_valid.r_meas:.3f}, 2s={2 * rough_valid.s_meas:.3f} > r",
        )
    )
    checks.append(
        _check(
            "rough_T0_unbiased",
            rough_valid.t0_passed,
            f"z={rough_valid.t0_z:.3f} <= 3, mean={np.mean(rough_valid.reps.values):.6f} vs mu={ROUGH.true_mu:.6f}",
        )
    )

    # --- negative control: idealized near-singular bracket, 2s <= r -------
    # Interval arithmetic cannot certify s < 1 for a bounded density (a panel's
    # value enclosure is O(h) however singular the integrand), so the failure
    # regime is studied on the *idealized* bracket sequence obtained from the
    # exact primitive of the near-singular family: b_l = midpoint quadrature,
    # width_l = 2 |b_l - int f|.  This is the sequence a bracket engine with an
    # exact local primitive would produce, and it exposes the true h^(1-alpha)
    # convergence that interval enclosures mask.
    neg_ideal = _ideal_singular_levels(lmax=8)
    s_neg = convergence_exponent(neg_ideal)
    r_neg = work_exponent(neg_ideal)
    neg_interval = build_levels(SINGULAR, rho=1, lmax=8)
    s_neg_interval = convergence_exponent(neg_interval)
    checks.append(
        _check(
            "negative_control_regime",
            2 * s_neg <= r_neg + 0.25,
            f"idealized s={s_neg:.3f} (analytic 1-alpha=0.2), r={r_neg:.3f}, 2s={2 * s_neg:.3f} <= r={r_neg:.3f} "
            f"(interval-certified bracket measures s={s_neg_interval:.2f}, masking the failure)",
        )
    )
    wt_a, vt_a = tail_sums(neg_ideal, gamma=0.7)
    work_ratio = float(wt_a[-1] / max(wt_a[-2] - wt_a[-1], 1e-300))
    var_ratio = float(vt_a[-1] / max(vt_a[-2] - vt_a[-1], 1e-300))
    work_grows = bool(work_ratio > 1.15)
    var_grows = bool(var_ratio > 1.15)
    checks.append(
        _check(
            "negative_control_divergence",
            work_grows and var_grows,
            f"gamma=0.7 between 2s and r: work term ratio={work_ratio:.2f}, "
            f"var term ratio={var_ratio:.2f} (no gamma makes both summable)",
        )
    )

    # --- event-probability variant ---------------------------------------
    ew_smooth = expected_event_work(smooth_valid.levels)
    ew_neg = expected_event_work(neg_ideal)
    ev_smooth = event_replicates(jax.random.PRNGKey(seed + 100), smooth_valid.levels, n_rep)
    ev_neg = event_replicates(jax.random.PRNGKey(seed + 101), neg_ideal, n_rep)
    t0_ev = gate_t0_finite_unbiased(ev_smooth.values, SMOOTH.true_mu)
    checks.append(
        _check(
            "event_smooth_s_greater_r",
            bool(t0_ev.passed),
            f"s={smooth_valid.s_meas:.2f} > r={smooth_valid.r_meas:.2f}, z={t0_ev.metrics.get('z_score', float('nan')):.3f}, "
            f"mean work={np.mean(ev_smooth.work):.1f} (truncated E[work]={ew_smooth[-1]:.1f})",
        )
    )
    growth = ew_neg[-1] / ew_neg[-2]
    checks.append(
        _check(
            "event_negative_s_less_r",
            bool(growth > 1.2),
            f"s={s_neg:.2f} < r={r_neg:.2f}, truncated E[work] grows by {growth:.2f}x per level "
            f"({ew_neg[-2]:.1f}->{ew_neg[-1]:.1f}); empirical mean work={np.mean(ev_neg.work):.1f}",
        )
    )

    # --- cap residual bias -----------------------------------------------
    cap_ok = True
    cap_detail = []
    for res, fam in ((smooth_valid, SMOOTH), (rough_valid, ROUGH)):
        lv = res.levels[-1]
        err = abs(lv.mid - fam.true_mu)
        cap_ok = cap_ok and err <= lv.width
        cap_detail.append(f"{fam.name}: |a_cap-mu|={err:.2e} <= width={lv.width:.2e}")
    checks.append(_check("cap_residual_bias", cap_ok, "; ".join(cap_detail)))

    # --- resumable censoring-safe logger ----------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        logger = ReplicateLogger(Path(tmp) / "reps.jsonl")
        r0 = smooth_valid.reps
        logger.append_many("single_term", r0.values[:20], r0.work[:20], r0.level[:20], r0.censored[:20])
        n_after_first = logger.completed()
        logger.append_many("single_term", r0.values[20:40], r0.work[20:40], r0.level[20:40], r0.censored[20:40])
        rows = logger.load()
        resumed = logger.completed() == 40 and n_after_first == 20
        censored_kept = logger.censored_count() == int(np.sum(r0.censored[:40]))
    checks.append(
        _check(
            "resumable_censoring_logger",
            bool(resumed and censored_kept),
            f"20+20 rows resumed, censored rows preserved ({logger.censored_count()})",
        )
    )

    # --- baseline comparison ---------------------------------------------
    baseline = {}
    for fam, res in ((SMOOTH, smooth_valid), (ROUGH, rough_valid)):
        n_samples = max(4, int(round(res.mean_work)))
        est, n = _snis_replicates(fam, n_samples, n_rep, seed)
        mse = float(np.mean((est - fam.true_mu) ** 2))
        baseline[fam.name] = {
            "n_samples": n,
            "mse": mse,
            "bias": float(np.mean(est) - fam.true_mu),
            "score": float(-np.log10(max(mse * n, 1e-30))),
        }

    gate_pass = bool(all(ok for _, ok, _ in checks))
    print(
        f"\nbaseline SNIS: smooth MSE={baseline[SMOOTH.name]['mse']:.3e} (n={baseline[SMOOTH.name]['n_samples']:.0f}) "
        f"vs randomized MSE={smooth_valid.mse:.3e}; "
        f"rough MSE={baseline[ROUGH.name]['mse']:.3e} (n={baseline[ROUGH.name]['n_samples']:.0f}) "
        f"vs randomized MSE={rough_valid.mse:.3e}"
    )
    return {
        "checks": checks,
        "gate_pass": gate_pass,
        "held_in_score": smooth_valid.score,
        "held_out_score": rough_valid.score,
        "baseline": baseline,
        "smooth": smooth_valid,
        "rough": rough_valid,
        "negative_s": s_neg,
        "negative_r": r_neg,
    }


def run_baseline(n_rep: int, seed: int) -> dict:
    """Work-matched baseline row: SNIS with n equal to the single-term estimator's expected work."""
    out = {}
    for fam, lmax, gamma in ((SMOOTH, 12, 2.5), (ROUGH, 10, 2.5)):
        levels = build_levels(fam, rho=1, lmax=lmax, panel_offset=4 if fam is SMOOTH else 0)
        p = geometric_probs(gamma, lmax)
        work = np.array([lv.work for lv in levels], dtype=np.float64)
        expected_work = float(np.sum(p * (work[1:] + work[:-1])))
        n_samples = max(4, int(round(expected_work)))
        est, n = _snis_replicates(fam, n_samples, n_rep, seed)
        mse = float(np.mean((est - fam.true_mu) ** 2))
        out[fam.name] = {"mse": mse, "score": float(-np.log10(max(mse * n, 1e-30))), "n": n}
        print(
            f"[baseline] {fam.name}: SNIS n={n} (matched to randomized mean work {expected_work:.1f}) "
            f"MSE={mse:.3e} score={out[fam.name]['score']:.3f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 114_randomized_bracket_unbias")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--mode", choices=("poc", "baseline"), default="poc", help="Run the PoC checks or the baseline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=N_REPLICATES)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        if args.mode == "baseline":
            res = run_with_timeout(run_baseline, DEFAULT_TIMEOUT_SEC, args.replicates, args.seed)
            wall = time.perf_counter() - t0
            hi = res[SMOOTH.name]
            ho = res[ROUGH.name]
            notes = f"{args.notes} | SNIS baseline hi_mse={hi['mse']:.3e} ho_mse={ho['mse']:.3e}".strip(" |")
            if not args.no_log:
                log_result("baseline", float(hi["score"]), float(ho["score"]), True, wall, notes)
            print(f"[BASELINE] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s")
            return

        res = run_with_timeout(run_checks, DEFAULT_TIMEOUT_SEC, args.replicates, args.seed)
        wall = time.perf_counter() - t0
        gate_pass = bool(res["gate_pass"] and wall <= MAX_WALL_SEC)
        n_pass = sum(1 for _, ok, _ in res["checks"] if ok)
        n_total = len(res["checks"])
        sm, ro = res["smooth"], res["rough"]
        summary = (
            f"checks={n_pass}/{n_total} hi_s={sm.s_meas:.2f} hi_r={sm.r_meas:.2f} "
            f"hi_mse={sm.mse:.2e} hi_work={sm.mean_work:.1f} "
            f"ho_s={ro.s_meas:.2f} ho_r={ro.r_meas:.2f} ho_mse={ro.mse:.2e} ho_work={ro.mean_work:.1f} "
            f"neg_s={res['negative_s']:.2f} neg_r={res['negative_r']:.2f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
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
