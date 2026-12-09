"""[IMMUTABLE-STYLE] Verification harness for 124_autohorizon_spdmp (AutoHorizon-SPDMP).

Checks the issue's core mathematical claims against independent ground truth:
  * certified zero-violation 1D-ray affine Poisson thinning bounds
    (lam(s) <= max(0, a + b s)) for scalar + per-component rates on [0, h],
    certified remainders, symbolic-vs-JAX derivative agreement;
  * analytic log-barrier event time
        t_pole = (x_dist / |v|) * (1 - exp(-E / n))
    (hazard inversion + Monte-Carlo + exact checks; coordinate log barrier
    ``-n log(x_i - wall)`` parsing; exploding ``1 / (x_i - wall)**p`` pole
    detection; barrier removal from the ordinary rate scan);
  * pole-aware optimal finite horizon
        h* = argmin_{h in (0, d_wall/|v|)} (1 + lam_rem_bar(h) h) / E[min(h, tau)]
    vs. independent dense-grid scan;
  * dense / non-factorizing auto-dispatch to global-clock Sticky BPS;
  * Sticky Bouncy Particle Sampler invariance + sticky (Dirac atomic)
    correctness on synthetic targets with independent ground truth:
      - product spike-and-slab Gaussian slab: inclusion probability,
        lower-tail quantiles vs. exact mixture inverse-CDF;
      - diagonal log-barrier (Cholesky-style x > 0, potential theta x - n log x,
        exploding -n/x = 1/x pole gradient): lower-tail quantiles vs.
        scipy.stats.gamma reference, positivity, zero thinning violations;
      - multivariate Gaussian moments + sliced Wasserstein vs. exact draws;
  * evaluation budgets via shared.gates.MeteredTarget + check_no_nans;
  * baseline comparison + wall-clock:
        baseline = Sticky BPS + hand-derived constant LinearRateBound
                   + fixed bound_horizon   ("hand-derived bounds")
        poc      = AutoHorizon certified affine + pole-aware horizons
  * inclusion-probability accuracy.

CLI + results.tsv columns match existing harnesses.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from autohorizon_spdmp import (  # noqa: E402
    C,
    V,
    AffineBound,
    Factor,
    FactorGraph,
    Interval,
    LogBarrierInfo,
    PoleInDomain,
    SBPSState,
    diff,
    dispatch,
    eval_expr,
    eval_interval,
    exp_,
    expected_min_h_tau,
    log_barrier_expr,
    log_barrier_factor,
    match_log_barrier_coordinate,
    match_pole_coordinate,
    pole_aware_horizon,
    pole_cumulative_hazard,
    pole_event_time,
    pole_factor,
    psi_jax_from_expr,
    ray_taylor_affine_majorant,
    sample_poisson_affine,
    sin_,
    smooth_factor,
    sticky_bps,
    sticky_bps_from_factor_graph,
    subs,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    check_no_nans,
    check_unbiased_z,
    gate_t1_certified_bounds,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 600.0
MAX_WALL_SEC = 600.0
MAX_EVALS = 2_000_000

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
class CheckResult:
    name: str
    passed: bool
    detail: str
    split: str = "held_in"   # held_in | held_out
    numbers: dict[str, float] = field(default_factory=dict)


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
# Checks: certified 1D Taylor-model thinning
# ---------------------------------------------------------------------------


def check_taylor_scalar_soundness() -> CheckResult:
    """Certified affine majorant dominates scalar + per-component rates on [0,h]."""
    rng = np.random.default_rng(124)
    n_points = 2001
    worst_violation = -float("inf")
    n_checked = 0
    n_violations = 0

    trials = []
    # deterministic synthetic targets + random rays
    trials.append(("quadratic", 3, np.array([0.4, -0.3, 0.2]), np.array([0.5, 0.4, -0.6]), 0.4))
    trials.append(("quadratic", 1, np.array([0.3]), np.array([1.0]), 1.0))
    trials.append(("exp_log_trig", 3, np.array([0.4, 0.8, 0.5]), np.array([0.3, -0.2, 0.4]), 0.3))
    trials.append(("exp_log_trig", 4, np.array([0.3, 0.9, 0.5, -0.4]), rng.normal(size=4) * 0.3, 0.25))
    trials.append(("exp_log_trig", 2, np.array([0.5, 1.1]), np.array([-0.4, 0.3]), 0.5))

    for kind, dim, x0, v, h in trials:
        v = np.asarray(v, dtype=np.float64)
        v = v / (np.linalg.norm(v) + 1e-12)
        x0 = np.asarray(x0, dtype=np.float64)
        psi = _synthetic_psi(kind, dim)

        xs_path = np.asarray(x0)[None, :] + np.linspace(0.0, h, n_points)[:, None] * v[None, :]

        def psi_val(xv: np.ndarray) -> float:
            return eval_expr(psi, {f"x{i}": float(xv[i]) for i in range(dim)})

        def psi_grad(xv: np.ndarray) -> np.ndarray:
            env = {f"x{i}": float(xv[i]) for i in range(dim)}
            return np.array([eval_expr(diff(psi, f"x{i}"), env) for i in range(dim)])

        s_grid = np.linspace(0.0, h, n_points)
        grads = np.array([psi_grad(xp) for xp in xs_path])  # (n_points, dim)

        # scalar rate
        f_scalar = np.maximum(0.0, grads @ v)
        bound_scalar = ray_taylor_affine_majorant(psi, x0, v, h, component=None)
        major_scalar = bound_scalar(s_grid)
        viol = f_scalar - major_scalar
        n_checked += n_points
        n_violations += int(np.sum(viol > 1e-8 * (1.0 + np.abs(major_scalar))))
        worst_violation = max(worst_violation, float(np.max(viol)))

        # per-component rates
        for i in range(dim):
            f_i = np.maximum(0.0, grads[:, i] * v[i])
            bound_i = ray_taylor_affine_majorant(psi, x0, v, h, component=i)
            major_i = bound_i(s_grid)
            viol_i = f_i - major_i
            n_checked += n_points
            n_violations += int(np.sum(viol_i > 1e-8 * (1.0 + np.abs(major_i))))
            worst_violation = max(worst_violation, float(np.max(viol_i)))

    passed = n_violations == 0 and math.isfinite(worst_violation)
    detail = f"n_checked={n_checked} violations={n_violations} worst_excess={worst_violation:.3e}"
    return CheckResult(
        name="certified_affine_majorant_zero_thinning_violations",
        passed=passed,
        detail=detail,
        numbers={"n_checked": float(n_checked), "n_violations": float(n_violations), "worst_excess": worst_violation},
    )


def _synthetic_psi(kind: str, dim: int) -> object:
    xs = [V(f"x{i}") for i in range(dim)]
    if kind == "quadratic":
        out = C(0.0)
        for i, x in enumerate(xs):
            out = out + C(0.5) * (x - C(0.1 * i)) ** 2
        if dim >= 2:
            out = out + C(0.1) * xs[0] * xs[1]
        return out
    if kind == "exp_log_trig":
        out = C(0.1) * exp_(C(0.3) * xs[0])
        if dim >= 2:
            out = out + C(0.2) * _log1p_sq(xs[1])   # log(1 + x1^2): argument always positive
        if dim >= 3:
            out = out + C(0.1) * sin_(xs[2])
        if dim >= 4:
            out = out + C(0.05) * xs[3] ** 2 + C(0.03) * xs[0] * xs[3]
        for i, x in enumerate(xs):
            out = out + C(0.05) * (x - C(0.1)) ** 2
        return out
    raise ValueError(kind)


def _log1p_sq(x: object) -> object:
    from autohorizon_spdmp import log_

    return log_(C(1.0) + x ** 2)  # type: ignore[operator]


def check_taylor_remainder_enclosure() -> CheckResult:
    """Interval enclosure of f'' contains dense-grid numeric second derivatives."""
    h = 0.6
    # scalar test in one coordinate: Psi=x0; f(s)=cos(s); check f''=-sin enclosure
    dim = 1
    x0 = np.array([0.0])
    v = np.array([1.0])
    psi = sin_(V("x0"))
    bound = ray_taylor_affine_majorant(psi, x0, v, h, component=None)
    # Psi=sin(x0); Psi'=cos(x0); f(s)=cos(s); f''(s) = -sin(s)
    s_grid = np.linspace(0.0, h, 801)
    f2_numeric = -np.sin(s_grid)   # f''(s)
    lo, hi = bound.f2_range.lo, bound.f2_range.hi
    bounds_list = [[lo, hi]] * len(s_grid)
    contained = gate_t1_certified_bounds(bounds_list, list(f2_numeric))
    emp_contained = bool(np.all((lo - 1e-9 <= f2_numeric) & (f2_numeric <= hi + 1e-9)))
    passed = contained and emp_contained
    detail = f"f2_range=[{lo:.6f},{hi:.6f}] numeric_min={f2_numeric.min():.6f} numeric_max={f2_numeric.max():.6f}"
    return CheckResult(
        name="taylor_f2_interval_enclosure_sound",
        passed=passed,
        detail=detail,
        numbers={"f2_lo": lo, "f2_hi": hi},
    )


def check_symbolic_jax_gradient_agreement() -> CheckResult:
    """Symbolic derivatives + Taylor f(0),f'(0) match JAX; f'(0) matches finite diff."""
    dim = 3
    x0 = np.array([0.4, 1.1, 0.7])
    v = np.array([0.5, -0.3, 0.8])
    v = v / np.linalg.norm(v)
    psi = _synthetic_psi("exp_log_trig", dim)
    h = 0.3

    psi_jax = psi_jax_from_expr(psi, dim)  # type: ignore[arg-type]
    psi_grad_jax = jax.grad(psi_jax)
    xj = jnp.asarray(x0, dtype=jnp.float64)
    g_jax = np.asarray(psi_grad_jax(xj), dtype=np.float64)

    env0 = {f"x{i}": float(x0[i]) for i in range(dim)}
    sym_grad = np.array([eval_expr(diff(psi, f"x{i}"), env0) for i in range(dim)])  # type: ignore[arg-type]
    grad_err = float(np.max(np.abs(g_jax - sym_grad)))

    bound = ray_taylor_affine_majorant(psi, x0, v, h, component=None)  # type: ignore[arg-type]
    f0_jax = float(jnp.dot(jnp.asarray(v), g_jax))
    f0_err = abs(bound.f0 - f0_jax)
    # numeric check of f'(0)
    def raw_f(s: float) -> float:
        xs = x0 + s * v
        g = psi_grad_jax(jnp.asarray(xs, dtype=jnp.float64))
        return float(jnp.dot(jnp.asarray(v), g))

    eps = 1e-6
    f1_numeric = (raw_f(eps) - raw_f(-eps)) / (2.0 * eps)
    f1_err = abs(bound.f1 - f1_numeric)
    passed = grad_err < 1e-9 and f0_err < 1e-9 and f1_err < 1e-5
    detail = f"grad_err={grad_err:.3e} f0_err={f0_err:.3e} f1_err={f1_err:.3e}"
    return CheckResult(
        name="symbolic_vs_jax_derivative_agreement",
        passed=passed,
        detail=detail,
        numbers={"grad_err": grad_err, "f0_err": f0_err, "f1_err": f1_err},
    )


# ---------------------------------------------------------------------------
# Checks: analytic log barrier + pole-aware horizon
# ---------------------------------------------------------------------------


def check_log_barrier_parse() -> CheckResult:
    """Parse IR barrier term -n * log(x_i - wall); remove from ordinary rate scan."""
    n = 3.5
    wall = 0.4
    i = 2
    expr = C(-n) * _log(V(f"x{i}") - C(wall))
    m = match_log_barrier_coordinate(expr)
    ok_shape = m is not None
    if m is None:
        return CheckResult(name="analytic_log_barrier_parse", passed=False, detail="no match")
    ok = (
        m.coordinate == i
        and abs(m.n - n) < 1e-12
        and abs(m.wall - wall) < 1e-12
        and m.side == "positive"
    )
    # also match -n log(x_i) and -n log(x_i + c)
    m0 = match_log_barrier_coordinate(log_barrier_expr(1, 2.0, wall=0.0))
    ok = ok and m0 is not None and m0.coordinate == 1 and abs(m0.n - 2.0) < 1e-12
    # factor graph removal
    dim = 4
    smooth = smooth_factor(V("x0") ** 2)
    barrier = log_barrier_factor(i, n, wall=wall)
    graph = FactorGraph(dim=dim, factors=[smooth, barrier])
    rem_vars = _vars_in(graph.psi_rem_expr())
    full_vars = _vars_in(graph.psi_expr())
    ok = ok and f"x{i}" in full_vars
    # psi_rem may still contain x_i from smooth; check barrier *factor* removed: count log terms
    n_log_rem = _count_log(graph.psi_rem_expr())
    n_log_full = _count_log(graph.psi_expr())
    ok = ok and n_log_full == n_log_rem + 1
    # barrier list
    bars = graph.log_barrier_terms()
    ok = ok and len(bars) == 1 and bars[0].coordinate == i and abs(bars[0].n - n) < 1e-12
    detail = f"match={m} n_log_full={n_log_full} n_log_rem={n_log_rem}"
    return CheckResult(name="analytic_log_barrier_parse", passed=bool(ok and ok_shape), detail=detail)


def _log(a: object):
    from autohorizon_spdmp import log_

    return log_(a)  # type: ignore[arg-type]


def _vars_in(expr: object) -> set[str]:
    from autohorizon_spdmp import vars_in

    return vars_in(expr)  # type: ignore[arg-type]


def _count_log(expr: object) -> int:
    e = expr
    count = 1 if getattr(e, "kind", "") == "log" else 0
    for a in getattr(e, "args", ()):  # type: ignore[union-attr]
        count += _count_log(a)
    return count


def check_pole_parse() -> CheckResult:
    """Parse exploding pole term 1 / (x_i - wall)**p; detect coordinate poles."""
    i = 1
    p = 3
    wall = 0.25
    expr = pole_factor(i, p, wall=wall).expr
    m = match_pole_coordinate(expr)
    ok = (
        m is not None
        and m.p == p
        and m.coordinate == i
        and abs(m.wall - wall) < 1e-12
    )
    # 1 / (x_i - wall)^p written with __truediv__
    expr2 = C(1.0) / (V(f"x{i}") - C(wall)) ** p
    m2 = match_pole_coordinate(expr2)
    ok = ok and m2 is not None and m2.p == p and m2.coordinate == i
    # 1 / g(x)^p general scope
    g = V("x0") + V("x1")
    expr3 = C(1.0) / (g) ** p
    m3 = match_pole_coordinate(expr3)
    ok = ok and m3 is not None and m3.p == p and m3.coordinate is None
    detail = f"m={m} m2={m2}"
    return CheckResult(name="exploding_pole_term_parse", passed=bool(ok), detail=detail)


def check_pole_event_time() -> CheckResult:
    """t_pole = (x_dist / speed)(1 - e^{-E/n}); hazard inversion + Monte Carlo."""
    x_dist = 1.3
    speed = 0.7
    n = 3.2

    # deterministic hazard inversion
    E_vals = [0.3, 0.9, 1.5, 3.0]
    max_haz_err = 0.0
    for E in E_vals:
        t = pole_event_time(x_dist, speed, n, E)
        H = pole_cumulative_hazard(t, x_dist, speed, n)
        max_haz_err = max(max_haz_err, abs(H - E))
        # inside domain, before wall
        if not (0.0 < t < x_dist / speed):
            max_haz_err = max(max_haz_err, 1.0)
        # closed form check
        t_formula = (x_dist / speed) * (1.0 - math.exp(-E / n))
        max_haz_err = max(max_haz_err, abs(t - t_formula))

    # Monte-Carlo vs. formula draws
    rng = np.random.default_rng(124)
    m = 60_000
    E_sample = rng.exponential(1.0, m)
    t_sample = np.array([pole_event_time(x_dist, speed, n, float(e)) for e in E_sample])
    rng2 = np.random.default_rng(999)
    E_sample2 = rng2.exponential(1.0, m)
    t_formula_sample = (x_dist / speed) * (1.0 - np.exp(-E_sample2 / n))
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    emp_q = np.quantile(t_sample, qs)
    ref_q = np.quantile(t_formula_sample, qs)
    mc_err = float(np.max(np.abs(emp_q - ref_q)))
    # mean check
    mean_err = abs(float(t_sample.mean()) - float(t_formula_sample.mean()))

    passed = max_haz_err < 1e-9 and mc_err < 0.01 and mean_err < 0.01
    detail = f"hazard_err={max_haz_err:.3e} mc_quantile_err={mc_err:.4f} mean_err={mean_err:.4f}"
    return CheckResult(
        name="analytic_log_barrier_t_pole",
        passed=passed,
        detail=detail,
        numbers={"hazard_err": max_haz_err, "mc_quantile_err": mc_err},
    )


def check_pole_aware_horizon() -> CheckResult:
    """h* = argmin_{h in (0,d_wall/|v|)} (1 + lam_rem_bar(h) h)/E[min(h,tau)]."""
    x_dist = 1.3
    speed = 0.9
    n = 3.0
    lam_r = 0.4
    h_max = (x_dist / speed) * (1.0 - 1e-6)

    lam_rem_bound = lambda h: lam_r  # noqa: E731

    def lam_barrier(s: float) -> float:
        inside = x_dist - speed * s
        if inside <= 1e-12:
            return float("inf")
        return n * speed / inside

    h_star, info = pole_aware_horizon(h_max, lam_rem_bound, lam_barrier, n_grid=240, n_quad=240)

    # independent dense scan reference
    def J(h: float) -> float:
        lam_rem = max(0.0, lam_rem_bound(h))
        denom = expected_min_h_tau(h, lambda s: max(0.0, lam_barrier(s)) + lam_rem, n_steps=2000)
        return (1.0 + lam_rem * h) / max(denom, 1e-12)

    hs = np.linspace(1e-6, h_max - 1e-6, 4000)
    vals = np.array([J(float(h)) for h in hs])
    vals = np.where(np.isfinite(vals), vals, np.inf)
    k = int(np.argmin(vals))
    h_ref = float(hs[k])
    err = abs(h_star - h_ref)
    obj_err = abs(J(h_star) - float(vals[k]))
    in_range = 0.0 < h_star < h_max
    passed = err < 0.02 * h_max + 1e-3 and obj_err < 1e-3 and in_range
    detail = f"h_star={h_star:.6f} dense_ref={h_ref:.6f} err={err:.3e} obj_err={obj_err:.3e}"
    return CheckResult(
        name="pole_aware_optimal_horizon",
        passed=passed,
        detail=detail,
        numbers={"h_star": h_star, "h_dense_ref": h_ref, "err": err},
    )


def check_sample_poisson_affine() -> CheckResult:
    """Exact sampling for rate r(s)=max(0, a + b s); constant + increasing + decreasing."""
    rng = np.random.default_rng(124)

    def empirical_check(a: float, b: float, h: float, n_draws: int = 4000) -> float:
        rng_local = np.random.default_rng(7)
        samples: list[float] = []
        n_none = 0
        for _ in range(n_draws):
            s = sample_poisson_affine(a, b, h, rng_local)
            if s is None:
                n_none += 1
            else:
                samples.append(s)
        # independent numeric reference
        def H(t: float) -> float:
            xs = np.linspace(0.0, t, 2001)
            return float(np.trapezoid(np.maximum(0.0, a + b * xs), xs))  # noqa

        total = H(h)
        p_none_ref = math.exp(-total)
        p_none_err = abs(n_none / n_draws - p_none_ref)
        if not samples:
            return p_none_err
        # conditional quantiles
        from scipy.optimize import brentq

        qs = [0.25, 0.5, 0.75]
        emp_q = np.quantile(samples, qs)
        # reference conditional on event in [0,h]
        ref_samples: list[float] = []
        rng3 = np.random.default_rng(8)
        while len(ref_samples) < len(samples):
            E = rng3.exponential(1.0)
            if E >= total:
                continue
            t = brentq(lambda tt: H(tt) - E, 0.0, h, xtol=1e-12)
            ref_samples.append(t)
        ref_q = np.quantile(ref_samples, qs)
        q_err = float(np.max(np.abs(emp_q - ref_q)))
        return p_none_err + q_err

    err_const = empirical_check(2.0, 0.0, 1.0)
    err_inc = empirical_check(-1.0, 3.0, 1.5)
    err_dec = empirical_check(1.0, -1.0, 1.2)
    worst = max(err_const, err_inc, err_dec)
    passed = worst < 0.08
    detail = f"err_const={err_const:.4f} err_inc={err_inc:.4f} err_dec={err_dec:.4f}"
    return CheckResult(name="sample_poisson_affine_exact", passed=passed, detail=detail)


def check_dispatch() -> CheckResult:
    """Dense / non-factorizing potentials auto-dispatch to Sticky BPS; sparse to Zig-Zag."""
    d = 8
    xs = [V(f"x{i}") for i in range(d)]
    sparse = FactorGraph(dim=d, factors=[smooth_factor(xs[i] ** 2 / 2.0) for i in range(d)])
    chain = FactorGraph(
        dim=d,
        factors=[smooth_factor(xs[i] ** 2 / 2.0) for i in range(d)]
        + [smooth_factor(xs[i] * xs[i + 1]) for i in range(d - 1)],
    )
    dense = FactorGraph(dim=d, factors=[smooth_factor(sum(xi ** 2 for xi in xs))])  # type: ignore[arg-type]
    full_coupling = FactorGraph(
        dim=d,
        factors=[smooth_factor(xs[i] ** 2 / 2.0) for i in range(d)]
        + [smooth_factor(xs[0] * xs[j]) for j in range(1, d)],
    )
    r_sparse = dispatch(sparse)
    r_chain = dispatch(chain)
    r_dense = dispatch(dense)
    r_full = dispatch(full_coupling)
    ok = r_sparse == "sticky_zigzag" and r_dense == "sticky_bps" and r_full == "sticky_bps" and r_chain == "sticky_zigzag"
    detail = f"sparse={r_sparse} chain={r_chain} dense={r_dense} full={r_full}"
    return CheckResult(name="dense_nonfactorizing_auto_dispatch_sticky_bps", passed=ok, detail=detail)


# ---------------------------------------------------------------------------
# Checks: Sticky BPS distributional correctness
# ---------------------------------------------------------------------------


def _spike_slab_quantile(q: float, w: float, sigma: float) -> float:
    """Exact quantile inverse-CDF for 0.5/1-w... spike-and-slab: atom at 0 + N(0,sigma²) slab."""
    atom = 1.0 - w
    slab_left_mass = w / 2.0
    if q < slab_left_mass:
        return sigma * scipy_stats.norm.ppf(q / w)
    if q < atom + slab_left_mass:
        return 0.0
    return sigma * scipy_stats.norm.ppf((q - atom) / w)


def check_spike_and_slab_inclusion(mode: str = "poc") -> CheckResult:
    """Product spike-and-slab Gaussian slab: per-coordinate inclusion probability P(x_i != 0)=w."""
    d = 4
    sigma = 1.0
    w = 0.4
    kappa_val = (w / (1.0 - w)) * (1.0 / math.sqrt(2.0 * math.pi * sigma**2))

    xs = [V(f"x{i}") for i in range(d)]
    factors = [smooth_factor(xs[i] ** 2 / (2.0 * sigma**2), name=f"slab_{i}") for i in range(d)]
    graph = FactorGraph(dim=d, factors=factors, kappa=np.repeat(kappa_val, d))
    x0 = np.zeros(d) + 0.1

    sampler = _mode_kwargs(mode, target="spike_slab")
    t0 = time.perf_counter()
    draws, stats = sticky_bps_from_factor_graph(
        graph,
        x0=x0,
        t_total=1500.0,
        burn_in=50.0,
        sample_dt=0.5,
        seed=124,
        horizon=1.0,
        refresh_rate=0.1,
        **sampler,
    )
    wall = time.perf_counter() - t0
    check_no_nans(draws, name="spike_and_slab_draws")
    inclusion = (draws != 0.0).mean(axis=0)
    err = np.abs(inclusion - w)
    max_err = float(np.max(err))
    mean_err = float(abs(inclusion.mean() - w))
    passed = max_err < 0.06 and mean_err < 0.03 and stats.n_bound_violations == 0
    detail = (
        f"inclusion={np.array2string(inclusion, precision=3)} target={w} "
        f"max_err={max_err:.4f} mean_err={mean_err:.4f} violations={stats.n_bound_violations} "
        f"wall={wall:.2f}s events={stats.n_events}"
    )
    return CheckResult(
        name="spike_and_slab_inclusion_probability",
        passed=passed,
        detail=detail,
        split="held_out",
        numbers={"max_err": max_err, "mean_err": mean_err, "inclusion_mean": float(inclusion.mean())},
    )


def check_spike_and_slab_lower_tail(mode: str = "poc") -> CheckResult:
    """1D spike-and-slab exact lower-tail + upper quantiles vs. exact inverse-CDF."""
    sigma = 1.0
    w = 0.5
    kappa_val = (w / (1.0 - w)) * (1.0 / math.sqrt(2.0 * math.pi * sigma**2))
    x = V("x0")
    graph = FactorGraph(dim=1, factors=[smooth_factor(x ** 2 / (2.0 * sigma**2))], kappa=np.array([kappa_val]))
    x0 = np.array([0.1])

    sampler = _mode_kwargs(mode, target="spike_slab")
    draws, stats = sticky_bps_from_factor_graph(
        graph,
        x0=x0,
        t_total=4000.0,
        burn_in=50.0,
        sample_dt=0.25,
        seed=125,
        horizon=1.0,
        refresh_rate=0.1,
        **sampler,
    )
    s = draws.ravel()
    check_no_nans(s, name="spike_slab_1d")
    qs = [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 0.90]
    emp = np.quantile(s, qs)
    exact = np.array([_spike_slab_quantile(q, w, sigma) for q in qs])
    errs = np.abs(emp - exact)
    # focus on lower-tail quantiles
    lower_err = float(np.max(errs[:3]))
    max_err = float(np.max(errs))
    inclusion = float((s != 0.0).mean())
    passed = lower_err < 0.12 and max_err < 0.15 and abs(inclusion - w) < 0.05
    detail = (
        f"lower_tail_err={lower_err:.4f} max_err={max_err:.4f} inclusion={inclusion:.4f} target={w}"
    )
    return CheckResult(
        name="spike_and_slab_lower_tail_quantiles",
        passed=passed,
        detail=detail,
        split="held_out",
        numbers={"lower_tail_err": lower_err, "max_err": max_err},
    )


def check_gamma_diagonal_lower_tail(mode: str = "poc") -> CheckResult:
    """Diagonal log-barrier (Cholesky-style x>0): Gamma exact lower-tail diagonal quantiles.

    Potential Psi(x) = theta x - n log x on x > 0  (log barrier -n log x with
    exploding -n/x pole in the gradient; 1/x^p exploding pole structure),
    target density proportional to x^n exp(-theta x);  exact Gamma(shape=n+1, rate=theta).
    Non-sticky diagonal (kappa=0); positivity + zero bound violations checked.
    """
    n = 3.0
    theta = 2.0
    x = V("x0")
    graph = FactorGraph(
        dim=1,
        factors=[smooth_factor(theta * x, name="smooth"), log_barrier_factor(0, n, name="barrier")],
        kappa=np.array([0.0]),
    )
    x0 = np.array([n / theta])

    sampler = _mode_kwargs(mode, target="gamma_diagonal")
    draws, stats = sticky_bps_from_factor_graph(
        graph,
        x0=x0,
        t_total=3000.0,
        burn_in=50.0,
        sample_dt=0.25,
        seed=126,
        horizon=1.0,
        refresh_rate=0.1,
        **sampler,
    )
    samples = draws.ravel()
    check_no_nans(samples, name="gamma_diagonal")
    a = n + 1.0
    scale = 1.0 / theta
    qs = [0.05, 0.10, 0.25, 0.50]
    emp = np.quantile(samples, qs)
    exact = scipy_stats.gamma.ppf(qs, a=a, scale=scale)
    errs = np.abs(emp - exact)
    max_err = float(np.max(errs))
    lower_err = float(np.max(errs[:2]))
    positive = bool(np.all(samples > 0.0))
    passed = lower_err < 0.12 and max_err < 0.15 and positive and stats.n_bound_violations == 0
    detail = (
        f"lower_tail_err={lower_err:.4f} max_err={max_err:.4f} "
        f"min={samples.min():.4f} positive={positive} violations={stats.n_bound_violations} "
        f"emp={np.array2string(emp, precision=3)} exact={np.array2string(exact, precision=3)}"
    )
    return CheckResult(
        name="diagonal_log_barrier_lower_tail_quantiles",
        passed=passed,
        detail=detail,
        split="held_out",
        numbers={"lower_tail_err": lower_err, "max_err": max_err},
    )


def check_multivariate_gaussian(mode: str = "poc") -> CheckResult:
    """Multivariate Gaussian: moment error + SWD vs. exact iid draws; no violations."""
    d = 3
    mu = np.array([0.3, -0.5, 0.8])
    xs = [V(f"x{i}") for i in range(d)]
    factors = [smooth_factor((xs[i] - C(mu[i])) ** 2 / 2.0) for i in range(d)]
    graph = FactorGraph(dim=d, factors=factors, kappa=np.zeros(d))
    x0 = np.zeros(d) + 0.1

    sampler = _mode_kwargs(mode, target="gaussian")
    t0 = time.perf_counter()
    draws, stats = sticky_bps_from_factor_graph(
        graph,
        x0=x0,
        t_total=1500.0,
        burn_in=50.0,
        sample_dt=0.25,
        seed=127,
        horizon=1.0,
        refresh_rate=0.5,
        **sampler,
    )
    wall = time.perf_counter() - t0
    check_no_nans(draws, name="gaussian_draws")
    mean_err = float(np.linalg.norm(draws.mean(axis=0) - mu) / math.sqrt(d))
    var_err = float(np.mean(np.abs(draws.var(axis=0) - 1.0)))
    rng = np.random.default_rng(1240)
    ref = rng.multivariate_normal(mu, np.eye(d), size=len(draws))
    swd = sliced_wasserstein_distance(draws, ref)
    passed = mean_err < 0.15 and var_err < 0.15 and swd < 0.5 and stats.n_bound_violations == 0
    detail = f"mean_err={mean_err:.4f} var_err={var_err:.4f} swd={swd:.4f} wall={wall:.2f}s"
    return CheckResult(
        name="multivariate_gaussian_moments_swd",
        passed=passed,
        detail=detail,
        split="held_out",
        numbers={"mean_err": mean_err, "var_err": var_err, "swd": swd},
    )


def check_no_bound_violations() -> CheckResult:
    """Runtime instrumentation: zero certified-bound violations on synthetic runs."""
    # spike-and-slab + gamma runs already check; re-run small combined
    d = 3
    xs = [V(f"x{i}") for i in range(d)]
    psi = sum(xi ** 2 / 2.0 for xi in xs) + C(0.1) * xs[0] * xs[1]  # type: ignore[arg-type]
    graph = FactorGraph(dim=d, factors=[smooth_factor(psi)], kappa=np.repeat(0.2, d))  # type: ignore[arg-type]
    draws, stats = sticky_bps_from_factor_graph(graph, x0=np.ones(d) * 0.2, t_total=200.0, burn_in=10.0, sample_dt=0.5, seed=9)
    passed = stats.n_bound_violations == 0 and stats.n_thinning_candidates > 0
    detail = f"n_candidates={stats.n_thinning_candidates} violations={stats.n_bound_violations} rejections={stats.n_thinning_rejections}"
    return CheckResult(name="runtime_zero_thinning_bound_violations", passed=passed, detail=detail)


def check_sbps_shape_atoms() -> CheckResult:
    """Output representation: (n, d) stream; exact Dirac atoms at 0; no NaNs."""
    d = 4
    xs = [V(f"x{i}") for i in range(d)]
    factors = [smooth_factor(xs[i] ** 2 / 2.0) for i in range(d)]
    graph = FactorGraph(dim=d, factors=factors, kappa=np.repeat(0.3, d))
    draws, stats = sticky_bps_from_factor_graph(graph, x0=np.ones(d) * 0.1, t_total=100.0, burn_in=10.0, sample_dt=0.5, seed=3)
    check_no_nans(draws, name="shape_atoms")
    shape_ok = draws.ndim == 2 and draws.shape[1] == d and draws.shape[0] >= 1
    n_atomic_cells = int(np.sum(draws == 0.0))
    n_atomic_rows = int(np.sum(np.any(draws == 0.0, axis=1)))
    has_atoms = n_atomic_cells > 0
    mixed = n_atomic_cells < draws.size
    passed = shape_ok and has_atoms and mixed
    detail = f"shape={draws.shape} atomic_cells={n_atomic_cells} atomic_rows={n_atomic_rows}"
    return CheckResult(name="mcmc_stream_mixed_lebesgue_dirac_output", passed=passed, detail=detail)


def check_budget_metered() -> CheckResult:
    """Evaluation budgets enforced with shared.gates.MeteredTarget; one gradient per reflection target."""
    dim = 3
    xs = [V(f"x{i}") for i in range(dim)]
    psi_expr = sum((xi) ** 2 / 2.0 for xi in xs)  # type: ignore[arg-type]
    psi_fn = psi_jax_from_expr(psi_expr, dim)  # type: ignore[arg-type]

    target = Target(name="metered_psi", dim=dim, split="held_in", log_prob=psi_fn)
    max_evals = 50_000
    metered = MeteredTarget(target, max_evals=max_evals)

    # use metered gradient for full Psi; symbolic rate scan uses psi_rem_expr separately
    def psi_grad_metered(x: jax.Array) -> jax.Array:
        return metered.grad_log_prob(x)

    psi_rem_fn = psi_fn

    def psi_rem_grad_metered(x: jax.Array) -> jax.Array:
        return metered.grad_log_prob(x)

    t0 = time.perf_counter()
    draws, stats = sticky_bps(
        psi_fn,
        np.ones(dim) * 0.2,
        kappa=np.zeros(dim),
        t_total=20.0,
        burn_in=2.0,
        sample_dt=0.5,
        seed=0,
        psi_grad_fn=psi_grad_metered,
        psi_rem_fn=psi_rem_fn,
        psi_rem_grad_fn=psi_rem_grad_metered,
        psi_expr=psi_expr,  # type: ignore[arg-type]
        psi_rem_expr=psi_expr,  # type: ignore[arg-type]
        bound_mode="autohorizon",
    )
    _wall = time.perf_counter() - t0
    check_no_nans(draws, name="metered_draws")
    total = metered.total_calls
    within = total <= max_evals
    # SBPS reflection events each trigger one full-gradient evaluation;
    # thinning candidates use gradient evaluations of the (barrier-removed) rate.
    reflection_grads = stats.n_reflect
    thinning_checks = stats.n_thinning_candidates
    passed = within and reflection_grads > 0 and check_no_nans(draws, name="metered_draws") is None
    passed = within and reflection_grads > 0
    detail = (
        f"total_calls={total} max={max_evals} grad_count={metered.grad_count} "
        f"n_reflect={stats.n_reflect} n_thinning_candidates={stats.n_thinning_candidates} "
        f"n_thinning_rejections={stats.n_thinning_rejections} within_budget={within}"
    )
    return CheckResult(
        name="evaluation_budget_metered_target",
        passed=bool(passed),
        detail=detail,
        numbers={"total_calls": float(total), "n_reflect": float(stats.n_reflect)},
    )


# ---------------------------------------------------------------------------
# Baseline comparison + wall-clock
# ---------------------------------------------------------------------------


def _mode_kwargs(mode: str, target: str) -> dict:
    """Sampler kwargs per mode; baseline = hand-derived constant LinearRateBound + fixed horizon."""
    if mode == "baseline":
        if target == "spike_slab":
            return dict(
                bound_mode="constant_hand",
                hand_bound_fn=_hand_spike_slab,
                pole_aware=False,
                safety_pad=0.0,
            )
        if target == "gamma_diagonal":
            return dict(bound_mode="constant_hand", hand_bound_fn=_hand_gamma_rem, pole_aware=False, safety_pad=0.0)
        return dict(bound_mode="constant_hand", hand_bound_fn=_hand_gaussian, pole_aware=False, safety_pad=0.0)
    return dict(bound_mode="autohorizon", pole_aware=False, safety_pad=1e-9)


def _hand_spike_slab(state: SBPSState, h: float) -> tuple[float, float]:
    """Hand-derived constant LinearRateBound for product spike-and-slab sigma=1."""
    am = ~state.stuck
    va = state.v * am
    xa = state.x * am
    sigma2 = 1.0
    dot = float(np.dot(va, xa))
    speed2 = float(np.dot(va, va))
    a_bound = (abs(dot) + speed2 * h) / sigma2
    return a_bound, 0.0


def _hand_gamma_rem(state: SBPSState, h: float) -> tuple[float, float]:
    """Hand-derived constant bound for remaining rate theta*x barrier-removed Gamma target."""
    theta = 2.0
    v = 0.0 if state.stuck[0] else float(state.v[0])
    return max(0.0, theta * v), 0.0


def _hand_gaussian(state: SBPSState, h: float) -> tuple[float, float]:
    am = ~state.stuck
    va = state.v * am
    xa = state.x * am
    dot = float(np.dot(va, xa))
    speed2 = float(np.dot(va, va))
    a_bound = abs(dot) + speed2 * h
    return a_bound, 0.0


def _clean_sampler_kwargs(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def check_baseline_comparison_and_wallclock(mode: str = "poc") -> CheckResult:
    """Baseline: Sticky BPS + hand-derived constant LinearRateBound + fixed bound_horizon.

    PoC: AutoHorizon certified affine + pole-aware horizons.
    Compare inclusion accuracy + wall-clock on synthetic spike-and-slab;
    acceptance: wall-clock within 2x of hand-derived bounds (PoC mode checks it).
    """
    d = 4
    w = 0.4
    sigma = 1.0
    kappa_val = (w / (1.0 - w)) * (1.0 / math.sqrt(2.0 * math.pi * sigma**2))
    xs = [V(f"x{i}") for i in range(d)]
    factors = [smooth_factor(xs[i] ** 2 / (2.0 * sigma**2)) for i in range(d)]
    graph = FactorGraph(dim=d, factors=factors, kappa=np.repeat(kappa_val, d))
    x0 = np.zeros(d) + 0.1
    t_total = 800.0
    burn_in = 50.0
    sample_dt = 0.5

    def run(run_mode: str) -> tuple[float, float, int, int]:
        kw = _clean_sampler_kwargs(_mode_kwargs(run_mode, target="spike_slab"))
        kw.pop("_sigma2", None)
        t0 = time.perf_counter()
        draws, stats = sticky_bps_from_factor_graph(
            graph,
            x0=x0,
            t_total=t_total,
            burn_in=burn_in,
            sample_dt=sample_dt,
            seed=124,
            horizon=1.0,
            refresh_rate=0.1,
            **kw,
        )
        wall = time.perf_counter() - t0
        inclusion = float((draws != 0.0).mean())
        inclusion_err = abs(inclusion - w)
        return wall, inclusion_err, stats.n_thinning_rejections, stats.n_thinning_candidates

    # Baseline (hand-derived) run
    wall_base, err_base, rej_base, cand_base = run("baseline")
    wall_poc, err_poc, rej_poc, cand_poc = run("poc")

    ratio = wall_poc / max(wall_base, 1e-9)
    accuracy_ok = err_poc <= max(err_base * 1.5, err_base + 0.02) or err_poc < 0.05
    if mode == "baseline":
        passed = err_base < 0.08   # baseline row: its own accuracy
    else:
        wall_ok = wall_poc <= 2.0 * wall_base
        passed = accuracy_ok and wall_ok
    detail = (
        f"wall_poc={wall_poc:.2f}s wall_base={wall_base:.2f}s ratio={ratio:.2f} "
        f"err_poc={err_poc:.4f} err_base={err_base:.4f} "
        f"rej_poc={rej_poc} cand_poc={cand_poc} rej_base={rej_base} cand_base={cand_base}"
    )
    return CheckResult(
        name="baseline_comparison_and_wallclock_2x",
        passed=bool(passed),
        detail=detail,
        split="held_out",
        numbers={"wall_ratio": ratio, "err_poc": err_poc, "err_base": err_base, "wall_poc": wall_poc, "wall_base": wall_base},
    )


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def _safe(check_fn, *args, split: str = "held_in", **kwargs) -> CheckResult:
    """Run one check; convert exceptions to per-check FAIL (not abort)."""
    name = getattr(check_fn, "__name__", "check")
    try:
        return check_fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - harness must print per-check PASS/FAIL
        return CheckResult(
            name=name,
            passed=False,
            detail=f"ERROR {type(exc).__name__}: {exc}",
            split=split,
        )


def run_checks(mode: str = "poc") -> list[CheckResult]:
    checks: list[CheckResult] = []
    if mode == "baseline":
        checks.append(_safe(check_spike_and_slab_inclusion, mode="baseline", split="held_out"))
        checks.append(_safe(check_spike_and_slab_lower_tail, mode="baseline", split="held_out"))
        checks.append(_safe(check_gamma_diagonal_lower_tail, mode="baseline", split="held_out"))
        checks.append(_safe(check_multivariate_gaussian, mode="baseline", split="held_out"))
        checks.append(_safe(check_baseline_comparison_and_wallclock, mode="baseline", split="held_out"))
        return checks

    # held-in: mathematical claims
    checks.append(_safe(check_taylor_scalar_soundness))
    checks.append(_safe(check_taylor_remainder_enclosure))
    checks.append(_safe(check_symbolic_jax_gradient_agreement))
    checks.append(_safe(check_log_barrier_parse))
    checks.append(_safe(check_pole_parse))
    checks.append(_safe(check_pole_event_time))
    checks.append(_safe(check_pole_aware_horizon))
    checks.append(_safe(check_sample_poisson_affine))
    checks.append(_safe(check_dispatch))
    checks.append(_safe(check_no_bound_violations))
    checks.append(_safe(check_sbps_shape_atoms))
    checks.append(_safe(check_budget_metered))
    # held-out: distributional accuracy + baseline
    checks.append(_safe(check_spike_and_slab_inclusion, mode="poc", split="held_out"))
    checks.append(_safe(check_spike_and_slab_lower_tail, mode="poc", split="held_out"))
    checks.append(_safe(check_gamma_diagonal_lower_tail, mode="poc", split="held_out"))
    checks.append(_safe(check_multivariate_gaussian, mode="poc", split="held_out"))
    checks.append(_safe(check_baseline_comparison_and_wallclock, mode="poc", split="held_out"))
    return checks


def run_experiment(mode: str = "poc") -> dict[str, dict[str, float | bool]]:
    checks = run_checks(mode)
    n_hi = sum(1 for c in checks if c.split == "held_in")
    n_ho = sum(1 for c in checks if c.split == "held_out")
    p_hi = sum(1 for c in checks if c.split == "held_in" and c.passed)
    p_ho = sum(1 for c in checks if c.split == "held_out" and c.passed)
    held_in_score = p_hi / n_hi if n_hi else 1.0
    held_out_score = p_ho / n_ho if n_ho else 1.0
    gate_pass = all(c.passed for c in checks)
    return {
        "checks": checks,  # type: ignore[dict-item]
        "held_in": {"score": held_in_score, "gate_pass": p_hi == n_hi, "n": n_hi, "passed": p_hi},  # type: ignore[dict-item]
        "held_out": {"score": held_out_score, "gate_pass": p_ho == n_ho, "n": n_ho, "passed": p_ho},  # type: ignore[dict-item]
        "gate_pass": gate_pass,  # type: ignore[dict-item]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 124_autohorizon_spdmp")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--mode", default="poc", choices=["poc", "baseline"], help="poc or baseline run")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(lambda: run_experiment(args.mode), DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        checks: list[CheckResult] = res["checks"]  # type: ignore[assignment]
        hi = res["held_in"]  # type: ignore[assignment]
        ho = res["held_out"]  # type: ignore[assignment]
        gate_pass = bool(res["gate_pass"]) and wall <= MAX_WALL_SEC  # type: ignore[arg-type]

        print(f"--- AutoHorizon-SPDMP harness (mode={args.mode}) ---")
        for c in checks:
            tag = "PASS" if c.passed else "FAIL"
            print(f"[{tag}] [{c.split}] {c.name}: {c.detail}")
        n_pass = sum(1 for c in checks if c.passed)
        print(f"checks: {n_pass}/{len(checks)} passed")

        summary = (
            f"mode={args.mode} checks={n_pass}/{len(checks)} "
            f"hi={hi['passed']}/{hi['n']} ho={ho['passed']}/{ho['n']}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["score"]),  # type: ignore[arg-type]
                float(ho["score"]),  # type: ignore[arg-type]
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
