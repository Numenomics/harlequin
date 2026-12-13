"""Verification harness for 124_autohorizon_spdmp.

Ground truth never reuses the method's own code path: rates and derivatives
come from JAX autodiff (not the symbolic differentiator), hazards and
horizon objectives from scipy quadrature, and sampler targets have closed-form
distributions.  One run logs a ``baseline`` row (Sticky BPS with hand-derived
constant bounds, fixed horizon) and a PoC row (certified ray Taylor bounds,
pole-aware horizons).
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import integrate
from scipy import stats as sps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: E402,F401  # Ensures jax_enable_x64=True
from autohorizon_spdmp import (  # noqa: E402
    C,
    V,
    FactorGraph,
    SBPSState,
    dispatch,
    exp_,
    log_,
    log_barrier_factor,
    match_log_barrier_coordinate,
    match_pole_coordinate,
    pole_aware_horizon,
    pole_event_time,
    pole_factor,
    psi_jax_from_expr,
    ray_taylor_affine_majorant,
    sample_poisson_affine,
    sin_,
    smooth_factor,
    sticky_bps,
    sticky_bps_from_factor_graph,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t1_certified_bounds,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 1500.0
MAX_WALL_SEC = 1500.0
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score", "gate_pass", "wall_sec", "notes"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    split: str = "held_in"


def _xs(d: int) -> list:
    return [V(f"x{i}") for i in range(d)]


def _jax_grad(psi, d: int) -> Callable[[np.ndarray], np.ndarray]:
    g = jax.jit(jax.grad(psi_jax_from_expr(psi, d)))
    return lambda x: np.asarray(g(jnp.asarray(x, dtype=jnp.float64)))


def _test_potentials():
    x = _xs(4)
    return [
        ("quadratic", 3, x[0] ** 2 / 2 + (x[1] - C(0.1)) ** 2 / 2 + x[2] ** 2 / 2 + C(0.1) * x[0] * x[1]),
        ("exp_log_trig", 4, C(0.1) * exp_(C(0.3) * x[0]) + C(0.2) * log_(C(1.0) + x[1] ** 2) + C(0.1) * sin_(x[2]) + C(0.05) * x[3] ** 2 + C(0.03) * x[0] * x[3]),
        ("pole", 2, C(0.5) * (x[0] - C(1.0)) ** 2 + x[0] ** (-2) + C(0.3) * x[0] * x[1] + x[1] ** 2 / 2),
        ("quartic", 2, C(0.25) * x[0] ** 4 + C(0.5) * x[0] ** 2 * x[1] ** 2 + x[1] ** 2 / 2),
    ]


# ------------------------------------------------------------- held-in checks


def check_majorant_soundness() -> CheckResult:
    """Dense scans: JAX-autodiff rates never exceed the certified majorants (scalar and per component)."""
    rng = np.random.default_rng(124)
    n_checked = n_viol = 0
    worst = -INF
    for name, d, psi in _test_potentials():
        g = _jax_grad(psi, d)
        for _ in range(6):
            x0 = rng.uniform(0.3, 1.5, size=d)  # keeps the pole potential's x0 > 0
            v = rng.normal(size=d)
            h = float(rng.uniform(0.05, 0.6))
            if name == "pole" and v[0] < 0:
                h = min(h, 0.9 * x0[0] / -v[0])  # bound segments stop before the x0 = 0 pole
            s = np.linspace(0.0, h, 401)
            grads = np.array([g(x0 + si * v) for si in s])
            for comp in [None, *range(d)]:
                rate = np.maximum(0.0, grads @ v if comp is None else grads[:, comp] * v[comp])
                major = ray_taylor_affine_majorant(psi, x0, v, h, component=comp)(s)
                excess = rate - major
                n_checked += s.size
                n_viol += int(np.sum(excess > 1e-9 * (1.0 + np.abs(major))))
                worst = max(worst, float(excess.max()))
    return CheckResult("certified_majorant_zero_violations", n_viol == 0 and n_checked > 0, f"n_checked={n_checked} violations={n_viol} worst_excess={worst:.3e}")


def check_f2_enclosure() -> CheckResult:
    """Interval enclosure of f'' contains finite-difference f'' of the JAX rate (T1 gate)."""
    rows, truths = [], []
    for name, d, psi in _test_potentials():
        if name == "pole":
            continue
        g = _jax_grad(psi, d)
        x0, v, h = np.linspace(0.4, 1.0, d), np.linspace(1.0, -0.5, d), 0.5
        bound = ray_taylor_affine_majorant(psi, x0, v, h)
        f = lambda s: float(g(x0 + s * v) @ v)  # noqa: E731
        eps = 1e-4
        for s in np.linspace(eps, h - eps, 60):
            truths.append((f(s + eps) - 2 * f(s) + f(s - eps)) / eps**2)
            rows.append((bound.f2_range.lo - 1e-5, bound.f2_range.hi + 1e-5))
    gate = gate_t1_certified_bounds(rows, truths)
    return CheckResult("taylor_f2_interval_enclosure", gate.passed, f"n={len(rows)} {gate.reason or 'all contained'}")


def check_symbolic_vs_jax() -> CheckResult:
    """Taylor-model f(0), f'(0) agree with JAX autodiff of the same potential."""
    worst = 0.0
    for _, d, psi in _test_potentials():
        g = _jax_grad(psi, d)
        x0, v = np.linspace(0.5, 1.2, d), np.linspace(-0.7, 0.9, d)
        b = ray_taylor_affine_majorant(psi, x0, v, 0.2)
        f = jax.grad(lambda s: jnp.dot(jnp.asarray(v), jax.grad(psi_jax_from_expr(psi, d))(jnp.asarray(x0) + s * jnp.asarray(v))))
        worst = max(worst, abs(b.f0 - float(g(x0) @ v)), abs(b.f1 - float(f(0.0))))
    return CheckResult("symbolic_vs_jax_f0_f1", worst < 1e-9, f"max_abs_err={worst:.2e}")


def check_barrier_and_pole_parse() -> CheckResult:
    """Barrier and pole factors are recognised and the barrier leaves the thinned remainder."""
    m = match_log_barrier_coordinate(C(-3.5) * log_(V("x2") - C(0.4)))
    p = match_pole_coordinate(C(1.0) / (V("x1") - C(0.25)) ** 3)
    p_general = match_pole_coordinate(C(1.0) / (V("x0") + V("x1")) ** 2)
    graph = FactorGraph(dim=3, factors=[smooth_factor(V("x0") ** 2), log_barrier_factor(2, 3.5, wall=0.4), pole_factor(1, 3, wall=0.25)])
    rem_has_log = "log" in repr(graph.psi_rem_expr())
    ok = (
        m is not None and (m.coordinate, m.n, m.wall) == (2, 3.5, 0.4)
        and p is not None and (p.coordinate, p.p, p.wall) == (1, 3, 0.25)
        and p_general is not None and p_general.coordinate is None and p_general.scope == (0, 1)
        and len(graph.log_barrier_terms()) == 1 and not rem_has_log
        and [q.coordinate for q in graph.pole_terms()] == [1]
    )
    return CheckResult("barrier_and_pole_parse", ok, f"barrier={m} pole={p} general_scope={p_general and p_general.scope} rem_has_log={rem_has_log}")


def check_t_pole() -> CheckResult:
    """Hazard of the barrier rate n|v|/(d - |v|s), integrated by scipy quad, equals E at t_pole."""
    worst = 0.0
    for d, sp, n in [(1.3, 0.7, 3.2), (0.2, 2.0, 1.0), (5.0, 0.3, 0.5)]:
        for E in [0.01, 0.3, 1.5, 6.0]:
            t = pole_event_time(d, sp, n, E)
            H, _ = integrate.quad(lambda s: n * sp / (d - sp * s), 0.0, t)
            worst = max(worst, abs(H - E) / E, 0.0 if 0.0 < t < d / sp else 1.0)
    return CheckResult("analytic_log_barrier_t_pole", worst < 1e-8, f"max_rel_hazard_err={worst:.2e}")


def check_pole_aware_horizon() -> CheckResult:
    """h* matches a dense scan of the objective with E[min(h,tau)] from scipy quad of the exact survival."""
    worst_rel_obj = 0.0
    details = []
    for d, sp, n, lam_r in [(1.3, 0.9, 3.0, 0.4), (2.0, 1.0, 1.0, 2.0), (0.5, 1.5, 0.5, 0.05)]:
        h_max = d / sp
        bar = lambda s, d=d, sp=sp, n=n: n * sp / np.maximum(d - sp * s, 1e-300)  # noqa: E731
        h_star, _ = pole_aware_horizon(h_max, lambda h: lam_r, bar)

        def objective(h: float, d=d, sp=sp, n=n, lam_r=lam_r) -> float:
            surv, _ = integrate.quad(lambda s: math.exp(-lam_r * s) * (1.0 - sp * s / d) ** n, 0.0, h)
            return (1.0 + lam_r * h) / surv

        hs = np.linspace(h_max * 1e-3, h_max * (1 - 1e-6), 3000)
        vals = np.array([objective(h) for h in hs])
        best = float(vals.min())
        worst_rel_obj = max(worst_rel_obj, objective(h_star) / best - 1.0)
        details.append(f"h*={h_star:.4f}/ref={hs[vals.argmin()]:.4f}")
    return CheckResult("pole_aware_horizon_vs_dense_scan", worst_rel_obj < 2e-3, f"max_rel_objective_gap={worst_rel_obj:.2e} " + " ".join(details))


def check_sample_poisson_affine() -> CheckResult:
    """Kolmogorov distance of affine-rate event times to the quad-integrated CDF 1 - exp(-H(t))."""
    rng = np.random.default_rng(7)
    n = 20_000
    worst = 0.0
    for a, b, h in [(2.0, 0.0, 1.0), (-1.0, 3.0, 1.5), (1.0, -1.0, 1.2), (0.3, 0.5, 2.0)]:
        draws = np.array([sample_poisson_affine(a, b, h, rng) or h for _ in range(n)])  # None -> censored at h
        grid = np.linspace(0.0, h * (1 - 1e-9), 200)
        cdf = np.array([1.0 - math.exp(-integrate.quad(lambda u: max(0.0, a + b * u), 0.0, t)[0]) for t in grid])
        emp = np.searchsorted(np.sort(draws), grid, side="right") / n
        worst = max(worst, float(np.abs(emp - cdf).max()))
    return CheckResult("sample_poisson_affine_exact", worst < 0.02, f"max_kolmogorov={worst:.4f} (n={n}, 5% critical about 0.0096)")


def check_dispatch() -> CheckResult:
    d = 8
    x = _xs(d)
    quad = [smooth_factor(x[i] ** 2 / 2.0) for i in range(d)]
    cases = {
        "sparse": FactorGraph(d, quad),
        "chain": FactorGraph(d, quad + [smooth_factor(x[i] * x[i + 1]) for i in range(d - 1)]),
        "dense": FactorGraph(d, [smooth_factor(sum((xi**2 for xi in x[1:]), x[0] ** 2))]),
        "star": FactorGraph(d, quad + [smooth_factor(x[0] * x[j]) for j in range(1, d)]),
    }
    got = {k: dispatch(g) for k, g in cases.items()}
    want = {"sparse": "sticky_zigzag", "chain": "sticky_zigzag", "dense": "sticky_bps", "star": "sticky_bps"}
    return CheckResult("dense_auto_dispatch", got == want, str(got))


def check_budget_enforced() -> CheckResult:
    """MeteredTarget counts exactly one gradient per thinning candidate and stops the run at its budget."""
    d = 3
    psi = sum((xi**2 / 2.0 for xi in _xs(d)[1:]), _xs(d)[0] ** 2 / 2.0)
    target = Target(name="metered_psi", dim=d, split="held_in", log_prob=lambda x: -psi_jax_from_expr(psi, d)(x))

    def run(max_evals: int):
        metered = MeteredTarget(target, max_evals=max_evals)
        grad = lambda x: -np.asarray(metered.grad_log_prob(jnp.asarray(x)))  # noqa: E731
        _, st = sticky_bps(grad, np.full(d, 0.2), np.zeros(d), t_total=20.0, burn_in=2.0, seed=0, psi_rem_expr=psi)
        return metered, st

    metered, st = run(100_000)
    counted = metered.total_calls == st.n_grad_evals == st.n_thinning_candidates
    try:
        run(5)
        stopped = False
    except BudgetExceededError:
        stopped = True
    return CheckResult("evaluation_budget_metered", counted and stopped, f"calls={metered.total_calls} grad_evals={st.n_grad_evals} candidates={st.n_thinning_candidates} stopped_at_5={stopped}")


# ------------------------------------------------------------- held-out checks

SPIKE_W, SPIKE_D = 0.4, 4


def _spike_kappa(w: float) -> float:
    return (w / (1.0 - w)) / math.sqrt(2.0 * math.pi)  # P(x_i != 0) = w for a N(0,1) slab


def _hand_quadratic(hess: np.ndarray, grad: Callable[[np.ndarray], np.ndarray]):
    """Hand-derived constant LinearRateBound for a quadratic Psi_rem: (v.g)^+ + (v'Hv)^+ h."""

    def bound(state: SBPSState, h: float) -> tuple[float, float]:
        vf = np.where(state.stuck, 0.0, state.v)
        g = grad(state.x)
        g[state.stuck] = 0.0
        return max(0.0, float(vf @ g)) + max(0.0, float(vf @ hess @ vf)) * h, 0.0

    return bound


def _sampler_kwargs(mode: str, hess: np.ndarray, grad, barrier: bool = False) -> dict:
    if mode == "baseline":
        return {"bound_mode": "constant_hand", "hand_bound_fn": _hand_quadratic(hess, grad), "pole_aware": False}
    return {"bound_mode": "autohorizon", "pole_aware": barrier}


def _spike_graph(d: int, w: float) -> FactorGraph:
    return FactorGraph(d, [smooth_factor(xi**2 / 2.0) for xi in _xs(d)], kappa=np.full(d, _spike_kappa(w)))


def check_spike_slab_inclusion(mode: str) -> CheckResult:
    g = _spike_graph(SPIKE_D, SPIKE_W)
    kw = _sampler_kwargs(mode, np.eye(SPIKE_D), lambda x: x.copy())
    draws, st = sticky_bps_from_factor_graph(g, np.full(SPIKE_D, 0.1), t_total=6000.0, burn_in=50.0, sample_dt=0.5, seed=124, **kw)
    check_no_nans(draws, name="spike_slab")
    inc = (draws != 0.0).mean(axis=0)
    max_err = float(np.abs(inc - SPIKE_W).max())
    ok = max_err < 0.06 and abs(inc.mean() - SPIKE_W) < 0.03 and st.n_bound_violations == 0
    return CheckResult("spike_slab_inclusion", ok, f"inclusion={np.round(inc, 3).tolist()} target={SPIKE_W} max_err={max_err:.4f} violations={st.n_bound_violations}", "held_out")


def check_spike_slab_quantiles(mode: str) -> CheckResult:
    w = 0.5
    g = _spike_graph(1, w)
    kw = _sampler_kwargs(mode, np.eye(1), lambda x: x.copy())
    draws, _ = sticky_bps_from_factor_graph(g, np.array([0.1]), t_total=4000.0, burn_in=50.0, sample_dt=0.25, seed=125, **kw)
    s = draws.ravel()
    qs = np.array([0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 0.90])
    # Mixture CDF: atom 1-w at 0, slab w N(0,1).
    exact = np.where(qs < w / 2, sps.norm.ppf(qs / w), np.where(qs < 1 - w / 2, 0.0, sps.norm.ppf((qs - (1 - w)) / w)))
    err = np.abs(np.quantile(s, qs) - exact)
    ok = err[:3].max() < 0.12 and err.max() < 0.15 and abs((s != 0).mean() - w) < 0.05
    return CheckResult("spike_slab_quantiles", ok, f"lower_tail_err={err[:3].max():.4f} max_err={err.max():.4f} inclusion={(s != 0).mean():.4f}", "held_out")


def check_gamma_barrier(mode: str) -> CheckResult:
    """Psi = theta x - n log x on x > 0: x ~ Gamma(n+1, rate theta); the barrier is an exact clock."""
    n, theta = 3.0, 2.0
    g = FactorGraph(1, [smooth_factor(C(theta) * V("x0")), log_barrier_factor(0, n)], kappa=np.zeros(1))
    kw = _sampler_kwargs(mode, np.zeros((1, 1)), lambda x: np.full(1, theta), barrier=True)
    draws, st = sticky_bps_from_factor_graph(g, np.array([n / theta]), t_total=3000.0, burn_in=50.0, sample_dt=0.25, seed=126, **kw)
    s = draws.ravel()
    qs = [0.05, 0.10, 0.25, 0.50]
    err = np.abs(np.quantile(s, qs) - sps.gamma.ppf(qs, a=n + 1, scale=1 / theta))
    ok = err[:2].max() < 0.12 and err.max() < 0.15 and s.min() > 0 and st.n_bound_violations == 0
    if mode == "poc":
        ok = ok and st.n_pole_aware_horizons > 0
    return CheckResult("gamma_log_barrier_quantiles", ok, f"lower_tail_err={err[:2].max():.4f} max_err={err.max():.4f} min={s.min():.4f} pole_aware_horizons={st.n_pole_aware_horizons}/{st.n_segments} segments barrier_events={st.n_reflect_barrier}", "held_out")


def check_coupled_barrier(mode: str) -> CheckResult:
    """Psi = theta x0 - n log x0 + (x1 - rho x0)^2 / 2: x0 ~ Gamma(n+1, theta), x1 | x0 ~ N(rho x0, 1).

    Each clock must reflect off its own gradient; reflecting barrier events off
    the full gradient biases x1.
    """
    n, theta, rho = 2.0, 1.5, 1.2
    x0, x1 = V("x0"), V("x1")
    g = FactorGraph(2, [smooth_factor(C(theta) * x0 + (x1 - C(rho) * x0) ** 2 / 2.0), log_barrier_factor(0, n)], kappa=np.zeros(2))
    hess = np.array([[rho * rho, -rho], [-rho, 1.0]])
    grad = lambda x: np.array([theta - rho * (x[1] - rho * x[0]), x[1] - rho * x[0]])  # noqa: E731
    kw = _sampler_kwargs(mode, hess, grad, barrier=True)
    draws, st = sticky_bps_from_factor_graph(g, np.array([1.5, 1.5]), t_total=24000.0, burn_in=50.0, sample_dt=0.5, seed=128, **kw)
    a = n + 1
    m0, v0 = a / theta, a / theta**2
    exact = np.array([m0, rho * m0, math.sqrt(v0), math.sqrt(1 + rho * rho * v0), rho * math.sqrt(v0 / (1 + rho * rho * v0))])
    est = np.array([draws[:, 0].mean(), draws[:, 1].mean(), draws[:, 0].std(), draws[:, 1].std(), np.corrcoef(draws.T)[0, 1]])
    err = np.abs(est - exact)
    q_err = float(np.abs(np.quantile(draws[:, 0], [0.05, 0.1]) - sps.gamma.ppf([0.05, 0.1], a=a, scale=1 / theta)).max())
    ok = err[:4].max() < 0.12 and err[4] < 0.04 and q_err < 0.08 and draws[:, 0].min() > 0 and st.n_bound_violations == 0
    if mode == "poc":
        ok = ok and st.n_pole_aware_horizons > 0
    return CheckResult("coupled_log_barrier_2d", ok, f"mean/sd/corr err={np.round(err, 4).tolist()} x0_lower_q_err={q_err:.4f} barrier_events={st.n_reflect_barrier} pole_aware_horizons={st.n_pole_aware_horizons}/{st.n_segments} segments", "held_out")


def check_correlated_gaussian(mode: str) -> CheckResult:
    d = 3
    mu = np.array([0.3, -0.5, 0.8])
    prec = np.array([[1.5, 0.6, 0.0], [0.6, 1.2, -0.4], [0.0, -0.4, 1.0]])
    x = _xs(d)
    r = [x[i] - C(mu[i]) for i in range(d)]
    psi = sum((C(0.5 * prec[i, j]) * r[i] * r[j] for i in range(d) for j in range(d)), C(0.0))
    g = FactorGraph(d, [smooth_factor(psi)], kappa=np.zeros(d))
    kw = _sampler_kwargs(mode, prec, lambda z: prec @ (z - mu))
    draws, st = sticky_bps_from_factor_graph(g, np.full(d, 0.1), t_total=6000.0, burn_in=50.0, sample_dt=0.25, seed=127, refresh_rate=0.5, **kw)
    cov = np.linalg.inv(prec)
    mean_err = float(np.abs(draws.mean(0) - mu).max())
    cov_err = float(np.abs(np.cov(draws.T) - cov).max())
    swd = sliced_wasserstein_distance(draws, np.random.default_rng(1240).multivariate_normal(mu, cov, size=len(draws)))
    ok = mean_err < 0.15 and cov_err < 0.15 and swd < 0.1 and st.n_bound_violations == 0
    return CheckResult("correlated_gaussian_moments_swd", ok, f"mean_err={mean_err:.4f} cov_err={cov_err:.4f} swd={swd:.4f}", "held_out")


def check_wallclock_vs_hand(_mode: str) -> CheckResult:
    """Issue criterion: certified bounds within 2x the wall-clock of hand-derived bounds (spike-and-slab)."""
    g = _spike_graph(SPIKE_D, SPIKE_W)
    out = {}
    for m in ("baseline", "poc"):
        kw = _sampler_kwargs(m, np.eye(SPIKE_D), lambda x: x.copy())
        sticky_bps_from_factor_graph(g, np.full(SPIKE_D, 0.1), t_total=5.0, burn_in=1.0, seed=0, **kw)  # JIT warm-up
        t0 = time.perf_counter()
        draws, st = sticky_bps_from_factor_graph(g, np.full(SPIKE_D, 0.1), t_total=800.0, burn_in=50.0, sample_dt=0.5, seed=124, **kw)
        out[m] = (time.perf_counter() - t0, abs((draws != 0).mean() - SPIKE_W), st.n_thinning_candidates, st.n_thinning_rejections)
    ratio = out["poc"][0] / out["baseline"][0]
    detail = " ".join(f"{m}: wall={w:.2f}s incl_err={e:.4f} candidates={c} rejections={r}" for m, (w, e, c, r) in out.items())
    return CheckResult("wallclock_within_2x_of_hand_bounds", ratio <= 2.0, f"ratio={ratio:.2f} | {detail}", "held_out")


HELD_OUT = [check_spike_slab_inclusion, check_spike_slab_quantiles, check_gamma_barrier, check_coupled_barrier, check_correlated_gaussian]
HELD_IN = [check_majorant_soundness, check_f2_enclosure, check_symbolic_vs_jax, check_barrier_and_pole_parse, check_t_pole, check_pole_aware_horizon, check_sample_poisson_affine, check_dispatch, check_budget_enforced]
INF = float("inf")


def _safe(fn, *args, split: str) -> CheckResult:
    try:
        res = fn(*args)
    except Exception as exc:  # noqa: BLE001 - one failing check must not hide the others
        res = CheckResult(fn.__name__, False, f"ERROR {type(exc).__name__}: {exc}", split)
    print(f"[{'PASS' if res.passed else 'FAIL'}] [{res.split}] {res.name}: {res.detail}", flush=True)
    return res


def run_mode(mode: str) -> list[CheckResult]:
    print(f"--- mode={mode} ---", flush=True)
    checks = [] if mode == "baseline" else [_safe(f, split="held_in") for f in HELD_IN]
    checks += [_safe(f, mode, split="held_out") for f in HELD_OUT]
    if mode == "poc":
        checks.append(_safe(check_wallclock_vs_hand, mode, split="held_out"))
    return checks


def _score(checks: list[CheckResult], split: str) -> float | str:
    sel = [c for c in checks if c.split == split]
    return sum(c.passed for c in sel) / len(sel) if sel else "nan"


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log_result(status: str, held_in, held_out, gate_pass: bool, wall: float, notes: str) -> None:
    write_header = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        fmt = lambda v: f"{v:.6f}" if isinstance(v, float) else v  # noqa: E731
        w.writerow(
            {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": fmt(held_in),
                "held_out_score": fmt(held_out),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall:.2f}",
                "notes": notes,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 124_autohorizon_spdmp")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        base, poc = run_with_timeout(lambda: (run_mode("baseline"), run_mode("poc")), DEFAULT_TIMEOUT_SEC)
    except (TimeoutError, BudgetExceededError) as exc:
        print(f"[GATE FAIL] {exc}")
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, time.perf_counter() - t0, str(exc))
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0
    gate_pass = all(c.passed for c in poc) and wall <= MAX_WALL_SEC
    fails = lambda cs: ",".join(c.name for c in cs if not c.passed) or "none"  # noqa: E731
    if not args.no_log:
        log_result("baseline", "nan", _score(base, "held_out"), all(c.passed for c in base), wall, f"{args.notes} | hand-derived constant bounds, fixed horizon | failed={fails(base)}".strip(" |"))
        log_result(args.status if gate_pass else "gate_fail", _score(poc, "held_in"), _score(poc, "held_out"), gate_pass, wall, f"{args.notes} | checks={sum(c.passed for c in poc)}/{len(poc)} failed={fails(poc)}".strip(" |"))
    print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in={_score(poc, 'held_in')} held_out={_score(poc, 'held_out')} baseline_held_out={_score(base, 'held_out')} wall={wall:.1f}s failed={fails(poc)}")
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
