"""[IMMUTABLE] Evaluation harness for 113_empty_ordinal_cutpoints.

Checks the issue #11 claims against independent ground truth: analytic ordered
volumes, exact-arithmetic (Fraction) prefix recursion, and dense midpoint
quadrature on a breakpoint-aligned grid.  Compares the exact backward block
sampler with the named baseline "independent-window product + scalar truncated
Gibbs", enforces evaluation/wall budgets with shared.gates, and prints a
PASS/FAIL line per check.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: E402,F401  # Ensures jax_enable_x64=True
from empty_ordinal_cutpoints import (  # noqa: E402
    CutpointProblem,
    block_mass,
    build_prefix_state,
    default_bernstein_shape,
    sample_block,
    scalar_gibbs_chain,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    gate_t2_exact_start_invariance,
    gate_t3_tunable_stability,
    run_with_timeout,
)
from shared.metrics import min_ess  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 600.0
MAX_WALL_SEC = 240.0
MAX_WORK_UNITS = 4_000_000

N_SAMPLES = 4000
N_GIBBS = 1800
GIBBS_BURN = 150

# Two occupied windows followed by three consecutive empty categories that
# share the feasible gap [0.30, 0.85].
EMPTY_BOUNDS = np.array(
    [
        [0.05, 0.12],
        [0.18, 0.25],
        [0.30, 0.85],
        [0.30, 0.85],
        [0.30, 0.85],
    ],
    dtype=np.float64,
)
# All categories occupied: disjoint windows, so ordering is nearly automatic.
OCCUPIED_BOUNDS = np.array(
    [
        [0.02, 0.16],
        [0.22, 0.36],
        [0.42, 0.56],
        [0.62, 0.76],
        [0.82, 0.96],
    ],
    dtype=np.float64,
)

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
class WorkCounter:
    units: int = 0
    cap: int = MAX_WORK_UNITS

    def add(self, n: int) -> None:
        self.units += int(n)
        if self.units > self.cap:
            raise BudgetExceededError(f"Work budget exceeded: {self.units} > {self.cap}")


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
# Independent ground truth: dense quadrature on a breakpoint-aligned grid
# ---------------------------------------------------------------------------


def _quad_weight(j: int, s: np.ndarray, bounds: np.ndarray, degree: int, shape: np.ndarray | None) -> np.ndarray:
    """Independent reimplementation of w_j(s) (not the method's weight_at)."""
    lo, hi = bounds[j]
    inside = (s >= lo) & (s <= hi)
    if degree == 0:
        return inside.astype(np.float64)
    xi = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
    beta = np.asarray(shape[j], dtype=np.float64)
    val = np.zeros_like(s, dtype=np.float64)
    for k, bk in enumerate(beta):
        val += bk * math.comb(degree, k) * (xi**k) * ((1.0 - xi) ** (degree - k))
    return np.where(inside, val, 0.0)


def quadrature_prefix(
    bounds: np.ndarray,
    degree: int = 0,
    shape: np.ndarray | None = None,
    per_segment: int = 2500,
    work: WorkCounter | None = None,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Dense midpoint-rule prefix integrals; breakpoints are grid nodes."""
    edges = np.unique(np.concatenate([[0.0, 1.0], bounds.ravel()]))
    pieces = [np.linspace(edges[k], edges[k + 1], per_segment + 1) for k in range(len(edges) - 1)]
    grid = np.concatenate([p[:-1] for p in pieces] + [[1.0]])
    dx = np.diff(grid)
    mid = 0.5 * (grid[:-1] + grid[1:])
    m = bounds.shape[0]
    qs: list[np.ndarray] = [np.ones_like(grid)]
    for j in range(m):
        wj = _quad_weight(j, mid, bounds, degree, shape)
        qmid = 0.5 * (qs[-1][:-1] + qs[-1][1:])
        inc = wj * qmid * dx
        qs.append(np.concatenate([[0.0], np.cumsum(inc)]))
    if work is not None:
        work.add(m * len(mid))
    return grid, qs, float(qs[-1][-1])


def quad_cdf(grid: np.ndarray, qj: np.ndarray, s: np.ndarray | float, mass: float) -> np.ndarray:
    return np.interp(s, grid, qj) / mass


def quadrature_marginal_prob(
    grid: np.ndarray,
    qs: list[np.ndarray],
    bounds: np.ndarray,
    degree: int,
    shape: np.ndarray | None,
    j0: int,
    a: float,
    b: float,
) -> float:
    """P(c_{j0+1} in [a,b]) by grid quadrature with the reverse tail recursion.

    The joint marginal density of c_j is proportional to
    w_j(s) H_{j-1}(s) G_{j+1}(s), where G_{j+1}(t) is the integrated mass of
    all higher cutpoints constrained above t.  Both the tail recursion and the
    final interval integral are independent of the method's polynomial code.
    """
    dx = np.diff(grid)
    mid = 0.5 * (grid[:-1] + grid[1:])
    tail = np.ones_like(grid)  # G_{m+1} = 1
    for k in range(bounds.shape[0] - 1, j0, -1):
        wk = _quad_weight(k, mid, bounds, degree, shape)
        inc = wk * np.interp(mid, grid, tail) * dx
        tail = np.concatenate([np.cumsum(inc[::-1])[::-1], [0.0]])
    wj = _quad_weight(j0, mid, bounds, degree, shape)
    qprev = 0.5 * (qs[j0][:-1] + qs[j0][1:])  # H_{j0} at midpoints
    dens_mid = wj * qprev * np.interp(mid, grid, tail)
    total = float(np.sum(dens_mid * dx))
    sel = (mid >= a) & (mid <= b)
    return float(np.sum(dens_mid[sel] * dx[sel]) / total)


def exact_mass_fraction(bounds_frac: list[tuple[Fraction, Fraction]]) -> Fraction:
    """Exact-arithmetic prefix recursion (degree-0 weights) using Fractions."""

    def pmul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for k, y in enumerate(b):
                out[i + k] += x * y
        return out

    def pint(a: list[Fraction]) -> list[Fraction]:
        return [Fraction(0)] + [a[k] / (k + 1) for k in range(len(a))]

    def peval(a: list[Fraction], x: Fraction) -> Fraction:
        out = Fraction(0)
        for c in reversed(a):
            out = out * x + c
        return out

    pts = sorted({Fraction(0), Fraction(1)} | {v for pair in bounds_frac for v in pair})
    prev: list[list[Fraction]] = [[Fraction(1)] for _ in range(len(pts) - 1)]
    for lo, hi in bounds_frac:
        cur: list[list[Fraction]] = []
        cum = Fraction(0)
        for s in range(len(pts) - 1):
            a, b = pts[s], pts[s + 1]
            w = [Fraction(1)] if (a >= lo and b <= hi) else [Fraction(0)]
            poly = pint(pmul(w, prev[s]))
            poly[0] += cum
            cur.append(poly)
            cum = peval(poly, b - a)
        prev = cur
    return cum


# ---------------------------------------------------------------------------
# Baseline: independent-window product estimator + scalar truncated Gibbs
# ---------------------------------------------------------------------------


def baseline_product_mass(bounds: np.ndarray) -> float:
    return float(np.prod(bounds[:, 1] - bounds[:, 0]))


def mc_unbiased_block_mass(
    bounds: np.ndarray, true_mass: float, n_rep: int = 8, n_draw: int = 20000, seed: int = 7
) -> list[float]:
    """Independent IS estimator: product-window proposal with ordering indicator."""
    rng = np.random.default_rng(seed)
    width = bounds[:, 1] - bounds[:, 0]
    out: list[float] = []
    for _ in range(n_rep):
        c = bounds[:, 0][None, :] + rng.uniform(size=(n_draw, bounds.shape[0])) * width[None, :]
        ok = np.all(np.diff(c, axis=1) > 0.0, axis=1)
        out.append(float(ok.mean() * np.prod(width)))
    return out


def max_cdf_error(draws: np.ndarray, state: Any, probes: np.ndarray) -> float:
    """KS-style distance between sampled marginals and exact conditional CDFs."""
    m = state.m
    worst = 0.0
    for j in range(1, m + 1):
        # Exact conditional CDF averaged over each draw's realized successor.
        if j == m:
            denom = np.full(len(draws), float(state.block_mass))
        else:
            caps = np.minimum(draws[:, j], state.edges[-1])
            denom = np.asarray(state.H_at(j, caps), dtype=np.float64)
        num = np.asarray(state.H_at(j, probes), dtype=np.float64)
        ratio = num[None, :] / denom[:, None]
        ref = np.mean(np.minimum(ratio, 1.0), axis=0)  # CDF is 1 above the cap
        emp = np.mean(draws[:, j - 1][:, None] <= probes[None, :], axis=0)
        worst = max(worst, float(np.max(np.abs(emp - ref))))
    return worst


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def run_checks(work: WorkCounter) -> dict[str, Any]:
    results: list[tuple[str, bool, str]] = []
    metrics: dict[str, Any] = {}

    def record(name: str, passed: bool, detail: str) -> None:
        results.append((name, bool(passed), detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    # 1. Analytic ordered volume: all windows equal -> 1/m!.
    rels = []
    for m in (2, 3, 4, 6):
        got = block_mass(np.tile([0.0, 1.0], (m, 1)))
        exp = 1.0 / math.factorial(m)
        rels.append(abs(got - exp) / exp)
        work.add(m)
    record("analytic_uniform_block_mass", max(rels) <= 1e-9, f"max_rel_err={max(rels):.2e}")

    # 2. Exact-arithmetic (Fraction) reference on rational windows.
    fb = [(Fraction(0), Fraction(1)), (Fraction(1, 4), Fraction(3, 4)), (Fraction(1, 2), Fraction(1))]
    exact = exact_mass_fraction(fb)
    got = block_mass(np.array([[float(a), float(b)] for a, b in fb]))
    rel = abs(got - float(exact)) / float(exact)
    record(
        "exact_arithmetic_reference",
        rel < 1e-10,
        f"float={got:.12g} exact={float(exact):.12g} rel_err={rel:.2e}",
    )

    # 3. Block mass vs independent dense quadrature (three empty categories).
    state = build_prefix_state(CutpointProblem(jnp.asarray(EMPTY_BOUNDS)))
    grid, qs, qmass = quadrature_prefix(EMPTY_BOUNDS, 0, None, work=work)
    rel_empty = abs(float(state.block_mass) - qmass) / qmass
    check_no_nans(np.asarray(float(state.block_mass)), "block_mass")
    record(
        "quadrature_block_mass_empty_gap",
        rel_empty < 1e-5,
        f"method={float(state.block_mass):.10g} quad={qmass:.10g} rel_err={rel_empty:.2e}",
    )
    metrics["poc_mass_rel_err"] = rel_empty
    metrics["block_mass"] = float(state.block_mass)

    # 4. Prior-polynomial-degree sweep vs quadrature (Bernstein local basis).
    deg_rels: list[float] = []
    for deg in (0, 1, 2, 3):
        shape = default_bernstein_shape(EMPTY_BOUNDS.shape[0], deg, tilt=0.3)
        st = build_prefix_state(
            CutpointProblem(jnp.asarray(EMPTY_BOUNDS), degree=deg, shape=jnp.asarray(shape))
        )
        _, _, qm = quadrature_prefix(EMPTY_BOUNDS, deg, shape, work=work)
        deg_rels.append(abs(float(st.block_mass) - qm) / qm)
    record(
        "degree_sweep_vs_quadrature",
        max(deg_rels) < 1e-5,
        "rel_err(deg=0..3)=" + ", ".join(f"{r:.1e}" for r in deg_rels),
    )

    # 5. Threshold CDFs against quadrature (unconditional marginals).
    cdf_errs: list[float] = []
    for j0 in (0, 2, 4):
        lo, hi = EMPTY_BOUNDS[j0]
        probes = lo + np.array([0.25, 0.5, 0.75]) * (hi - lo)
        exact_cdf = np.asarray(state.cdf(j0 + 1, probes, np.inf))
        quad_cdf_vals = quad_cdf(grid, qs[j0 + 1], probes, qs[j0 + 1][-1])
        cdf_errs.append(float(np.max(np.abs(exact_cdf - quad_cdf_vals))))
    record(
        "threshold_cdf_vs_quadrature",
        max(cdf_errs) < 1e-5,
        f"max_cdf_err={max(cdf_errs):.2e} (3 cutpoints x 3 probes)",
    )
    metrics["poc_cdf_err"] = max(cdf_errs)

    # 6. Backward sampler: support, ordering, and exact-CDF agreement.
    draws, _ = sample_block(jax.random.PRNGKey(0), EMPTY_BOUNDS, N_SAMPLES, state=state)
    check_no_nans(draws, "backward_draws")
    order_ok = bool(np.all(np.diff(draws, axis=1) > 0.0))
    support_ok = bool(
        np.all(draws >= EMPTY_BOUNDS[:, 0] - 1e-12)
        and np.all(draws <= EMPTY_BOUNDS[:, 1] + 1e-12)
    )
    record(
        "backward_sampler_order_and_support",
        order_ok and support_ok,
        f"n={N_SAMPLES} order_ok={order_ok} support_ok={support_ok}",
    )
    probes = np.linspace(0.30, 0.85, 21)
    ks = max_cdf_error(draws, state, probes)
    record("backward_sampler_cdf", ks < 0.03, f"max_ks={ks:.4f} (tol=0.03, n={N_SAMPLES})")
    metrics["poc_ks"] = ks
    work.add(N_SAMPLES * EMPTY_BOUNDS.shape[0])

    # 6b. Rare-category probability: c_3 in a thin sub-gap of the empty block.
    rare_a, rare_b = 0.40, 0.45
    rare_quad = quadrature_marginal_prob(grid, qs, EMPTY_BOUNDS, 0, None, 2, rare_a, rare_b)
    rare_emp = float(np.mean((draws[:, 2] >= rare_a) & (draws[:, 2] <= rare_b)))
    rare_err = abs(rare_emp - rare_quad)
    record(
        "rare_category_probability",
        rare_err < 0.02,
        f"P(c_3 in [{rare_a},{rare_b}]) quad={rare_quad:.4f} empirical={rare_emp:.4f} "
        f"abs_err={rare_err:.4f} (tol=0.02, n={N_SAMPLES})",
    )
    work.add(len(grid) * EMPTY_BOUNDS.shape[0])

    # 7. T0/T2/T3 gates from shared.gates.
    mc_est = mc_unbiased_block_mass(EMPTY_BOUNDS, float(state.block_mass))
    t0 = gate_t0_finite_unbiased(mc_est, float(state.block_mass), tol_sigma=3.0)
    record(
        "T0_unbiased_block_mass",
        t0.passed,
        f"mean={t0.metrics['mean']:.4e} true={float(state.block_mass):.4e} z={t0.metrics['z_score']:.2f}",
    )
    draws_b, _ = sample_block(jax.random.PRNGKey(99), EMPTY_BOUNDS, N_SAMPLES, state=state)
    t2 = gate_t2_exact_start_invariance(
        draws, draws_b, max_swd=0.08, max_mean_diff=0.01, seed=0
    )
    record(
        "T2_start_invariance",
        t2.passed,
        f"swd={t2.metrics['swd']:.4f} mean_diff={t2.metrics['mean_diff']:.4f}",
    )
    t3 = gate_t3_tunable_stability(draws)
    record("T3_finite_bounded_draws", t3.passed, f"max_abs={t3.metrics['max_abs']:.4f}")
    work.add(8 * 20000)

    # 8. Named baseline on empty categories: independent-window product + Gibbs.
    base_mass = baseline_product_mass(EMPTY_BOUNDS)
    base_rel = abs(base_mass - float(state.block_mass)) / float(state.block_mass)
    gibbs = scalar_gibbs_chain(
        jax.random.PRNGKey(5),
        draws[:1],
        state,
        N_GIBBS,
        burn_in=GIBBS_BURN,
    )
    ess_block = min_ess(draws[None, :, :])
    ess_gibbs = min_ess(gibbs)
    gibbs_ks = max_cdf_error(gibbs[0], state, probes)
    record(
        "baseline_empty_gap_vs_block",
        base_rel > 0.5 and ess_block > 1.2 * ess_gibbs,
        f"baseline_product_rel_err={base_rel:.2f} block_ESS={ess_block:.0f} "
        f"gibbs_ESS={ess_gibbs:.0f} gibbs_ks={gibbs_ks:.4f}",
    )
    metrics["baseline_mass_rel_err"] = base_rel
    metrics["baseline_ks"] = gibbs_ks
    metrics["ess_block"] = ess_block
    metrics["ess_gibbs_empty"] = ess_gibbs
    work.add(N_GIBBS * EMPTY_BOUNDS.shape[0])

    # 9. All-categories-occupied case: honest report of where scalar draws win.
    occ_state = build_prefix_state(CutpointProblem(jnp.asarray(OCCUPIED_BOUNDS)))
    occ_draws, _ = sample_block(jax.random.PRNGKey(3), OCCUPIED_BOUNDS, N_SAMPLES, state=occ_state)
    occ_gibbs = scalar_gibbs_chain(
        jax.random.PRNGKey(6), occ_draws[:1], occ_state, N_GIBBS, burn_in=GIBBS_BURN
    )
    occ_ess_block = min_ess(occ_draws[None, :, :])
    occ_ess_gibbs = min_ess(occ_gibbs)
    occ_ks = max_cdf_error(occ_gibbs[0], occ_state, np.linspace(0.02, 0.96, 21))
    record(
        "occupied_case_honest_report",
        bool(np.isfinite(occ_ess_gibbs) and np.isfinite(occ_ess_block)),
        f"block_ESS={occ_ess_block:.0f} gibbs_ESS={occ_ess_gibbs:.0f} "
        f"gibbs_ks={occ_ks:.4f} (scalar mixing competitive when windows are disjoint)",
    )
    metrics["ess_gibbs_occupied"] = occ_ess_gibbs
    work.add(N_GIBBS * OCCUPIED_BOUNDS.shape[0] + N_SAMPLES * OCCUPIED_BOUNDS.shape[0])

    # 10. Negative control: a dependent gap prior breaks the product recursion.
    lam = 3.0
    # Integrate c_1 in [0, c_2] and c_3 in [c_2, 1] analytically, then apply
    # smooth 1D Gauss-Legendre to the remaining c_2 integral:
    #   Z = int_0^1 (1 - exp(-lam*c2)) * (1 - c2) / lam  dc2.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    c = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    dependent = float(np.sum(w * (1.0 - np.exp(-lam * c)) * (1.0 - c) / lam))
    product = 1.0 / 6.0
    rel_dep = abs(product - dependent) / dependent
    record(
        "dependent_gap_prior_negative_control",
        rel_dep > 0.05,
        f"product_mass={product:.4f} dependent_mass={dependent:.4f} rel_diff={rel_dep:.2f} "
        "(1D recursion invalid for dependent gap priors)",
    )
    work.add(len(c))

    # 11. Ordinal probit likelihood normalization (light cumulative-link check).
    eta = np.array([-0.7, 0.1, 0.9, 1.6])
    cuts = np.array([-0.4, 0.5, 1.2])
    ext = np.concatenate([[-np.inf], cuts, [np.inf]])
    probs = ndtr(ext[1:] - eta[:, None]) - ndtr(ext[:-1] - eta[:, None])
    lik_ok = bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-12) and np.all(probs >= 0.0))
    record(
        "cumulative_link_likelihood_normalized",
        lik_ok,
        f"max_abs(sum_k P(y=k)-1)={np.max(np.abs(probs.sum(axis=1) - 1.0)):.2e}",
    )

    gate_pass = all(p for _, p, _ in results)
    metrics["checks"] = results
    metrics["gate_pass"] = gate_pass
    metrics["work_units"] = work.units
    return metrics


def run_experiment(work: WorkCounter) -> dict[str, Any]:
    return run_checks(work)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 113_empty_ordinal_cutpoints")
    parser.add_argument("--status", default="keep", help="Status label for the PoC results row")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    work = WorkCounter()
    t0 = time.perf_counter()
    try:
        res = run_with_timeout(lambda: run_experiment(work), DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        gate_pass = bool(res["gate_pass"] and wall <= MAX_WALL_SEC and work.units <= work.cap)
        poc_hi = -float(res["poc_mass_rel_err"])
        poc_ho = -float(res["poc_ks"])
        base_hi = -float(res["baseline_mass_rel_err"])
        base_ho = -float(res["baseline_ks"])
        base_notes = (
            "baseline: independent-window product mass + scalar truncated Gibbs | "
            f"empty_rel_err={res['baseline_mass_rel_err']:.4f} "
            f"empty_ESS={res['ess_gibbs_empty']:.0f} occupied_ESS={res['ess_gibbs_occupied']:.0f} "
            f"gibbs_ks={res['baseline_ks']:.4f}"
        )
        poc_notes = (
            f"{args.notes} | exact prefix-integral block mass + backward sampler | "
            f"empty_rel_err={res['poc_mass_rel_err']:.2e} block_ESS={res['ess_block']:.0f} "
            f"ks={res['poc_ks']:.4f} work={work.units} wall={wall:.2f}s"
        ).strip(" |")
        if not args.no_log:
            log_result("baseline", base_hi, base_ho, True, wall, base_notes)
            log_result(
                args.status if gate_pass else "gate_fail",
                poc_hi,
                poc_ho,
                gate_pass,
                wall,
                poc_notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={poc_hi:.6f} held_out_score={poc_ho:.6f} "
            f"wall={wall:.2f}s work={work.units} | {poc_notes}",
            flush=True,
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
