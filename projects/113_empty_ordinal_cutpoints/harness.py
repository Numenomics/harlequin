"""Evaluation harness for 113_empty_ordinal_cutpoints (issue #11).

Cutpoint windows come from synthetic utilities with runs of empty categories
(``windows_from_utilities``).  The prior b_j is a fixed Bernstein polynomial on
the anchored support [0, 1], identical for every data set.

Checks
  1. Ordered volume 1/m! for m equal unit windows.
  2. Finite-precision sweep: block mass against an exact rational (Fraction)
     recursion on the same float inputs, over (cutpoints, empty categories)
     in {(5,0), (5,2), (8,5), (12,9)} and prior degree {0, 3}.
  3. Independent midpoint quadrature (prior evaluated in Bernstein form):
     threshold CDFs and a rare event P(c_m <= L + 0.05) computed exactly.
  4. Backward sampler: ordering and support, CDF against exact conditional
     CDFs, a marginal interval probability against quadrature.
  5. An independent importance-sampling estimate of the block mass is unbiased
     around the exact value (shared gate_t0_finite_unbiased).
  6. Scalar truncated Gibbs baseline samples the right law (CDF check).

Comparisons (reported, not gated; uniform prior, one chain, every block draw
rebuilds the operator because in a full sampler the utilities change every
sweep):
  * ESS per draw and per second, block sampler vs scalar Gibbs, per config.
  * block mass: exact operator vs importance sampling with the same wall time.

Scores (higher is better):
  held_in  = -relative error of the block mass on the (8,5) degree-3 config
             (PoC: exact operator; baseline: importance sampling at equal wall time)
  held_out = log10(ESS per second) for the cutpoint block on the (12,9) config
             (PoC: backward sampler; baseline: scalar truncated Gibbs)
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: E402,F401
from empty_ordinal_cutpoints import PrefixOperator, scalar_gibbs, windows_from_utilities  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.metrics import min_ess  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 900.0
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score",
              "gate_pass", "wall_sec", "notes"]
CONFIGS = [(5, 0), (5, 2), (8, 5), (12, 9)]   # (cutpoints m, consecutive empty categories r)
N_DRAWS = 4000
GIBBS_SWEEPS = 20000


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status, held_in, held_out, gate_pass, wall_sec, notes="") -> None:
    write_header = not RESULTS_FILE.exists()
    fmt = lambda x: f"{x:.6f}" if isinstance(x, float) else x  # noqa: E731
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "git_commit": _git_short_sha(), "status": status,
                    "held_in_score": fmt(held_in), "held_out_score": fmt(held_out),
                    "gate_pass": str(gate_pass), "wall_sec": f"{wall_sec:.2f}",
                    "notes": " ".join(str(notes).split())})


def run_check(checks, name, passed, details) -> None:
    checks.append((name, bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}", flush=True)


# ---------------------------------------------------------------------------
# Synthetic data and prior
# ---------------------------------------------------------------------------


def suite(m: int, r: int, seed: int = 0) -> np.ndarray:
    """Windows from utilities: m+1 categories in equal bands of [0, 1], each
    occupied by 5 utilities, except the r categories just below the top."""
    rng = np.random.default_rng(seed + 100 * m + r)
    n_cat = m + 1
    empty = set(range(n_cat - r, n_cat))      # categories m+1-r .. m (1-based)
    v, y = [], []
    for k in range(1, n_cat + 1):
        if k in empty:
            continue
        lo, hi = (k - 1) / n_cat, k / n_cat
        v += list(rng.uniform(lo + 0.15 / n_cat, hi - 0.15 / n_cat, 5))
        y += [k] * 5
    return windows_from_utilities(np.array(v), np.array(y), m)


def prior_beta(m: int, degree: int) -> np.ndarray | None:
    """Fixed Bernstein coefficients on [0, 1]; degree 0 is the uniform prior."""
    if degree == 0:
        return None
    k = np.arange(degree + 1)
    return np.array([1.0 + 0.6 * np.cos(1.3 * j + k) for j in range(m)])


def bernstein_value(beta, s):
    """b(s) evaluated directly in Bernstein form (independent of the method)."""
    if beta is None:
        return np.ones_like(s)
    d = len(beta) - 1
    return sum(b * math.comb(d, k) * s**k * (1 - s) ** (d - k) for k, b in enumerate(beta))


# ---------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------


def exact_mass_fraction(bounds: np.ndarray, beta: np.ndarray | None) -> Fraction:
    """Prefix recursion in exact rational arithmetic on the same float inputs."""
    m = len(bounds)
    B = [[Fraction(float(x)) for x in row] for row in bounds]
    prior = []
    for j in range(m):
        bj = [Fraction(1)] if beta is None else [Fraction(float(x)) for x in beta[j]]
        d = len(bj) - 1
        mono = [Fraction(0)] * (d + 1)
        for k, bk in enumerate(bj):
            for r in range(d - k + 1):
                mono[k + r] += bk * math.comb(d, k) * math.comb(d - k, r) * (-1) ** r
        prior.append(mono)

    def mul(a, b):
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for k, z in enumerate(b):
                out[i + k] += x * z
        return out

    def shifted(p, a):
        return [sum(p[q] * math.comb(q, k) * a ** (q - k) for q in range(k, len(p))) for k in range(len(p))]

    def ev(p, x):
        out = Fraction(0)
        for c in reversed(p):
            out = out * x + c
        return out

    pts = sorted({Fraction(0), Fraction(1)} | {x for row in B for x in row})
    prev = [[Fraction(1)] for _ in range(len(pts) - 1)]
    total = Fraction(0)
    for j in range(m):
        cur, total = [], Fraction(0)
        for s in range(len(pts) - 1):
            a, b = pts[s], pts[s + 1]
            if B[j][0] <= a and b <= B[j][1]:
                prod = mul(shifted(prior[j], a), prev[s])
                poly = [total] + [c / (k + 1) for k, c in enumerate(prod)]
            else:
                poly = [total]
            cur.append(poly)
            total = ev(poly, b - a)
        prev = cur
    return total


def quadrature_prefix(bounds, beta, per_segment=2500):
    """Midpoint-rule prefix integrals on a grid that contains every breakpoint."""
    edges = np.unique(np.concatenate([[0.0, 1.0], bounds.ravel()]))
    grid = np.concatenate([np.linspace(edges[k], edges[k + 1], per_segment + 1)[:-1]
                           for k in range(len(edges) - 1)] + [[1.0]])
    dx, mid = np.diff(grid), 0.5 * (grid[:-1] + grid[1:])
    qs = [np.ones_like(grid)]
    for j in range(len(bounds)):
        w = np.where((mid >= bounds[j, 0]) & (mid <= bounds[j, 1]),
                     bernstein_value(None if beta is None else beta[j], mid), 0.0)
        qs.append(np.concatenate([[0.0], np.cumsum(w * 0.5 * (qs[-1][:-1] + qs[-1][1:]) * dx)]))
    return grid, qs


def quadrature_interval_prob(grid, qs, bounds, beta, j0, a, b):
    """P(c_{j0+1} in [a, b]) from forward and backward (tail) quadrature."""
    dx, mid = np.diff(grid), 0.5 * (grid[:-1] + grid[1:])

    def w(k):
        return np.where((mid >= bounds[k, 0]) & (mid <= bounds[k, 1]),
                        bernstein_value(None if beta is None else beta[k], mid), 0.0)

    tail = np.ones_like(grid)
    for k in range(len(bounds) - 1, j0, -1):
        inc = w(k) * np.interp(mid, grid, tail) * dx
        tail = np.concatenate([np.cumsum(inc[::-1])[::-1], [0.0]])
    dens = w(j0) * 0.5 * (qs[j0][:-1] + qs[j0][1:]) * np.interp(mid, grid, tail)
    sel = (mid >= a) & (mid <= b)
    return float(np.sum(dens[sel] * dx[sel]) / np.sum(dens * dx))


def is_block_mass(rng, bounds, beta, n):
    """Importance sampling: uniform draws in the window box, weight 1{ordered} prod b_j."""
    width = bounds[:, 1] - bounds[:, 0]
    c = bounds[:, 0] + rng.random((n, len(bounds))) * width
    w = np.all(np.diff(c, axis=1) > 0, axis=1).astype(float)
    if beta is not None:
        for j in range(len(bounds)):
            w = w * bernstein_value(beta[j], c[:, j])
    return float(np.prod(width) * w.mean())


def max_cdf_error(draws: np.ndarray, op: PrefixOperator, probes: np.ndarray) -> float:
    """sup over probes and cutpoints of |empirical CDF - exact CDF averaged over successors|."""
    worst = 0.0
    for j in range(1, op.m + 1):
        caps = np.ones(len(draws)) if j == op.m else draws[:, j]
        ref = np.mean(op.cdf(j, probes[None, :], caps[:, None]), axis=0)
        emp = np.mean(draws[:, j - 1][:, None] <= probes[None, :], axis=0)
        worst = max(worst, float(np.max(np.abs(emp - ref))))
    return worst


# ---------------------------------------------------------------------------


def run_experiment() -> dict:
    checks: list = []
    rng = np.random.default_rng(0)

    rel = max(abs(PrefixOperator(np.tile([0.0, 1.0], (m, 1))).mass * math.factorial(m) - 1) for m in (2, 3, 4, 6))
    run_check(checks, "ordered_volume_1_over_m_factorial", rel < 1e-12, f"max rel err={rel:.1e} (m=2,3,4,6)")

    sweep = []
    for m, r in CONFIGS:
        bounds = suite(m, r)
        for deg in (0, 3):
            beta = prior_beta(m, deg)
            exact = exact_mass_fraction(bounds, beta)
            got = PrefixOperator(bounds, beta).mass
            sweep.append((m, r, deg, float(exact), abs(got - float(exact)) / float(exact)))
    worst = max(s[4] for s in sweep)
    run_check(checks, "block_mass_vs_exact_rational", worst < 1e-12,
              "rel err " + ", ".join(f"(m={m},r={r},deg={d})={e:.1e}" for m, r, d, _, e in sweep))

    # Quadrature, sampler and IS checks on the (8,5) config with the degree-3 prior.
    m, r = 8, 5
    bounds, beta = suite(m, r), prior_beta(8, 3)
    op = PrefixOperator(bounds, beta)
    grid, qs = quadrature_prefix(bounds, beta)
    cdf_err = 0.0
    for j in (1, 4, m):
        probes = np.linspace(*bounds[j - 1], 7)[1:-1]
        cdf_err = max(cdf_err, float(np.max(np.abs(op.H_at(j, probes) / op.H_at(j, 1.0)
                                                    - np.interp(probes, grid, qs[j]) / qs[j][-1]))))
    rel_q = abs(op.mass - qs[-1][-1]) / op.mass
    run_check(checks, "mass_and_cdf_vs_quadrature", rel_q < 1e-5 and cdf_err < 1e-5,
              f"mass rel err={rel_q:.1e}; max |H_j(s)/H_j(1) - quadrature|={cdf_err:.1e}")

    s_rare = bounds[-1, 0] + 0.05
    p_exact = float(op.cdf(m, s_rare))
    p_quad = float(np.interp(s_rare, grid, qs[m]) / qs[m][-1])
    run_check(checks, "rare_event_probability_exact", abs(p_exact - p_quad) / p_quad < 1e-3,
              f"P(c_{m} <= L+0.05) exact={p_exact:.4e} quadrature={p_quad:.4e} "
              f"(a Monte Carlo estimate would need ~{100 / p_exact:.0e} draws for 10% error)")

    draws = op.sample(rng, N_DRAWS)
    check_no_nans(draws, "draws")
    ok = bool(np.all(np.diff(draws, axis=1) > 0) and np.all(draws >= bounds[:, 0]) and np.all(draws <= bounds[:, 1]))
    ks = max_cdf_error(draws, op, np.linspace(0.0, 1.0, 41))
    a, b = bounds[4].mean() - 0.03, bounds[4].mean() + 0.03
    p_q = quadrature_interval_prob(grid, qs, bounds, beta, 4, a, b)
    p_mc = float(np.mean((draws[:, 4] >= a) & (draws[:, 4] <= b)))
    se = math.sqrt(p_q * (1 - p_q) / N_DRAWS)
    run_check(checks, "backward_sampler_exact", ok and ks < 0.03 and abs(p_mc - p_q) < 4 * se,
              f"ordered and in-window={ok}; max CDF err={ks:.4f} (n={N_DRAWS}); "
              f"P(c_5 in [{a:.3f},{b:.3f}]) draws={p_mc:.4f} quadrature={p_q:.4f} (SE {se:.4f})")

    est = [is_block_mass(rng, bounds, beta, 200000) for _ in range(10)]
    gate = gate_t0_finite_unbiased(est, op.mass, tol_sigma=3.0)
    run_check(checks, "importance_sampling_mass_unbiased_around_exact", gate.passed,
              f"IS mean={gate.metrics['mean']:.4e} exact={op.mass:.4e} z={gate.metrics['z_score']:.2f}")

    # Equal-wall-time mass baseline: importance sampling given the operator's build time.
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps):
        PrefixOperator(bounds, beta)
    t_build = (time.perf_counter() - t0) / reps
    n_is, t_is = 1000, 0.0
    while t_is < t_build and n_is < 10**7:
        n_is *= 2
        t0 = time.perf_counter()
        is_block_mass(np.random.default_rng(1), bounds, beta, n_is)
        t_is = time.perf_counter() - t0
    is_err = float(np.mean([abs(is_block_mass(np.random.default_rng(10 + k), bounds, beta, n_is) - op.mass)
                            for k in range(20)]) / op.mass)
    exact_err = next(s[4] for s in sweep if (s[0], s[1], s[2]) == (8, 5, 3))
    print(f"  mass at equal wall time ({t_build * 1e3:.2f} ms): exact rel err={exact_err:.1e}, "
          f"importance sampling ({n_is} draws) mean rel err={is_err:.3f}")

    # Gibbs correctness, then ESS per draw / per second for every config (uniform prior).
    b52 = suite(5, 2)
    op52 = PrefixOperator(b52)
    chain = scalar_gibbs(rng, b52, op52.sample(rng, 1)[0], GIBBS_SWEEPS)
    ks_g = max_cdf_error(chain[::10], op52, np.linspace(0.0, 1.0, 41))
    run_check(checks, "gibbs_baseline_targets_same_law", ks_g < 0.05,
              f"max CDF err of thinned chain={ks_g:.4f} (n={len(chain[::10])})")

    print("  m  r | ESS/draw block gibbs | ms/draw block(rebuild+1) gibbs(1 sweep) | ESS/s block gibbs")
    perf = {}
    for m_, r_ in CONFIGS:
        bd = suite(m_, r_)
        opb = PrefixOperator(bd)
        ess_b = min_ess(opb.sample(rng, N_DRAWS)) / N_DRAWS
        t0 = time.perf_counter()
        for _ in range(200):
            PrefixOperator(bd).sample(rng, 1)
        t_b = (time.perf_counter() - t0) / 200
        t0 = time.perf_counter()
        ch = scalar_gibbs(rng, bd, opb.sample(rng, 1)[0], GIBBS_SWEEPS)
        t_g = (time.perf_counter() - t0) / GIBBS_SWEEPS
        ess_g = min_ess(ch) / GIBBS_SWEEPS
        perf[(m_, r_)] = (ess_b / t_b, ess_g / t_g)
        print(f"  {m_:2d} {r_:2d} | {ess_b:6.3f} {ess_g:6.4f} | {t_b * 1e3:8.3f} {t_g * 1e3:8.4f} "
              f"| {ess_b / t_b:9.1f} {ess_g / t_g:9.1f}", flush=True)

    return {"checks": checks, "sweep": sweep, "exact_err": exact_err, "is_err": is_err,
            "perf": perf, "ks": ks, "n_is": n_is}


def main() -> None:
    ap = argparse.ArgumentParser(description="113_empty_ordinal_cutpoints harness")
    ap.add_argument("--status", default="keep")
    ap.add_argument("--desc", "--notes", dest="notes", default="")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0
    n_pass = sum(p for _, p in res["checks"])
    gate_pass = n_pass == len(res["checks"])
    perf = res["perf"]
    blk, gib = perf[(12, 9)]
    summary = (f"checks={n_pass}/{len(res['checks'])} ESS/s (block, gibbs): "
               + " ".join(f"m{m}r{r}=({b:.0f},{g:.0f})" for (m, r), (b, g) in perf.items())
               + f" | mass rel err exact={res['exact_err']:.1e} IS({res['n_is']})={res['is_err']:.3f}")
    print(f"\n{n_pass}/{len(res['checks'])} checks passed; wall={wall:.1f}s\n{summary}")
    if not args.no_log:
        log_result("baseline", -res["is_err"], math.log10(gib), gate_pass, wall,
                   f"importance-sampling mass at equal wall time + scalar truncated Gibbs | {summary}")
        log_result(args.status if gate_pass else "gate_fail", -res["exact_err"], math.log10(blk), gate_pass,
                   wall, f"{args.notes} | prefix-integral operator + backward sampler | {summary}".strip(" |"))
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
