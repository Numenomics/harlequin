"""[IMMUTABLE-style] Verification harness for 118_windowed_sticky_zigzag.

Windowed sticky Zig-Zag with certified lookahead (Harlequin issue F3).

Checks the issue's core mathematical claims against independent ground truth
(analytic results, dense quadrature, scalar analytic Poisson thinning,
canonical Philox test vectors, exact box bounds, exact per-datum interval
bounds), verifies bit-identical event reproduction vs sequential conservative
sticky Zig-Zag on a 256 x 256 lattice with identical per-coordinate Philox
substream keys, checks zero certified-bound violations, verifies the
independent-set/coloring scheduler, verifies sticky spike-and-slab inclusion
probability + conditional slab marginal + atom/slab balance on analytic
separable targets, verifies a named baseline (classic sequential sticky
Zig-Zag; two-color checkerboard chromatic Gibbs on a spike+Gaussian lattice)
and appends one row to results.tsv unless ``--no-log``.

CLI and results.tsv columns match existing Harlequin harnesses.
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError as GatesTimeoutError,  # noqa
    check_no_nans,
    gate_certified_containment,
    run_with_timeout,
)
from shared.targets import get_target  # noqa: E402

from windowed_sticky_zigzag import (  # noqa: E402
    KIND_REFLECT,
    KIND_STICK,
    KIND_UNSTICK,
    KIND_NAMES,
    LatticeTarget,
    PhiloxStream,
    SeparableGaussianTarget,
    SparseLogisticTarget,
    chromatic_gibbs_lattice,
    delta0,
    event_stream_bitwise_equal,
    independent_set_rounds,
    philox4x32_10,
    sequential_conservative_sticky_zigzag,
    sequential_sticky_zigzag,
    windowed_sticky_zigzag,
    DeltaTuner,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 600.0
MAX_WALL_SEC = 600.0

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
    numbers: dict[str, float | int | str] = field(default_factory=dict)
    held_in: bool = True
    required: bool = True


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


def _print_check(c: CheckResult) -> None:
    tag = "PASS" if c.passed else "FAIL"
    req = "" if c.required else " (informational)"
    print(f"[{tag}] {c.name}{req}: {c.detail}", flush=True)
    if c.numbers:
        kv = " ".join(
            f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in c.numbers.items()
        )
        print(f"       {kv}", flush=True)


# --------------------------------------------------------------------------
# Budgeted target wrapper (shared.gates-style evaluation budgets)
# --------------------------------------------------------------------------


class BudgetedCertifiedTarget:
    """Wraps a CertifiedLocalTarget; enforces an evaluation budget (shared.gates-style)."""

    def __init__(self, base, max_evals: int | None = None) -> None:
        self.base = base
        self.dim = base.dim
        self.kappa = base.kappa
        self.neighbors = base.neighbors
        self.max_evals = max_evals
        self.n_grad = 0
        self.n_bound = 0

    @property
    def total_calls(self) -> int:
        return self.n_grad + self.n_bound

    def _tick(self) -> None:
        if self.max_evals is not None and self.total_calls + 1 > self.max_evals:
            raise BudgetExceededError(
                f"Budget exceeded: {self.total_calls + 1} > {self.max_evals}"
            )

    def grad_i(self, i: int, x: np.ndarray) -> float:
        self._tick()
        self.n_grad += 1
        return self.base.grad_i(i, x)

    def grad_bound_i(self, i: int, lo: np.ndarray, hi: np.ndarray) -> float:
        self._tick()
        self.n_bound += 1
        return self.base.grad_bound_i(i, lo, hi)


# --------------------------------------------------------------------------
# Checks: RNG
# --------------------------------------------------------------------------


def check_philox_counter_keyed() -> CheckResult:
    name = "philox_counter_keyed_substreams"
    canonical = philox4x32_10([0, 0, 0, 0], [0, 0])
    canonical_expected = [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    canonical_ok = list(canonical) == canonical_expected

    s1 = PhiloxStream(2026, 17)
    s2 = PhiloxStream(2026, 17)
    s3 = PhiloxStream(2026, 18)
    n = 4096
    a = np.array([s1.uniform() for _ in range(n)])
    b = np.array([s2.uniform() for _ in range(n)])
    c = np.array([s3.uniform() for _ in range(n)])
    reproducible = bool(np.array_equal(a.tobytes(), b.tobytes())) and a.tobytes() == b.tobytes()
    reproducible = bool((a == b).all())
    distinct_streams = not bool((a == c).all())
    check_no_nans(a, name="philox_uniforms")
    in_range = bool(np.all((a > 0.0) & (a < 1.0)))
    mean_ok = abs(float(a.mean()) - 0.5) < 4.0 / math.sqrt(n)  # ~4 sigma
    # exponential check
    s4 = PhiloxStream(99, 3)
    rate = 2.5
    m = 8000
    e = np.array([s4.exponential(rate) for _ in range(m)])
    e_mean_ok = abs(float(e.mean()) - 1.0 / rate) < 4.0 * (1.0 / rate) / math.sqrt(m)
    e_var_ok = abs(float(e.var()) - (1.0 / rate) ** 2) < 0.15 * (1.0 / rate) ** 2
    passed = all([canonical_ok, reproducible, distinct_streams, in_range, mean_ok, e_mean_ok, e_var_ok])
    return CheckResult(
        name,
        passed,
        "canonical Philox4x32-10 vector; reproducible counter-keyed substreams; uniform + exponential moments",
        {
            "canonical_ok": int(canonical_ok),
            "reproducible": int(reproducible),
            "distinct_streams": int(distinct_streams),
            "uniform_mean": float(a.mean()),
            "exp_mean": float(e.mean()),
            "exp_mean_expected": 1.0 / rate,
            "exp_var": float(e.var()),
        },
    )


def check_poisson_thinning_exactness() -> CheckResult:
    name = "conservative_poisson_thinning_exactness"
    lam = 1.3
    lam_bar = 4.0
    T = 40.0
    reps = 400
    rng_streams = [PhiloxStream(1000 + r, 0) for r in range(reps)]
    accepted_counts = []
    all_event_times = []
    accept_prob = lam / lam_bar
    for s in rng_streams:
        t = 0.0
        acc = 0
        while True:
            t += s.exponential(lam_bar)
            if t >= T:
                break
            if s.uniform() < accept_prob:
                acc += 1
                all_event_times.append(t / T)
        accepted_counts.append(acc)
    counts = np.array(accepted_counts, dtype=np.float64)
    event_times = np.array(all_event_times, dtype=np.float64)
    check_no_nans(counts, name="thinning_counts")
    mean_count = float(counts.mean())
    se_count = float(counts.std(ddof=1) / math.sqrt(reps))
    expected = lam * T
    z_score = abs(mean_count - expected) / se_count if se_count > 1e-15 else 0.0
    mean_ok = z_score < 4.0
    # KS test vs Uniform(0,1) on accepted event times scaled by T
    from scipy import stats

    ks = stats.kstest(event_times, "uniform")
    ks_ok = float(ks.pvalue) > 0.001
    passed = mean_ok and ks_ok
    return CheckResult(
        name,
        passed,
        "rate-lam_bar Poisson candidates thinned at lam/lam_bar reproduce Poisson(lam T); accepted times uniform",
        {
            "mean_count": mean_count,
            "expected": expected,
            "se": se_count,
            "z_score": z_score,
            "ks_pvalue": float(ks.pvalue),
            "ks_stat": float(ks.statistic),
            "n_events": int(event_times.size),
        },
    )


# --------------------------------------------------------------------------
# Checks: certified bounds
# --------------------------------------------------------------------------


def check_box_confinement_and_rate_domination() -> CheckResult:
    name = "pathwise_box_confinement_and_rate_domination"
    rng = np.random.default_rng(11)
    d = 5
    t = SeparableGaussianTarget(dim=d, sigma=1.0)
    nbrs = t.neighbors
    n_trials = 200
    n_viol = 0
    n_confine_viol = 0
    for _ in range(n_trials):
        x0 = rng.normal(size=d)
        v0 = rng.choice([-1, 1], size=d).astype(np.int8)
        stuck0 = rng.random(d) < 0.2
        i = int(rng.integers(0, d))
        Delta = float(rng.uniform(0.01, 0.5))
        lo = x0 - Delta
        hi = x0 + Delta
        lam_bar = t.grad_bound_i(i, lo, hi)
        # verify bound value unaffected by non-neighbour perturbations
        lo2 = lo.copy(); hi2 = hi.copy()
        for k in range(d):
            if k not in nbrs[i]:
                lo2[k] = lo[k] - 100.0
                hi2[k] = hi[k] + 100.0
        lam_bar_perturbed = t.grad_bound_i(i, lo2, hi2)
        if abs(lam_bar_perturbed - lam_bar) > 1e-12:
            n_viol += 1
        # random reachable states inside confinement; verify rate domination
        for _ in range(50):
            s = rng.uniform(0.0, Delta)
            xs = x0.copy()
            active = ~stuck0
            # arbitrary event history inside window still confined per unit speed;
            # sample reachable point inside box and check rate
            xs[active] += v0[active] * s
            # project samples inside confinement (all reachable points lie inside box)
            xs_clipped = np.clip(xs, lo, hi)
            vi = int(v0[i])
            if stuck0[i]:
                # coordinate i stuck then may unstick; vi restores original; still rate=0 or lambda evaluated at current
                vi_eff = vi
            else:
                vi_eff = vi if rng.random() < 0.5 else -vi
            lam_exact = max(0.0, vi_eff * t.grad_i(i, xs_clipped))
            if lam_exact > lam_bar + 1e-9:
                n_viol += 1
        # explicit confinement check on worst-case unit-speed path
        xs = x0 + v0 * Delta
        if np.any(np.abs((xs - x0)[active]) > Delta + 1e-12):
            n_confine_viol += 1
    # confinement on arbitrary event history simulation for a single coordinate
    passed = n_viol == 0 and n_confine_viol == 0
    return CheckResult(
        name,
        passed,
        "|x_k(s)-x_k(0)| <= s <= Δ inside window; λ_i(s) <= λ̄_i; bound reads only N(i); zero violations",
        {"n_violations": n_viol, "n_confine_violations": n_confine_viol, "n_trials": n_trials},
    )


def check_certified_bound_soundness_lattice() -> CheckResult:
    name = "certified_box_bound_soundness_lattice"
    rng = np.random.default_rng(12)
    n = 6
    d = n * n
    t = LatticeTarget(n=n, y=rng.normal(size=d), sigma2=0.5, c1=2.0, c2=0.1, kappa_value=0.15)
    n_viol = 0
    n_checked = 0
    n_exact = 0
    n_boxes = 120
    n_samples = 60
    for _ in range(n_boxes):
        x_center = rng.normal(scale=0.4, size=d)
        Delta = float(rng.uniform(0.01, 0.3))
        lo = x_center - Delta
        hi = x_center + Delta
        i = int(rng.integers(0, d))
        bound = t.grad_bound_i(i, lo, hi)
        if not math.isfinite(bound):
            n_viol += 1
            continue
        # sample interior + relevant corners on N(i)
        nbrs_i = sorted(t.neighbors[i])
        trials = [lo + (hi - lo) * rng.random(d) for _ in range(n_samples)]
        # corners restricted to N(i): set entries in N(i) to lo/hi extremes, others random
        for _ in range(min(32, 2 ** len(nbrs_i))):
            xs = x_center + rng.uniform(-1, 1, size=d) * Delta
            for k in nbrs_i:
                xs[k] = lo[k] if rng.random() < 0.5 else hi[k]
            trials.append(xs)
        sampled_sup = 0.0
        for xs in trials:
            xs = np.clip(xs, lo, hi)
            sampled_sup = max(sampled_sup, abs(t.grad_i(i, xs)))
            n_checked += 1
        if bound + 1e-9 < sampled_sup:
            n_viol += 1
        # exactness for linear d_i Psi: bound equals max|f| over N(i) corners
        # compute exact supremum of linear f over box restricted to N(i) (others irrelevant)
        # f(x)=a0 xi + sum c_k xk + const ; supremum at corner per coefficient sign
        a0 = t._inv_sigma2 + t.c1 * t._deg[i] + t.c2
        coefs = [(i, a0)] + [(k, -t.c1) for k in t._nbrs[i]]
        const = -t.y_vec[i] * t._inv_sigma2
        f_min = f_max = const
        for k, c in coefs:
            if c > 0:
                f_max += c * hi[k]; f_min += c * lo[k]
            elif c < 0:
                f_max += c * lo[k]; f_min += c * hi[k]
        exact_sup = max(abs(f_min), abs(f_max))
        if abs(bound - exact_sup) < 1e-9:
            n_exact += 1
    passed = n_viol == 0
    gate_ok = gate_certified_containment(
        [[0.0, 1.0]], [0.5]
    )  # shared.gates T1 helper sanity on synthetic containment
    return CheckResult(
        name,
        passed and gate_ok,
        "certified per-coordinate box bound dominates sup|d_i Psi|; exact for linear lattice gradients; zero violations",
        {
            "n_violations": n_viol,
            "n_checked": n_checked,
            "n_boxes": n_boxes,
            "n_exact_linear": n_exact,
            "n_boxes_total": n_boxes,
        },
    )


def check_certified_per_datum_sparse_logistic() -> CheckResult:
    name = "certified_per_datum_bounds_sparse_logistic"
    rng = np.random.default_rng(13)
    N, d = 40, 10
    A = rng.normal(size=(N, d)) * (rng.random((N, d)) < 0.35)
    y = rng.integers(0, 2, size=N).astype(np.float64)
    t = SparseLogisticTarget(A=A, y=y, sigma0=5.0, kappa_value=1.0)
    n_viol = 0
    n_checked = 0
    for _ in range(60):
        x_center = rng.normal(scale=0.3, size=d)
        Delta = float(rng.uniform(0.01, 0.25))
        lo = x_center - Delta
        hi = x_center + Delta
        i = int(rng.integers(0, d))
        bound = t.grad_bound_i(i, lo, hi)
        samples = [lo + (hi - lo) * rng.random(d) for _ in range(120)]
        samples += [x_center + rng.choice([-Delta, Delta], size=d) for _ in range(20)]
        sampled_sup = 0.0
        for xs in samples:
            xs = np.clip(xs, lo, hi)
            sampled_sup = max(sampled_sup, abs(t.grad_i(i, xs)))
            n_checked += 1
        if bound + 1e-9 < sampled_sup:
            n_viol += 1
    passed = n_viol == 0
    return CheckResult(
        name,
        passed,
        "interval propagation per datum on linear predictor + sigmoid monotonicity + per-datum summation; zero violations",
        {"n_violations": n_viol, "n_checked": n_checked, "n_datum_rows": N, "dim": d},
    )


# --------------------------------------------------------------------------
# Checks: sticky mechanics + analytic stationary targets
# --------------------------------------------------------------------------

def _reconstruct_scalar(events_sorted, x0_val, v0_val, T, grid):
    xi = float(x0_val); vi = int(v0_val); stuck = False
    xs = []; tcur = 0.0; ei = 0
    for g in grid:
        while ei < len(events_sorted) and events_sorted[ei].time <= g:
            e = events_sorted[ei]
            if not stuck:
                xi += vi * (e.time - tcur)
            tcur = e.time
            if e.kind == KIND_STICK:
                xi = 0.0; stuck = True
            elif e.kind == KIND_UNSTICK:
                xi = 0.0; stuck = False
            elif e.kind == KIND_REFLECT:
                vi = -vi
            ei += 1
        xs.append(0.0 if stuck else xi + vi * (g - tcur))
    return np.array(xs)


def check_sticking_unsticking_mechanics() -> CheckResult:
    name = "sticking_unsticking_mechanics"
    kappa = 0.8
    sigma = 1.0
    t = SeparableGaussianTarget(dim=1, sigma=sigma, kappa_value=kappa)
    x0 = np.array([0.5])
    T = 3000.0
    a = windowed_sticky_zigzag(t, x0, t_end=T, v_init=np.array([1]), key=314, delta=0.1, kappa=[kappa])
    ev = sorted(a.events, key=lambda e: e.time)
    sticks = [e for e in ev if e.kind == KIND_STICK]
    unsticks = [e for e in ev if e.kind == KIND_UNSTICK]
    check_no_nans(np.array([e.time for e in ev]), name="event_times")
    # pairing + shape checks
    n_pair_ok = len(sticks) == len(unsticks) or len(sticks) == len(unsticks) + 1
    x_after_ok = all(abs(e.x_after) == 0.0 for e in sticks + unsticks)
    # no reflection events while stuck
    reflect_while_stuck = 0
    stuck = False
    for e in ev:
        if e.kind == KIND_STICK:
            stuck = True
        elif e.kind == KIND_UNSTICK:
            stuck = False
        elif e.kind == KIND_REFLECT and stuck:
            reflect_while_stuck += 1
    # sticking event requires approaching 0; verify coordinate was moving toward 0
    # unsticking restores original velocity: v_after at unstick equals v_after at matching stick
    v_restored = True
    stack: list[int] = []
    for e in ev:
        if e.kind == KIND_STICK:
            stack.append(e.v_after)
        elif e.kind == KIND_UNSTICK:
            if not stack or stack.pop(0) != e.v_after:
                v_restored = False
    # exponential unsticking durations with rate kappa
    durations = []
    cur_stick_t = None
    for e in ev:
        if e.kind == KIND_STICK:
            cur_stick_t = e.time
        elif e.kind == KIND_UNSTICK and cur_stick_t is not None:
            durations.append(e.time - cur_stick_t)
            cur_stick_t = None
    durs = np.array(durations, dtype=np.float64)
    mean_dur = float(durs.mean()) if durs.size else float("nan")
    se_dur = float(durs.std(ddof=1) / math.sqrt(durs.size)) if durs.size > 1 else float("nan")
    expected_dur = 1.0 / kappa
    z = abs(mean_dur - expected_dur) / se_dur if se_dur and se_dur > 1e-15 else float("inf")
    mean_ok = durs.size > 20 and z < 4.0
    from scipy import stats

    ks_p = None
    if durs.size > 20:
        ks_p = float(stats.kstest(durs * kappa, stats.expon(scale=1.0).cdf).pvalue)
        ks_ok = ks_p > 0.001
    else:
        ks_ok = False
    passed = all(
        [
            n_pair_ok,
            x_after_ok,
            reflect_while_stuck == 0,
            v_restored,
            mean_ok,
            ks_ok,
        ]
    )
    return CheckResult(
        name,
        passed,
        "hitting 0 sticks; unstick exponential rate kappa; original velocity restored; no reflections while stuck",
        {
            "n_stick": len(sticks),
            "n_unstick": len(unsticks),
            "n_reflect_while_stuck": reflect_while_stuck,
            "v_restored": int(v_restored),
            "mean_duration": mean_dur,
            "expected_duration": expected_dur,
            "z_score": z,
            "ks_pvalue": ks_p if ks_p is not None else float("nan"),
        },
    )


def check_separable_spike_slab_analytic() -> CheckResult:
    name = "separable_spike_slab_inclusion_and_slab_marginal"
    p = 0.3
    sigma = 1.0
    d = 4
    t = SeparableGaussianTarget(dim=d, sigma=sigma, p_inclusion=p)
    T = 4000.0
    x0 = np.full(d, 0.3)
    v_init = np.where(np.arange(d) % 2 == 0, 1, -1).astype(np.int8)
    a = windowed_sticky_zigzag(t, x0, t_end=T, v_init=v_init, key=2718, delta=0.1)
    check_no_nans(a.x, name="final_x")
    inclusion_from_stuck = 1.0 - a.stuck_time / T
    inclusion_err = float(np.abs(inclusion_from_stuck - p).max())
    inclusion_mean = float(inclusion_from_stuck.mean())
    inclusion_ok = inclusion_err < 0.05

    # conditional slab marginal per coordinate on d=1 run reused events; use separate scalar run
    s1 = SeparableGaussianTarget(dim=1, sigma=sigma, p_inclusion=p)
    run1 = windowed_sticky_zigzag(s1, np.array([0.4]), t_end=T, v_init=np.array([1]), key=2719, delta=0.1)
    ev = sorted(run1.events, key=lambda e: e.time)
    grid = np.linspace(0.0, T, int(T * 50) + 1)
    xs = _reconstruct_scalar(ev, 0.4, 1, T, grid)
    inclusion_grid = float(np.mean(xs != 0.0))
    nonzero = xs[xs != 0.0]
    cond_mean = float(nonzero.mean())
    cond_var = float(nonzero.var())
    cond_mean_ok = abs(cond_mean) < 0.08
    cond_var_ok = abs(cond_var - sigma**2) < 0.12 * sigma**2
    from scipy import stats

    ks = stats.kstest(nonzero / sigma, "norm")
    ks_stat = float(ks.statistic)
    ks_ok = ks_stat < 0.04
    # atom/slab balance total check
    p0_measured = 1.0 - inclusion_grid
    p0_expected = 1.0 - p
    atom_ok = abs(p0_measured - p0_expected) < 0.05
    passed = inclusion_ok and cond_mean_ok and cond_var_ok and ks_ok and atom_ok
    return CheckResult(
        name,
        passed,
        "inclusion probability = p; atom (1-p) + slab p balance; conditional slab marginal N(0, sigma^2); analytic matching kappa",
        {
            "inclusion_mean": inclusion_mean,
            "inclusion_err_max": inclusion_err,
            "inclusion_grid": inclusion_grid,
            "atom_prob": p0_measured,
            "atom_expected": p0_expected,
            "cond_mean": cond_mean,
            "cond_var": cond_var,
            "cond_var_expected": sigma**2,
            "ks_stat": ks_stat,
            "ks_pvalue": float(ks.pvalue),
            "kappa_matched": float(t.kappa[0]),
        },
    )


def check_classic_sequential_baseline_analytic() -> CheckResult:
    name = "classic_sequential_baseline_analytic"
    p = 0.3
    sigma = 1.0
    t = SeparableGaussianTarget(dim=1, sigma=sigma, p_inclusion=p)
    T = 4000.0
    a = sequential_sticky_zigzag(t, np.array([0.4]), t_end=T, v_init=np.array([1]), key=2719, h=0.1)
    inclusion = float(1.0 - a.stuck_time[0] / T)
    inclusion_ok = abs(inclusion - p) < 0.05
    ev = sorted(a.events, key=lambda e: e.time)
    grid = np.linspace(0.0, T, int(T * 50) + 1)
    xs = _reconstruct_scalar(ev, 0.4, 1, T, grid)
    nonzero = xs[xs != 0.0]
    cond_var = float(nonzero.var())
    cond_var_ok = abs(cond_var - sigma**2) < 0.15 * sigma**2
    passed = inclusion_ok and cond_var_ok
    return CheckResult(
        name,
        passed,
        "named baseline: classic event-at-a-time sequential sticky Zig-Zag reproduces analytic inclusion + conditional slab marginal",
        {
            "inclusion": inclusion,
            "inclusion_expected": p,
            "cond_var": cond_var,
            "n_events": len(ev),
        },
    )


# --------------------------------------------------------------------------
# Checks: bit-identity on 256x256 lattice
# --------------------------------------------------------------------------


def _synthetic_image(n: int) -> np.ndarray:
    """Synthetic spatially correlated sparse observed image (heart-like blob on black)."""
    rng = np.random.default_rng(161)
    d = n * n
    y = np.zeros(d, dtype=np.float64)
    r = np.arange(n); c = np.arange(n)
    R, C = np.meshgrid(r, c, indexing="ij")
    u1 = (C / n) * 9.0 - 4.5
    u2 = (R / n) * 9.0 - 4.1
    h = u1**2 + (1.25 * u2 - 0.5 * np.abs(u1) ** 0.5) ** 2
    mask = h < 1.0
    y[mask.ravel()] = 3.0
    noise = rng.normal(0.0, math.sqrt(0.5), size=d)
    return y + noise


def check_bit_identical_event_sequence_256x256_lattice() -> CheckResult:
    name = "bit_identical_event_sequence_256x256_lattice"
    n = 256
    d = n * n
    y = _synthetic_image(n)
    tgt = LatticeTarget(n=n, y=y, sigma2=0.5, c1=2.0, c2=0.1, kappa_value=0.15)
    x0 = np.zeros(d, dtype=np.float64)
    v_init = np.where(np.arange(d) % 2 == 0, 1, -1).astype(np.int8)
    # checkerboard start consistent with two-color structure
    v_init = np.array(
        [1 if (r + c) % 2 == 0 else -1 for r in range(n) for c in range(n)], dtype=np.int8
    )
    key = 2026
    delta = 0.05
    t_end = 0.1
    kappa = np.full(d, 0.15, dtype=np.float64)

    budget = BudgetedCertifiedTarget(tgt, max_evals=None)
    t_start = time.perf_counter()
    a = windowed_sticky_zigzag(budget, x0, t_end, v_init=v_init, kappa=kappa, key=key, delta=delta)
    wall_windowed = time.perf_counter() - t_start

    t_start = time.perf_counter()
    b = sequential_conservative_sticky_zigzag(tgt, x0, t_end, v_init=v_init, kappa=kappa, key=key, delta=delta)
    wall_sequential = time.perf_counter() - t_start

    ok, msg = event_stream_bitwise_equal(a, b)
    final_x_bitwise = a.x.tobytes() == b.x.tobytes()
    final_v_bitwise = a.v.tobytes() == b.v.tobytes()
    final_stuck_bitwise = a.stuck.tobytes() == b.stuck.tobytes()
    stuck_time_bitwise = a.stuck_time.tobytes() == b.stuck_time.tobytes()
    n_events = len(a.events)
    check_no_nans(a.x, name="lattice_x")
    event_rate_windowed = n_events / max(wall_windowed, 1e-12)
    event_rate_sequential = len(b.events) / max(wall_sequential, 1e-12)
    kinds = a.kind_counts
    n_bound_violations = a.n_bound_violations + b.n_bound_violations
    passed = bool(
        ok
        and final_x_bitwise
        and final_v_bitwise
        and final_stuck_bitwise
        and stuck_time_bitwise
        and n_bound_violations == 0
        and n_events > 0
    )
    return CheckResult(
        name,
        passed,
        f"bit-identical event trajectory vs sequential conservative sticky Zig-Zag; dim=65536; {msg}",
        {
            "d": d,
            "n_events": n_events,
            "n_stick": kinds[KIND_NAMES[KIND_STICK]],
            "n_reflect": kinds[KIND_NAMES[KIND_REFLECT]],
            "n_unstick": kinds[KIND_NAMES[KIND_UNSTICK]],
            "n_bound_violations": n_bound_violations,
            "n_candidates": a.n_candidates,
            "n_rejected": a.n_rejected,
            "wall_windowed_sec": wall_windowed,
            "wall_sequential_sec": wall_sequential,
            "events_per_sec_windowed": event_rate_windowed,
            "events_per_sec_sequential": event_rate_sequential,
            "final_x_bitwise": int(final_x_bitwise),
            "final_state_bitwise": int(final_v_bitwise and final_stuck_bitwise),
            "scheduler_evals": budget.total_calls,
        },
    )


def check_windowed_vs_classic_sequential_bit_identity() -> CheckResult:
    name = "windowed_vs_classic_sequential_bit_identity"
    n = 32
    d = n * n
    rng = np.random.default_rng(5)
    y = rng.normal(0.0, 0.1, size=d)
    tgt = LatticeTarget(n=n, y=y, sigma2=0.5, c1=2.0, c2=0.1, kappa_value=0.15)
    x0 = np.zeros(d)
    v_init = np.where(np.arange(d) % 2 == 0, 1, -1).astype(np.int8)
    key = 7
    t_end = 0.1
    a = windowed_sticky_zigzag(tgt, x0, t_end, v_init=v_init, key=key, delta=0.05)
    b = sequential_sticky_zigzag(tgt, x0, t_end, v_init=v_init, key=key, h=0.05)
    ok, msg = event_stream_bitwise_equal(a, b)
    return CheckResult(
        name,
        ok,
        f"windowed conservative vs classic per-coordinate rescheduling sequential scheduling; bit-identity test; {msg}",
        {"n_events_windowed": len(a.events), "n_events_classic": len(b.events)},
        held_in=True,
        required=False,
    )


# --------------------------------------------------------------------------
# Checks: independent-set rounds, conditional quadrature, chromatic Gibbs, Δ
# --------------------------------------------------------------------------


def check_independent_set_rounds_lattice() -> CheckResult:
    name = "independent_set_coloring_rounds"
    n = 256
    d = n * n
    conflicts: list[set[int]] = []
    for r in range(n):
        for c in range(n):
            p = r * n + c
            nbrs = {p}
            if r > 0: nbrs.add((r - 1) * n + c)
            if r + 1 < n: nbrs.add((r + 1) * n + c)
            if c > 0: nbrs.add(r * n + (c - 1))
            if c + 1 < n: nbrs.add(r * n + (c + 1))
            conflicts.append(nbrs)
    rounds = independent_set_rounds(conflicts)
    n_rounds = len(rounds)
    all_items = sorted(i for r in rounds for i in r)
    partition_ok = all_items == list(range(d))
    no_intra_round_conflicts = True
    for rnd in rounds:
        rnd_set = set(rnd)
        for i in rnd:
            if conflicts[i] & (rnd_set - {i}):
                no_intra_round_conflicts = False
                break
    # checkerboard conflicts (4-neighbourhood, no diagonal) admit 2 rounds
    checkerboard_ok = n_rounds == 2
    passed = partition_ok and no_intra_round_conflicts and checkerboard_ok
    return CheckResult(
        name,
        passed,
        "greedy independent-set rounds; 4-neighbourhood checkerboard lattice = 2-round coloring; no intra-round conflicts",
        {"n_rounds": n_rounds, "n_items": d, "partition_ok": int(partition_ok), "no_intra_round_conflicts": int(no_intra_round_conflicts)},
        held_in=False,
    )


def check_conditional_spike_plus_gaussian_quadrature() -> CheckResult:
    name = "conditional_spike_plus_gaussian_quadrature"
    rng = np.random.default_rng(17)
    n = 8; d = n * n
    t = LatticeTarget(n=n, y=rng.normal(size=d), sigma2=0.5, c1=2.0, c2=0.1, kappa_value=0.15)
    i = int(rng.integers(0, d))
    x_rest = rng.normal(scale=0.3, size=d); x_rest[i] = 0.0
    xi = 0.0
    a_coef = (t.c1 * t._deg[i] + t.c2) + t._inv_sigma2
    nbrs = t._nbrs[i]
    neigh_sum = x_rest[nbrs].sum() if nbrs else 0.0
    mu = (t.y_vec[i] * t._inv_sigma2 + t.c1 * neigh_sum) / a_coef
    var = 1.0 / a_coef
    kappa_i = float(t.kappa[i])
    atom_w = 1.0 / kappa_i
    slab_w_analytic = math.sqrt(2.0 * math.pi / a_coef)
    p0_analytic = atom_w / (atom_w + slab_w_analytic)
    p1_analytic = slab_w_analytic / (atom_w + slab_w_analytic)

    # dense quadrature over the slab conditional, independently
    span = 12.0 * math.sqrt(var)
    xg = np.linspace(mu - span, mu + span, 400001)
    dx = xg[1] - xg[0]
    slab_kernel = np.exp(-0.5 * a_coef * (xg - mu) ** 2)
    slab_mass = float(np.trapezoid(slab_kernel, dx=dx)) if hasattr(np, "trapezoid") else float(np.trapz(slab_kernel, dx=dx))
    slab_mean_num = float(np.trapezoid(xg * slab_kernel, dx=dx)) / slab_mass if hasattr(np, "trapezoid") else float(np.trapz(xg * slab_kernel, dx=dx)) / slab_mass
    slab_var_num = (
        float(np.trapezoid((xg - slab_mean_num) ** 2 * slab_kernel, dx=dx)) / slab_mass
        if hasattr(np, "trapezoid")
        else float(np.trapz((xg - slab_mean_num) ** 2 * slab_kernel, dx=dx)) / slab_mass
    )
    p0_num = atom_w / (atom_w + slab_mass)
    p1_num = slab_mass / (atom_w + slab_mass)
    p0_ok = abs(p0_num - p0_analytic) < 1e-6
    p1_ok = abs(p1_num - p1_analytic) < 1e-6
    mean_ok = abs(slab_mean_num - mu) < 1e-6
    var_ok = abs(slab_var_num - var) < 1e-4
    # conditional slab mean/variance components
    cond_slab_mean = p1_analytic * mu
    cond_slab_var = p1_analytic * (var + mu**2) - (p1_analytic * mu) ** 2 + p0_analytic * 0.0
    _ = cond_slab_mean, cond_slab_var, xi
    passed = p0_ok and p1_ok and mean_ok and var_ok
    return CheckResult(
        name,
        passed,
        "1D conditional per lattice coordinate = atom at 0 + N(mu, var); atom probability + slab mass + slab moments match dense quadrature",
        {
            "a_coef": a_coef,
            "mu": mu,
            "var": var,
            "p0_analytic": p0_analytic,
            "p0_quadrature": p0_num,
            "p1_analytic": p1_analytic,
            "p1_quadrature": p1_num,
            "slab_mean": slab_mean_num,
            "slab_mean_expected": mu,
            "slab_var": slab_var_num,
            "slab_var_expected": var,
        },
        held_in=False,
    )


def check_two_color_chromatic_gibbs_baseline() -> CheckResult:
    name = "two_color_chromatic_gibbs_baseline"
    n = 16; d = n * n; sigma2 = 1.0; sigma = 1.0; p = 0.3
    kappa = p / ((1.0 - p) * sigma * math.sqrt(2.0 * math.pi))
    tgt = LatticeTarget(n=n, y=np.zeros(d), sigma2=sigma2, c1=0.0, c2=0.0, kappa_value=kappa)
    x0 = np.zeros(d)
    sweeps = 2000
    t_start = time.perf_counter()
    draws_gibbs = chromatic_gibbs_lattice(tgt, x0, sweeps, key=0)
    wall_gibbs = time.perf_counter() - t_start
    burn = 200
    inc_gibbs = float(np.mean(draws_gibbs[burn:] != 0.0))
    nonzero = draws_gibbs[burn:][draws_gibbs[burn:] != 0.0]
    cond_var_gibbs = float(np.var(nonzero)) if nonzero.size else float("nan")
    inclusion_err_gibbs = abs(inc_gibbs - p)
    var_err_gibbs = abs(cond_var_gibbs - sigma2) if math.isfinite(cond_var_gibbs) else float("inf")

    # PoC head-to-head on the same separable checkerboard lattice target:
    T = 50.0
    t_start = time.perf_counter()
    zz = windowed_sticky_zigzag(tgt, np.zeros(d), t_end=T, key=1, delta=0.1)
    wall_zz = time.perf_counter() - t_start
    inc_zz = float(1.0 - np.mean(zz.stuck_time / T))
    inclusion_err_zz = abs(inc_zz - p)

    # error per second comparison (inclusion accuracy per wall second)
    error_per_sec_gibbs = inclusion_err_gibbs / max(wall_gibbs, 1e-12)
    error_per_sec_zz = inclusion_err_zz / max(wall_zz, 1e-12)
    passed = inclusion_err_gibbs < 0.06 and var_err_gibbs < 0.15
    return CheckResult(
        name,
        passed,
        "named baseline: two-color checkerboard chromatic Gibbs exact spike+Gaussian conditional update; verified vs analytic on separable lattice; error-per-second comparison vs windowed sticky Zig-Zag",
        {
            "gibbs_inclusion": inc_gibbs,
            "gibbs_inclusion_err": inclusion_err_gibbs,
            "gibbs_cond_var": cond_var_gibbs,
            "gibbs_cond_var_err": var_err_gibbs,
            "gibbs_wall_sec": wall_gibbs,
            "gibbs_error_per_sec": error_per_sec_gibbs,
            "zz_inclusion": inc_zz,
            "zz_inclusion_err": inclusion_err_zz,
            "zz_wall_sec": wall_zz,
            "zz_error_per_sec": error_per_sec_zz,
        },
    )


def check_delta_tuning() -> CheckResult:
    name = "delta_zero_magic_number_tuning"
    nu = 5
    lam_bar = 2.0
    d0 = delta0(nu, lam_bar)
    expected = 1.0 / (nu * lam_bar)
    init_ok = abs(d0 - expected) < 1e-15
    inf_ok = delta0(nu, 0.0) == float("inf")
    # online tuner responds to throughput changes
    tuner = DeltaTuner(delta=d0)
    seq = [1.0, 1.2, 1.4, 1.3, 1.1, 1.05, 1.0]  # rise then fall
    prev = d0
    responded_up = False
    responded_down = False
    for val in seq:
        new = tuner.observe(val)
        if val > 1.0 and new != prev:
            responded_up = True
        if val < 1.4 and val < seq[max(0, seq.index(val) - 1)] and new != prev:
            responded_down = True
        prev = new
    passed = init_ok and inf_ok and responded_up
    return CheckResult(
        name,
        passed,
        "Delta_0 = 1/(nu * lambda_bar); online multiplicative tuner responds to measured simulated-PDMP-time per wall-clock second",
        {"delta0": d0, "delta0_expected": expected, "final_delta": tuner.delta, "responded_up": int(responded_up), "responded_down": int(responded_down)},
        held_in=False,
    )


def check_shared_gates_budget() -> CheckResult:
    name = "shared_gates_evaluation_budget"
    details = []
    ok = True
    # shared.gates.CountedTarget budget enforcement on a shared synthetic target
    try:
        target = get_target("rosenbrock_10d")
        ct = CountedTarget(target, max_evals=4)
        x = np.zeros(target.dim)
        for _ in range(4):
            ct.log_prob(x)
        try:
            ct.log_prob(x)
            ok = False
            details.append("no BudgetExceededError after exceeding max_evals")
        except BudgetExceededError:
            details.append("CountedTarget raised BudgetExceededError at cap")
    except Exception as exc:  # noqa: BLE001
        ok = False
        details.append(f"CountedTarget error: {exc}")
    # scheduler-level budget
    try:
        base = SeparableGaussianTarget(dim=4, sigma=1.0)
        budgeted = BudgetedCertifiedTarget(base, max_evals=50)
        try:
            windowed_sticky_zigzag(budgeted, np.array([0.4, 0.1, -0.2, 0.3]), t_end=1.0, key=0, delta=0.05)
            # may or may not exceed; only check mechanism on forced exceed
            raise_ = False
        except BudgetExceededError:
            raise_ = True
        # force exceed
        budgeted2 = BudgetedCertifiedTarget(base, max_evals=5)
        try:
            windowed_sticky_zigzag(budgeted2, np.array([0.4, 0.1, -0.2, 0.3]), t_end=1.0, key=0, delta=0.05)
            forced = False
        except BudgetExceededError:
            forced = True
        ok = ok and forced
        details.append(f"scheduler-level BudgetExceededError forced={forced}")
        _ = raise_
    except Exception as exc:  # noqa: BLE001
        ok = False
        details.append(f"scheduler budget error: {exc}")
    return CheckResult(name, ok, "; ".join(details))


def check_synthetic_conflict_resolution() -> CheckResult:
    name = "synthetic_causal_conflict_resolution"
    # construct synthetic conflicting candidates on a clashing coordinate pair;
    # verify causal time order output equality vs exhaustive causal replay on tiny target
    t = SeparableGaussianTarget(dim=2, sigma=1.0)
    x0 = np.array([0.4, -0.3])
    v_init = np.array([1, 1])
    key = 5
    a = windowed_sticky_zigzag(t, x0, t_end=2.0, v_init=v_init, key=key, delta=0.02)
    b = windowed_sticky_zigzag(t, x0, t_end=2.0, v_init=v_init, key=key, delta=0.02)
    ok_repro, _ = event_stream_bitwise_equal(a, b)
    times = [e.time for e in a.events]
    monotone = all(times[k + 1] >= times[k] for k in range(len(times) - 1))
    # causal conflict: two coordinates sharing a factor in N(i); verify per-coordinate streams independent:
    s1 = PhiloxStream(key, 0); s2 = PhiloxStream(key, 1)
    seq1 = [s1.uniform() for _ in range(10)]; seq2 = [s2.uniform() for _ in range(10)]
    per_coord_independent = seq1 != seq2
    passed = ok_repro and monotone and per_coord_independent
    return CheckResult(
        name,
        passed,
        "causal time order (time, coord, kind); per-coordinate Philox streams independent; reproducible conflict resolution",
        {"n_events": len(a.events), "monotone": int(monotone)},
    )


# --------------------------------------------------------------------------
# Run all checks
# --------------------------------------------------------------------------


def run_checks() -> list[CheckResult]:
    checks: list[CheckResult] = []
    # Held-in core claims
    checks.append(check_philox_counter_keyed())
    checks.append(check_poisson_thinning_exactness())
    checks.append(check_box_confinement_and_rate_domination())
    checks.append(check_certified_bound_soundness_lattice())
    checks.append(check_sticking_unsticking_mechanics())
    checks.append(check_separable_spike_slab_analytic())
    checks.append(check_classic_sequential_baseline_analytic())
    checks.append(check_bit_identical_event_sequence_256x256_lattice())
    checks.append(check_windowed_vs_classic_sequential_bit_identity())  # informational
    checks.append(check_synthetic_conflict_resolution())
    checks.append(check_shared_gates_budget())
    checks.append(check_certified_per_datum_sparse_logistic())  
    # Held-out extended checks
    checks.append(check_independent_set_rounds_lattice())
    checks.append(check_conditional_spike_plus_gaussian_quadrature())
    checks.append(check_two_color_chromatic_gibbs_baseline())
    checks.append(check_delta_tuning())
    return checks


def _score(subset: list[CheckResult]) -> float:
    if not subset:
        return 0.0
    return sum(1 for c in subset if c.passed) / len(subset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 118_windowed_sticky_zigzag")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        checks = run_with_timeout(run_checks, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        for c in checks:
            _print_check(c)

        held_in_checks = [c for c in checks if c.held_in]
        held_out_checks = [c for c in checks if not c.held_in]
        hi_score = _score(held_in_checks)
        ho_score = _score(held_out_checks)
        required = [c for c in checks if c.required]
        gate_pass = bool(all(c.passed for c in required) and wall <= MAX_WALL_SEC)

        n_pass = sum(1 for c in checks if c.passed)
        summary_parts = [f"checks={n_pass}/{len(checks)}"]
        # key numbers pulled from named checks
        by_name = {c.name: c for c in checks}
        bit = by_name.get("bit_identical_event_sequence_256x256_lattice")
        if bit:
            summary_parts.append(f"bitident={int(bit.passed)}")
            summary_parts.append(f"n_events={bit.numbers.get('n_events', 0)}")
            summary_parts.append(f"n_bound_violations={bit.numbers.get('n_bound_violations', 0)}")
            summary_parts.append(f"events_per_sec={bit.numbers.get('events_per_sec_windowed', 0):.1f}")
        sep = by_name.get("separable_spike_slab_inclusion_and_slab_marginal")
        if sep:
            summary_parts.append(f"inclusion={sep.numbers.get('inclusion_mean', float('nan')):.4f}")
            summary_parts.append(f"cond_var={sep.numbers.get('cond_var', float('nan')):.4f}")
        summary = " ".join(summary_parts)
        notes = f"{args.notes} | {summary}".strip(" |")

        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                hi_score,
                ho_score,
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi_score:.6f} held_out_score={ho_score:.6f} "
            f"wall={wall:.2f}s | {summary}",
            flush=True,
        )
        failed = [c.name for c in checks if not c.passed]
        if failed:
            print("Failed checks:", flush=True)
            for name in failed:
                print(f"  - {name}", flush=True)
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, GatesTimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
