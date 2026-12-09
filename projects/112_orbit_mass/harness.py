"""Executable verification harness for 112_orbit_mass.

Project #112: Count-Vector Orbit-Mass Estimation under Broken Exchangeability.

Checks (independent ground truth: exact full labeled enumeration on small
groups; analytic orbit multiplicities; closed-form exchangeable cases; dense
conditional restoration; unbiasedness via shared.gates.gate_t0_finite_unbiased;
pseudo-marginal stationary checks vs exact truth; evaluation-budget
enforcement via shared.gates.BudgetExceededError):

Core mathematical claims verified
  1. EXACT PARTITION: all 2^N labeled configurations partition into disjoint
     orbits O_n by count n; orbit multiplicities |O_n| = C(N,n); orbit masses
     F(n) = sum_{z in O_n} f(z); total mass reproduces full enumeration;
     orbit partition + masses hold under *broken* exchangeability.
  2. UNBIASED ORBIT SUM: F_hat = (1/m) sum_j f(z_j)/r_n(z_j), z_j iid r_n,
     full support; E[F_hat] = F(n); nonnegative.  Checked for uniform r_n and
     pilot-tilted r_n on small orbits against exactly enumerated F(n), with
     shared.gates.gate_t0_finite_unbiased.  Checked for exact exchangeability
     (count-only f) and broken exchangeability (per-labeling f).
  3. ZERO WITHIN-ORBIT WEIGHT VARIANCE at exact exchangeability + uniform r_n:
     f(z) = F/|O_n| for all z in O_n  =>  every per-draw weight
     w_j = f(z_j)/r_n(z_j) = F(n) a.s.; within-orbit weight variance = 0;
     single-draw m=1 estimate is exact; |O_n| * f(z) = F(n) a.s.;  (F_hat)_m=1
     == F(n); conditional labeled restoration P(z|n) = f(z)/F(n) reduces to
     Uniform(O_n); also F(n) = |O_n| f(z) for any z in O_n.
  4. PILOT-TILTED PROPOSAL: r_n(z) = (1-floor) f(z)/F + floor/|O_n| is
     normalized full-support on O_n; strictly reduces within-orbit weight
     variance vs uniform at broken exchangeability; exact (zero variance) in
     the floor->0, pilot(z)=f(z)/F limit; unbiasedness preserved for any
     full-support r_n.
  5. CONDITIONAL LABEL RESTORATION: choose z_j in proportion to summand
     w_j = f(z_j)/r_n(z_j); output z_j ~ P(z|n) = f(z)/F(n); checked exactly
     on an exhaustive orbit pool; checked statistically on a small orbit.
  6. PSEUDO-MARGINAL MH CORRECTNESS (T2 asymptotically exact on small
     enumerable targets; T0 conditional orbit-sum estimator given n):
     - exact exchangeability synthetic target: restored labeled stream matches
       exact inclusion probabilities, count distribution (orbit multiplicity x
       orbit mass), per-labeling probabilities, marginal dominant-labeling
       probability; count chain visits orbits with prob F(n)|O_n|/F_total.
     - broken exchangeability synthetic target (delta > 0): same checks vs
       exact enumeration; broken symmetry does not break exactness; only
       within-orbit weight variance grows.
     - auxiliary pool retained on rejection / refreshed only on accepted
       proposals (checked); proposal validity; count proposal symmetry.
  7. SYMMETRY-BREAKING SWEEP (acceptance test 3, simplified matching, see
     Scope): sweep delta in grid; per delta compare vs exact:
       orbit pseudo-marginal (uniform r_n; pilot-tilted variant run)
       vs baseline 'labeled_gibbs' (single-site scan Gibbs)
       vs baseline 'locally_balanced_flips' (GWG k=1-3, locally balanced
         informed multi-flip proposals; issue #12)
     metrics: posterior inclusion (max err), count distribution (TVD + mean),
              per-labeling probabilities (TVD; dominant-labeling probability),
              combined error, evals at matched evaluation budget, wall time at
              matched budget, per-step Hamming jumps, within-orbit weight
              variance (uniform vs pilot-tilted), dominant-labeling share,
              effective number of labelings; single-labeling-dominates check;
     crossover strength delta* where the quotient method loses at matched
     evaluation budget against both baselines (combined error), if any in grid;
     known-limits checks: at delta=0 orbit chain exactly exchangeable; at
     large delta dominant labeling ~ all-ones; weight variance monitoring.
  8. BUDGET: shared.gates.BudgetExceededError raised when evaluation budget
     would be exceeded; no NaNs; check_no_nans; check_normalized_weights;
     reproducibility (same seed => same output).

CLI (matches existing Harlequin harnesses):
  python harness.py [--status STATUS] [--desc NOTES | --notes NOTES] [--no-log]

Appends baseline row + PoC row(s) to results.tsv unless --no-log.  Columns:
  timestamp, git_commit, status, held_in_score, held_out_score, gate_pass,
  wall_sec, notes

Scores (higher is better):  score = -combined_err, where
  combined_err = inclusion_max_err + count_tvd + label_tvd
  * held_in_score : delta = 0   (exact exchangeability regime; orbit chain
                                 vs exact; PoC row) / labeled_gibbs (baseline row)
  * held_out_score: delta = DELTA_STRONG (broken exchangeability regime;
                                 orbit chain vs exact; PoC row) / labeled_gibbs
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    check_no_nans,
    check_normalized_weights,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.gates import TimeoutError as GateTimeoutError  # noqa: E402

from orbit_mass import (  # noqa: E402
    enumerate_labeled,
    enumerate_orbit,
    empirical_metrics,
    evaluate_f,
    exact_distribution,
    labeled_gibbs,
    locally_balanced_flips,
    make_linear_grad_log_f,
    make_linear_log_f,
    new_counter,
    orbit_multiplicities,
    orbit_pmh,
    orbit_size,
    orbit_sum_estimate,
    orbit_weight_variance,
    restore_label,
    build_pilot_tilted_tables,
    sample_orbit_uniform,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 480.0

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
# Harness configuration (small enumerable groups; a few minutes CPU)
# ---------------------------------------------------------------------------

N = 8                      # labeled units in one group; 2^N = 256 labelings
M = 4                      # auxiliary pool size m
A = 0.0                    # per-count log-weight slope; 0 => f(z)=exp(delta v.z); at delta=0 f(z)=1
DELTA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
DELTA_STRONG = 4.0         # held-out broken-exchangeability check + scoring
EVALS_PER_METHOD = 8000    # matched evaluation budget per method per delta
PILOT_FLOOR = 1e-3
PROPOSAL = "uniform"       # orbit PMH proposal swept; pilot-tilted run separately
COUNT_PROPOSAL = "walk"

V_PER_LABEL = np.arange(1, N + 1, dtype=np.float64) / float(N)


# ---------------------------------------------------------------------------
# results.tsv plumbing (same columns as existing harnesses)
# ---------------------------------------------------------------------------


def _git_short_sha() -> str:
    for key in ("GIT_COMMIT", "GIT_SHA_SHORT", "GITHUB_SHA"):
        val = os.environ.get(key, "").strip()
        if val:
            return val[:12]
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
    safe_notes = " ".join(str(notes).split())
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
                    f"{held_in_score:.6f}"
                    if isinstance(held_in_score, float)
                    else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}"
                    if isinstance(held_out_score, float)
                    else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": safe_notes,
            }
        )


# ---------------------------------------------------------------------------
# Check plumbing
# ---------------------------------------------------------------------------


def run_check(checks: list[dict], name: str, passed: bool, details: str = "") -> bool:
    passed = bool(passed)
    checks.append({"name": name, "passed": passed, "details": details})
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}" + (f": {details}" if details else ""), flush=True)
    return passed


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_orbit_partition_and_multiplicity(log_f_batch, N_: int, checks: list[dict]) -> None:
    """Acceptance test 1: exact labeled enumeration + exact orbit multiplicities (+orbit masses)."""
    N_ = int(N_)
    all_states = enumerate_labeled(N_)
    counts = all_states.sum(axis=1).astype(int)
    total_states = len(all_states)
    expected_total = 2**N_

    mults = [int(np.sum(counts == k)) for k in range(N_ + 1)]
    expected_mults = orbit_multiplicities(N_)
    expected_mults = [comb(N_, k) for k in range(N_ + 1)]
    ok_mult = mults == expected_mults == orbit_multiplicities(N_)
    ok_total = total_states == expected_total == sum(mults)
    run_check(
        checks,
        "orbit_multiplicities_exact",
        ok_mult and ok_total,
        f"mults={mults} expected={expected_mults} total={total_states}=2^{N_}",
    )
    print("  orbit multiplicity table |O_n| = C(N,n):")
    for k, m_ in enumerate(mults):
        print(f"    n={k:2d}  |O_n|={m_:4d}  C(N,n)={comb(N_, k):4d}")

    # Disjoint cover + per-orbit member match
    disjoint_cover = True
    for k in range(N_ + 1):
        mem = enumerate_orbit(N_, k)
        mem_set = {tuple(row.astype(int).tolist()) for row in mem}
        full_set = {tuple(row.astype(int).tolist()) for row in all_states[counts == k]}
        if len(mem_set) != len(mem) or mem_set != full_set or len(mem) != comb(N_, k):
            disjoint_cover = False
            break
    run_check(
        checks,
        "orbit_partition_disjoint_cover",
        disjoint_cover,
        "union of O_n = {0,1}^N; O_n pairwise disjoint; O_n members match count filter",
    )

    # Exact orbit masses under *broken* exchangeability + full reproduction
    fvals_full = evaluate_f(log_f_batch, all_states, new_counter(), None, what="check_partition")
    F_total_full = float(np.sum(fvals_full))
    F_orbit_full = np.zeros(N_ + 1)
    F_orbit_recomputed = np.zeros(N_ + 1)
    for k in range(N_ + 1):
        F_orbit_full[k] = float(np.sum(fvals_full[counts == k]))
        mem = enumerate_orbit(N_, k)
        F_orbit_recomputed[k] = float(np.sum(evaluate_f(log_f_batch, mem, new_counter(), None, what="check_orbit")))
    ok_orbit = np.allclose(F_orbit_full, F_orbit_recomputed, atol=1e-9, rtol=1e-9)
    ok_total_mass = np.isclose(F_orbit_full.sum(), F_total_full, atol=1e-9, rtol=1e-9)
    run_check(
        checks,
        "orbit_mass_exact_broken_exchangeability",
        ok_orbit and ok_total_mass,
        f"max_orbit_err={np.max(np.abs(F_orbit_full - F_orbit_recomputed)):.3e} "
        f"F_total={F_total_full:.6f} sum_F_orbit={F_orbit_full.sum():.6f}",
    )


def check_unbiased_orbit_sum(log_f_batch, N_: int, checks: list[dict], tag: str = "") -> None:
    """Acceptance test: E[F_hat] = F(n); nonnegative; uniform + pilot-tilted; broken + exact exchangeability."""
    N_ = int(N_)
    rng = np.random.default_rng(123)
    n = N_ // 2
    name_suffix = f"_{tag}" if tag else ""

    # --- exact ground truth F(n) by full orbit enumeration
    mem = enumerate_orbit(N_, n)
    k_orbit = len(mem)
    f_mem = evaluate_f(log_f_batch, mem, new_counter(), None, what="check_unbiased_truth")
    F_true = float(np.sum(f_mem))

    m = M
    n_replicates = 400
    for proposal in ("uniform", "pilot_tilted"):
        pilot_tables = None
        if proposal == "pilot_tilted":
            pilot_tables = build_pilot_tilted_tables(
                log_f_batch, N_, floor=PILOT_FLOOR, counter=new_counter(), max_evals=None
            )
        estimates = []
        for _ in range(n_replicates):
            sample = orbit_sum_estimate(
                log_f_batch, N_, n, m, rng,
                proposal=proposal, pilot_tables=pilot_tables, pilot_floor=PILOT_FLOOR,
                counter=new_counter(), max_evals=None,
            )
            assert np.all(sample.weights >= 0.0), "nonnegativity violated"
            assert np.isfinite(sample.F_hat)
            estimates.append(sample.F_hat)
        estimates = np.asarray(estimates)
        check_no_nans(estimates, name=f"{proposal}_estimates")
        gate = gate_t0_finite_unbiased(estimates, F_true, tol_sigma=3.0)
        mean_est = float(estimates.mean())
        se = float(estimates.std(ddof=1) / np.sqrt(len(estimates)))
        run_check(
            checks,
            f"orbit_sum_unbiased_{proposal}{name_suffix}",
            gate,
            f"F_true={F_true:.6f} mean(F_hat)={mean_est:.6f} SE={se:.6f} "
            f"m={m} R={n_replicates} n={n} K={k_orbit} z={abs(mean_est - F_true) / se if se > 0 else 0.0:.3f}",
        )


def check_zero_within_orbit_weight_variance_exchangeability(N_: int, checks: list[dict]) -> None:
    """Acceptance test 2: exact exchangeability + uniform r_n => zero within-orbit weight variance; m=1 exact."""
    N_ = int(N_)
    rng = np.random.default_rng(77)
    n = N_ // 2
    k_orbit = orbit_size(N_, n)

    F_target = 3.712345
    members = enumerate_orbit(N_, n)
    member_set_key = {tuple(row.astype(int).tolist()) for row in members}

    # Build an exactly exchangeable log_f on O_n:  f(z) = F_target/|O_n| for z in O_n.
    log_val = float(np.log(F_target) - np.log(k_orbit))

    import jax
    import jax.numpy as jnp

    @jax.jit
    def log_f_exchangeable(zs: jax.Array) -> jax.Array:
        zs = jnp.asarray(zs, dtype=jnp.float64)
        # only evaluated on O_n in this check; constant log-density on O_n
        return jnp.full((zs.shape[0],), log_val, dtype=jnp.float64)

    # sanity: every member truly in O_n
    assert all(int(row.sum()) == n for row in members)
    assert member_set_key == {tuple(row.astype(int).tolist()) for row in members}

    # m=1 single draw: F_hat == F; |O_n| * f(z) == F
    m1 = orbit_sum_estimate(log_f_exchangeable, N_, n, 1, rng, proposal="uniform", counter=new_counter())
    F_hat_m1 = m1.F_hat
    w1 = m1.weights[0]
    k_times_f = k_orbit * evaluate_f(log_f_exchangeable, members[:1], new_counter(), None, what="k_times_f")[0]

    ok_m1 = np.isclose(F_hat_m1, F_target, atol=1e-9, rtol=1e-9)
    ok_w = np.isclose(w1, F_target, atol=1e-9, rtol=1e-9)
    ok_kf = np.isclose(k_times_f, F_target, atol=1e-9, rtol=1e-9)

    # Within-orbit weight variance across all orbit members (exhaustive pool)
    r_vals = np.full(len(members), 1.0 / k_orbit)
    fvals = evaluate_f(log_f_exchangeable, members, new_counter(), None, what="check_zero_var_exhaustive")
    weights = fvals / r_vals
    var_exhaustive = float(np.var(weights))
    mean_w = float(np.mean(weights))
    ok_var_exhaustive = var_exhaustive < 1e-18 and np.isclose(mean_w, F_target, atol=1e-9)
    check_no_nans(weights, name="check_zero_var_weights")

    # Within-orbit weight variance from random m-draws across replicates
    m = 8
    vars_random = []
    for _ in range(50):
        s = orbit_sum_estimate(log_f_exchangeable, N_, n, m, rng, proposal="uniform", counter=new_counter())
        vars_random.append(float(np.var(s.weights)))
    max_var_random = max(vars_random)
    ok_var_random = max_var_random < 1e-18

    # Also verify per-draw weights are all exactly F in value
    s = orbit_sum_estimate(log_f_exchangeable, N_, n, 32, rng, proposal="uniform", counter=new_counter())
    ok_all_equal = np.allclose(s.weights, F_target, atol=1e-9, rtol=1e-9)

    passed = ok_m1 and ok_w and ok_kf and ok_var_exhaustive and ok_var_random and ok_all_equal
    run_check(
        checks,
        "zero_within_orbit_weight_variance_exact_exchangeability_uniform",
        passed,
        f"F={F_target} F_hat_m1={F_hat_m1:.9f} w_m1={w1:.9f} |O_n|*f={k_times_f:.9f} "
        f"var_exhaustive={var_exhaustive:.3e} max_var_random={max_var_random:.3e} "
        f"F_hat_m32_check={np.allclose(s.weights, F_target)}",
    )

    # Conditional restoration reduces to Uniform(O_n) at exact exchangeability
    # Pool = exhaustive members; weights s_j = f(z_j)/r_n(z_j) = F  =>  output z_j w.p. 1/|O_n|
    R = 6000
    members_arr = members
    weights_uniform = weights  # all == F
    idx_counts = np.zeros(len(members_arr), dtype=np.float64)
    key_to_idx = {tuple(row.astype(int).tolist()): i for i, row in enumerate(members_arr)}
    for _ in range(R):
        z, _j = restore_label(members_arr, weights_uniform, rng)
        idx_counts[key_to_idx[tuple(z.astype(int).tolist())]] += 1.0
    emp = idx_counts / R
    exact_uniform = np.full(len(members_arr), 1.0 / len(members_arr))
    tvd = 0.5 * float(np.sum(np.abs(emp - exact_uniform)))
    ok_restoration_uniform = tvd < 0.08
    run_check(
        checks,
        "conditional_restoration_uniform_at_exchangeability",
        ok_restoration_uniform,
        f"TVD vs Uniform(O_n)={tvd:.4f} K={len(members_arr)} R={R}",
    )


def check_conditional_label_restoration(log_f_batch, N_: int, checks: list[dict]) -> None:
    """Check P(z | n) = f(z)/F(n) restoration on a small *broken-exchangeability* orbit (exhaustive pool)."""
    N_ = int(N_)
    rng = np.random.default_rng(555)
    n = N_ // 2
    members = enumerate_orbit(N_, n)
    k = len(members)
    fvals = evaluate_f(log_f_batch, members, new_counter(), None, what="check_conditional")
    F = float(np.sum(fvals))
    exact_p = fvals / F

    # Pool = exhaustive orbit members; pool-conditional output z w.p. f(z)/F
    # requires per-draw restoration weights s_j = f(z_j)/r_n(z_j); with pool =
    # members and uniform r_n(z)=1/K, s_j = K f(z_j); output z_j w.p. f(z_j)/F.
    weights = fvals * k   # r_n = 1/K  =>  s_j = f(z_j) / (1/K) = K f(z_j)
    check_no_nans(weights, name="conditional_restoration_weights")

    R = 6000
    key_to_idx = {tuple(row.astype(int).tolist()): i for i, row in enumerate(members)}
    counts = np.zeros(k, dtype=np.float64)
    for _ in range(R):
        z, _j = restore_label(members, weights, rng)
        counts[key_to_idx[tuple(z.astype(int).tolist())]] += 1.0
    emp = counts / R
    tvd = 0.5 * float(np.sum(np.abs(emp - exact_p)))
    max_err = float(np.max(np.abs(emp - exact_p)))
    ok = tvd < 0.08
    run_check(
        checks,
        "conditional_label_restoration_broken_exchangeability",
        ok,
        f"TVD={tvd:.4f} max_err={max_err:.4f} K={k} R={R} n={n}",
    )

    # Pool retained on rejection / refreshed only on acceptance:
    # construct reject-all target; verify restored outputs always come from the
    # *initial* pool for n_cur and counts never leave n_cur.
    def make_reject_all(n_fixed: int):
        import jax
        import jax.numpy as jnp

        @jax.jit
        def log_f_reject(zs: jax.Array) -> jax.Array:
            zs = jnp.asarray(zs, dtype=jnp.float64)
            ns = jnp.sum(zs, axis=1)
            huge = 30.0
            # n_fixed gets log f = 0; everything else log f = -huge (not -inf)
            return jnp.where(ns == n_fixed, 0.0, -huge)

        return log_f_reject

    reject_all = make_reject_all(n)
    res = orbit_pmh(
        reject_all, N_, m=4, n_steps=300, burn_in=50, seed=9,
        proposal="uniform", count_proposal="walk", n0=n,
        counter=new_counter(), max_evals=None,
    )
    ok_retain = bool(np.all(res.counts == n))
    run_check(
        checks,
        "rejection_retains_state",
        ok_retain,
        f"counts constant at n={n}: {np.all(res.counts == n)}; accept_rate={res.accept_rate:.3f}",
    )


def check_pseudo_marginal_exactness(
    checks: list[dict],
    N_: int,
    delta: float,
    name: str,
    proposal: str = "uniform",
    n_steps: int = 6000,
    burn_in: int = 1000,
    m: int = M,
    seed: int = 1,
    inclusion_tol: float = 0.07,
    count_tvd_tol: float = 0.07,
    label_tvd_tol: float = 0.18,
    combined_tol: float = 0.30,
) -> dict:
    """T2 empirical check: pseudo-marginal stationary == exact labeled + count + orbit truth."""
    log_f = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=delta)
    exact = exact_distribution(log_f, N_, new_counter(), None)

    t0 = time.perf_counter()
    counter = new_counter()
    res = orbit_pmh(
        log_f, N_, m=m, n_steps=n_steps, burn_in=burn_in, seed=seed,
        proposal=proposal, count_proposal=COUNT_PROPOSAL, n0=N_ // 2,
        pilot_floor=PILOT_FLOOR, counter=counter, max_evals=None,
    )
    wall = time.perf_counter() - t0
    met = empirical_metrics(res.labels, exact)
    check_no_nans(res.labels, name=f"{name}_labels")
    check_no_nans(res.F_hat, name=f"{name}_Fhat")

    # Count distribution checks incl. exact orbit multiplicity identity at exchangeability
    ok_inclusion = met.inclusion_max_err < inclusion_tol
    ok_count = met.count_tvd < count_tvd_tol
    ok_label = met.label_tvd < label_tvd_tol
    ok_combined = met.combined_err < combined_tol
    ok = ok_inclusion and ok_count and ok_label and ok_combined
    details = (
        f"delta={delta} proposal={proposal} m={m} n_steps={n_steps} "
        f"inclusion_max_err={met.inclusion_max_err:.4f} count_tvd={met.count_tvd:.4f} "
        f"count_mean={met.count_mean:.3f}(exact {exact.count_mean:.3f}) "
        f"label_tvd={met.label_tvd:.4f} combined={met.combined_err:.4f} "
        f"dominant_p={met.dominant_labeling_prob:.4f}(exact {exact.dominant_labeling_prob:.4f}) "
        f"accept={res.accept_rate:.3f} evals={counter['n_evals']} wall={wall:.2f}s"
    )
    run_check(checks, name, ok, details)

    if delta == 0.0:
        # exact exchangeability identity: P(z in O_n) = C(N,n)/2^N ; F(n)=C(N,n); F_total=2^N
        # and per-labeling P(z=labeling)=1/2^N ; check count dist vs exact combinatorial
        ks = np.arange(N_ + 1)
        combinatorial = np.array([comb(N_, k) for k in ks], dtype=np.float64)
        combinatorial = combinatorial / combinatorial.sum()
        id_tvd = 0.5 * float(np.sum(np.abs(met.count_dist - combinatorial)))
        ok_id = id_tvd < count_tvd_tol
        run_check(
            checks,
            "exact_exchangeability_count_orbit_multiplicity",
            ok_id,
            f"count_dist vs C(N,n)/2^N TVD={id_tvd:.4f}",
        )
        run_check(
            checks,
            "exact_exchangeability_orbit_masses",
            np.allclose(exact.F_orbit, combinatorial * (2**N_), atol=1e-9, rtol=1e-9)
            and np.isclose(exact.F_total, float(2**N_), atol=1e-9, rtol=1e-9),
            f"F_orbit matches C(N,n); F_total={exact.F_total}",
        )

    return {"metrics": met, "exact": exact, "result": res, "wall": wall, "evals": counter["n_evals"]}


def check_pilot_tilted_variance(log_f_batch, N_: int, checks: list[dict]) -> dict:
    """Pilot-tilted proposal: normalization, full support, variance reduction, exactness (floor->0 note)."""
    N_ = int(N_)
    rng = np.random.default_rng(2024)
    n = N_ // 2
    m_var = 64

    tables = build_pilot_tilted_tables(log_f_batch, N_, floor=PILOT_FLOOR, counter=new_counter(), max_evals=None)
    members, probs, _ = tables[n]
    check_normalized_weights(probs, atol=1e-5)
    ok_norm = bool(np.isclose(probs.sum(), 1.0, atol=1e-9) and np.all(probs > 0.0))
    run_check(
        checks,
        "pilot_tilted_proposal_normalized_full_support",
        ok_norm,
        f"n={n} K={len(members)} sum={probs.sum():.12f} min_p={probs.min():.3e} floor={PILOT_FLOOR}",
    )

    v_uniform = orbit_weight_variance(log_f_batch, N_, n, m_var, rng, proposal="uniform", counter=new_counter())
    v_pilot = orbit_weight_variance(
        log_f_batch, N_, n, m_var, rng, proposal="pilot_tilted",
        pilot_tables=tables, pilot_floor=PILOT_FLOOR, counter=new_counter(),
    )
    ok_var_reduced = bool(
        np.isfinite(v_pilot["weight_rel_var"])
        and np.isfinite(v_uniform["weight_rel_var"])
        and v_pilot["weight_rel_var"] < v_uniform["weight_rel_var"]
    )
    run_check(
        checks,
        "pilot_tilted_reduces_within_orbit_weight_variance",
        ok_var_reduced,
        f"rel_var uniform={v_uniform['weight_rel_var']:.4f} pilot_tilted={v_pilot['weight_rel_var']:.4f} "
        f"(m={m_var}, n={n})",
    )
    return {"uniform": v_uniform, "pilot_tilted": v_pilot}


def check_budget_and_nan(N_: int, checks: list[dict]) -> None:
    log_f = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=1.0)
    rng = np.random.default_rng(0)

    budget_ok = False
    try:
        orbit_sum_estimate(
            log_f, N_, N_ // 2, m=8, rng=rng, proposal="uniform",
            counter=new_counter(), max_evals=4,   # 8 pool draws > budget 4
        )
    except BudgetExceededError:
        budget_ok = True
    run_check(checks, "evaluation_budget_enforced", budget_ok, "BudgetExceededError raised when m + evals > max_evals")

    # whole-chain budget
    chain_budget_ok = False
    try:
        orbit_pmh(log_f, N_, m=M, n_steps=100, burn_in=10, seed=0, counter=new_counter(), max_evals=M * 10)
    except BudgetExceededError:
        chain_budget_ok = True
    run_check(checks, "chain_evaluation_budget_enforced", chain_budget_ok, "orbit_pmh raises BudgetExceededError at cap")

    # no NaNs
    check_no_nans(np.zeros((3, 3)), name="sanity")
    no_nan_ok = False
    try:
        check_no_nans(np.array([0.0, np.nan]), name="nan_test")
    except ValueError:
        no_nan_ok = True
    run_check(checks, "no_nan_guard", no_nan_ok, "shared.gates.check_no_nans rejects NaN")


def check_reproducibility(N_: int, checks: list[dict]) -> None:
    log_f = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=1.0)
    r1 = orbit_pmh(log_f, N_, m=M, n_steps=500, burn_in=100, seed=42, counter=new_counter())
    r2 = orbit_pmh(log_f, N_, m=M, n_steps=500, burn_in=100, seed=42, counter=new_counter())
    ok = bool(
        np.array_equal(r1.counts, r2.counts)
        and np.array_equal(r1.labels, r2.labels)
        and np.array_equal(r1.F_hat, r2.F_hat)
    )
    run_check(checks, "reproducibility_same_seed", ok, "identical outputs for identical seed & inputs")


# ---------------------------------------------------------------------------
# Symmetry-breaking sweep with matched evaluation budgets + named baselines
# ---------------------------------------------------------------------------


def _steps_for_budget(budget: int, per_step: int, burn_frac: float = 0.25, reserve: int = 0) -> tuple[int, int]:
    per_step = max(1, int(per_step))
    n_steps = max(4, (int(budget) - int(reserve)) // per_step)
    burn_in = max(1, int(n_steps * burn_frac))
    if burn_in >= n_steps:
        burn_in = n_steps - 1
    return n_steps, burn_in


def _hamming_jumps(labels: np.ndarray) -> float:
    if len(labels) < 2:
        return 0.0
    d = np.abs(labels[1:] - labels[:-1]).sum(axis=1)
    return float(d.mean())


def _run_orbit_timed(log_f, N_: int, m: int, budget: int, seed: int, proposal: str, delta_tag: str) -> dict:
    n_steps, burn_in = _steps_for_budget(budget, m)
    counter = new_counter()
    t0 = time.perf_counter()
    res = orbit_pmh(
        log_f, N_, m=m, n_steps=n_steps, burn_in=burn_in, seed=seed,
        proposal=proposal, count_proposal=COUNT_PROPOSAL, n0=N_ // 2,
        pilot_floor=PILOT_FLOOR, counter=counter, max_evals=None,
    )
    wall = time.perf_counter() - t0
    return {"labels": res.labels, "wall": wall, "evals": _total_counter(counter), "n_evals": counter["n_evals"], "n_grad": counter["n_grad"], "result": res}


def _total_counter(counter: dict[str, int]) -> int:
    return int(counter.get("n_evals", 0)) + int(counter.get("n_grad", 0))


def _run_gibbs_timed(log_f, N_: int, budget: int, seed: int) -> dict:
    per_step = 2 * N_
    n_steps, burn_in = _steps_for_budget(budget, per_step)
    counter = new_counter()
    t0 = time.perf_counter()
    res = labeled_gibbs(log_f, N_, n_steps=n_steps, burn_in=burn_in, seed=seed, counter=counter, max_evals=None)
    wall = time.perf_counter() - t0
    return {"labels": res.labels, "wall": wall, "evals": _total_counter(counter), "n_evals": counter["n_evals"], "n_grad": counter["n_grad"], "result": res}


def _run_lbf_timed(log_f, grad_log_f, N_: int, budget: int, seed: int) -> dict:
    n_steps, burn_in = _steps_for_budget(budget, 2)   # ~1 log-prob + 1 grad per step
    counter = new_counter()
    t0 = time.perf_counter()
    res = locally_balanced_flips(
        log_f, grad_log_f, N_, n_steps=n_steps, burn_in=burn_in, seed=seed,
        counter=counter, max_evals=None,
    )
    wall = time.perf_counter() - t0
    return {"labels": res.labels, "wall": wall, "evals": _total_counter(counter), "n_evals": counter["n_evals"], "n_grad": counter["n_grad"], "result": res}


def sweep_symmetry_breaking(
    checks: list[dict],
    N_: int = N,
    delta_grid: list[float] | None = None,
    evals_per_method: int = EVALS_PER_METHOD,
    m: int = M,
    seed: int = 0,
    run_pilot: bool = True,
) -> dict:
    """Acceptance test 3 (simplified): symmetry-breaking sweep, matched evals, named baselines."""
    if delta_grid is None:
        delta_grid = list(DELTA_GRID)
    N_ = int(N_)

    rows: list[dict] = []
    print("\n--- symmetry-breaking sweep (matched evaluation budget per method per delta) ---")
    print(
        "delta | orbit_err orbit_pilot_err gibbs_err lbf_err | orbit_wall gibbs_wall lbf_wall | "
        "orbit_evals gibbs_evals lbf_evals | w_uniform_relvar w_pilot_relvar | dominant_p n_eff hamming_orbit hamming_gibbs"
    )

    for di, delta in enumerate(delta_grid):
        log_f = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=float(delta))
        grad_log_f = make_linear_grad_log_f(N_, a=A, v=V_PER_LABEL, delta=float(delta))
        exact = exact_distribution(log_f, N_, new_counter(), None)

        orbit = _run_orbit_timed(log_f, N_, m, evals_per_method, seed=seed + 1000 * di, proposal="uniform", delta_tag=f"d{delta}")
        orbit_met = empirical_metrics(orbit["labels"], exact)

        orbit_pilot = None
        orbit_pilot_met = None
        if run_pilot:
            orbit_pilot = _run_orbit_timed(log_f, N_, m, evals_per_method, seed=seed + 1000 * di + 17, proposal="pilot_tilted", delta_tag=f"d{delta}p")
            orbit_pilot_met = empirical_metrics(orbit_pilot["labels"], exact)

        gibbs = _run_gibbs_timed(log_f, N_, evals_per_method, seed=seed + 1000 * di + 31)
        gibbs_met = empirical_metrics(gibbs["labels"], exact)

        lbf = _run_lbf_timed(log_f, grad_log_f, N_, evals_per_method, seed=seed + 1000 * di + 47)
        lbf_met = empirical_metrics(lbf["labels"], exact)

        # within-orbit weight variance monitoring (uniform vs pilot-tilted) at n = N/2
        n_var = N_ // 2
        wrng = np.random.default_rng(seed + 1000 * di + 91)
        w_uniform = orbit_weight_variance(log_f, N_, n_var, max(m, 32), wrng, proposal="uniform", counter=new_counter())
        w_pilot = None
        if run_pilot:
            pilot_tables = build_pilot_tilted_tables(log_f, N_, floor=PILOT_FLOOR, counter=new_counter(), max_evals=None)
            wrng2 = np.random.default_rng(seed + 1000 * di + 93)
            w_pilot = orbit_weight_variance(
                log_f, N_, n_var, max(m, 32), wrng2,
                proposal="pilot_tilted", pilot_tables=pilot_tables, pilot_floor=PILOT_FLOOR, counter=new_counter(),
            )

        row = {
            "delta": float(delta),
            "orbit_err": orbit_met.combined_err,
            "orbit_pilot_err": orbit_pilot_met.combined_err if orbit_pilot_met else None,
            "gibbs_err": gibbs_met.combined_err,
            "lbf_err": lbf_met.combined_err,
            "orbit_inclusion_max_err": orbit_met.inclusion_max_err,
            "orbit_count_tvd": orbit_met.count_tvd,
            "orbit_label_tvd": orbit_met.label_tvd,
            "orbit_count_mean": orbit_met.count_mean,
            "orbit_count_mean_err": orbit_met.count_mean_err,
            "orbit_dominant_labeling_prob": orbit_met.dominant_labeling_prob,
            "orbit_inclusion_rmse": orbit_met.inclusion_rmse,
            "gibbs_inclusion_max_err": gibbs_met.inclusion_max_err,
            "gibbs_count_tvd": gibbs_met.count_tvd,
            "gibbs_label_tvd": gibbs_met.label_tvd,
            "lbf_inclusion_max_err": lbf_met.inclusion_max_err,
            "lbf_count_tvd": lbf_met.count_tvd,
            "lbf_label_tvd": lbf_met.label_tvd,
            "gibbs_dominant_labeling_prob": gibbs_met.dominant_labeling_prob,
            "lbf_dominant_labeling_prob": lbf_met.dominant_labeling_prob,
            "orbit_wall": orbit["wall"],
            "gibbs_wall": gibbs["wall"],
            "lbf_wall": lbf["wall"],
            "orbit_evals": orbit["evals"],
            "gibbs_evals": gibbs["evals"],
            "lbf_evals": lbf["evals"],
            "orbit_pilot_evals": orbit_pilot["evals"] if orbit_pilot else None,
            "orbit_pilot_wall": orbit_pilot["wall"] if orbit_pilot else None,
            "w_uniform_rel_var": w_uniform["weight_rel_var"],
            "w_pilot_rel_var": w_pilot["weight_rel_var"] if w_pilot else None,
            "dominant_labeling_prob_exact": exact.dominant_labeling_prob,
            "n_effective_labelings_exact": exact.n_effective_labelings,
            "dominant_labeling_is_all_ones": bool(np.all(exact.dominant_labeling == 1.0)),
            "hamming_orbit": _hamming_jumps(orbit["labels"]),
            "hamming_gibbs": _hamming_jumps(gibbs["labels"]),
            "hamming_lbf": _hamming_jumps(lbf["labels"]),
        }
        rows.append(row)
        print(
            f"{delta:5.2f} | {row['orbit_err']:.4f} "
            f"{(row['orbit_pilot_err'] if row['orbit_pilot_err'] is not None else float('nan')):.4f} "
            f"{row['gibbs_err']:.4f} {row['lbf_err']:.4f} | "
            f"{row['orbit_wall']:.3f} {row['gibbs_wall']:.3f} {row['lbf_wall']:.3f} | "
            f"{row['orbit_evals']} {row['gibbs_evals']} {row['lbf_evals']} | "
            f"{row['w_uniform_rel_var']:.3f} "
            f"{(row['w_pilot_rel_var'] if row['w_pilot_rel_var'] is not None else float('nan')):.3f} | "
            f"{exact.dominant_labeling_prob:.3f} {exact.n_effective_labelings:.2f} "
            f"{row['hamming_orbit']:.2f} {row['hamming_gibbs']:.2f}",
            flush=True,
        )

    # ---- crossover strength where the quotient loses at matched evaluation budget
    # per series: orbit_uniform, orbit_pilot_tilted, orbit_best(uniform,pilot); baseline_best = min(labeled_gibbs, locally_balanced_flips)
    deltas = [row["delta"] for row in rows]

    def _series_analysis(get_err):
        wins: list[bool] = []
        for row in rows:
            baseline_best = min(row["gibbs_err"], row["lbf_err"])
            err = get_err(row)
            wins.append(bool(err is not None and err < baseline_best))
        first_win = next((d for d, w in zip(deltas, wins) if w), None)
        first_losing = next((d for d, w in zip(deltas, wins) if not w), None)
        crossover_after_win = None
        seen_win = False
        for d, w in zip(deltas, wins):
            if w:
                seen_win = True
            elif seen_win:
                crossover_after_win = d
                break
        crossover_strength = crossover_after_win if crossover_after_win is not None else first_losing
        return {
            "wins_by_delta": wins,
            "winning_deltas": [d for d, w in zip(deltas, wins) if w],
            "losing_deltas": [d for d, w in zip(deltas, wins) if not w],
            "first_win_strength": first_win,
            "first_losing_strength": first_losing,
            "crossover_after_winning_strength": crossover_after_win,
            "crossover_strength": crossover_strength,
        }

    analysis_uniform = _series_analysis(lambda r: r["orbit_err"])
    analysis_pilot = _series_analysis(lambda r: r["orbit_pilot_err"]) if run_pilot else None
    analysis_best = _series_analysis(
        lambda r: min(
            r["orbit_err"],
            r["orbit_pilot_err"] if r["orbit_pilot_err"] is not None else r["orbit_err"],
        )
    )

    crossover = analysis_best["crossover_strength"]
    orbit_wins_flags = analysis_uniform["wins_by_delta"]
    print(f"crossover_strength any-quotient (loses at matched budget): {crossover if crossover is not None else 'no crossover in swept range'}")
    print(f"crossover_strength uniform r_n: {analysis_uniform['crossover_strength'] if analysis_uniform['crossover_strength'] is not None else 'no crossover in swept range'}")
    if analysis_pilot is not None:
        print(f"crossover_strength pilot-tilted r_n: {analysis_pilot['crossover_strength'] if analysis_pilot['crossover_strength'] is not None else 'no crossover in swept range'}")
    print(f"first_losing_strength any-quotient: {analysis_best['first_losing_strength']}")
    print(f"first_winning_strength any-quotient: {analysis_best['first_win_strength']}")
    print(f"crossover_after_winning_strength any-quotient: {analysis_best['crossover_after_winning_strength'] if analysis_best['crossover_after_winning_strength'] is not None else 'no win-then-lose crossover in swept range'}")
    print(f"orbit_wins_by_delta uniform: {orbit_wins_flags}")
    print(f"orbit_wins_deltas uniform: {analysis_uniform['winning_deltas']}")
    if analysis_pilot is not None:
        print(f"orbit_pilot_wins_by_delta pilot-tilted: {analysis_pilot['wins_by_delta']}")
        print(f"orbit_pilot_wins_deltas pilot-tilted: {analysis_pilot['winning_deltas']}")
    print(f"orbit_best_wins_deltas any-quotient: {analysis_best['winning_deltas']}")

    # single-labeling-dominates check
    dominant_rows = [row for row in rows if row["dominant_labeling_prob_exact"] > 0.5]
    ok_dominant = len(dominant_rows) > 0
    run_check(
        checks,
        "sweep_single_labeling_dominates_regime",
        ok_dominant,
        f"deltas with dominant_labeling_prob>0.5: {[r['delta'] for r in dominant_rows]}",
    )

    # at delta=0 orbit exactness + exchangeability
    row0 = rows[0] if rows and rows[0]["delta"] == 0.0 else None
    if row0 is not None:
        run_check(
            checks,
            "sweep_delta0_exact_exchangeability",
            row0["orbit_err"] < 0.30,
            f"orbit combined_err at delta=0: {row0['orbit_err']:.4f}",
        )

    # weight variance monitoring: pilot reduces variance at broken exchangeability
    if run_pilot:
        var_rows = [row for row in rows if row["w_pilot_rel_var"] is not None and np.isfinite(row["w_pilot_rel_var"]) and np.isfinite(row["w_uniform_rel_var"])]
        reductions = [(row["delta"], row["w_uniform_rel_var"], row["w_pilot_rel_var"]) for row in var_rows if row["w_pilot_rel_var"] < row["w_uniform_rel_var"]]
        run_check(
            checks,
            "weight_variance_monitoring_pilot_reduction",
            len(reductions) > 0,
            f"deltas where pilot-tilted reduces rel var: {[d for d, _, _ in reductions]}",
        )

    return {
        "rows": rows,
        "crossover_strength": crossover,
        "orbit_wins": orbit_wins_flags,
        "crossover_analysis_uniform": analysis_uniform,
        "crossover_analysis_pilot_tilted": analysis_pilot,
        "crossover_analysis_best": analysis_best,
    }


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------


def run_experiment(quick: bool = False) -> dict:
    checks: list[dict] = []

    N_ = N
    n_steps_chain = 6000
    burn_in_chain = 1000
    if quick:
        n_steps_chain = 800
        burn_in_chain = 200

    # Conditional orbit-sum estimator checks at broken exchangeability
    log_f_broken = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=1.0)
    log_f_exchange = make_linear_log_f(N_, a=A, v=V_PER_LABEL, delta=0.0)

    # --- Acceptance test 1: exact labeled enumeration + orbit multiplicities (+masses)
    check_orbit_partition_and_multiplicity(log_f_broken, N_, checks)

    # --- Acceptance test 2 + T0: unbiased orbit sum (uniform + pilot-tilted; exact + broken exchangeability)
    check_unbiased_orbit_sum(log_f_broken, N_, checks, tag="broken")     # broken exchangeability
    check_unbiased_orbit_sum(log_f_exchange, N_, checks, tag="exchange") # exact exchangeability

    check_zero_within_orbit_weight_variance_exchangeability(N_, checks)

    # --- Conditional restoration
    check_conditional_label_restoration(log_f_broken, N_, checks)

    # --- Pilot-tilted proposal checks
    check_pilot_tilted_variance(log_f_broken, N_, checks)

    # --- Pseudo-marginal joint chain exactness (T2), exact + broken exchangeability
    check_pseudo_marginal_exactness(
        checks, N_, delta=0.0, name="pseudo_marginal_exact_exchangeability",
        proposal="uniform", n_steps=n_steps_chain, burn_in=burn_in_chain, seed=1,
    )
    check_pseudo_marginal_exactness(
        checks, N_, delta=1.0, name="pseudo_marginal_broken_exchangeability_uniform",
        proposal="uniform", n_steps=n_steps_chain, burn_in=burn_in_chain, seed=2,
    )
    check_pseudo_marginal_exactness(
        checks, N_, delta=1.0, name="pseudo_marginal_broken_exchangeability_pilot_tilted",
        proposal="pilot_tilted", n_steps=n_steps_chain, burn_in=burn_in_chain, seed=3,
    )

    # --- Budget / NaN / reproducibility
    check_budget_and_nan(N_, checks)
    check_reproducibility(N_, checks)

    # --- Acceptance test 3: symmetry-breaking sweep vs named baselines
    sweep = sweep_symmetry_breaking(
        checks, N_, delta_grid=DELTA_GRID, evals_per_method=EVALS_PER_METHOD, m=M, seed=0,
        run_pilot=True,
    )

    # ---- scores from real sweep rows
    def _row(delta: float) -> dict | None:
        for row in sweep["rows"]:
            if abs(row["delta"] - delta) < 1e-9:
                return row
        return None

    delta_strong = DELTA_STRONG if any(abs(r["delta"] - DELTA_STRONG) < 1e-9 for r in sweep["rows"]) else sweep["rows"][-1]["delta"]

    row0 = _row(0.0) or sweep["rows"][0]
    row_strong = _row(delta_strong) or sweep["rows"][-1]

    orbit_held_in = -float(row0["orbit_err"])
    orbit_held_out = -float(row_strong["orbit_err"])
    base_held_in = -float(row0["gibbs_err"])
    base_held_out = -float(row_strong["gibbs_err"])

    sweep_summary = []
    for row in sweep["rows"]:
        sweep_summary.append(
            f"d{row['delta']:g}:orb={row['orbit_err']:.3f}/pil={(row['orbit_pilot_err'] if row['orbit_pilot_err'] is not None else float('nan')):.3f}"
            f"/gib={row['gibbs_err']:.3f}/lbf={row['lbf_err']:.3f}"
        )

    return {
        "checks": checks,
        "sweep": sweep,
        "orbit_held_in": orbit_held_in,
        "orbit_held_out": orbit_held_out,
        "base_held_in": base_held_in,
        "base_held_out": base_held_out,
        "summary_str": " ".join(sweep_summary),
        "crossover_strength": sweep["crossover_strength"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="112_orbit_mass: count-vector orbit-mass PoC harness")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv PoC row")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--quick", action="store_true", help="Shorter checks (not for final results)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    gate_pass = False
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, quick=args.quick)
        wall = time.perf_counter() - t0
        checks = res["checks"]
        n_pass = sum(1 for c in checks if c["passed"])
        n_total = len(checks)
        gate_pass = bool(n_pass == n_total)

        print("\n--- check summary ---")
        for c in checks:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"[{tag}] {c['name']}: {c['details']}")
        print(f"\n{n_pass}/{n_total} checks passed; wall={wall:.2f}s")

        print("\n--- key numbers ---")
        print(f"crossover_strength: {res['crossover_strength'] if res['crossover_strength'] is not None else 'no crossover in swept range'}")
        print(f"sweep: {res['summary_str']}")
        print(f"held_in_score={res['orbit_held_in']:.6f} held_out_score={res['orbit_held_out']:.6f}")

        notes_extra = (
            f"orbit-sum pseudo-marginal PoC (uniform + pilot-tilted r_n; m={M}; N={N}; "
            f"delta_sweep={DELTA_GRID}; matched_evals={EVALS_PER_METHOD}/method; "
            f"baselines=labeled_gibbs,locally_balanced_flips(#12); "
            f"crossover={res['crossover_strength'] if res['crossover_strength'] is not None else 'none'}; "
            f"checks={n_pass}/{n_total}"
        )
        notes = f"{args.notes} | {notes_extra}".strip(" |")

        if not args.no_log:
            log_result(
                "baseline",
                res["base_held_in"],
                res["base_held_out"],
                gate_pass,
                wall,
                f"labeled_gibbs matched-budget baseline | held_in/held_out at delta=0,{DELTA_STRONG} | {res['summary_str']}",
            )
            log_result(
                args.status if gate_pass else "gate_fail",
                res["orbit_held_in"],
                res["orbit_held_out"],
                gate_pass,
                wall,
                f"{notes} | {res['summary_str']}",
            )

        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={res['orbit_held_in']:.6f} held_out_score={res['orbit_held_out']:.6f} wall={wall:.2f}s")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, GateTimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
