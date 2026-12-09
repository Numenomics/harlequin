"""Evaluation harness for 112_orbit_mass (count-vector orbit-mass estimation, issue #10).

Ground truth is exact enumeration of all 2^N labelings of a small group
(N = 8), computed by bit decomposition, independently of the orbit code.

Checks
  1. Orbit partition: bit enumeration split by count equals the combination
     enumeration of each O_n; |O_n| = C(N, n); orbit masses add up to F_total.
  2. Exact exchangeability (delta = 0) with uniform r_n: every per-draw weight
     equals F(n) = C(N, n), so m = 1 is exact.
  3. Unbiasedness of F_hat against enumerated F(n): shared gate
     ``gate_t0_finite_unbiased`` (its ``.passed`` field), uniform and tilted
     r_n, delta in {1, 4}.
  4. Tilted r_n: sums to 1 over each enumerated O_n; the DP sampler's
     frequencies match its log_prob; lower weight variance than uniform.
  5. Label restoration from an exhaustive pool reproduces f(z)/F(n).
  6. Pseudo-marginal chain vs exact inclusion / count / labeling distribution
     (delta 0, 1 uniform; delta 4 tilted); pool retained on rejection.
  7. Budget enforcement and same-seed reproducibility.

Sweep (issue acceptance test 3): delta in DELTA_GRID, SWEEP_SEEDS seeds per
delta, every method gets EVALS_PER_METHOD log-density evaluations (gradients
count as evaluations; the tilted pilot phase is paid from the same budget):
orbit PMH (uniform r_n), orbit PMH (tilted r_n), labeled Gibbs (N evals per
sweep), locally balanced flips (issue #12, 2 evals per step).  Error metric
combined_err = inclusion_max_err + count_tvd + label_tvd, mean over seeds.

Scores (higher is better) = -combined_err of the tilted orbit chain at
delta = 0 (held_in) and delta = DELTA_STRONG (held_out).  The baseline row is
locally balanced flips, the stronger of the two baselines.
"""

from __future__ import annotations

import argparse
import csv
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
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.gates import TimeoutError as GateTimeoutError  # noqa: E402

from orbit_mass import (  # noqa: E402
    OrbitProposal,
    TiltedOrbit,
    empirical_metrics,
    enumerate_labeled,
    enumerate_orbit,
    evaluate_log_f,
    exact_distribution,
    fit_tilted_proposal,
    labeled_gibbs,
    locally_balanced_flips,
    make_linear_target,
    new_counter,
    orbit_pmh,
    orbit_sum_estimate,
    relative_weight_variance,
    restore_label,
    total_evals,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 900.0
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score",
              "gate_pass", "wall_sec", "notes"]

N = 8
M = 4
PILOT_DRAWS = 32
DELTA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
DELTA_STRONG = 4.0
EVALS_PER_METHOD = 8000
SWEEP_SEEDS = 3
BURN_FRAC = 0.25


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
        w.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(), "status": status,
            "held_in_score": fmt(held_in), "held_out_score": fmt(held_out),
            "gate_pass": str(gate_pass), "wall_sec": f"{wall_sec:.2f}",
            "notes": " ".join(str(notes).split()),
        })


def run_check(checks: list[dict], name: str, passed: bool, details: str = "") -> None:
    checks.append({"name": name, "passed": bool(passed), "details": details})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}", flush=True)


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def _tilted(log_f, seed: int) -> OrbitProposal:
    return fit_tilted_proposal(log_f, N, PILOT_DRAWS, np.random.default_rng(seed), new_counter())


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_partition(checks: list[dict]) -> None:
    log_f, _ = make_linear_target(N, delta=1.0)
    states = enumerate_labeled(N)
    counts = states.sum(1).astype(int)
    ok = len(states) == 2**N
    for n in range(N + 1):
        a = {tuple(r) for r in states[counts == n].astype(int)}
        b = {tuple(r) for r in enumerate_orbit(N, n).astype(int)}
        ok &= a == b and len(b) == comb(N, n)
    run_check(checks, "orbit_partition_and_multiplicities", ok,
              f"|O_n|={[comb(N, n) for n in range(N + 1)]} cover 2^{N}")

    exact = exact_distribution(log_f, N)
    F_direct = np.array([np.exp(evaluate_log_f(log_f, enumerate_orbit(N, n), new_counter())).sum()
                         for n in range(N + 1)])
    err = float(np.max(np.abs(F_direct - exact.F_orbit)))
    run_check(checks, "orbit_masses_broken_exchangeability",
              err < 1e-9 * exact.F_total and np.isclose(F_direct.sum(), exact.F_total),
              f"max |F_orbit err|={err:.2e} F_total={exact.F_total:.6f}")


def check_exchangeable_zero_variance(checks: list[dict]) -> None:
    log_f, _ = make_linear_target(N, delta=0.0)   # f = 1: exactly exchangeable
    rng = np.random.default_rng(77)
    uniform = OrbitProposal(N)
    worst = 0.0
    for n in range(N + 1):
        s1 = orbit_sum_estimate(log_f, uniform, n, 1, rng, new_counter())
        s8 = orbit_sum_estimate(log_f, uniform, n, 8, rng, new_counter())
        worst = max(worst, abs(s1.F_hat / comb(N, n) - 1.0), float(np.ptp(s8.log_w)))
    run_check(checks, "exchangeable_uniform_zero_weight_variance", worst < 1e-12,
              f"max over n of |F_hat(m=1)/C(N,n)-1| and weight spread = {worst:.1e}")


def check_unbiased(checks: list[dict]) -> None:
    n, R = N // 2, 400
    for delta in (1.0, DELTA_STRONG):
        log_f, _ = make_linear_target(N, delta=delta)
        F_true = exact_distribution(log_f, N).F_orbit[n]
        for name, prop in (("uniform", OrbitProposal(N)), ("tilted", _tilted(log_f, 5))):
            rng = np.random.default_rng(123)
            est = np.array([orbit_sum_estimate(log_f, prop, n, M, rng, new_counter()).F_hat
                            for _ in range(R)])
            gate = gate_t0_finite_unbiased(est, F_true, tol_sigma=3.0)
            run_check(checks, f"orbit_sum_unbiased_{name}_delta{delta:g}", gate.passed,
                      f"F_true={F_true:.4f} mean={gate.metrics['mean']:.4f} "
                      f"SE={gate.metrics['se']:.4f} z={gate.metrics['z_score']:.2f} m={M} R={R}")


def check_tilted_proposal(checks: list[dict]) -> None:
    log_f, _ = make_linear_target(N, delta=DELTA_STRONG)
    tilted = _tilted(log_f, 5)
    worst = max(abs(np.exp(tilted.log_prob(n, enumerate_orbit(N, n))).sum() - 1.0) for n in range(N + 1))
    run_check(checks, "tilted_proposal_normalized_on_each_orbit", worst < 1e-10,
              f"max |sum_{{O_n}} r_n - 1| = {worst:.1e}")

    n, R = N // 2, 20000
    members = enumerate_orbit(N, n)
    probs = np.exp(tilted.log_prob(n, members))
    draws, _ = tilted.draw(n, R, np.random.default_rng(9))
    code = lambda z: (z.astype(np.int64) << np.arange(N)).sum(-1)  # noqa: E731
    index = {c: i for i, c in enumerate(code(members))}
    emp = np.bincount([index[c] for c in code(draws)], minlength=len(members)) / R
    tvd = _tvd(emp, probs)
    run_check(checks, "tilted_sampler_matches_log_prob", tvd < 0.03,
              f"TVD(sampled, exp(log_prob))={tvd:.4f} K={len(members)} R={R}")

    rng = np.random.default_rng(2024)
    rv_u = relative_weight_variance(orbit_sum_estimate(log_f, OrbitProposal(N), n, 512, rng, new_counter()))
    rv_t = relative_weight_variance(orbit_sum_estimate(log_f, tilted, n, 512, rng, new_counter()))
    run_check(checks, "tilted_reduces_weight_variance", rv_t < rv_u,
              f"Var(w)/E[w]^2 uniform={rv_u:.3f} tilted={rv_t:.3f} delta={DELTA_STRONG:g} n={n}")


def check_restoration(checks: list[dict]) -> None:
    log_f, _ = make_linear_target(N, delta=1.0)
    n, R = N // 2, 6000
    members = enumerate_orbit(N, n)
    lf = evaluate_log_f(log_f, members, new_counter())
    exact_p = np.exp(lf - lf.max())
    exact_p /= exact_p.sum()
    log_w = lf + np.log(len(members))          # uniform r_n = 1/K
    rng = np.random.default_rng(555)
    code = lambda z: (z.astype(np.int64) << np.arange(N)).sum(-1)  # noqa: E731
    index = {c: i for i, c in enumerate(code(members))}
    hits = np.bincount([index[code(restore_label(members, log_w, rng))] for _ in range(R)],
                       minlength=len(members)) / R
    tvd = _tvd(hits, exact_p)
    run_check(checks, "label_restoration_matches_f_over_F", tvd < 0.08,
              f"TVD={tvd:.4f} K={len(members)} R={R} delta=1")


def check_chain(checks, delta, proposal_kind, seed, n_steps, burn_in) -> None:
    log_f, _ = make_linear_target(N, delta=delta)
    exact = exact_distribution(log_f, N)
    prop = OrbitProposal(N) if proposal_kind == "uniform" else _tilted(log_f, seed + 100)
    res = orbit_pmh(log_f, N, prop, M, n_steps, burn_in, seed)
    met = empirical_metrics(res.labels, exact)
    ok = met.inclusion_max_err < 0.07 and met.count_tvd < 0.07 and met.label_tvd < 0.18
    run_check(checks, f"pmh_matches_exact_delta{delta:g}_{proposal_kind}", ok,
              f"incl_max_err={met.inclusion_max_err:.4f} count_tvd={met.count_tvd:.4f} "
              f"label_tvd={met.label_tvd:.4f} accept={res.accept_rate:.3f} steps={n_steps}")
    if delta == 1.0:
        same_n = res.counts[1:] == res.counts[:-1]
        retained = bool(np.all(res.log_F_hat[1:][same_n] == res.log_F_hat[:-1][same_n]))
        run_check(checks, "pmh_pool_retained_on_rejection", retained,
                  f"F_hat unchanged across all {int(same_n.sum())} rejected steps")


def check_budget_and_reproducibility(checks: list[dict]) -> None:
    log_f, _ = make_linear_target(N, delta=1.0)
    raised = False
    try:
        orbit_pmh(log_f, N, OrbitProposal(N), M, 100, 10, seed=0, max_evals=10 * M)
    except BudgetExceededError:
        raised = True
    run_check(checks, "budget_enforced", raised, "orbit_pmh raises BudgetExceededError at max_evals")
    r1 = orbit_pmh(log_f, N, OrbitProposal(N), M, 500, 100, seed=42)
    r2 = orbit_pmh(log_f, N, OrbitProposal(N), M, 500, 100, seed=42)
    run_check(checks, "reproducible_same_seed",
              np.array_equal(r1.labels, r2.labels) and np.array_equal(r1.log_F_hat, r2.log_F_hat),
              "identical output for identical seed")


# ---------------------------------------------------------------------------
# Symmetry-breaking sweep at matched evaluation budget
# ---------------------------------------------------------------------------


def _run_methods(delta: float, seed: int, budget: int) -> dict[str, dict]:
    log_f, grad_f = make_linear_target(N, delta=delta)
    exact = exact_distribution(log_f, N)
    out = {}

    def record(name, fn):
        counter = new_counter()
        t0 = time.perf_counter()
        res = fn(counter)
        out[name] = {"err": empirical_metrics(res.labels, exact).combined_err,
                     "wall": time.perf_counter() - t0, "evals": total_evals(counter),
                     "hamming": float(np.abs(np.diff(res.labels, axis=0)).sum(1).mean())}

    # Off-range count proposals cost no evaluation, so the orbit chain runs until
    # its evaluation budget is spent; burn-in is applied to the recorded draws.
    def orbit_run(c, prop, s):
        res = orbit_pmh(log_f, N, prop, M, budget, 0, s, counter=c, stop_evals=budget)
        res.labels = res.labels[int(BURN_FRAC * len(res.labels)):]
        return res

    record("orbit", lambda c: orbit_run(c, OrbitProposal(N), seed))
    record("tilted", lambda c: orbit_run(
        c, fit_tilted_proposal(log_f, N, PILOT_DRAWS, np.random.default_rng(seed + 7), c), seed + 1))

    sweeps = (budget - 1) // N
    record("gibbs", lambda c: labeled_gibbs(log_f, N, sweeps, int(BURN_FRAC * sweeps), seed + 2, counter=c))
    lbf_steps = (budget - 2) // 2
    record("lbf", lambda c: locally_balanced_flips(log_f, grad_f, N, lbf_steps,
                                                   int(BURN_FRAC * lbf_steps), seed + 3, counter=c))
    return out


def sweep() -> list[dict]:
    methods = ("orbit", "tilted", "gibbs", "lbf")
    rows = []
    print("\n--- sweep: mean combined_err over seeds at matched budget "
          f"({EVALS_PER_METHOD} evals/method, {SWEEP_SEEDS} seeds) ---")
    print("delta | orbit tilted gibbs lbf | wall o/t/g/l s | evals o/t/g/l | hamming/sample o/g/l "
          "| relvar u->t | dom_p n_eff")
    for di, delta in enumerate(DELTA_GRID):
        runs = [_run_methods(delta, 1000 * di + 10 * s, EVALS_PER_METHOD) for s in range(SWEEP_SEEDS)]
        row = {"delta": delta}
        for k in methods:
            for field in ("err", "wall", "evals", "hamming"):
                row[f"{k}_{field}"] = float(np.mean([r[k][field] for r in runs]))
            row[f"{k}_err_sd"] = float(np.std([r[k]["err"] for r in runs], ddof=1))
        log_f, _ = make_linear_target(N, delta=delta)
        rng = np.random.default_rng(91 + di)
        row["relvar_uniform"] = relative_weight_variance(
            orbit_sum_estimate(log_f, OrbitProposal(N), N // 2, 256, rng, new_counter()))
        row["relvar_tilted"] = relative_weight_variance(
            orbit_sum_estimate(log_f, _tilted(log_f, 93 + di), N // 2, 256, rng, new_counter()))
        exact = exact_distribution(log_f, N)
        row["dominant_p"], row["n_eff"] = exact.dominant_prob, exact.n_effective_labelings
        rows.append(row)
        print(f"{delta:5.2f} | " + " ".join(f"{row[k + '_err']:.3f}" for k in methods)
              + " | " + "/".join(f"{row[k + '_wall']:.2f}" for k in methods)
              + " | " + "/".join(f"{row[k + '_evals']:.0f}" for k in methods)
              + f" | {row['orbit_hamming']:.2f}/{row['gibbs_hamming']:.2f}/{row['lbf_hamming']:.2f}"
              + f" | {row['relvar_uniform']:.3f}->{row['relvar_tilted']:.3f}"
              + f" | {row['dominant_p']:.3f} {row['n_eff']:.1f}", flush=True)
    return rows


def crossover(rows: list[dict]) -> dict:
    """Deltas where an orbit variant beats both baselines; first loss after a win."""
    wins = [min(r["orbit_err"], r["tilted_err"]) < min(r["gibbs_err"], r["lbf_err"]) for r in rows]
    deltas = [r["delta"] for r in rows]
    cross = None
    for i in range(1, len(wins)):
        if wins[i - 1] and not wins[i]:
            cross = deltas[i]
            break
    beats_gibbs = [r["delta"] for r in rows if min(r["orbit_err"], r["tilted_err"]) < r["gibbs_err"]]
    return {"winning_deltas": [d for d, w in zip(deltas, wins) if w],
            "crossover": cross, "beats_gibbs_deltas": beats_gibbs}


# ---------------------------------------------------------------------------


def run_experiment(quick: bool = False) -> dict:
    checks: list[dict] = []
    steps, burn = (800, 200) if quick else (6000, 1000)
    check_partition(checks)
    check_exchangeable_zero_variance(checks)
    check_unbiased(checks)
    check_tilted_proposal(checks)
    check_restoration(checks)
    check_chain(checks, 0.0, "uniform", 1, steps, burn)
    check_chain(checks, 1.0, "uniform", 2, steps, burn)
    check_chain(checks, DELTA_STRONG, "tilted", 3, steps, burn)
    check_budget_and_reproducibility(checks)
    rows = sweep()
    return {"checks": checks, "rows": rows, "cross": crossover(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description="112_orbit_mass harness")
    ap.add_argument("--status", default="keep")
    ap.add_argument("--desc", "--notes", dest="notes", default="")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--quick", action="store_true", help="shorter exactness chains (not for results)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, quick=args.quick)
    except (BudgetExceededError, GateTimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0

    checks, rows, cross = res["checks"], res["rows"], res["cross"]
    n_pass = sum(c["passed"] for c in checks)
    gate_pass = n_pass == len(checks)
    by_delta = {r["delta"]: r for r in rows}
    r0, rs = by_delta[0.0], by_delta[DELTA_STRONG]
    summary = " ".join(f"d{r['delta']:g}:orb={r['orbit_err']:.3f}/til={r['tilted_err']:.3f}"
                       f"/gib={r['gibbs_err']:.3f}/lbf={r['lbf_err']:.3f}" for r in rows)
    print(f"\n{n_pass}/{len(checks)} checks passed; wall={wall:.2f}s")
    print(f"orbit beats both baselines at deltas: {cross['winning_deltas'] or 'none'}")
    print(f"orbit beats labeled Gibbs at deltas: {cross['beats_gibbs_deltas'] or 'none'}")
    print(f"win-then-lose crossover delta*: {cross['crossover'] if cross['crossover'] is not None else 'none in grid'}")
    print(f"held_in={-r0['tilted_err']:.6f} held_out={-rs['tilted_err']:.6f} "
          f"(lbf {-r0['lbf_err']:.6f} / {-rs['lbf_err']:.6f})")

    if not args.no_log:
        cfg = f"N={N} m={M} pilot={PILOT_DRAWS}/orbit evals={EVALS_PER_METHOD} seeds={SWEEP_SEEDS}"
        log_result("baseline", -r0["lbf_err"], -rs["lbf_err"], gate_pass, wall,
                   f"locally_balanced_flips (#12) at matched budget; delta 0 / {DELTA_STRONG:g} | {cfg} | {summary}")
        notes = (f"{args.notes} | orbit PMH tilted r_n; {cfg}; checks={n_pass}/{len(checks)}; "
                 f"wins_vs_both={cross['winning_deltas']}; crossover={cross['crossover']} | {summary}")
        log_result(args.status if gate_pass else "gate_fail", -r0["tilted_err"], -rs["tilted_err"],
                   gate_pass, wall, notes.strip(" |"))
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
