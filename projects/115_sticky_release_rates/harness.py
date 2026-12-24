"""Verification harness for 115_sticky_release_rates.

Ground truth is built here, independently of the sampler: the slabs integrate
to one, so face S has total mass prod_{i not in S} A_i * exp(mask potential),
and enumerating all 2^d masks gives exact inclusion probabilities.  All checks
use unequal speeds, slab scales, atom masses and fields, so a dropped factor
cannot hide behind a unit parameter.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sticky_release_rates import (  # noqa: E402
    OccupationTime,
    PairwiseIsingSlabTarget,
    StickyMaskZigZag,
    grid_edges,
    kappa_release,
    probabilities_from_masks,
    single_site_gibbs,
)

import shared  # noqa: E402,F401  # Enables JAX float64
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 540.0
MAX_WALL_SEC = 600.0
MAX_EVENTS = 2_000_000
BASELINE_NAME = "single-site Gibbs on collapsed masks (matched wall-clock)"
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score", "gate_pass", "wall_sec", "notes"]

# Heterogeneous 2x2 lattice used by the flux and sampling checks.
D = 4
EDGES = grid_edges(2, 2)
SPEED = np.array([0.5, 1.0, 2.0, 1.5])
SLAB_SD = np.array([1.0, 0.5, 2.0, 1.3])
ATOM = np.array([1.0, 2.0, 0.5, 1.5])
FIELD = np.array([0.3, -0.2, 0.0, 0.1])
COUPLING = 0.6
# Sampling run and accuracy thresholds (several Monte Carlo SEs at T_SAMPLE; the old
# speed-1 flip time missed them by 2-20x in a T=5000 trial).
T_BURN, T_SAMPLE = 200.0, 60_000.0
MAX_MARGINAL_ERR, MAX_PAIRWISE_ERR, MAX_MASK_TVD, MAX_X2_REL_ERR = 0.02, 0.02, 0.04, 0.05

Metrics = dict[str, float | int | str]


def make_target(coupling: float = COUPLING, field: np.ndarray = FIELD, edges=EDGES) -> PairwiseIsingSlabTarget:
    return PairwiseIsingSlabTarget(
        d=D, edges=edges, coupling=coupling, field=field, slab_sd=SLAB_SD, atom_mass=ATOM, speed=SPEED
    )


def exact_mask_probabilities(coupling: float, field: np.ndarray) -> dict[int, float]:
    """P(mask) by enumeration: prod_{inactive} A_i * exp(h.eta + J sum_edges eta_a eta_b)."""
    weights = {}
    for key in range(1 << D):
        eta = [(key >> i) & 1 for i in range(D)]
        log_w = sum(field[i] * eta[i] + (0.0 if eta[i] else math.log(ATOM[i])) for i in range(D))
        log_w += coupling * sum(eta[a] * eta[b] for a, b in EDGES)
        weights[key] = math.exp(log_w)
    z = sum(weights.values())
    return {k: w / z for k, w in weights.items()}


def moments_from_masks(probs: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    marginal, pairwise = np.zeros(D), np.zeros((D, D))
    for key, p in probs.items():
        eta = np.array([(key >> i) & 1 for i in range(D)], dtype=float)
        marginal += p * eta
        pairwise += p * np.outer(eta, eta)
    return marginal, pairwise


def tvd(a: dict[int, float], b: dict[int, float]) -> float:
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


# ----------------------------------------------------------------- checks


def check_release_rate_formula() -> tuple[bool, str, Metrics]:
    """kappa_release on a density with a coupled smooth term vs the hand closed form."""
    target = make_target()
    q = np.array([[1.0, 0.3, 0.0, 0.2], [0.3, 1.5, 0.4, 0.0], [0.0, 0.4, 0.8, 0.1], [0.2, 0.0, 0.1, 1.2]])

    def log_f(active, x):  # coupled smooth potential restricted to the face
        xs = np.where(active, x, 0.0)
        return target.log_face_density(active, x) - 0.5 * xs @ q @ xs - 0.1 * np.sum(np.sin(xs))

    rng = np.random.default_rng(1)
    err_closed = err_local = err_nonnbr = 0.0
    n = 0
    for _ in range(50):
        active = rng.random(D) < 0.5
        x = np.where(active, rng.normal(size=D), 0.0)
        for i in np.flatnonzero(~active):
            k = kappa_release(log_f, i, active, x, speed=SPEED)
            n_act = sum(active[b if a == i else a] for a, b in EDGES if i in (a, b))
            closed = SPEED[i] / (math.sqrt(2 * math.pi) * SLAB_SD[i] * ATOM[i]) * math.exp(FIELD[i] + COUPLING * n_act)
            err_closed = max(err_closed, abs(k / closed - 1.0))
            err_local = max(err_local, abs(target.kappa_local(i, active) / closed - 1.0))
            # Flip the diagonal site (never a neighbour on the 2x2 grid) and move every active x.
            flipped = active.copy()
            flipped[3 - i] = not flipped[3 - i]
            x2 = np.where(flipped, x + rng.normal(size=D), 0.0)
            err_nonnbr = max(err_nonnbr, abs(kappa_release(log_f, i, flipped, x2, speed=SPEED) / k - 1.0))
            n += 1
    passed = n > 0 and max(err_closed, err_local, err_nonnbr) < 1e-10
    return passed, f"cases={n} closed_form_rel_err={err_closed:.2e} local_rel_err={err_local:.2e} non_neighbor_rel_err={err_nonnbr:.2e}", {}


def check_face_flux_balance() -> tuple[bool, str, Metrics]:
    """For every face S and i not in S: P_S kappa_i = P_{S+i} s_i p_i(0) against enumeration."""
    target = make_target()
    probs = exact_mask_probabilities(COUPLING, FIELD)
    p0 = 1.0 / (math.sqrt(2 * math.pi) * SLAB_SD)
    rng = np.random.default_rng(2)
    worst = 0.0
    n = 0
    for key, p_s in probs.items():
        active = np.array([(key >> i) & 1 for i in range(D)], dtype=bool)
        x = np.where(active, rng.normal(size=D), 0.0)
        for i in np.flatnonzero(~active):
            out_flux = p_s * kappa_release(target.log_face_density, i, active, x, speed=SPEED)
            in_flux = probs[key | (1 << i)] * SPEED[i] * p0[i]  # both incoming signs, half each
            worst = max(worst, abs(out_flux / in_flux - 1.0))
            n += 1
    return n == D * 2 ** (D - 1) and worst < 1e-10, f"face_transitions={n} max_rel_flux_err={worst:.2e}", {}


def check_residual_hazard() -> tuple[bool, str, Metrics]:
    """Rate 1 -> 2 at t=4 for a clock due at t=10 must move it to t=7."""
    s = StickyMaskZigZag(make_target(), seed=0)
    s.release_rate[0], s.event_time[0], s.t = 1.0, 10.0, 4.0
    s._rescale_release(0, 2.0)
    top = [e for e in s.heap if e.site == 0 and e.version == s.version[0]]
    ok = len(top) == 1 and abs(top[0].time - 7.0) < 1e-12
    return ok, f"new_event_time={top[0].time if top else 'missing'} expected=7", {}


def check_local_invalidation() -> tuple[bool, str, Metrics]:
    """3x3 lattice: toggling the centre touches only its stuck neighbours, and all cached rates stay exact."""
    target = PairwiseIsingSlabTarget(d=9, edges=grid_edges(3, 3), coupling=0.8, speed=1.7, slab_sd=0.7, atom_mass=1.3)
    s = StickyMaskZigZag(target, seed=3)
    s.set_active(0, True)  # corner active, so the centre's neighbours differ in degree of activity
    before = s.version.copy()
    rescaled = s.set_active(4, True)
    touched = sorted(int(i) for i in np.flatnonzero(s.version != before) if i != 4)
    expected = [i for i in target.neighbors[4] if not s.active[i]]
    stale = max(abs(s.release_rate[i] / target.kappa_local(i, s.active) - 1.0) for i in np.flatnonzero(~s.active))
    zero_j = PairwiseIsingSlabTarget(d=9, edges=grid_edges(3, 3), coupling=0.0, speed=1.7)
    s0 = StickyMaskZigZag(zero_j, seed=3)
    rescaled_j0 = s0.set_active(4, True)
    ok = touched == expected and sorted(rescaled) == expected and stale < 1e-12 and rescaled_j0 == []
    return ok, f"rescaled={sorted(rescaled)} touched={touched} expected={expected} max_cached_rate_err={stale:.1e} rescaled_at_J0={rescaled_j0}", {}


def check_occupation_estimator() -> tuple[bool, str, Metrics]:
    acc = OccupationTime(d=2)
    acc.add_interval(1.0, np.array([True, False]), np.array([0.0, 0.0]), np.array([2.0, 0.0]))  # int (2t)^2 = 4/3
    acc.add_interval(3.0, np.array([True, True]), np.array([2.0, 0.0]), np.array([0.0, -1.0]))  # 12 ; 9
    acc.add_interval(2.0, np.array([False, True]), np.array([0.0, -3.0]), np.array([0.0, 1.0]))  # 0 ; int(-3+t)^2 = 26/3
    errs = [
        np.abs(acc.marginal_inclusion - [4 / 6, 5 / 6]).max(),
        np.abs(acc.pairwise_inclusion - [[4 / 6, 3 / 6], [3 / 6, 5 / 6]]).max(),
        tvd(acc.mask_probabilities(), {1: 1 / 6, 3: 3 / 6, 2: 2 / 6}),
        np.abs(acc.active_second_moment - [(4 / 3 + 12) / 4, (9 + 26 / 3) / 5]).max(),
    ]
    return max(errs) < 1e-12, f"max_err={max(errs):.1e}", {}


def check_event_budget() -> tuple[bool, str, Metrics]:
    try:
        StickyMaskZigZag(make_target(), seed=0).run(0.0, 1e6, max_events=10)
    except BudgetExceededError:
        return True, "BudgetExceededError raised at 10 events", {}
    return False, "event budget not enforced", {}


def _sampling_errors(occ: OccupationTime, probs: dict[int, float]) -> Metrics:
    marginal, pairwise = moments_from_masks(probs)
    check_no_nans(occ.marginal_inclusion, name="marginal")
    return {
        "marginal_err": float(np.abs(occ.marginal_inclusion - marginal).max()),
        "pairwise_err": float(np.abs(occ.pairwise_inclusion - pairwise).max()),
        "mask_tvd": tvd(occ.mask_probabilities(), probs),
        "x2_rel_err": float(np.abs(occ.active_second_moment / SLAB_SD**2 - 1.0).max()),
    }


def _within_thresholds(m: Metrics) -> bool:
    return (
        m["marginal_err"] < MAX_MARGINAL_ERR
        and m["pairwise_err"] < MAX_PAIRWISE_ERR
        and m["mask_tvd"] < MAX_MASK_TVD
        and m["x2_rel_err"] < MAX_X2_REL_ERR
    )


def check_constant_kappa_reduction(seed: int) -> tuple[bool, str, Metrics]:
    """J = 0, h = 0: rates constant s_i p_i(0)/A_i, no neighbour rescales, P(active_i) = 1/(1+A_i)."""
    zero = np.zeros(D)
    target = make_target(coupling=0.0, field=zero)
    s = StickyMaskZigZag(target, seed=seed + 100)
    occ = s.run(T_BURN, T_SAMPLE, MAX_EVENTS)
    m = _sampling_errors(occ, exact_mask_probabilities(0.0, zero))
    closed = SPEED / (math.sqrt(2 * math.pi) * SLAB_SD * ATOM)
    rate_err = max(abs(target.kappa_local(i, np.ones(D, bool) ^ (np.arange(D) == i)) / closed[i] - 1) for i in range(D))
    ok = _within_thresholds(m) and s.stats["neighbor_rescales"] == 0 and rate_err < 1e-12
    detail = (
        f"rate_rel_err={rate_err:.1e} neighbor_rescales={s.stats['neighbor_rescales']} "
        + " ".join(f"{k}={v:.4f}" for k, v in m.items())
    )
    return ok, detail, m


def check_sampling_vs_exhaustive(seed: int) -> tuple[bool, str, Metrics]:
    """Ising-coupled run vs exact enumeration; baseline Gibbs gets the same wall-clock."""
    probs = exact_mask_probabilities(COUPLING, FIELD)
    target = make_target()
    t0 = time.perf_counter()
    s = StickyMaskZigZag(target, seed=seed)
    occ = s.run(T_BURN, T_SAMPLE, MAX_EVENTS)
    poc_wall = time.perf_counter() - t0
    m = _sampling_errors(occ, probs)

    masks = single_site_gibbs(target, max_wall_sec=poc_wall, seed=seed + 9001)
    b_marg, b_pair, b_masks = probabilities_from_masks(masks)
    marginal, pairwise = moments_from_masks(probs)
    b = {
        "marginal_err": float(np.abs(b_marg - marginal).max()),
        "pairwise_err": float(np.abs(b_pair - pairwise).max()),
        "mask_tvd": tvd(b_masks, probs),
    }
    m.update(
        poc_score=max(0.0, 1.0 - m["marginal_err"] - m["pairwise_err"] - m["mask_tvd"]),
        baseline_score=max(0.0, 1.0 - b["marginal_err"] - b["pairwise_err"] - b["mask_tvd"]),
        poc_wall=poc_wall,
        events=s.stats["events"],
        neighbor_rescales_per_event=s.stats["neighbor_rescales"] / max(1, s.stats["events"]),
        stale_pops=s.stats["stale_pops"],
        max_heap=s.stats["max_heap"],
        baseline_sweeps=len(masks),
        **{f"baseline_{k}": v for k, v in b.items()},
    )
    detail = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())
    return _within_thresholds(m), detail, m


# ----------------------------------------------------------------- driver


def run_check(name: str, fn: Callable[[], tuple[bool, str, Metrics]]) -> tuple[str, bool, Metrics]:
    try:
        passed, details, metrics = fn()
    except Exception as exc:  # noqa: BLE001 - report each check separately
        passed, details, metrics = False, f"{type(exc).__name__}: {exc}", {}
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}", flush=True)
    return name, bool(passed), metrics


def run_experiment(seed: int) -> list[tuple[str, bool, Metrics]]:
    return [
        run_check("release_rate_formula", check_release_rate_formula),
        run_check("face_flux_balance_exhaustive", check_face_flux_balance),
        run_check("residual_hazard_rescale", check_residual_hazard),
        run_check("local_invalidation", check_local_invalidation),
        run_check("occupation_time_estimator", check_occupation_estimator),
        run_check("event_budget", check_event_budget),
        run_check("constant_kappa_reduction", lambda: check_constant_kappa_reduction(seed)),
        run_check("sampling_vs_exhaustive", lambda: check_sampling_vs_exhaustive(seed)),
    ]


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
    parser = argparse.ArgumentParser(description="Evaluate 115_sticky_release_rates")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        checks = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, args.seed)
    except (TimeoutError, BudgetExceededError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0
    n_pass = sum(p for _, p, _ in checks)
    gate_pass = n_pass == len(checks) and wall <= MAX_WALL_SEC
    m = checks[-1][2]
    poc_score = float(m.get("poc_score", 0.0))
    base_score = float(m.get("baseline_score", 0.0))
    failed = [n for n, p, _ in checks if not p]
    summary = f"checks={n_pass}/{len(checks)}"
    if m:
        summary += (
            f" marginal_err={m['marginal_err']:.4f} pairwise_err={m['pairwise_err']:.4f} mask_tvd={m['mask_tvd']:.4f}"
            f" x2_rel_err={m['x2_rel_err']:.4f} events={m['events']} poc_wall={m['poc_wall']:.1f}s"
            f" | baseline marginal_err={m['baseline_marginal_err']:.4f} pairwise_err={m['baseline_pairwise_err']:.4f}"
            f" mask_tvd={m['baseline_mask_tvd']:.4f} sweeps={m['baseline_sweeps']}"
        )
    if failed:
        summary += " failed=" + ",".join(failed)
    if not args.no_log:
        log_result("baseline", base_score, base_score, True, float(m.get("poc_wall", 0.0)), f"{args.notes} | {BASELINE_NAME}".strip(" |"))
        log_result(args.status if gate_pass else "gate_fail", n_pass / len(checks), poc_score, gate_pass, wall, f"{args.notes} | {summary}".strip(" |"))
    print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in={n_pass / len(checks):.4f} held_out={poc_score:.6f} wall={wall:.1f}s | {summary}")
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
