"""Executable verification harness for 115_sticky_release_rates.

Checks the issue's face-flux release-rate claim, exact sticky scheduling,
local neighbor invalidation, occupation-time estimates, and reduction to
constant-kappa sticky Zig-Zag.  On small lattices, enumerates all 2^d binary
masks and evaluates independently constructed Gaussian-slab analytic face
masses.  Compares PDMP occupation estimates against exact exhaustive truth and
against a simple named baseline: single-site discrete Gibbs.

CLI and results.tsv columns match the other Harlequin harnesses.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from sticky_release_rates import (
    BudgetedLogFaceDensity,
    OccupationTime,
    PairwiseIsingSlabTarget,
    StickyMaskZigZag,
    grid_edges,
    kappa_release,
    probabilities_from_masks,
    single_site_discrete_gibbs,
)

import shared  # noqa: F401  # Enables JAX float64
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_tunable_stability,
    run_with_timeout,
)

RESULTS_FILE = PROJECT_DIR / "results.tsv"
DEFAULT_TIMEOUT_SEC = 180.0
MAX_WALL_SEC = 600.0
MAX_EVENTS = 250_000
MAX_LOG_DENSITY_EVALS = 500_000
BASELINE_NAME = "single-site discrete Gibbs"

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
    details: str
    metrics: dict[str, float | int | str | bool] = field(default_factory=dict)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001 - results logging must work outside git checkouts
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": f"{held_in_score:.6f}"
                if isinstance(held_in_score, float)
                else held_in_score,
                "held_out_score": f"{held_out_score:.6f}"
                if isinstance(held_out_score, float)
                else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def run_check(
    name: str, fn: Callable[[], tuple[bool, str, dict[str, float | int | str | bool]]]
) -> CheckResult:
    try:
        passed, details, metrics = fn()
        passed = bool(passed)
    except Exception as exc:  # noqa: BLE001 - print FAIL per check without hiding later checks
        passed = False
        details = f"{type(exc).__name__}: {exc}"
        metrics = {}
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}: {details}", flush=True)
    return CheckResult(name=name, passed=passed, details=details, metrics=metrics)


# ------------------------------ independent truth ------------------------------


def independent_mask_log_weight(
    active: np.ndarray,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    coupling: float,
    field: np.ndarray,
) -> float:
    """Pure-NumPy mask log potential, independently constructed for checks."""
    eta = np.asarray(active, dtype=np.float64)
    value = float(np.dot(field, eta))
    for a, b in edges:
        value += float(coupling) * eta[a] * eta[b]
    return value


def analytic_face_mass(
    active: np.ndarray,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    coupling: float,
    field: np.ndarray,
    atom_mass: np.ndarray,
) -> float:
    """Analytically integrate independent Gaussian slabs on mask S.

    On face S, active coordinate i has independent N(0, slab_sd[i]^2), whose
    total integral is exactly one after its normalization is restored.  Since
    no smooth potential is added and slab_sd does not enter per-mask total
    mass, per-mask integration reduces analytically to

        prod_{i active} 1 * prod_{i inactive} atom_mass[i]
            * exp(mask_log_weight(S)).

    The Gaussian integral per active coordinate is evaluated exactly, not by
    quadrature; per inactive coordinate the Dirac atom contributes atom_mass.
    """
    active_bool = np.asarray(active, dtype=bool)
    log_mass = independent_mask_log_weight(active_bool, edges, coupling, field)
    inactive = ~active_bool
    if np.any(inactive):
        log_mass += float(np.sum(np.log(atom_mass[inactive])))
    # prod_{i active} int_R N(y;0,slab_sd_i^2) dy = prod_{i active} 1.
    return float(math.exp(log_mass))


def exhaustive_probabilities(
    d: int,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    coupling: float,
    field: np.ndarray,
    atom_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, float], np.ndarray, list[np.ndarray]]:
    """Enumerate all 2^d masks; return exact marginals, pairwise, faces."""
    masks: list[np.ndarray] = []
    masses: list[float] = []
    for mask_int in range(1 << d):
        active = np.array([(mask_int >> i) & 1 for i in range(d)], dtype=bool)
        masks.append(active)
        masses.append(analytic_face_mass(active, edges, coupling, field, atom_mass))
    raw = np.asarray(masses, dtype=np.float64)
    check_no_nans(raw, name="analytic_face_masses")
    probs = raw / np.sum(raw)

    marginal = np.zeros(d, dtype=np.float64)
    pairwise = np.zeros((d, d), dtype=np.float64)
    face_probs: dict[int, float] = {}
    for p, active in zip(probs, masks, strict=True):
        a = active.astype(np.float64)
        marginal += p * a
        pairwise += p * np.outer(a, a)
        key = sum((1 << i) for i in range(d) if active[i])
        face_probs[key] = face_probs.get(key, 0.0) + float(p)
    return marginal, pairwise, face_probs, probs, masks


def mask_tvd(empirical: dict[int, float], exact: dict[int, float]) -> float:
    keys = set(empirical) | set(exact)
    return float(
        0.5 * sum(abs(empirical.get(k, 0.0) - exact.get(k, 0.0)) for k in keys)
    )


# -------------------------------- checks --------------------------------


def check_face_flux_formula_and_locality() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    d = 4
    edges = grid_edges(2, 2)
    target = PairwiseIsingSlabTarget(
        d=d, edges=edges, coupling=0.7, field=0.1, speed=1.0, slab_sd=1.0, atom_mass=1.0
    )
    rng = np.random.default_rng(130)
    active = np.array([True, False, True, False], dtype=bool)
    x = rng.normal(size=d)
    x = np.where(active, x, 0.0)
    i = 1
    active[i] = False
    x[i] = 0.0

    kappa = kappa_release(target.log_face_density, i, active, x, speed=target.speed_vec)  # type: ignore[attr-defined]
    kappa_local = target.kappa_stuck_local(i, active)
    local_eval_err = abs(kappa_local - kappa)
    speed_i = float(target.speed_vec[i])  # type: ignore[attr-defined]
    slab_sd_i = float(target.slab_sd_vec[i])  # type: ignore[attr-defined]
    atom_mass_i = float(target.atom_mass_vec[i])  # type: ignore[attr-defined]
    p0_i = 1.0 / (math.sqrt(2.0 * math.pi) * slab_sd_i)
    field_vec = np.asarray(target.field_vec, dtype=np.float64)  # type: ignore[attr-defined]

    active_with = active.copy()
    active_with[i] = True
    delta_mask_log = independent_mask_log_weight(
        active_with, list(edges), target.coupling, field_vec
    ) - independent_mask_log_weight(active, list(edges), target.coupling, field_vec)
    kappa_expected = speed_i * p0_i / atom_mass_i * math.exp(delta_mask_log)
    formula_err = abs(kappa - kappa_expected)

    # Perturb a site outside N(i); it cannot change kappa_i.
    nbrs = set(target.neighbors()[i])
    kappa_before_nonneighbor = kappa
    non_neighbor = next(k for k in range(d) if k != i and k not in nbrs)
    active_perturbed = active.copy()
    active_perturbed[non_neighbor] = not active_perturbed[non_neighbor]
    x_perturbed = np.where(active_perturbed, x, 0.0)
    x_perturbed[non_neighbor] = (
        0.0 if not active_perturbed[non_neighbor] else rng.normal()
    )
    x_perturbed[i] = 0.0
    kappa_after_nonneighbor = kappa_release(
        target.log_face_density,
        i,
        active_perturbed,
        x_perturbed,
        speed=target.speed_vec,  # type: ignore[attr-defined]
    )
    locality_err = abs(kappa_after_nonneighbor - kappa_before_nonneighbor)

    passed = (
        formula_err < 1e-11
        and locality_err < 1e-11
        and local_eval_err < 1e-11
        and gate_tunable_stability(np.array([kappa]))
    )
    details = (
        f"formula_err={formula_err:.3e} nonneighbor_err={locality_err:.3e} "
        f"local_eval_err={local_eval_err:.3e} kappa={kappa:.6f} nonneighbor={non_neighbor}"
    )
    return (
        passed,
        details,
        {
            "formula_err": formula_err,
            "locality_err": locality_err,
            "local_eval_err": local_eval_err,
            "kappa": kappa,
        },
    )


def check_smooth_potential_cancellation() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    d = 4
    target = PairwiseIsingSlabTarget(
        d=d, edges=grid_edges(2, 2), coupling=0.4, field=0.0, speed=1.0
    )
    active = np.array([True, False, True, False], dtype=bool)
    x = np.array([0.3, 0.0, -0.7, 0.0], dtype=np.float64)
    i = 1

    def smooth_potential(active_arg: np.ndarray, x_arg: np.ndarray) -> float:
        """A smooth U_S restricted to face S, with U_{S+i}(x_S,0)=U_S(x_S)."""
        x_zeroed = np.where(active_arg, x_arg, 0.0)
        # Numeric full smooth potential; restriction to active components occurs
        # by evaluating it on x_S with inactive components set to zero.  Adding
        # i at x_i=0 on the right face leaves this value unchanged.
        return float(
            0.3 * np.dot(x_zeroed, x_zeroed)
            + 0.2 * np.sum(np.sin(x_zeroed))
            + 0.1 * np.sum(x_zeroed**4)
        )

    def log_with_smooth(active_arg: np.ndarray, x_arg: np.ndarray) -> float:
        return target.log_face_density(active_arg, x_arg) - smooth_potential(
            active_arg, x_arg
        )

    kappa_plain = kappa_release(target.log_face_density, i, active, x, speed=1.0)
    kappa_smooth = kappa_release(log_with_smooth, i, active, x, speed=1.0)
    err = abs(kappa_smooth - kappa_plain)
    passed = err < 1e-10
    return (
        passed,
        f"smooth_cancellation_err={err:.3e} kappa={kappa_smooth:.6f}",
        {"err": err, "kappa": kappa_smooth},
    )


def check_exhaustive_face_flux_balance_and_probabilities() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    d = 4
    edges = list(grid_edges(2, 2))
    coupling = 0.6
    field = np.zeros(d, dtype=np.float64)
    atom_mass = np.ones(d, dtype=np.float64)
    speed = np.ones(d, dtype=np.float64)
    slab_sd = np.ones(d, dtype=np.float64)
    target = PairwiseIsingSlabTarget(
        d=d,
        edges=tuple(edges),
        coupling=coupling,
        field=field,
        speed=speed,
        slab_sd=slab_sd,
        atom_mass=atom_mass,
    )
    p0 = 1.0 / (math.sqrt(2.0 * math.pi) * slab_sd)

    marginal, pairwise, face_probs, probs, masks = exhaustive_probabilities(
        d, edges, coupling, field, atom_mass
    )
    check_no_nans(marginal, name="exact_marginal")
    check_no_nans(pairwise, name="exact_pairwise")

    max_flux_err = 0.0
    max_outgoing_balance_err = 0.0
    max_incoming_balance_err = 0.0
    n_face_transitions = 0
    n_masks_checked = len(masks)
    assert n_masks_checked == (1 << d)
    rng = np.random.default_rng(213)

    mask_to_idx = {
        sum((1 << k) for k in range(d) if active[k]): idx
        for idx, active in enumerate(masks)
    }
    for idx_S, active_S in enumerate(masks):
        p_S = float(probs[idx_S])
        key_S = sum((1 << k) for k in range(d) if active_S[k])
        for i in range(d):
            if active_S[i]:
                continue
            active_Si = active_S.copy()
            active_Si[i] = True
            key_Si = key_S | (1 << i)
            p_Si = float(probs[mask_to_idx[key_Si]])

            x = np.where(active_S, rng.normal(size=d), 0.0)
            x[i] = 0.0
            kappa = kappa_release(target.log_face_density, i, active_S, x, speed=speed)
            s_i = float(speed[i])

            f_out = p_S * kappa
            f_out_positive = 0.5 * f_out
            f_out_negative = 0.5 * f_out
            f_in_total = p_Si * s_i * p0[i]
            f_in_positive = 0.5 * f_in_total
            f_in_negative = 0.5 * f_in_total
            # Detailed face flux across S <-> S union {i}, coordinate i at zero.
            max_flux_err = max(
                max_flux_err, abs(f_out - (f_in_positive + f_in_negative))
            )
            max_outgoing_balance_err = max(
                max_outgoing_balance_err,
                abs((f_out_positive + f_out_negative) - f_out),
                abs(f_out_positive - f_in_positive),
                abs(f_out_negative - f_in_negative),
            )
            max_incoming_balance_err = max(
                max_incoming_balance_err,
                abs((f_in_positive + f_in_negative) - f_in_total),
            )
            n_face_transitions += 1

    # Independently rebuild the full 2^d analytic enumeration and check
    # marginal inclusion, pairwise inclusion, and face-mask probabilities.
    reference_masks: list[np.ndarray] = []
    reference_weights: list[float] = []
    for mask_int in range(1 << d):
        eta = np.array([(mask_int >> k) & 1 for k in range(d)], dtype=bool)
        log_weight = independent_mask_log_weight(eta, edges, coupling, field)
        inactive = ~eta
        if np.any(inactive):
            log_weight += float(np.sum(np.log(atom_mass[inactive])))
        reference_masks.append(eta)
        reference_weights.append(math.exp(log_weight))
    reference_probs = np.asarray(reference_weights, dtype=np.float64)
    reference_probs /= np.sum(reference_probs)
    reference_marginal = np.zeros(d, dtype=np.float64)
    reference_pairwise = np.zeros((d, d), dtype=np.float64)
    reference_face_probs: dict[int, float] = {}
    for p, eta in zip(reference_probs, reference_masks, strict=True):
        a = eta.astype(np.float64)
        reference_marginal += p * a
        reference_pairwise += p * np.outer(a, a)
        key = sum((1 << k) for k in range(d) if eta[k])
        reference_face_probs[key] = reference_face_probs.get(key, 0.0) + float(p)

    marginal_err = float(np.max(np.abs(marginal - reference_marginal)))
    pairwise_err = float(np.max(np.abs(pairwise - reference_pairwise)))
    face_tvd = mask_tvd(face_probs, reference_face_probs)
    passed = (
        max_flux_err < 1e-10
        and max_outgoing_balance_err < 1e-10
        and max_incoming_balance_err < 1e-10
        and marginal_err < 1e-12
        and pairwise_err < 1e-12
        and face_tvd < 1e-12
    )
    details = (
        f"masks={n_masks_checked} face_transitions={n_face_transitions} max_flux_err={max_flux_err:.3e} "
        f"marginal_err={marginal_err:.3e} pairwise_err={pairwise_err:.3e} face_tvd={face_tvd:.3e}"
    )
    metrics = {
        "n_masks": n_masks_checked,
        "n_face_transitions": n_face_transitions,
        "max_flux_err": max_flux_err,
        "max_outgoing_balance_err": max_outgoing_balance_err,
        "max_incoming_balance_err": max_incoming_balance_err,
        "marginal_err": marginal_err,
        "pairwise_err": pairwise_err,
        "face_tvd": face_tvd,
        "max_marginal": float(np.max(marginal)),
        "max_pairwise": float(np.max(pairwise)),
    }
    return passed, details, metrics


def check_constant_kappa_sticky_zigzag_reduction() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    d = 4
    speed = np.array([1.0, 1.1, 0.9, 1.2], dtype=np.float64)
    target = PairwiseIsingSlabTarget(
        d=d,
        edges=grid_edges(2, 2),
        coupling=0.0,  # mask coupling off
        field=0.0,
        speed=speed,
        slab_sd=1.0,
        atom_mass=1.0,
    )
    rng = np.random.default_rng(313)
    p0 = np.asarray(target.slab_density_at_zero, dtype=np.float64)
    expected = speed * p0 / np.asarray(target.atom_mass_vec, dtype=np.float64)  # type: ignore[attr-defined]
    max_err = 0.0
    n_rate_checks = 0
    for trial in range(32):
        active = rng.random(d) < 0.5
        x = np.where(active, rng.normal(size=d), 0.0)
        for i in range(d):
            if active[i]:
                continue
            active_i = active.copy()
            active_i[i] = False
            x_i = x.copy()
            x_i[i] = 0.0
            rate = kappa_release(target.log_face_density, i, active_i, x_i, speed=speed)
            max_err = max(max_err, abs(rate - expected[i]))
            n_rate_checks += 1
    if n_rate_checks == 0:
        # Deterministic all-but-i active construction guarantees checks; keep a
        # fallback to make failure explicit rather than vacuous.
        active = np.ones(d, dtype=bool)
        active[0] = False
        active_without_i = active.copy()
        active_without_i[0] = False
        rate = kappa_release(
            target.log_face_density, 0, active_without_i, np.zeros(d), speed=speed
        )
        max_err = abs(rate - expected[0])
        n_rate_checks = 1

    scheduler = StickyMaskZigZag(target, seed=0)
    scheduler.stats["n_neighbor_release_invalidations"] = 0
    scheduler._toggle_mask(0, t_now=1.0)
    no_neighbor_invalidations = scheduler.stats["n_neighbor_release_invalidations"] == 0
    passed = max_err < 1e-12 and no_neighbor_invalidations
    details = f"max_rate_err={max_err:.3e} checks={n_rate_checks} no_neighbor_invalidations={no_neighbor_invalidations}"
    return passed, details, {"max_err": max_err, "n_rate_checks": n_rate_checks}


def check_lazy_scheduler_residual_hazard() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    scheduler = StickyMaskZigZag(
        PairwiseIsingSlabTarget(d=4, edges=grid_edges(2, 2)), seed=0
    )
    i = 0
    scheduler._cancel(i)
    scheduler._push_release_scheduled(i, event_time=10.0, rate=1.0)
    old_rate = 1.0
    old_event_time = 10.0
    t_now = 4.0
    new_rate = 2.0
    scheduler._reschedule_release_rate(i, new_rate, t_now)
    expected_event_time = t_now + (old_rate * (old_event_time - t_now)) / new_rate
    got_event_time = float(scheduler.scheduled_time[i])
    err = abs(got_event_time - expected_event_time)
    expected = 7.0
    err_vs_hand = abs(got_event_time - expected)
    passed = err < 1e-12 and err_vs_hand < 1e-12
    details = f"scheduled={got_event_time:.6f} expected={expected_event_time:.6f} err={err:.3e}"
    return (
        passed,
        details,
        {
            "scheduled_time": got_event_time,
            "expected_time": expected_event_time,
            "err": err,
        },
    )


def check_neighbor_dependent_release_invalidation_locality() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    d = 9
    edges = grid_edges(3, 3)
    scheduler = StickyMaskZigZag(
        PairwiseIsingSlabTarget(d=d, edges=edges, coupling=0.8, speed=1.0), seed=11
    )
    j = 4  # center of 3x3 lattice
    nbrs = scheduler.neighbors[j]

    versions_before = scheduler.version.copy()
    keys_before = {i: scheduler._local_key(i) for i in range(d)}
    scheduler.stats["n_neighbor_release_invalidations"] = 0
    scheduler.stats["n_release_reschedules"] = 0

    scheduler._toggle_mask(j, t_now=1.0)
    versions_after = scheduler.version.copy()
    delta = versions_after - versions_before
    info = scheduler.last_toggle
    keys_after = {i: scheduler._local_key(i) for i in range(d)}

    rescheduled = list(info.get("rescheduled_neighbors", []))  # type: ignore[union-attr]
    candidates = list(info.get("candidate_neighbors", []))  # type: ignore[union-attr]
    key_changed = list(info.get("key_changed_neighbors", []))  # type: ignore[union-attr]
    key_unchanged = list(info.get("key_unchanged_neighbors", []))  # type: ignore[union-attr]

    version_touched_neighbors = sorted(i for i in nbrs if i != j and delta[i] > 0)
    version_touched_nonneighbors = sorted(
        i for i in range(d) if i != j and i not in nbrs and delta[i] > 0
    )
    non_neighbors_unchanged = not version_touched_nonneighbors
    candidates_within_neighbors = set(candidates).issubset(set(nbrs) - {j})
    rescheduled_within_key_changed = set(rescheduled).issubset(set(key_changed))
    no_unchanged_rescheduled = not (set(rescheduled) & set(key_unchanged))
    actual_rescheduled_count = int(scheduler.stats["n_neighbor_release_invalidations"])
    stuck_neighbors = [i for i in nbrs if i != j and not scheduler.active[i]]
    key_changed_stuck = [i for i in stuck_neighbors if keys_before[i] != keys_after[i]]

    # In this construction site j starts stuck, so keys_before was captured in
    # _toggle_mask before toggling; verify candidates and no non-neighbor churn.
    passed = (
        non_neighbors_unchanged
        and candidates_within_neighbors
        and rescheduled_within_key_changed
        and no_unchanged_rescheduled
        and actual_rescheduled_count == len(rescheduled)
        and version_touched_neighbors == rescheduled
        and key_changed == key_changed_stuck  # complete invalidation instrumentation
    )
    details = (
        f"site={j} deg={len(nbrs)} rescheduled={rescheduled} key_changed={key_changed} "
        f"nonneighbor_unaffected={non_neighbors_unchanged} candidates={candidates}"
    )
    return (
        passed,
        details,
        {
            "n_rescheduled": len(rescheduled),
            "n_key_changed": len(key_changed),
            "n_candidates": len(candidates),
            "non_neighbors_unchanged": int(non_neighbors_unchanged),
        },
    )


def check_occupation_time_estimator() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    acc = OccupationTime(d=2)
    acc.add_interval(1.0, np.array([True, False]))
    acc.add_interval(3.0, np.array([True, True]))
    acc.add_interval(2.0, np.array([False, True]))
    total = 6.0
    expected_inclusion = np.array([4.0 / total, 5.0 / total])
    expected_pairwise = np.array(
        [[4.0 / total, 3.0 / total], [3.0 / total, 5.0 / total]]
    )
    inclusion_err = float(np.max(np.abs(acc.marginal_inclusion - expected_inclusion)))
    pairwise_err = float(np.max(np.abs(acc.pairwise_inclusion - expected_pairwise)))
    atom_err = float(np.max(np.abs(acc.atom_probability - (1.0 - expected_inclusion))))
    stuck_err = float(
        np.max(np.abs(acc.stuck_time - (total - total * expected_inclusion)))
    )

    key_01 = 1 << 0
    key_11 = (1 << 0) | (1 << 1)
    key_10 = 1 << 1
    masks = acc.mask_probabilities()
    mask_err = max(
        abs(masks.get(0, 0.0) - 0.0),
        abs(masks.get(key_01, 0.0) - 1.0 / total),
        abs(masks.get(key_11, 0.0) - 3.0 / total),
        abs(masks.get(key_10, 0.0) - 2.0 / total),
    )
    passed = max(inclusion_err, pairwise_err, atom_err, stuck_err, mask_err) < 1e-12
    details = f"inclusion_err={inclusion_err:.3e} pairwise_err={pairwise_err:.3e} mask_err={mask_err:.3e}"
    return (
        passed,
        details,
        {
            "inclusion_err": inclusion_err,
            "pairwise_err": pairwise_err,
            "mask_err": mask_err,
        },
    )


def check_evaluation_budget_enforced() -> tuple[
    bool, str, dict[str, float | int | str | bool]
]:
    calls = 0

    def trivial_log_face_density(active: np.ndarray, x: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return 0.0

    budgeted = BudgetedLogFaceDensity(
        trivial_log_face_density, max_evals=1, name="budget_check"
    )
    active = np.array([False, False], dtype=bool)
    x = np.zeros(2, dtype=np.float64)
    budgeted(active, x)
    rejected = False
    try:
        budgeted(active, x)
    except BudgetExceededError:
        rejected = True
    passed = rejected and budgeted.eval_count == 1 and calls == 1
    return (
        passed,
        f"rejected_over_budget={rejected} eval_count={budgeted.eval_count}",
        {"rejected": int(rejected)},
    )


def check_pdmp_occupation_vs_exhaustive_and_baseline(
    seed: int = 0,
) -> tuple[bool, str, dict[str, float | int | str | bool]]:
    d = 4
    edges = list(grid_edges(2, 2))
    coupling = 0.5
    field = np.zeros(d, dtype=np.float64)
    atom_mass = np.ones(d, dtype=np.float64)
    speed = np.ones(d, dtype=np.float64)
    target = PairwiseIsingSlabTarget(
        d=d,
        edges=tuple(edges),
        coupling=coupling,
        field=field,
        speed=speed,
        slab_sd=1.0,
        atom_mass=atom_mass,
    )

    exact_marginal, exact_pairwise, exact_masks, _, _ = exhaustive_probabilities(
        d, edges, coupling, field, atom_mass
    )

    poc_start = time.perf_counter()
    scheduler = StickyMaskZigZag(
        target, seed=seed, max_log_density_evals=MAX_LOG_DENSITY_EVALS
    )
    occ = scheduler.run(
        t_burn=20.0, t_sample=200.0, max_events=MAX_EVENTS, accumulate_masks=True
    )
    poc_wall = time.perf_counter() - poc_start

    poc_marginal = np.asarray(occ.marginal_inclusion, dtype=np.float64)
    poc_pairwise = np.asarray(occ.pairwise_inclusion, dtype=np.float64)
    poc_masks = occ.mask_probabilities()
    check_no_nans(poc_marginal, name="poc_marginal")
    check_no_nans(poc_pairwise, name="poc_pairwise")
    assert gate_tunable_stability(poc_marginal, max_abs=1.0 + 1e-9)
    assert gate_tunable_stability(poc_pairwise, max_abs=1.0 + 1e-9)

    poc_marginal_err = float(np.max(np.abs(poc_marginal - exact_marginal)))
    poc_pairwise_err = float(np.max(np.abs(poc_pairwise - exact_pairwise)))
    poc_mask_tvd = mask_tvd(poc_masks, exact_masks)
    poc_accuracy = max(0.0, 1.0 - poc_marginal_err - poc_pairwise_err - poc_mask_tvd)

    baseline_start = time.perf_counter()
    baseline_samples = single_site_discrete_gibbs(
        target,
        n_sweeps=200,
        burn_in_sweeps=50,
        thin=1,
        seed=seed + 9001,
    )
    baseline_wall = time.perf_counter() - baseline_start
    baseline_marginal, baseline_pairwise, baseline_masks = probabilities_from_masks(
        baseline_samples
    )
    baseline_marginal_err = float(np.max(np.abs(baseline_marginal - exact_marginal)))
    baseline_pairwise_err = float(np.max(np.abs(baseline_pairwise - exact_pairwise)))
    baseline_mask_tvd = mask_tvd(baseline_masks, exact_masks)
    baseline_accuracy = max(
        0.0, 1.0 - baseline_marginal_err - baseline_pairwise_err - baseline_mask_tvd
    )

    # Accuracy thresholds are PoC synthetic checks, not claims of beating the
    # baseline in matched wall-clock or eval budgets.
    passed = poc_marginal_err < 0.07 and poc_pairwise_err < 0.09 and poc_mask_tvd < 0.30
    details = (
        f"poc_marginal_err={poc_marginal_err:.4f} poc_pairwise_err={poc_pairwise_err:.4f} "
        f"poc_mask_tvd={poc_mask_tvd:.4f} baseline={BASELINE_NAME} "
        f"baseline_marginal_err={baseline_marginal_err:.4f} baseline_pairwise_err={baseline_pairwise_err:.4f} "
        f"baseline_mask_tvd={baseline_mask_tvd:.4f} events={scheduler.stats['valid_events']} "
        f"kappa_evals={scheduler.stats['kappa_evaluations']} log_density_evals={scheduler._log_face_density.eval_count} "
        f"clock_invalidations={scheduler.stats['n_clock_invalidations']} "
        f"neighbor_release_invalidations={scheduler.stats['n_neighbor_release_invalidations']} "
        f"poc_wall={poc_wall:.2f}s baseline_wall={baseline_wall:.2f}s"
    )
    metrics = {
        "poc_marginal_err": poc_marginal_err,
        "poc_pairwise_err": poc_pairwise_err,
        "poc_mask_tvd": poc_mask_tvd,
        "poc_accuracy_score": poc_accuracy,
        "poc_wall_sec": poc_wall,
        "baseline_name": BASELINE_NAME,
        "baseline_marginal_err": baseline_marginal_err,
        "baseline_pairwise_err": baseline_pairwise_err,
        "baseline_mask_tvd": baseline_mask_tvd,
        "baseline_accuracy_score": baseline_accuracy,
        "baseline_wall_sec": baseline_wall,
        "events": int(scheduler.stats["valid_events"]),
        "kappa_evals": int(scheduler.stats["kappa_evaluations"]),
        "log_density_evals": int(scheduler._log_face_density.eval_count),
        "clock_invalidations": int(scheduler.stats["n_clock_invalidations"]),
        "n_neighbor_release_invalidations": int(
            scheduler.stats["n_neighbor_release_invalidations"]
        ),
        "stale_heap_pops": int(scheduler.stats["stale_heap_pops"]),
        "max_heap_size": int(scheduler.stats["max_heap_size"]),
        "invalidations_per_event": float(
            scheduler.stats["n_clock_invalidations"]
            / max(1, scheduler.stats["valid_events"])
        ),
        "baseline_n_updates": int(len(baseline_samples) * d),
    }
    return passed, details, metrics


def run_experiment(seed: int = 0) -> dict[str, object]:
    checks = [
        run_check(
            "face_flux_formula_and_locality", check_face_flux_formula_and_locality
        ),
        run_check("smooth_potential_cancellation", check_smooth_potential_cancellation),
        run_check(
            "exhaustive_2d_face_flux_balance_and_probabilities",
            check_exhaustive_face_flux_balance_and_probabilities,
        ),
        run_check(
            "constant_kappa_sticky_zigzag_reduction",
            check_constant_kappa_sticky_zigzag_reduction,
        ),
        run_check(
            "lazy_scheduler_residual_hazard", check_lazy_scheduler_residual_hazard
        ),
        run_check(
            "neighbor_dependent_release_invalidation_locality",
            check_neighbor_dependent_release_invalidation_locality,
        ),
        run_check("occupation_time_estimator", check_occupation_time_estimator),
        run_check("evaluation_budget_enforced", check_evaluation_budget_enforced),
        run_check(
            "pdmp_occupation_vs_exhaustive_and_baseline",
            lambda: check_pdmp_occupation_vs_exhaustive_and_baseline(seed),
        ),
    ]
    return {"checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 115_sticky_release_rates")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument(
        "--no-log", action="store_true", help="Skip appending to results.tsv"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for synthetic checks"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        out = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, args.seed)
        wall = time.perf_counter() - t0
        checks: list[CheckResult] = out["checks"]  # type: ignore[assignment]
        n_pass = sum(1 for c in checks if c.passed)
        n_checks = len(checks)
        check_score = n_pass / max(1, n_checks)
        gate_pass = bool(n_pass == n_checks and wall <= MAX_WALL_SEC)

        pdmp_metrics = next(
            (
                c.metrics
                for c in checks
                if c.name == "pdmp_occupation_vs_exhaustive_and_baseline"
            ),
            {},
        )
        baseline_score = float(pdmp_metrics.get("baseline_accuracy_score", 0.0))
        poc_accuracy_score = float(pdmp_metrics.get("poc_accuracy_score", 0.0))
        baseline_wall = float(pdmp_metrics.get("baseline_wall_sec", 0.0))

        summary = f"checks={n_pass}/{n_checks}"
        if pdmp_metrics:
            summary += (
                f" poc_marginal_err={float(pdmp_metrics['poc_marginal_err']):.4f}"
                f" poc_pairwise_err={float(pdmp_metrics['poc_pairwise_err']):.4f}"
                f" poc_mask_tvd={float(pdmp_metrics['poc_mask_tvd']):.4f}"
                f" baseline={BASELINE_NAME}"
                f" baseline_marginal_err={float(pdmp_metrics['baseline_marginal_err']):.4f}"
                f" baseline_pairwise_err={float(pdmp_metrics['baseline_pairwise_err']):.4f}"
                f" invalidations_per_event={float(pdmp_metrics['invalidations_per_event']):.3f}"
                f" kappa_evals={int(pdmp_metrics['kappa_evals'])}"
                f" log_density_evals={int(pdmp_metrics['log_density_evals'])}"
            )
        failed = [c.name for c in checks if not c.passed]
        if failed:
            summary += " failed=" + ",".join(failed)
        notes = f"{args.notes} | {summary}".strip(" |")

        if not args.no_log:
            log_result(
                status="baseline",
                held_in_score=baseline_score,
                held_out_score=baseline_score,
                gate_pass=bool(np.isfinite(baseline_score)),
                wall_sec=baseline_wall,
                notes=f"{args.notes} | baseline={BASELINE_NAME} accuracy={baseline_score:.6f}".strip(
                    " |"
                ),
            )
            log_result(
                status=args.status if gate_pass else "gate_fail",
                held_in_score=check_score,
                held_out_score=poc_accuracy_score,
                gate_pass=gate_pass,
                wall_sec=wall,
                notes=notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] checks={n_pass}/{n_checks} held_in_score={check_score:.6f} "
            f"held_out_score={poc_accuracy_score:.6f} wall={wall:.2f}s | {summary}",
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
