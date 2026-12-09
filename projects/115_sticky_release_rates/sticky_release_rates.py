"""Sticky release rates for interacting inclusion indicators.

Sparse sticky Zig-Zag on mixed face measures.  Coordinates are either *stuck*
at zero (inactive) or move on an active face.  Stuck coordinate ``i`` has a
Poisson release clock with rate

    kappa_i(x_S) = s_i * f_{S union {i}}(x_S, 0) / f_S(x_S),

where ``S`` is the active set, ``i not in S`` and ``x_S`` are the active
coordinates.  Inactive coordinates other than ``i`` remain at zero.  Release
orientation is symmetric two-sided: v_i = +1 or -1 with equal probability.

The scheduler implemented here tracks *release clocks* for stuck sites in a
lazy heap.  When site ``j`` sticks or unsticks, only stuck neighbors of ``j``
can have a changed local neighborhood; their release clocks are rescheduled.
Stale heap entries are invalidated lazily with per-site version counters.

The full PDMP verification sampler in this file implements a separable Gaussian
slab plus finite-range pairwise Ising inclusion mask.  On each face the active
coordinate i has x_i ~ N(0, slab_sd[i]^2), independently across active sites;
inactive coordinates contribute atom mass at zero.  The smooth active-face
events are implemented for this separable Gaussian case.  The release-rate
formula itself accepts an arbitrary ``log_face_density`` callback.

Float64 is enabled by importing ``shared``.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Enables JAX float64
from shared.gates import BudgetExceededError, check_no_nans

LogFaceDensity = Callable[[np.ndarray, np.ndarray], float]


def _as_float_vector(value: float | np.ndarray, d: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(d, float(arr), dtype=np.float64)
    if arr.shape != (d,):
        raise ValueError(f"{name} must be a scalar or shape ({d},), got {arr.shape}")
    check_no_nans(arr, name=name)
    return arr.copy()


def _mask_key(active: np.ndarray) -> int:
    """Bitmask key for a small binary inclusion vector."""
    key = 0
    for i, bit in enumerate(np.asarray(active, dtype=bool)):
        if bit:
            key |= 1 << i
    return key


def mask_key(active: np.ndarray) -> int:
    """Public bitmask key for an inclusion vector."""
    return _mask_key(active)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def kappa_release(
    log_face_density: LogFaceDensity,
    i: int,
    active: np.ndarray,
    x: np.ndarray,
    speed: float | np.ndarray = 1.0,
) -> float:
    """Exact sticky face-flux-balanced release rate for stuck coordinate ``i``.

    ``log_face_density(active, x)`` returns log f_S(x_S) for active set ``S``
    with inactive coordinates represented by zeros in ``x``.  It must include
    slab/atom normalization, inclusion-indicator potentials, smooth potentials
    restricted to face S, and all other face-dependent constants.

    ``active[i]`` must be false.  The rate is
    ``s_i * exp(log_f_with - log_f_without)`` where ``f_with`` is evaluated on
    face S union {i} at x_i=0 with the same x_S, and ``f_without`` is evaluated
    on face S.  No approximation or thinning bound is used.
    """
    active_bool = np.asarray(active, dtype=bool).copy()
    d = active_bool.size
    x_vec = np.asarray(x, dtype=np.float64).copy()
    if x_vec.shape != (d,):
        raise ValueError(f"x must have shape ({d},), got {x_vec.shape}")
    if i < 0 or i >= d:
        raise IndexError(f"site index {i} out of range for d={d}")
    if active_bool[i]:
        raise ValueError(
            "release_rate requires stuck coordinate i: active[i] must be false"
        )
    check_no_nans(x_vec, name="x")

    # Inactive coordinates are exactly at zero; active coordinates retain x_S.
    x_vec = np.where(active_bool, x_vec, 0.0)
    x_vec[i] = 0.0
    active_without = active_bool.copy()
    active_without[i] = False
    active_with = active_bool.copy()
    active_with[i] = True
    x_with = x_vec.copy()
    x_with[i] = 0.0

    speed_vec = _as_float_vector(speed, d, "speed")
    if np.any(speed_vec <= 0.0):
        raise ValueError("speeds must be strictly positive")
    s_i = float(speed_vec[i])

    log_without = float(log_face_density(active_without, x_vec))
    log_with = float(log_face_density(active_with, x_with))
    if not (math.isfinite(log_without) and math.isfinite(log_with)):
        raise ValueError(
            f"non-finite face density at i={i}: log_without={log_without}, log_with={log_with}; "
            "zero-trace or hard-mask faces require separate reachability analysis"
        )

    log_kappa = math.log(s_i) + log_with - log_without
    try:
        kappa = math.exp(log_kappa)
    except OverflowError as exc:
        raise ValueError(
            f"release rate overflow at i={i}; log_kappa={log_kappa}"
        ) from exc
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(
            f"release rate must be finite and strictly positive, got {kappa} at i={i}; "
            "zero-trace faces require separate reachability analysis"
        )
    return kappa


# A descriptive alias matching the proposal's notation.
release_rate = kappa_release


@dataclass(frozen=True)
class PairwiseIsingSlabTarget:
    """Independent two-sided Gaussian slabs plus pairwise Ising inclusion mask.

    On face S, active coordinate i has density N(0, slab_sd[i]^2); inactive
    coordinate i contributes atom mass ``atom_mass[i]`` at zero.  Inclusion
    indicators have log-density

        coupling * sum_{(i,j) in edges} eta_i eta_j + sum_i field[i] eta_i.

    (The proposal calls a discontinuous pairwise Ising inclusion potential;
    this convention has ferromagnetic mask attraction when coupling > 0.)
    A separable common smooth potential would restrict to each face and cancel
    from the sticky boundary ratio, but is not needed for this verification
    target.  All arrays are immutable-by-convention NumPy/JAX float64 data.
    """

    d: int
    edges: tuple[tuple[int, int], ...] = ()
    coupling: float = 0.0
    field: float | tuple[float, ...] | np.ndarray = 0.0
    slab_sd: float | tuple[float, ...] | np.ndarray = 1.0
    atom_mass: float | tuple[float, ...] | np.ndarray = 1.0
    speed: float | tuple[float, ...] | np.ndarray = 1.0

    def __post_init__(self) -> None:
        if self.d <= 0:
            raise ValueError("d must be positive")
        # Materialize vectors once; dataclass frozen prevents reassignment.
        object.__setattr__(
            self, "slab_sd_vec", _as_float_vector(self.slab_sd, self.d, "slab_sd")
        )
        object.__setattr__(
            self, "atom_mass_vec", _as_float_vector(self.atom_mass, self.d, "atom_mass")
        )
        object.__setattr__(
            self, "speed_vec", _as_float_vector(self.speed, self.d, "speed")
        )
        object.__setattr__(
            self, "field_vec", _as_float_vector(self.field, self.d, "field")
        )
        if np.any(self.slab_sd_vec <= 0.0):  # type: ignore[attr-defined]
            raise ValueError("slab_sd entries must be strictly positive")
        if np.any(self.atom_mass_vec <= 0.0):  # type: ignore[attr-defined]
            raise ValueError("atom_mass entries must be strictly positive")
        if np.any(self.speed_vec <= 0.0):  # type: ignore[attr-defined]
            raise ValueError("speed entries must be strictly positive")
        if not math.isfinite(float(self.coupling)):
            raise ValueError("coupling must be finite")
        normalized_edges: list[tuple[int, int]] = []
        for a, b in self.edges:
            a_i, b_i = int(a), int(b)
            if a_i == b_i or not (0 <= a_i < self.d and 0 <= b_i < self.d):
                raise ValueError(f"invalid edge {(a, b)} for d={self.d}")
            normalized_edges.append((min(a_i, b_i), max(a_i, b_i)))
        object.__setattr__(self, "edges", tuple(normalized_edges))
        cached_neighbors: list[list[int]] = [[] for _ in range(self.d)]
        for a, b in normalized_edges:
            cached_neighbors[a].append(b)
            cached_neighbors[b].append(a)
        object.__setattr__(self, "_nbrs", [sorted(set(v)) for v in cached_neighbors])

    @property
    def slab_variance(self) -> np.ndarray:
        return self.slab_sd_vec**2  # type: ignore[attr-defined]

    @property
    def slab_density_at_zero(self) -> np.ndarray:
        """p_i(0) for a symmetric two-sided Gaussian slab."""
        return 1.0 / (math.sqrt(2.0 * math.pi) * self.slab_sd_vec)  # type: ignore[attr-defined]

    def mask_log_weight(self, active: np.ndarray) -> float:
        eta = np.asarray(active, dtype=np.float64)
        if eta.shape != (self.d,):
            raise ValueError(f"active must have shape ({self.d},)")
        value = float(np.dot(self.field_vec, eta))  # type: ignore[attr-defined]
        if self.edges and float(self.coupling) != 0.0:
            edge_sum = sum(eta[a] * eta[b] for a, b in self.edges)
            value += float(self.coupling) * float(edge_sum)
        return value

    def log_face_density(self, active: np.ndarray, x: np.ndarray) -> float:
        """Complete unnormalized log density on mixed face S."""
        active_bool = np.asarray(active, dtype=bool)
        x_vec = np.asarray(x, dtype=np.float64)
        if active_bool.shape != (self.d,) or x_vec.shape != (self.d,):
            raise ValueError(f"active and x must have shape ({self.d},)")
        check_no_nans(x_vec, name="x")

        x_active = jnp.asarray(np.where(active_bool, x_vec, 0.0), dtype=jnp.float64)
        slab_sd = jnp.asarray(self.slab_sd_vec, dtype=jnp.float64)  # type: ignore[attr-defined]
        atom_mass = jnp.asarray(self.atom_mass_vec, dtype=jnp.float64)  # type: ignore[attr-defined]

        log_two_pi = jnp.log(jnp.asarray(2.0 * math.pi, dtype=jnp.float64))
        active_slab_log = (
            -0.5 * log_two_pi - jnp.log(slab_sd) - 0.5 * (x_active / slab_sd) ** 2
        )
        # Only active coordinates contribute slab density; inactive coordinates
        # contribute Dirac atom mass at zero.
        per_site = jnp.where(active_bool, active_slab_log, jnp.log(atom_mass))
        log_density = jnp.sum(per_site)
        log_density = log_density + jnp.asarray(
            self.mask_log_weight(active_bool), dtype=jnp.float64
        )
        return float(log_density)

    def kappa(self, i: int, active: np.ndarray, x: np.ndarray) -> float:
        return kappa_release(self.log_face_density, i, active, x, speed=self.speed_vec)  # type: ignore[attr-defined]

    def kappa_stuck_local(self, i: int, active: np.ndarray) -> float:
        """O(deg(i)) local evaluation of kappa_i for independent slab + Ising.

        Adding stuck coordinate i changes only incident pairwise Ising edges
        and coordinate i's field/slab/atom terms.  The separable slab at i at
        zero cancels numerator/denominator incidence at its own site; inactive
        other sites are unchanged.  Unlike :func:`kappa_release`, which accepts
        an arbitrary full face density, this specialized path never scans
        non-incident edges.  Since no smooth potential is present in this
        target, the smooth trace ratio is exactly one.
        """
        active_bool = np.asarray(active, dtype=bool)
        if active_bool.shape != (self.d,):
            raise ValueError(f"active must have shape ({self.d},)")
        if i < 0 or i >= self.d:
            raise IndexError(i)
        if active_bool[i]:
            raise ValueError("kappa_stuck_local requires active[i] == false")
        incident_active_sum = sum(1.0 if active_bool[j] else 0.0 for j in self._nbrs[i])  # type: ignore[attr-defined]
        # Only incident edges can contribute to Delta kappa_i.
        field_vec = np.asarray(self.field_vec, dtype=np.float64)  # type: ignore[attr-defined]
        speed_vec = np.asarray(self.speed_vec, dtype=np.float64)  # type: ignore[attr-defined]
        atom_mass_vec = np.asarray(self.atom_mass_vec, dtype=np.float64)  # type: ignore[attr-defined]
        slab_sd_vec = np.asarray(self.slab_sd_vec, dtype=np.float64)  # type: ignore[attr-defined]
        p0_i = 1.0 / (math.sqrt(2.0 * math.pi) * float(slab_sd_vec[i]))
        delta_mask_log = (
            float(field_vec[i]) + float(self.coupling) * incident_active_sum
        )
        try:
            kappa = (
                float(speed_vec[i])
                * p0_i
                / float(atom_mass_vec[i])
                * math.exp(delta_mask_log)
            )
        except OverflowError as exc:
            raise ValueError(
                f"release rate overflow at i={i}; delta_mask_log={delta_mask_log}"
            ) from exc
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError(f"release rate must be finite and positive, got {kappa}")
        return kappa

    def neighbors(self) -> list[list[int]]:
        """Undirected finite-range graph neighborhoods N(i)."""
        return [list(v) for v in self._nbrs]  # type: ignore[attr-defined]


def grid_edges(rows: int, cols: int) -> tuple[tuple[int, int], ...]:
    """Nearest-neighbor undirected edges for a rectangular lattice."""
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                edges.append((i, i + 1))
            if r + 1 < rows:
                edges.append((i, i + cols))
    return tuple(edges)


class BudgetedLogFaceDensity:
    """Count face-density evaluations and enforce a shared-gates budget."""

    def __init__(
        self,
        fn: LogFaceDensity,
        max_evals: int | None = None,
        name: str = "sticky_release_rates",
    ) -> None:
        self.fn = fn
        self.max_evals = max_evals
        self.name = name
        self.eval_count = 0

    def __call__(self, active: np.ndarray, x: np.ndarray) -> float:
        if self.max_evals is not None and self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(
                f"Budget exceeded for '{self.name}': {self.eval_count + 1} > {self.max_evals}"
            )
        self.eval_count += 1
        value = float(self.fn(active, x))
        check_no_nans(np.asarray([value], dtype=np.float64), name="log_face_density")
        return value


@dataclass(order=True)
class _HeapEvent:
    time: float
    site: int
    kind: str
    version: int


@dataclass
class OccupationTime:
    """Exact event-interval occupation-time accumulator for inclusion observables.

    For a piecewise-constant inclusion stream, accumulates per-site active time,
    pairwise co-active time, per-mask time, and stuck/atomic time.  Estimates
    marginal inclusion, pairwise inclusion, and face-mask probabilities.  The
    underlying PDMP output is mixed Lebesgue on active faces plus Dirac atoms at
    zero; these are exact occupation-time estimators for inclusion observables.
    """

    d: int
    total_time: float = 0.0
    inclusion_time: np.ndarray | None = None
    pairwise_time: np.ndarray | None = None
    mask_time: dict[int, float] | None = None
    track_masks: bool = True

    def __post_init__(self) -> None:
        if self.d <= 0:
            raise ValueError("d must be positive")
        self.inclusion_time = np.zeros(self.d, dtype=np.float64)
        self.pairwise_time = np.zeros((self.d, self.d), dtype=np.float64)
        self.mask_time = {} if self.track_masks else None

    def add_interval(self, dt: float, active: np.ndarray) -> None:
        if dt <= 0.0:
            return
        if not math.isfinite(dt):
            raise ValueError("dt must be finite")
        active_bool = np.asarray(active, dtype=bool)
        if active_bool.shape != (self.d,):
            raise ValueError(f"active must have shape ({self.d},)")
        a = active_bool.astype(np.float64)
        assert self.inclusion_time is not None and self.pairwise_time is not None
        self.total_time += float(dt)
        self.inclusion_time += a * dt
        self.pairwise_time += np.outer(a, a) * dt
        if self.mask_time is not None:
            key = _mask_key(active_bool)
            self.mask_time[key] = self.mask_time.get(key, 0.0) + float(dt)

    @property
    def stuck_time(self) -> np.ndarray:
        assert self.inclusion_time is not None
        return self.total_time - self.inclusion_time

    @property
    def marginal_inclusion(self) -> np.ndarray:
        if self.total_time <= 0.0:
            return np.zeros(self.d, dtype=np.float64)
        assert self.inclusion_time is not None
        return self.inclusion_time / self.total_time

    @property
    def pairwise_inclusion(self) -> np.ndarray:
        if self.total_time <= 0.0:
            return np.zeros((self.d, self.d), dtype=np.float64)
        assert self.pairwise_time is not None
        return self.pairwise_time / self.total_time

    @property
    def atom_probability(self) -> np.ndarray:
        """Occupation probability of Dirac-at-zero for each coordinate."""
        return 1.0 - self.marginal_inclusion

    def mask_probabilities(self) -> dict[int, float]:
        if self.total_time <= 0.0 or self.mask_time is None:
            return {}
        return {key: value / self.total_time for key, value in self.mask_time.items()}

    def as_dict(self) -> dict[str, object]:
        return {
            "total_time": self.total_time,
            "marginal_inclusion": self.marginal_inclusion,
            "pairwise_inclusion": self.pairwise_inclusion,
            "atom_probability": self.atom_probability,
            "mask_probabilities": self.mask_probabilities(),
        }


def occupation_time(
    intervals: list[tuple[float, np.ndarray]], d: int
) -> OccupationTime:
    """Build an :class:`OccupationTime` estimate from ``(dt, active)`` intervals."""
    acc = OccupationTime(d=d)
    for dt, active in intervals:
        acc.add_interval(dt, active)
    return acc


@dataclass
class StickyMaskZigZag:
    """CPU lazy-event sticky Zig-Zag on pairwise Ising + Gaussian-slab faces."""

    target: PairwiseIsingSlabTarget
    seed: int = 0
    max_log_density_evals: int | None = None

    def __post_init__(self) -> None:
        self.d = int(self.target.d)
        self.speed = np.asarray(self.target.speed_vec, dtype=np.float64).copy()
        self.slab_sd = np.asarray(self.target.slab_sd_vec, dtype=np.float64).copy()
        self.neighbors = self.target.neighbors()
        self.rng = np.random.default_rng(self.seed)

        self.x = np.zeros(self.d, dtype=np.float64)
        self.v = np.ones(self.d, dtype=np.int64)
        self.active = np.zeros(self.d, dtype=bool)
        self.t = 0.0

        # Heap plus lazy per-site invalidation.  No in-place heap deletion.
        self.heap: list[_HeapEvent] = []
        self.version = np.zeros(self.d, dtype=np.int64)
        self.scheduled_time = np.full(self.d, np.inf, dtype=np.float64)
        self.scheduled_release_rate = np.zeros(self.d, dtype=np.float64)
        self._scheduled_kind = ["" for _ in range(self.d)]

        self._log_face_density = BudgetedLogFaceDensity(
            self.target.log_face_density,
            max_evals=self.max_log_density_evals,
            name="sticky_release_rates",
        )
        self.stats: dict[str, int] = {
            "events_processed": 0,
            "valid_events": 0,
            "stale_heap_pops": 0,
            "heap_pushes": 0,
            "heap_pops": 0,
            "release_events": 0,
            "stick_events": 0,  # active->stuck boundary hitting events
            "smooth_events": 0,
            "mask_toggles": 0,
            "release_clocks_scheduled": 0,
            "release_clock_reschedules": 0,
            "n_release_reschedules": 0,
            "n_neighbor_release_invalidations": 0,
            "neighborhood_changes": 0,
            "neighbor_candidates_checked": 0,
            "n_clock_invalidations": 0,
            "kappa_evaluations": 0,
            "max_heap_size": 0,
        }
        self.last_toggle: dict[str, object] = {}
        for i in range(self.d):
            self._schedule_release_fresh(i, 0.0)

    # -------------------------- release clocks --------------------------

    def _kappa_stuck(self, i: int) -> float:
        if self.active[i]:
            raise ValueError(f"_kappa_stuck called on active coordinate {i}")
        if isinstance(self.target, PairwiseIsingSlabTarget):
            # Specialized O(deg(i)) path; no full edge scan or full-face
            # evaluation.  Count rate evaluations under the caller's budget.
            if self.max_log_density_evals is not None:
                already = int(self.stats.get("kappa_evaluations", 0)) + int(
                    self._log_face_density.eval_count
                )
                if already + 1 > self.max_log_density_evals:
                    raise BudgetExceededError(
                        f"Budget exceeded for 'sticky_release_rates': {already + 1} > {self.max_log_density_evals}"
                    )
            self.stats["kappa_evaluations"] = (
                int(self.stats.get("kappa_evaluations", 0)) + 1
            )
            return self.target.kappa_stuck_local(i, self.active)
        return kappa_release(
            self._log_face_density,
            i,
            self.active,
            self.x,
            speed=self.speed,
        )

    def _local_key(self, i: int) -> tuple[bool, ...]:
        """Neighborhood configuration on which kappa_i depends."""
        return tuple(bool(self.active[j]) for j in self.neighbors[i])

    def _cancel(self, i: int) -> None:
        self.version[i] += 1
        self.scheduled_time[i] = np.inf
        self.scheduled_release_rate[i] = 0.0
        self._scheduled_kind[i] = ""
        self.stats["n_clock_invalidations"] += 1

    def _push_release(self, i: int, event_time: float, rate: float) -> None:
        if not math.isfinite(event_time) or event_time < self.t - 1e-12:
            raise ValueError(f"invalid release event time {event_time} at t={self.t}")
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError(f"release rate must be finite and positive, got {rate}")
        self.scheduled_time[i] = event_time
        self.scheduled_release_rate[i] = rate
        self._scheduled_kind[i] = "release"
        event = _HeapEvent(float(event_time), int(i), "release", int(self.version[i]))
        heapq.heappush(self.heap, event)
        self.stats["heap_pushes"] += 1
        self.stats["release_clocks_scheduled"] += 1
        self.stats["max_heap_size"] = max(self.stats["max_heap_size"], len(self.heap))

    def _schedule_release_fresh(self, i: int, t_now: float) -> None:
        """Schedule a fresh Exp(1) release clock at current hazard zero."""
        self._cancel(i)
        rate = self._kappa_stuck(i)
        residual_hazard = float(self.rng.exponential(1.0))
        event_time = t_now + residual_hazard / rate
        # Push release event under version assigned by _cancel.
        self.scheduled_time[i] = event_time
        self.scheduled_release_rate[i] = rate
        self._scheduled_kind[i] = "release"
        event = _HeapEvent(float(event_time), int(i), "release", int(self.version[i]))
        heapq.heappush(self.heap, event)
        self.stats["heap_pushes"] += 1
        self.stats["release_clocks_scheduled"] += 1
        self.stats["max_heap_size"] = max(self.stats["max_heap_size"], len(self.heap))

    def _push_release_scheduled(self, i: int, event_time: float, rate: float) -> None:
        """Push a release event after version was cancelled; no recomputation."""
        self.scheduled_time[i] = float(event_time)
        self.scheduled_release_rate[i] = float(rate)
        self._scheduled_kind[i] = "release"
        event = _HeapEvent(float(event_time), int(i), "release", int(self.version[i]))
        heapq.heappush(self.heap, event)
        self.stats["heap_pushes"] += 1
        self.stats["release_clocks_scheduled"] += 1
        self.stats["max_heap_size"] = max(self.stats["max_heap_size"], len(self.heap))

    def _reschedule_release_rate(
        self, i: int, new_rate: float, t_now: float, neighbor_change: bool = False
    ) -> None:
        """Recompute event time preserving residual hazard at current time.

        If T_old was scheduled under constant old rate kappa_old, at time t_now
        remaining hazard is kappa_old * max(0, T_old - t_now).  Under kappa_new,
        T_new = t_now + remaining_hazard / kappa_new.  No new independent
        Exp(1) clock is drawn; accumulated hazard is preserved.
        """
        if not math.isfinite(new_rate) or new_rate <= 0.0:
            raise ValueError(
                f"new release rate must be finite and positive, got {new_rate}"
            )
        if self.active[i]:
            raise ValueError(
                "cannot reschedule a release clock for an active coordinate"
            )
        old_rate = float(self.scheduled_release_rate[i])
        old_event_time = float(self.scheduled_time[i])
        if (
            old_rate <= 0.0
            or not math.isfinite(old_rate)
            or not math.isfinite(old_event_time)
        ):
            # No hazard accumulated in an inactive-rate interval: schedule from
            # current time under the newly positive rate, retaining any external
            # residual hazard supplied by callers.  In this scheduler positive
            # trace is required, so reaching here indicates inconsistent state.
            residual = 1.0
        else:
            residual = old_rate * max(0.0, old_event_time - t_now)
        event_time = t_now + residual / new_rate
        self._cancel(i)
        self._push_release_scheduled(i, event_time, new_rate)
        self.stats["release_clock_reschedules"] += 1
        self.stats["n_release_reschedules"] += 1
        self.stats["n_clock_invalidations"] += 1
        if neighbor_change:
            self.stats["n_neighbor_release_invalidations"] += 1

    # ---------------------------- active events ----------------------------

    def _schedule_active(self, i: int, t_now: float) -> None:
        """Schedule next boundary or smooth event for separable Gaussian active i."""
        self._cancel(i)
        s = float(self.speed[i])
        tau = float(self.slab_sd[i])
        x0 = float(self.x[i])
        v0 = int(self.v[i])
        a = float(v0 * x0)  # v * x0; lambda(t)=max(0,(a + s*t)/tau^2)

        # Boundary hitting at zero, if velocity points toward zero.
        if a < 0.0:
            boundary_dt = -a / s
        else:
            boundary_dt = math.inf

        # Scalar Gaussian smooth event with lambda(t)=(a + s*t)/tau^2 for a>=0.
        # Integrated rate reaches an Exp(1) threshold E:
        # (a*t + s*t^2/2)/tau^2 = E  =>
        # t = (-a + sqrt(a^2 + 2*s*tau^2*E))/s.
        if a >= 0.0:
            E = float(self.rng.exponential(1.0))
            discriminant = a * a + 2.0 * s * tau * tau * E
            smooth_dt = (-a + math.sqrt(max(0.0, discriminant))) / s
        else:
            # Boundary at zero will interrupt; if it does not, velocity would
            # have to change first.  No smooth event can occur before boundary.
            smooth_dt = math.inf

        event_dt = min(boundary_dt, smooth_dt)
        if not math.isfinite(event_dt):
            self.scheduled_time[i] = np.inf
            return
        if event_dt < 0.0 and event_dt > -1e-12:
            event_dt = 0.0
        if event_dt < 0.0:
            raise ValueError(f"negative event dt {event_dt} for site {i}")
        kind = "boundary" if boundary_dt <= smooth_dt else "smooth"
        event_time = t_now + event_dt
        self.scheduled_time[i] = event_time
        self._scheduled_kind[i] = kind
        event = _HeapEvent(float(event_time), int(i), kind, int(self.version[i]))
        heapq.heappush(self.heap, event)
        self.stats["heap_pushes"] += 1
        self.stats["max_heap_size"] = max(self.stats["max_heap_size"], len(self.heap))

    def _capture_stuck_neighbor_keys(self, j: int) -> dict[int, tuple[bool, ...]]:
        """Capture local keys of stuck neighbors before site j toggles."""
        keys_before: dict[int, tuple[bool, ...]] = {}
        for i in self.neighbors[j]:
            if i != j and not self.active[i]:
                keys_before[i] = self._local_key(i)
        return keys_before

    def _reschedule_stuck_neighbors(
        self,
        j: int,
        t_now: float,
        keys_before: dict[int, tuple[bool, ...]],
        toggle_direction: str = "external",
    ) -> dict[str, object]:
        """Reschedule exactly affected stuck neighbors after site j toggled."""
        rescheduled_neighbors: list[int] = []
        candidate_neighbors: list[int] = []
        key_changed_neighbors: list[int] = []
        key_unchanged_neighbors: list[int] = []
        for i in self.neighbors[j]:
            if i == j or i not in keys_before:
                continue
            if self.active[i]:
                continue
            candidate_neighbors.append(i)
            self.stats["neighbor_candidates_checked"] += 1
            key_after = self._local_key(i)
            key_before = keys_before[i]
            if key_after == key_before:
                key_unchanged_neighbors.append(i)
                continue
            key_changed_neighbors.append(i)
            self.stats["neighborhood_changes"] += 1
            new_rate = self._kappa_stuck(i)
            old_rate = float(self.scheduled_release_rate[i])
            if not math.isclose(new_rate, old_rate, rel_tol=1e-15, abs_tol=1e-15):
                self._reschedule_release_rate(i, new_rate, t_now, neighbor_change=True)
                rescheduled_neighbors.append(i)

        info: dict[str, object] = {
            "site": j,
            "direction": toggle_direction,
            "now_active": bool(self.active[j]),
            "neighbors": list(self.neighbors[j]),
            "stuck_before_neighbors": sorted(keys_before),
            "candidate_neighbors": sorted(candidate_neighbors),
            "key_changed_neighbors": sorted(key_changed_neighbors),
            "key_unchanged_neighbors": sorted(key_unchanged_neighbors),
            "rescheduled_neighbors": sorted(rescheduled_neighbors),
            "stuck_neighbors": sorted(
                i for i in self.neighbors[j] if i != j and not self.active[i]
            ),
        }
        self.last_toggle = info
        return info

    def _toggle_mask(
        self, j: int, t_now: float, kind_of_toggle: str = "external"
    ) -> None:
        """Toggle site j at time t, rescheduling only affected stuck neighbors."""
        if j < 0 or j >= self.d:
            raise IndexError(j)
        keys_before = self._capture_stuck_neighbor_keys(j)
        was_active = bool(self.active[j])
        self.stats["mask_toggles"] += 1

        if was_active:
            self.active[j] = False
            self.x[j] = 0.0
            self._schedule_release_fresh(j, t_now)
            toggle_direction = (
                "unstick" if kind_of_toggle == "external" else kind_of_toggle
            )
        else:
            self.active[j] = True
            self.x[j] = 0.0
            self.v[j] = 1 if self.rng.random() < 0.5 else -1
            self._schedule_active(j, t_now)
            toggle_direction = (
                "stick" if kind_of_toggle == "external" else kind_of_toggle
            )
        self._reschedule_stuck_neighbors(j, t_now, keys_before, toggle_direction)
        self.last_toggle["was_active"] = was_active

    # ------------------------------ dynamics ------------------------------

    def _advance_active(self, event_time: float) -> None:
        dt = float(event_time - self.t)
        if dt < -1e-12:
            raise ValueError(f"event time went backwards: {event_time} < {self.t}")
        dt = max(0.0, dt)
        if dt > 0.0:
            moving = self.active.astype(np.float64)
            self.x = self.x + moving * self.speed * self.v * dt
            self.x[~self.active] = 0.0
        self.t = float(event_time)

    def _accumulate_interval(
        self,
        acc: OccupationTime | None,
        a: float,
        b: float,
        sample_start: float,
        sample_end: float,
        active: np.ndarray,
    ) -> None:
        if acc is None:
            return
        lo = max(a, sample_start)
        hi = min(b, sample_end)
        if hi > lo:
            acc.add_interval(hi - lo, active)

    def _discard_stale_top(self) -> None:
        while self.heap:
            event = self.heap[0]
            if event.version == int(self.version[event.site]):
                return
            heapq.heappop(self.heap)
            self.stats["heap_pops"] += 1
            self.stats["stale_heap_pops"] += 1

    def run(
        self,
        t_burn: float = 10.0,
        t_sample: float = 100.0,
        max_events: int = 1_000_000,
        accumulate_masks: bool = True,
    ) -> OccupationTime:
        """Run burn-in + sampling; return exact event-interval occupation time."""
        if t_burn < 0.0 or t_sample <= 0.0:
            raise ValueError("t_burn must be >=0 and t_sample must be >0")
        if max_events <= 0:
            raise ValueError("max_events must be positive")

        acc = OccupationTime(self.d, track_masks=accumulate_masks)
        sample_start = self.t + float(t_burn)
        sample_end = sample_start + float(t_sample)
        t_end = sample_end
        events_this_call = 0

        while True:
            self._discard_stale_top()
            if not self.heap or self.heap[0].time > t_end:
                break
            if events_this_call >= max_events:
                raise BudgetExceededError(
                    f"Budget exceeded for 'sticky_release_rates_events': {events_this_call + 1} > {max_events}"
                )
            event = heapq.heappop(self.heap)
            self.stats["heap_pops"] += 1
            if event.version != int(
                self.version[event.site]
            ):  # defensive; normally discarded above
                self.stats["stale_heap_pops"] += 1
                continue

            interval_start = self.t
            interval_end = float(event.time)
            active_snapshot = self.active.copy()
            self._accumulate_interval(
                acc,
                interval_start,
                interval_end,
                sample_start,
                sample_end,
                active_snapshot,
            )
            self._advance_active(interval_end)

            i = int(event.site)
            kind = event.kind
            if kind == "release":
                if self.active[i]:
                    raise RuntimeError("valid release event for active coordinate")
                keys_before = self._capture_stuck_neighbor_keys(i)
                # stuck -> active (unstick); equal orientation weights.
                self.active[i] = True
                self.x[i] = 0.0
                self.v[i] = 1 if self.rng.random() < 0.5 else -1
                self._schedule_active(i, self.t)
                self._reschedule_stuck_neighbors(i, self.t, keys_before, "unstick")
                self.stats["release_events"] += 1
                self.stats["mask_toggles"] += 1
            elif kind == "boundary":
                if not self.active[i]:
                    raise RuntimeError("valid boundary event for stuck coordinate")
                keys_before = self._capture_stuck_neighbor_keys(i)
                # active -> stuck (stick) at zero.
                self.active[i] = False
                self.x[i] = 0.0
                self._schedule_release_fresh(i, self.t)
                self._reschedule_stuck_neighbors(i, self.t, keys_before, "stick")
                self.stats["stick_events"] += 1
                self.stats["mask_toggles"] += 1
            elif kind == "smooth":
                if not self.active[i]:
                    raise RuntimeError("valid smooth event for stuck coordinate")
                self.v[i] *= -1
                self._schedule_active(i, self.t)
                self.stats["smooth_events"] += 1
            else:
                raise RuntimeError(f"unknown event kind {kind!r}")
            events_this_call += 1
            self.stats["events_processed"] += 1
            self.stats["valid_events"] += 1

        # Accumulate final interval on currently active/inactive mask.
        self._accumulate_interval(
            acc, self.t, t_end, sample_start, sample_end, self.active.copy()
        )
        return acc


def _single_site_discrete_gibbs(
    target: PairwiseIsingSlabTarget,
    n_sweeps: int,
    burn_in_sweeps: int = 0,
    thin: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Simple named baseline: single-site discrete Gibbs on inclusion masks."""
    if n_sweeps <= 0 or burn_in_sweeps < 0 or thin <= 0:
        raise ValueError("n_sweeps > 0, burn_in_sweeps >= 0, thin > 0 required")
    rng = np.random.default_rng(seed)
    d = target.d
    active = np.zeros(d, dtype=bool)
    nbrs = target.neighbors()
    field = np.asarray(target.field_vec, dtype=np.float64)  # type: ignore[attr-defined]
    atom_mass = np.asarray(target.atom_mass_vec, dtype=np.float64)  # type: ignore[attr-defined]
    records: list[np.ndarray] = []
    for sweep in range(n_sweeps + burn_in_sweeps):
        for i in range(d):
            log_odds = float(field[i])
            if target.edges and float(target.coupling) != 0.0:
                log_odds += float(target.coupling) * sum(
                    1.0 if active[j] else 0.0 for j in nbrs[i]
                )
            # Conditional odds replace inactive atom mass at i by active
            # unit slab mass; hence log odds include -log(atom_mass[i]).
            log_odds -= math.log(float(atom_mass[i]))
            p1 = _sigmoid(log_odds)
            active[i] = rng.random() < p1
        if sweep >= burn_in_sweeps and (sweep - burn_in_sweeps) % thin == 0:
            records.append(active.copy())
    return np.asarray(records, dtype=bool)


def single_site_discrete_gibbs(
    target: PairwiseIsingSlabTarget,
    n_sweeps: int,
    burn_in_sweeps: int = 0,
    thin: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Single-site discrete Gibbs baseline returning sampled inclusion masks."""
    return _single_site_discrete_gibbs(target, n_sweeps, burn_in_sweeps, thin, seed)


def probabilities_from_masks(
    samples: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Empirical marginal, pairwise, and face-mask probabilities from masks."""
    masks = np.asarray(samples, dtype=bool)
    if masks.ndim != 2:
        raise ValueError(f"samples must have shape (n,d), got {masks.shape}")
    n, d = masks.shape
    if n == 0:
        return np.zeros(d), np.zeros((d, d)), {}
    a = masks.astype(np.float64)
    marginal = np.mean(a, axis=0)
    pairwise = (a.T @ a) / n
    counts: dict[int, int] = {}
    for row in masks:
        key = _mask_key(row)
        counts[key] = counts.get(key, 0) + 1
    mask_probs = {key: count / n for key, count in counts.items()}
    check_no_nans(marginal, name="marginal")
    check_no_nans(pairwise, name="pairwise")
    return marginal, pairwise, mask_probs
