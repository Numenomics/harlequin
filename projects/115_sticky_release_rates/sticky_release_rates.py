"""Sticky release rates for interacting inclusion indicators.

Sparse sticky Zig-Zag on mixed face measures.  Coordinate ``i`` is either
*stuck* at zero (inactive) or moves on the active face.  A stuck coordinate
leaves zero at the face-flux-balanced rate

    kappa_i(x_S) = s_i * f_{S union {i}}(x_S, 0) / f_S(x_S),

with orientation +1 or -1 with equal probability.  ``kappa_release`` evaluates
this for any user-supplied face density.

``StickyMaskZigZag`` samples a concrete target: independent Gaussian slabs on
active coordinates, Dirac atoms at zero on inactive ones, and a pairwise Ising
potential on the inclusion indicators.  Each site holds one event in a lazy
heap (release clock when stuck, boundary-hit or Zig-Zag flip when active).
When site ``j`` sticks or unsticks, only the release clocks of its stuck graph
neighbours are rescaled, keeping their accumulated hazard.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

import shared  # noqa: F401  # Enables JAX float64 (repo convention)
from shared.gates import BudgetExceededError, check_no_nans

LogFaceDensity = Callable[[np.ndarray, np.ndarray], float]


def _vector(value: float | np.ndarray, d: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(d, float(arr))
    if arr.shape != (d,):
        raise ValueError(f"{name} must be a scalar or shape ({d},), got {arr.shape}")
    check_no_nans(arr, name=name)
    return arr.copy()


def mask_key(active: np.ndarray) -> int:
    """Bitmask key of an inclusion vector (bit i set when site i is active)."""
    return sum(1 << i for i, bit in enumerate(np.asarray(active, dtype=bool)) if bit)


def kappa_release(
    log_face_density: LogFaceDensity,
    i: int,
    active: np.ndarray,
    x: np.ndarray,
    speed: float | np.ndarray = 1.0,
) -> float:
    """Face-flux-balanced release rate of stuck coordinate ``i``.

    ``log_face_density(active, x)`` returns log f_S(x_S), including slab/atom
    normalisation, mask potentials and smooth potentials restricted to face S;
    inactive coordinates of ``x`` are zero.  Returns
    ``s_i * exp(log f_{S+i}(x_S, 0) - log f_S(x_S))``.
    """
    active = np.asarray(active, dtype=bool)
    d = active.size
    if active[i]:
        raise ValueError("kappa_release needs a stuck coordinate: active[i] is True")
    x = np.where(active, np.asarray(x, dtype=np.float64), 0.0)
    with_i = active.copy()
    with_i[i] = True
    log_ratio = float(log_face_density(with_i, x)) - float(log_face_density(active, x))
    kappa = float(_vector(speed, d, "speed")[i]) * math.exp(log_ratio)
    if not (math.isfinite(kappa) and kappa > 0.0):
        raise ValueError(
            f"release rate {kappa} at i={i} is not finite and positive; "
            "zero-trace or hard-mask faces need separate reachability moves"
        )
    return kappa


def grid_edges(rows: int, cols: int) -> tuple[tuple[int, int], ...]:
    """Nearest-neighbour edges of a rows x cols lattice (row-major sites)."""
    edges = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                edges.append((i, i + 1))
            if r + 1 < rows:
                edges.append((i, i + cols))
    return tuple(edges)


class PairwiseIsingSlabTarget:
    """Independent Gaussian slabs plus a pairwise Ising inclusion potential.

    On face S, active x_i ~ N(0, slab_sd_i^2); inactive coordinate i carries
    atom mass ``atom_mass_i`` at zero.  The inclusion indicators eta add
    ``sum_i field_i eta_i + coupling * sum_{(i,j) in edges} eta_i eta_j`` to
    the log density (coupling > 0 is ferromagnetic).
    """

    def __init__(
        self,
        d: int,
        edges: tuple[tuple[int, int], ...] = (),
        coupling: float = 0.0,
        field: float | np.ndarray = 0.0,
        slab_sd: float | np.ndarray = 1.0,
        atom_mass: float | np.ndarray = 1.0,
        speed: float | np.ndarray = 1.0,
    ) -> None:
        self.d = int(d)
        self.edges = tuple((min(a, b), max(a, b)) for a, b in edges)
        if any(a == b or a < 0 or b >= self.d for a, b in self.edges):
            raise ValueError(f"invalid edge list for d={self.d}")
        self.coupling = float(coupling)
        self.field = _vector(field, self.d, "field")
        self.slab_sd = _vector(slab_sd, self.d, "slab_sd")
        self.atom_mass = _vector(atom_mass, self.d, "atom_mass")
        self.speed = _vector(speed, self.d, "speed")
        if min(self.slab_sd.min(), self.atom_mass.min(), self.speed.min()) <= 0.0:
            raise ValueError("slab_sd, atom_mass and speed must be positive")
        nbrs: list[set[int]] = [set() for _ in range(self.d)]
        for a, b in self.edges:
            nbrs[a].add(b)
            nbrs[b].add(a)
        self.neighbors = [sorted(n) for n in nbrs]

    @property
    def slab_density_at_zero(self) -> np.ndarray:
        return 1.0 / (math.sqrt(2.0 * math.pi) * self.slab_sd)

    def log_face_density(self, active: np.ndarray, x: np.ndarray) -> float:
        """Full unnormalised log density on face S (generic O(d + |E|) path)."""
        eta = np.asarray(active, dtype=bool)
        x = np.where(eta, np.asarray(x, dtype=np.float64), 0.0)
        slab = -0.5 * np.log(2.0 * np.pi) - np.log(self.slab_sd) - 0.5 * (x / self.slab_sd) ** 2
        value = float(np.sum(np.where(eta, slab, np.log(self.atom_mass))))
        value += float(self.field @ eta)
        value += self.coupling * sum(float(eta[a] and eta[b]) for a, b in self.edges)
        return value

    def kappa_local(self, i: int, active: np.ndarray) -> float:
        """O(deg i) closed form of ``kappa_release`` for this target.

        kappa_i = s_i p_i(0) / A_i * exp(h_i + J * #active neighbours of i).
        """
        if active[i]:
            raise ValueError("kappa_local needs a stuck coordinate")
        n_active = sum(1 for j in self.neighbors[i] if active[j])
        log_k = (
            math.log(self.speed[i] * self.slab_density_at_zero[i] / self.atom_mass[i])
            + self.field[i]
            + self.coupling * n_active
        )
        return math.exp(log_k)


@dataclass
class OccupationTime:
    """Exact event-interval occupation times of a piecewise-linear trajectory.

    Accumulates active time per site, co-active time per pair, time per mask,
    and the integral of x_i^2 over active time (x is linear between events).
    """

    d: int
    total_time: float = 0.0
    inclusion_time: np.ndarray = field(init=False)
    pairwise_time: np.ndarray = field(init=False)
    x2_time: np.ndarray = field(init=False)
    mask_time: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.inclusion_time = np.zeros(self.d)
        self.pairwise_time = np.zeros((self.d, self.d))
        self.x2_time = np.zeros(self.d)

    def add_interval(
        self, dt: float, active: np.ndarray, x0: np.ndarray | None = None, u: np.ndarray | None = None
    ) -> None:
        """Add ``dt`` time units on mask ``active`` with x(t) = x0 + u t."""
        if dt <= 0.0:
            return
        a = np.asarray(active, dtype=np.float64)
        self.total_time += dt
        self.inclusion_time += a * dt
        self.pairwise_time += np.outer(a, a) * dt
        key = mask_key(active)
        self.mask_time[key] = self.mask_time.get(key, 0.0) + dt
        if x0 is not None and u is not None:
            self.x2_time += a * (x0 * x0 * dt + x0 * u * dt * dt + u * u * dt**3 / 3.0)

    @property
    def marginal_inclusion(self) -> np.ndarray:
        return self.inclusion_time / self.total_time

    @property
    def pairwise_inclusion(self) -> np.ndarray:
        return self.pairwise_time / self.total_time

    @property
    def active_second_moment(self) -> np.ndarray:
        """E[x_i^2 | x_i active], from occupation time on active faces."""
        return self.x2_time / np.maximum(self.inclusion_time, 1e-300)

    def mask_probabilities(self) -> dict[int, float]:
        return {k: v / self.total_time for k, v in self.mask_time.items()}


@dataclass(order=True)
class _Event:
    time: float
    site: int
    kind: str
    version: int


class StickyMaskZigZag:
    """Lazy-heap sticky Zig-Zag for ``PairwiseIsingSlabTarget``."""

    def __init__(self, target: PairwiseIsingSlabTarget, seed: int = 0) -> None:
        self.target = target
        d = target.d
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.x = np.zeros(d)
        self.v = np.ones(d)
        self.active = np.zeros(d, dtype=bool)
        self.heap: list[_Event] = []
        self.version = np.zeros(d, dtype=np.int64)
        self.release_rate = np.zeros(d)  # current kappa_i of stuck sites
        self.event_time = np.full(d, np.inf)
        self.stats = dict.fromkeys(
            ("events", "releases", "sticks", "flips", "stale_pops", "neighbor_rescales", "kappa_evals"), 0
        )
        self.stats["max_heap"] = 0
        for i in range(d):
            self._schedule_release(i)

    # ------------------------------------------------------------ scheduling
    def _push(self, i: int, event_time: float, kind: str) -> None:
        self.version[i] += 1  # invalidates any older entry of site i
        self.event_time[i] = event_time
        heapq.heappush(self.heap, _Event(event_time, i, kind, int(self.version[i])))
        self.stats["max_heap"] = max(self.stats["max_heap"], len(self.heap))

    def _kappa(self, i: int) -> float:
        self.stats["kappa_evals"] += 1
        return self.target.kappa_local(i, self.active)

    def _schedule_release(self, i: int) -> None:
        """Fresh Exp(1) release clock for a newly stuck site."""
        rate = self._kappa(i)
        self.release_rate[i] = rate
        self._push(i, self.t + self.rng.exponential() / rate, "release")

    def _rescale_release(self, i: int, new_rate: float) -> None:
        """Change a stuck site's rate at time t, keeping its residual hazard."""
        residual = self.release_rate[i] * max(0.0, self.event_time[i] - self.t)
        self.release_rate[i] = new_rate
        self._push(i, self.t + residual / new_rate, "release")

    def _schedule_active(self, i: int) -> None:
        """Next boundary hit or Zig-Zag flip of active site i.

        Velocity is s v with v = +-1; the flip rate for U = x^2 / (2 tau^2) is
        (s v x(t) / tau^2)^+ = s (a + s t)^+ / tau^2 with a = v x(0).
        Inverting s (a t + s t^2 / 2) / tau^2 = E gives
        t = (-a + sqrt(a^2 + 2 tau^2 E)) / s for a >= 0.
        """
        s, tau = self.target.speed[i], self.target.slab_sd[i]
        a = self.v[i] * self.x[i]
        if a < 0.0:  # moving towards zero: rate is zero until the boundary
            self._push(i, self.t - a / s, "boundary")
        else:
            e = self.rng.exponential()
            self._push(i, self.t + (-a + math.sqrt(a * a + 2.0 * tau * tau * e)) / s, "flip")

    def set_active(self, j: int, value: bool) -> list[int]:
        """Stick or unstick site j at time t; return the rescaled neighbours.

        Only stuck neighbours of j can see a different kappa; each keeps its
        accumulated hazard.  No other site is touched.
        """
        self.active[j] = value
        self.x[j] = 0.0
        if value:
            self.v[j] = 1.0 if self.rng.random() < 0.5 else -1.0
            self._schedule_active(j)
        else:
            self._schedule_release(j)
        rescaled = []
        for i in self.target.neighbors[j]:
            if self.active[i]:
                continue
            new_rate = self._kappa(i)
            if new_rate != self.release_rate[i]:
                self._rescale_release(i, new_rate)
                rescaled.append(i)
        self.stats["neighbor_rescales"] += len(rescaled)
        return rescaled

    # ------------------------------------------------------------ dynamics
    def run(self, t_burn: float, t_sample: float, max_events: int) -> OccupationTime:
        """Simulate to t + t_burn + t_sample; return occupation over the sample window."""
        acc = OccupationTime(self.target.d)
        start = self.t + t_burn
        end = start + t_sample
        n_events = 0
        while True:
            ev = self.heap[0] if self.heap else None
            if ev is not None and ev.version != self.version[ev.site]:
                heapq.heappop(self.heap)
                self.stats["stale_pops"] += 1
                continue
            t_next = end if ev is None else min(ev.time, end)
            self._advance(t_next, acc, start)
            if ev is None or ev.time > end:
                return acc
            if n_events >= max_events:
                raise BudgetExceededError(f"sticky_release_rates: more than {max_events} events")
            heapq.heappop(self.heap)
            n_events += 1
            self.stats["events"] += 1
            i = ev.site
            if ev.kind == "release":
                self.set_active(i, True)
                self.stats["releases"] += 1
            elif ev.kind == "boundary":
                self.set_active(i, False)
                self.stats["sticks"] += 1
            else:
                self.v[i] = -self.v[i]
                self._schedule_active(i)
                self.stats["flips"] += 1

    def _advance(self, t_next: float, acc: OccupationTime, start: float) -> None:
        u = np.where(self.active, self.target.speed * self.v, 0.0)
        lo = max(self.t, start)
        if t_next > lo:
            acc.add_interval(t_next - lo, self.active, self.x + u * (lo - self.t), u)
        self.x = self.x + u * (t_next - self.t)
        self.t = t_next


def single_site_gibbs(
    target: PairwiseIsingSlabTarget, max_wall_sec: float, burn_in_sweeps: int = 50, seed: int = 0
) -> np.ndarray:
    """Single-site Gibbs on the collapsed inclusion masks, run for a wall-clock budget.

    The slabs integrate to one, so P(eta_i = 1 | rest) has log-odds
    h_i + J * #active neighbours - log A_i.  Returns one mask per sweep.
    """
    rng = np.random.default_rng(seed)
    d = target.d
    eta = np.zeros(d, dtype=bool)
    base = target.field - np.log(target.atom_mass)
    records = []
    t0 = time.perf_counter()
    sweep = 0
    while sweep < burn_in_sweeps or time.perf_counter() - t0 < max_wall_sec:
        for i in range(d):
            log_odds = base[i] + target.coupling * sum(eta[j] for j in target.neighbors[i])
            eta[i] = rng.random() < 1.0 / (1.0 + math.exp(-log_odds))
        if sweep >= burn_in_sweeps:
            records.append(eta.copy())
        sweep += 1
    return np.asarray(records, dtype=bool)


def probabilities_from_masks(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Empirical marginal, pairwise and mask probabilities of sampled masks."""
    a = np.asarray(samples, dtype=np.float64)
    n = a.shape[0]
    counts: dict[int, float] = {}
    for row in samples:
        k = mask_key(row)
        counts[k] = counts.get(k, 0.0) + 1.0 / n
    return a.mean(axis=0), a.T @ a / n, counts
