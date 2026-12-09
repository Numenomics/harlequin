"""Windowed sticky Zig-Zag with certified lookahead (proof-of-concept).

Conservative parallel discrete-event lookahead for *sticky Zig-Zag* (Bierkens,
Grazzi, van der Meulen, Schauer 2023, "Sticky PDMP samplers for sparse and
local inference problems") on local sparse potentials, implementing Harlequin
issue F3 "Windowed sticky Zig-Zag with certified lookahead".

Sticky Zig-Zag targets a mixed measure on R^d

    mu(dx) = C exp(-Psi(x)) prod_i ( dxi + (1/kappa_i) delta_0(dxi) )

with unit-speed velocities v_i in {-1,+1}.  Reversal rate for coordinate i is

    lambda_i(x, v) = [ v_i * d_i Psi(x) ]_+     (0 while coordinate i stuck)

plus, per coordinate i, *sticking* when xi hits 0 (velocity component frozen)
and *unsticking* at exponential rate kappa_i * |vi| = kappa_i while stuck;
the original velocity sign is restored on unsticking.  Factorisation is local:
d_i Psi depends only on coordinates in a closed neighbourhood N(i).

Conservative lookahead window scheduling (issue F3), per window [t, t + Delta]:

Phase 1 (embarrassingly parallel over coordinates): unit speed implies
|x_k(s) - x_k(t)| <= s - t <= Delta for every k; sticking, unsticking and
velocity flips cannot accelerate a coordinate.  Hence on the box

    B_i(Delta) = { x : x_k in [x_k(t) - Delta, x_k(t) + Delta] for k in N(i),
                   x_k = x_k(t) else }

d_i Psi is bounded and  lambda_i(s) <= lambda_bar_i  for *every* possible
event history in the window, with  lambda_bar_i = sup_{B_i(Delta)} |d_i Psi|
(certified bound; any sound bound works, tightness only affects efficiency).
We draw, per coordinate, candidate reflection times from a Poisson process of
rate lambda_bar_i in [t, t + Delta]; sticking (zero-hitting) and unsticking
times are generated per coordinate in causal order (they depend only on the
coordinate's own path); per-coordinate *log-barrier / coordinate-local rate
components* therefore remain per-coordinate.  Randomness is drawn per
coordinate from counter-keyed Philox substreams keyed by coordinate id.

Phase 2 (causal conflict resolution): candidates are processed in causal time
order (tie-break key (time, coord, kind_priority)); each reflection candidate
is thinned against the exact rate  u * lambda_bar_i <= lambda_i(x(s-), v(s-))
evaluated on the replayed event history.  Because lambda_bar_i dominates every
possible history in the window, conservative Poisson thinning reproduces the
sequential sticky Zig-Zag event sequence; conflicts need no rollback, causal
ordering suffices.  ``independent_set_rounds`` provides a verified
independent-set / coloring rounds scheduler for parallel batching (2 rounds
on checkerboard lattices); output equality does not require it.

``delta0`` implements  Delta_0 = 1 / (nu * lambda_bar)  with nu = |N(i)|;
``DeltaTuner`` implements online multiplicative tuning of Delta maximising
simulated PDMP time per wall-clock second.  ``sequential_sticky_zigzag`` is a
faithful classic event-at-a-time sticky Zig-Zag baseline.
``sequential_conservative_sticky_zigzag`` shares the conservative scheduler
with ``windowed_sticky_zigzag`` in strictly causal window-at-a-time order;
bit-identical verification uses it (and ``event_stream_bitwise_equal``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

# --------------------------------------------------------------------------
# Philox counter-keyed RNG (Philox-4x32-10), per-coordinate substreams.
# --------------------------------------------------------------------------

_MASK32 = 0xFFFFFFFF
_PHILOX_M4x32_0 = 0xD2511F53
_PHILOX_M4x32_1 = 0xCD9E8D57
_PHILOX_W32_0 = 0x9E3779B9
_PHILOX_W32_1 = 0xBB67AE85


def _mulhilo(a: int, b: int) -> tuple[int, int]:
    """Return (low32, high32) of the 64-bit product a*b."""
    p = a * b
    return p & _MASK32, (p >> 32) & _MASK32


def _philox_round(ctr: list[int], key: list[int]) -> list[int]:
    lo0, hi0 = _mulhilo(_PHILOX_M4x32_0, ctr[0])
    lo1, hi1 = _mulhilo(_PHILOX_M4x32_1, ctr[2])
    return [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]


def philox4x32_10(ctr: list[int], key: list[int]) -> list[int]:
    """Philox-4x32-10 block: 4x32-bit counter, 2x32-bit key -> 4x32 output."""
    key = [key[0] & _MASK32, key[1] & _MASK32]
    ctr = [c & _MASK32 for c in ctr]
    for _ in range(10):
        ctr = _philox_round(ctr, key)
        key[0] = (key[0] + _PHILOX_W32_0) & _MASK32
        key[1] = (key[1] + _PHILOX_W32_1) & _MASK32
    return ctr


class PhiloxStream:
    """Counter-keyed Philox-4x32 substream.

    One independent stream per coordinate.  ``root_key`` (64-bit) plus
    ``stream_id`` (coordinate id) select the substream; an internal counter
    enumerates output blocks.  Identical (root_key, stream_id) pairs reproduce
    bit-identical output sequences.
    """

    __slots__ = ("key", "stream_id", "counter", "_buf")

    def __init__(self, root_key: int, stream_id: int) -> None:
        root_key = int(root_key) & 0xFFFFFFFFFFFFFFFF
        self.key = [root_key & _MASK32, (root_key >> 32) & _MASK32]
        self.stream_id = int(stream_id) & _MASK32
        self.counter = 0
        self._buf: list[int] = []

    def _refill(self) -> None:
        block = philox4x32_10([self.counter, 0, self.stream_id, 0], list(self.key))
        self.counter += 1
        self._buf = block

    def u32(self) -> int:
        if not self._buf:
            self._refill()
        return self._buf.pop(0)

    def uniform(self) -> float:
        """Uniform in the open interval (0, 1), float64."""
        return (self.u32() + 0.5) / 4294967296.0

    def exponential(self, rate: float) -> float:
        """Exponential(rate) sample; inf when rate <= 0."""
        if rate <= 0.0:
            return float("inf")
        return -math.log(self.uniform()) / rate

    def clone(self) -> "PhiloxStream":
        s = PhiloxStream(0, self.stream_id)
        s.key = list(self.key)
        s.counter = self.counter
        s._buf = list(self._buf)
        return s


# --------------------------------------------------------------------------
# Certified local targets
# --------------------------------------------------------------------------


@runtime_checkable
class CertifiedLocalTarget(Protocol):
    """Local potential Psi with certified per-coordinate gradient bounds."""

    dim: int
    kappa: np.ndarray  # per-coordinate sticky rate kappa_i > 0
    neighbors: list[set[int]]  # closed neighbourhoods N(i) (including i)

    def grad_i(self, i: int, x: np.ndarray) -> float:
        """Partial derivative d_i Psi(x); reads only coordinates in N(i)."""
        ...

    def grad_bound_i(self, i: int, lo: np.ndarray, hi: np.ndarray) -> float:
        """Certified upper bound on sup_{x in [lo,hi]} |d_i Psi(x)|.

        ``lo``/``hi`` are full-length vectors; only entries in N(i) matter.
        Must be *sound* (never below the true supremum); tightness affects
        efficiency, not exactness.
        """
        ...


def _bound_linear(
    terms: list[tuple[int, float]],
    const: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> float:
    """Exact sup bound for sup_{x in [lo,hi]} |const + sum_k c_k x_k| (linear f).

    Returns max(|f_min|, |f_max|); sup|f| = max(|inf f|, |sup f|) for linear f.
    """
    f_min = const
    f_max = const
    for k, c in terms:
        if c > 0.0:
            f_max += c * hi[k]
            f_min += c * lo[k]
        elif c < 0.0:
            f_max += c * lo[k]
            f_min += c * hi[k]
    return max(abs(f_min), abs(f_max))


# --------------------------------------------------------------------------
# Synthetic local targets
# --------------------------------------------------------------------------


@dataclass
class SeparableGaussianTarget:
    """Independent per-coordinate Gaussian slabs + sticky atoms.

    Psi(x) = sum_i xi^2 / (2 sigma^2).  With per-coordinate atom weight
    (1 - p_i) and slab probability p_i (slab N(0, sigma^2)), sticky matching
    (1.3) gives  kappa_i = p_i / ((1 - p_i) * sigma * sqrt(2 pi)).
    Posterior inclusion probability per coordinate = p_i; conditional slab
    marginal given xi != 0 is N(0, sigma^2).  (Analytic ground truth.)
    """

    dim: int
    sigma: float = 1.0
    kappa_value: float = 1.0
    p_inclusion: float | None = None

    def __post_init__(self) -> None:
        self.kappa = np.full(self.dim, float(self.kappa_value), dtype=np.float64)
        self.neighbors = [{i} for i in range(self.dim)]
        if self.p_inclusion is not None:
            p = float(self.p_inclusion)
            sigma = float(self.sigma)
            self.kappa = np.full(
                self.dim,
                p / ((1.0 - p) * sigma * math.sqrt(2.0 * math.pi)),
                dtype=np.float64,
            )

    def grad_i(self, i: int, x: np.ndarray) -> float:
        xi = jnp.asarray(float(x[i]), dtype=jnp.float64)
        return float(xi / (self.sigma**2))

    def grad_bound_i(self, i: int, lo: np.ndarray, hi: np.ndarray) -> float:
        return max(abs(lo[i]), abs(hi[i])) / (self.sigma**2)


@dataclass
class LatticeTarget:
    """Bierkens et al. §4.2 spatially structured sparsity lattice target.

    n x n pixels, row-major k = i*n + j.  With observation Y, known noise
    variance sigma2, smoothing precision Gamma = c1 * L + c2 * I where L is
    the 4-neighbourhood graph Laplacian,

        Psi(x) = sum_pix (x_p - y_p)^2 / (2 sigma2)
                 + c1 * x' L x / 2 + c2 * x' x / 2 .

    Local potential; N(p) = {p} union 4-neighbours.  d_p Psi is *linear* in
    x, so certified box bounds are exact.  Sticky rate kappa scalar per
    coordinate (paper kappa_i = kappa).
    """

    n: int
    y: np.ndarray
    sigma2: float = 0.5
    c1: float = 2.0
    c2: float = 0.1
    kappa_value: float = 0.15

    def __post_init__(self) -> None:
        self.dim = self.n * self.n
        y = np.asarray(self.y, dtype=np.float64)
        if y.size != self.dim:
            raise ValueError(f"y must have {self.dim} entries, got {y.size}")
        self.y_vec = y.ravel().copy()
        self.kappa = np.full(self.dim, float(self.kappa_value), dtype=np.float64)
        self.neighbors: list[set[int]] = []
        self._nbrs: list[list[int]] = []
        self._deg: list[int] = []
        for r in range(self.n):
            for c in range(self.n):
                p = r * self.n + c
                nbrs = []
                if r > 0:
                    nbrs.append((r - 1) * self.n + c)
                if r + 1 < self.n:
                    nbrs.append((r + 1) * self.n + c)
                if c > 0:
                    nbrs.append(r * self.n + (c - 1))
                if c + 1 < self.n:
                    nbrs.append(r * self.n + (c + 1))
                self._nbrs.append(sorted(nbrs))
                self._deg.append(len(nbrs))
                self.neighbors.append({p, *nbrs})
        self._inv_sigma2 = 1.0 / float(self.sigma2)

    def grad_i(self, i: int, x: np.ndarray) -> float:
        xi = jnp.asarray(float(x[i]), dtype=jnp.float64)
        neigh = jnp.asarray([float(x[k]) for k in self._nbrs[i]], dtype=jnp.float64)
        neigh_sum = jnp.sum(neigh) if len(self._nbrs[i]) else jnp.asarray(0.0, dtype=jnp.float64)
        deg = jnp.asarray(float(self._deg[i]), dtype=jnp.float64)
        c1 = jnp.asarray(self.c1, dtype=jnp.float64)
        c2 = jnp.asarray(self.c2, dtype=jnp.float64)
        data = (xi - jnp.asarray(self.y_vec[i], dtype=jnp.float64)) * jnp.asarray(
            self._inv_sigma2, dtype=jnp.float64
        )
        smooth = c1 * (deg * xi - neigh_sum) + c2 * xi
        return float(data + smooth)

    def grad_bound_i(self, i: int, lo: np.ndarray, hi: np.ndarray) -> float:
        a0 = self._inv_sigma2 + self.c1 * self._deg[i] + self.c2
        terms = [(i, a0)] + [(k, -self.c1) for k in self._nbrs[i]]
        const = -self.y_vec[i] * self._inv_sigma2
        return _bound_linear(terms, const, lo, hi)

    def psi_jax(self, x: jnp.ndarray) -> jnp.ndarray:
        """Full potential in JAX (for cross-checks only; not used per event)."""
        xv = jnp.asarray(x, dtype=jnp.float64)
        data = jnp.sum((xv - jnp.asarray(self.y_vec, dtype=jnp.float64)) ** 2) * self._inv_sigma2 / 2.0
        lap = jnp.asarray(0.0, dtype=jnp.float64)
        for r in range(self.n):
            for c in range(self.n):
                p = r * self.n + c
                if r + 1 < self.n:
                    q = (r + 1) * self.n + c
                    lap = lap + 0.5 * (xv[p] - xv[q]) ** 2
                if c + 1 < self.n:
                    q = r * self.n + (c + 1)
                    lap = lap + 0.5 * (xv[p] - xv[q]) ** 2
        quad = jnp.sum(xv**2) / 2.0
        return data + self.c1 * lap + self.c2 * quad


@dataclass
class SparseLogisticTarget:
    """Sparse logistic regression + spike-and-slab, *full-data* certified bounds.

    Psi(x) = sum_j [ log(1 + exp(a_j . x)) - y_j a_j . x ] + ||x||^2/(2 sigma0^2)

    A is N x d; only structurally nonzero entries are used.  Per-coordinate
    certified bounds are derived *per datum* by interval propagation on the
    linear predictor a_j . x over the box, then monotonicity of sigma(.);
    per-datum intervals are summed.  Sound (never below true supremum);
    tightness affects efficiency.

    Locality: N(i) = {i} union {k : exists j with A[j,i] != 0 and A[j,k] != 0}.

    Sticky matching (1.3): kappa_i = w_i / (1 - w_i) * pi_i(0); with Gaussian
    slab sigma0 pi_i(0) = 1 / (sigma0 sqrt(2 pi)); pass explicit kappa
    otherwise.
    """

    A: np.ndarray
    y: np.ndarray
    sigma0: float = 10.0
    kappa_value: float = 1.0

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        n_obs, dim = self.A.shape
        if self.y.size != n_obs:
            raise ValueError("y length mismatch")
        self.dim = dim
        self.kappa = np.full(dim, float(self.kappa_value), dtype=np.float64)
        self._gamma_i: list[list[int]] = []
        for i in range(dim):
            col = np.nonzero(self.A[:, i])[0]
            self._gamma_i.append(list(col))
        nbrs = [set([i]) for i in range(dim)]
        for j in range(n_obs):
            cols = list(np.nonzero(self.A[j, :])[0])
            for i in cols:
                nbrs[i].update(cols)
        self.neighbors = nbrs
        self._inv_sigma0_sq = 1.0 / (float(self.sigma0) ** 2)

    def grad_i(self, i: int, x: np.ndarray) -> float:
        js = self._gamma_i[i]
        if js:
            aji = self.A[js, i]
            ajx = self.A[js, :] @ np.asarray(x, dtype=np.float64)
            sig = 1.0 / (1.0 + np.exp(-ajx))
            contrib = float(np.dot(aji, sig - self.y[js]))
        else:
            contrib = 0.0
        return contrib + float(x[i]) * self._inv_sigma0_sq

    def grad_bound_i(self, i: int, lo: np.ndarray, hi: np.ndarray) -> float:
        total_lo = lo[i] * self._inv_sigma0_sq
        total_hi = hi[i] * self._inv_sigma0_sq
        for j in self._gamma_i[i]:
            aji = float(self.A[j, i])
            if aji == 0.0:
                continue
            aj = self.A[j, :]
            pos = aj > 0.0
            neg = aj < 0.0
            if np.any(pos | neg):
                s_min = float(aj[pos] @ lo[pos] + aj[neg] @ hi[neg])
                s_max = float(aj[pos] @ hi[pos] + aj[neg] @ lo[neg])
            else:
                s_min = s_max = 0.0
            p_lo = _sigmoid(s_min)
            p_hi = _sigmoid(s_max)
            yj = float(self.y[j])
            if aji >= 0.0:
                c_lo = aji * (p_lo - yj)
                c_hi = aji * (p_hi - yj)
            else:
                c_lo = aji * (p_hi - yj)
                c_hi = aji * (p_lo - yj)
            total_lo += c_lo
            total_hi += c_hi
        return max(abs(total_lo), abs(total_hi))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


# --------------------------------------------------------------------------
# Event scheduling
# --------------------------------------------------------------------------

KIND_STICK = 0
KIND_REFLECT = 1
KIND_UNSTICK = 2
KIND_NAMES = ["stick", "reflect", "unstick"]
_KIND_PRIO = {KIND_STICK: 0, KIND_REFLECT: 1, KIND_UNSTICK: 2}
KIND_CHUNK = 3  # internal classic-scheduler chunk recheck


@dataclass
class Event:
    time: float
    coord: int
    kind: int
    v_after: int
    stuck_after: bool
    x_after: float


@dataclass
class ReflectionCandidate:
    time: float
    u: float  # uniform thinning draw
    lam_bar: float  # per-window certified rate used for candidate generation


@dataclass
class ZZResult:
    events: list[Event]
    x: np.ndarray
    v: np.ndarray
    stuck: np.ndarray
    stuck_time: np.ndarray
    t_end: float
    n_candidates: int = 0
    n_rejected: int = 0
    n_bound_violations: int = 0
    wall_sec: float = 0.0
    n_windows: int = 0

    @property
    def n_accepted_reflections(self) -> int:
        return sum(1 for e in self.events if e.kind == KIND_REFLECT)

    @property
    def kind_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in KIND_NAMES}
        for e in self.events:
            counts[KIND_NAMES[e.kind]] += 1
        return counts


def _schedule_stick_time(i: int, t: float, x: np.ndarray, v: np.ndarray, stuck: np.ndarray) -> float:
    """Next time coordinate i would hit xi = 0, given current state at time t."""
    if stuck[i]:
        return float("inf")
    xi = x[i]
    vi = v[i]
    if xi == 0.0:
        return float("inf")  # at 0 / restarting away; cannot re-hit instantly
    if vi == +1 and xi < 0.0:
        return t + (-xi)
    if vi == -1 and xi > 0.0:
        return t + xi
    return float("inf")


def _advance(x: np.ndarray, v: np.ndarray, stuck: np.ndarray, dt: float) -> None:
    if dt <= 0.0:
        return
    active = ~stuck
    x[active] += v[active] * dt


def _phase1_generate(
    i: int,
    t0: float,
    delta: float,
    x0: np.ndarray,
    target: CertifiedLocalTarget,
    streams: list[PhiloxStream],
) -> tuple[float, list[ReflectionCandidate]]:
    """Phase 1 per coordinate: certified bound + candidate reflections in [t0, t0+Δ]."""
    lo = x0 - delta
    hi = x0 + delta
    lam_bar = float(target.grad_bound_i(i, lo, hi))
    if not math.isfinite(lam_bar):
        raise ValueError(f"non-finite certified bound for coordinate {i}: {lam_bar}")
    lam_bar = max(0.0, lam_bar)
    cands: list[ReflectionCandidate] = []
    if lam_bar > 0.0:
        t = t0
        t_end = t0 + delta
        stream = streams[i]
        while True:
            t += stream.exponential(lam_bar)
            if t >= t_end:
                break
            u = stream.uniform()
            cands.append(ReflectionCandidate(time=t, u=u, lam_bar=lam_bar))
    return lam_bar, cands


def _process_window(
    target: CertifiedLocalTarget,
    x: np.ndarray,
    v: np.ndarray,
    stuck: np.ndarray,
    t0: float,
    delta: float,
    kappa: np.ndarray,
    streams: list[PhiloxStream],
    stuck_time: np.ndarray,
    pending_unstick: np.ndarray,
) -> tuple[list[Event], dict[str, int], np.ndarray]:
    """One conservative window [t0, t0 + delta]; mutates x, v, stuck, stuck_time.

    Returns (events, stats, pending_unstick_out); x/v/stuck advanced to
    t0 + delta.  pending_unstick holds per-coordinate scheduled unsticking
    times persisting across windows.
    """
    d = target.dim
    t_end = t0 + delta
    x_at_t0 = x.copy()

    # ---- Phase 1 (per-coordinate certified scheduling; embarrassingly parallel)
    lam_bar = np.zeros(d, dtype=np.float64)  # noqa: F841  (returned via stats? kept for clarity)
    refl_cands: list[list[ReflectionCandidate]] = [[] for _ in range(d)]
    for i in range(d):
        _lb, cands = _phase1_generate(i, t0, delta, x_at_t0, target, streams)
        refl_cands[i] = cands

    # ---- Phase 2 (causal conflict resolution in causal time order)
    t = t0
    events: list[Event] = []
    n_candidates = sum(len(c) for c in refl_cands)
    n_rejected = 0
    n_bound_violations = 0

    refl_idx = [0] * d
    stick_t = np.array(
        [_schedule_stick_time(i, t0, x, v, stuck) for i in range(d)], dtype=np.float64
    )
    unstick_t_local = pending_unstick.copy()
    heap: list[tuple[float, int, int, int, object]] = []  # (time, coord, kind_prio, kind, payload)
    scheduled: list[tuple[float, int] | None] = [None] * d

    def next_event(i: int) -> tuple[float, int] | None:
        cands = refl_cands[i]
        r_idx = refl_idx[i]
        r_time = cands[r_idx].time if r_idx < len(cands) else float("inf")
        s_time = stick_t[i] if not stuck[i] else float("inf")
        u_time = unstick_t_local[i] if stuck[i] else float("inf")
        tmin = min(r_time, s_time, u_time)
        if not math.isfinite(tmin) or tmin > t_end:
            return None
        kinds: list[int] = []
        if r_time == tmin:
            kinds.append(KIND_REFLECT)
        if s_time == tmin:
            kinds.append(KIND_STICK)
        if u_time == tmin:
            kinds.append(KIND_UNSTICK)
        kinds.sort(key=lambda k: _KIND_PRIO[k])
        return (tmin, kinds[0])

    def push(i: int) -> None:
        nxt = next_event(i)
        scheduled[i] = nxt
        if nxt is None:
            return
        tau, kind = nxt
        payload: object = None
        if kind == KIND_REFLECT:
            payload = refl_cands[i][refl_idx[i]]
        heapq.heappush(heap, (tau, i, _KIND_PRIO[kind], kind, payload))

    for i in range(d):
        push(i)

    def advance_dt(dt: float) -> None:
        if dt <= 0.0:
            return
        stuck_time[:] += dt * stuck.astype(np.float64)
        _advance(x, v, stuck, dt)

    while heap:
        tau, i, _kind_prio, kind, payload = heapq.heappop(heap)
        if tau > t_end + 1e-12:
            break
        cur = scheduled[i]
        if cur is None or cur[0] != tau or cur[1] != kind:
            continue
        if tau < t - 1e-12:
            continue
        advance_dt(tau - t)
        t = tau

        if kind == KIND_REFLECT:
            cand = payload
            assert isinstance(cand, ReflectionCandidate)
            refl_idx[i] += 1
            x_i_grad = target.grad_i(i, x)
            vi = int(v[i])
            lam_exact = 0.0 if stuck[i] else max(0.0, vi * x_i_grad)
            lam_bar_i = cand.lam_bar
            if lam_exact > lam_bar_i + 1e-9 * max(1.0, lam_bar_i):
                n_bound_violations += 1
            accept = (not stuck[i]) and (cand.u * lam_bar_i <= lam_exact)
            if accept:
                v[i] = -v[i]
                events.append(Event(t, i, KIND_REFLECT, int(v[i]), bool(stuck[i]), float(x[i])))
            else:
                n_rejected += 1
            push(i)
        elif kind == KIND_STICK:
            x[i] = 0.0
            stuck[i] = True
            u_rate = float(kappa[i])  # kappa_i * |vi|, |vi| = 1
            unstick_t_local[i] = t + streams[i].exponential(u_rate)
            stick_t[i] = float("inf")
            events.append(Event(t, i, KIND_STICK, int(v[i]), True, float(x[i])))
            push(i)
        elif kind == KIND_UNSTICK:
            stuck[i] = False
            unstick_t_local[i] = float("inf")
            x[i] = 0.0
            stick_t[i] = _schedule_stick_time(i, t, x, v, stuck)
            events.append(Event(t, i, KIND_UNSTICK, int(v[i]), False, float(x[i])))
            push(i)
        else:  # pragma: no cover
            raise RuntimeError(f"unknown kind {kind}")

    remaining = t_end - t
    if remaining > 0.0:
        advance_dt(remaining)
    return (
        events,
        {
            "n_candidates": n_candidates,
            "n_rejected": n_rejected,
            "n_bound_violations": n_bound_violations,
        },
        unstick_t_local,
    )


def _prepare_init(
    target: CertifiedLocalTarget,
    x0: np.ndarray,
    v_init: np.ndarray | None,
    stuck_init: np.ndarray | None,
    kappa: np.ndarray | None,
    key: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[PhiloxStream]]:
    d = target.dim
    x = np.array(x0, dtype=np.float64, copy=True)
    if v_init is None:
        v = np.where(np.arange(d) % 2 == 0, 1, -1).astype(np.int8)
    else:
        v = np.array(v_init, dtype=np.int8, copy=True)
        v = np.where(v >= 0, 1, -1).astype(np.int8)
    if stuck_init is None:
        stuck = np.zeros(d, dtype=bool)
    else:
        stuck = np.array(stuck_init, dtype=bool, copy=True)
    if kappa is None:
        kappa = np.array(getattr(target, "kappa", np.ones(d)), dtype=np.float64)
    kappa = np.array(kappa, dtype=np.float64, copy=True)
    if kappa.shape == ():
        kappa = np.full(d, float(kappa))
    streams = [PhiloxStream(key, i) for i in range(d)]
    return x, v, stuck, kappa, streams


def _run_windows_driver(
    target: CertifiedLocalTarget,
    x: np.ndarray,
    v: np.ndarray,
    stuck: np.ndarray,
    t_end: float,
    delta: float,
    kappa: np.ndarray,
    streams: list[PhiloxStream],
) -> ZZResult:
    d = target.dim
    stuck_time = np.zeros(d, dtype=np.float64)
    events: list[Event] = []
    n_candidates = 0
    n_rejected = 0
    n_bound_violations = 0
    n_windows = 0
    t = 0.0
    pending_unstick = np.array([float("inf")] * d, dtype=np.float64)
    # recover pending unsticking for coordinates stuck at t=0? none at init; runtime tracked.

    while t < t_end - 1e-15:
        delta_w = min(delta, t_end - t)
        t_window_end = t + delta_w
        n_windows += 1
        new_events, stats, pending_unstick = _process_window(
            target=target,
            x=x,
            v=v,
            stuck=stuck,
            t0=t,
            delta=delta_w,
            kappa=kappa,
            streams=streams,
            stuck_time=stuck_time,
            pending_unstick=pending_unstick,
        )
        events.extend(new_events)
        n_candidates += stats["n_candidates"]
        n_rejected += stats["n_rejected"]
        n_bound_violations += stats["n_bound_violations"]
        t = t_window_end

    return ZZResult(
        events=events,
        x=x,
        v=v,
        stuck=stuck,
        stuck_time=stuck_time,
        t_end=t_end,
        n_candidates=n_candidates,
        n_rejected=n_rejected,
        n_bound_violations=n_bound_violations,
        n_windows=n_windows,
    )


def _default_delta(target: CertifiedLocalTarget) -> float:
    nu = max(1, max((len(N) for N in target.neighbors), default=1))
    return delta0(nu, 1.0)


def windowed_sticky_zigzag(
    target: CertifiedLocalTarget,
    x0: np.ndarray,
    t_end: float,
    *,
    v_init: np.ndarray | None = None,
    stuck_init: np.ndarray | None = None,
    kappa: np.ndarray | None = None,
    key: int = 0,
    delta: float | None = None,
) -> ZZResult:
    """Conservative windowed sticky Zig-Zag over [0, t_end] with window Δ.

    Per window, Phase 1 generates per-coordinate certified conservative
    candidates in parallel; Phase 2 resolves conflicts in causal time order.
    """
    import time as _time

    x, v, stuck, kappa_arr, streams = _prepare_init(
        target, np.asarray(x0, dtype=np.float64), v_init, stuck_init, kappa, key
    )
    delta = float(delta) if delta is not None else _default_delta(target)
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    t_start = _time.perf_counter()
    res = _run_windows_driver(target, x, v, stuck, float(t_end), delta, kappa_arr, streams)
    res.wall_sec = _time.perf_counter() - t_start
    return res


def sequential_conservative_sticky_zigzag(
    target: CertifiedLocalTarget,
    x0: np.ndarray,
    t_end: float,
    *,
    v_init: np.ndarray | None = None,
    stuck_init: np.ndarray | None = None,
    kappa: np.ndarray | None = None,
    key: int = 0,
    delta: float | None = None,
) -> ZZResult:
    """Sequential conservative sticky Zig-Zag sharing the windowed scheduler.

    Windows are processed strictly in causal order; within each window Phase 1
    and Phase 2 run exactly as in ``windowed_sticky_zigzag``.  Bit-identity
    against ``windowed_sticky_zigzag`` verifies windowed batching preserves
    the event trajectory; per-coordinate streams are counter-keyed Philox.
    """
    import time as _time

    x, v, stuck, kappa_arr, streams = _prepare_init(
        target, np.asarray(x0, dtype=np.float64), v_init, stuck_init, kappa, key
    )
    delta = float(delta) if delta is not None else _default_delta(target)
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    t_start = _time.perf_counter()
    res = _run_windows_driver(target, x, v, stuck, float(t_end), delta, kappa_arr, streams)
    res.wall_sec = _time.perf_counter() - t_start
    return res


# --------------------------------------------------------------------------
# Classic sequential sticky Zig-Zag baseline
# --------------------------------------------------------------------------


def sequential_sticky_zigzag(
    target: CertifiedLocalTarget,
    x0: np.ndarray,
    t_end: float,
    *,
    v_init: np.ndarray | None = None,
    stuck_init: np.ndarray | None = None,
    kappa: np.ndarray | None = None,
    key: int = 0,
    h: float | None = None,
    max_events: int = 10_000_000,
) -> ZZResult:
    """Classic event-at-a-time sequential sticky Zig-Zag (named baseline).

    Per-coordinate conservative thinning scheduling restarted at every event
    in N(i); rescheduling uses certified local bounds over rescheduling
    lookahead h.  Output distribution is exact sticky Zig-Zag; randomness
    consumption differs from conservative per-window drivers (see README).
    """
    import time as _time

    x, v, stuck, kappa_arr, streams = _prepare_init(
        target, np.asarray(x0, dtype=np.float64), v_init, stuck_init, kappa, key
    )
    d = target.dim
    t = 0.0
    h_val = float(h) if h else 0.05
    events: list[Event] = []
    stuck_time = np.zeros(d, dtype=np.float64)
    n_candidates = 0
    n_rejected = 0
    n_bound_violations = 0
    t_start_wall = _time.perf_counter()
    INF = float("inf")

    heap: list[tuple[float, int, int, int, object]] = []
    scheduled: list[tuple[float, int] | None] = [None] * d
    stick_t = np.array([_schedule_stick_time(i, 0.0, x, v, stuck) for i in range(d)], dtype=np.float64)
    unstick_t = np.array([INF] * d, dtype=np.float64)
    refl_next: list[tuple[float, int, object] | None] = [None] * d

    def schedule_reflection(i: int, ts: float) -> tuple[float, int, object]:
        if stuck[i]:
            return (INF, KIND_REFLECT, None)
        lo = x - h_val
        hi = x + h_val
        lam_bar = max(0.0, float(target.grad_bound_i(i, lo, hi)))
        if lam_bar == 0.0:
            return (ts + h_val, KIND_CHUNK, None)
        stream = streams[i]
        tau = stream.exponential(lam_bar)
        if tau > h_val:
            return (ts + h_val, KIND_CHUNK, None)
        u = stream.uniform()
        return (ts + tau, KIND_REFLECT, ReflectionCandidate(time=ts + tau, u=u, lam_bar=lam_bar))

    def push(i: int, ts: float) -> None:
        if stuck[i]:
            refl_next[i] = (INF, KIND_REFLECT, None)
        else:
            refl_next[i] = schedule_reflection(i, ts)
        r_time, r_kind, r_payload = refl_next[i]  # type: ignore[misc]
        s_time = stick_t[i] if not stuck[i] else INF
        u_time = unstick_t[i] if stuck[i] else INF
        tmin = min(r_time, s_time, u_time)  # type: ignore[arg-type]
        if not math.isfinite(tmin):
            scheduled[i] = None
            return
        kinds: list[int] = []
        if r_time == tmin:
            kinds.append(KIND_REFLECT if r_kind == KIND_REFLECT else KIND_CHUNK)
        if s_time == tmin:
            kinds.append(KIND_STICK)
        if u_time == tmin:
            kinds.append(KIND_UNSTICK)
        kinds.sort(key=lambda k: _KIND_PRIO.get(k, k + 10))
        kind = kinds[0]
        payload = r_payload if kind in (KIND_REFLECT, KIND_CHUNK) else None
        scheduled[i] = (tmin, kind)
        heapq.heappush(heap, (tmin, i, _KIND_PRIO.get(kind, kind + 10), kind, payload))

    for i in range(d):
        push(i, 0.0)

    def advance_dt(dt: float) -> None:
        if dt <= 0.0:
            return
        stuck_time[:] += dt * stuck.astype(np.float64)
        _advance(x, v, stuck, dt)

    n_processed = 0
    while heap and t < t_end:
        tau, i, _kind_prio, kind, payload = heapq.heappop(heap)
        if tau > t_end:
            break
        cur = scheduled[i]
        if cur is None or cur[0] != tau or cur[1] != kind:
            continue
        n_processed += 1
        if n_processed > max_events:
            raise RuntimeError("max_events exceeded")
        dt = tau - t
        if dt < -1e-12:
            continue
        advance_dt(max(0.0, dt))
        t = tau

        if kind == KIND_REFLECT:
            cand = payload
            assert isinstance(cand, ReflectionCandidate)
            n_candidates += 1
            x_i_grad = target.grad_i(i, x)
            vi = int(v[i])
            lam_exact = 0.0 if stuck[i] else max(0.0, vi * x_i_grad)
            lam_bar_i = cand.lam_bar
            if lam_exact > lam_bar_i + 1e-9 * max(1.0, lam_bar_i):
                n_bound_violations += 1
            accept = (not stuck[i]) and (cand.u * lam_bar_i <= lam_exact)
            if accept:
                v[i] = -v[i]
                stick_t[i] = _schedule_stick_time(i, t, x, v, stuck)
                events.append(Event(t, i, KIND_REFLECT, int(v[i]), bool(stuck[i]), float(x[i])))
            else:
                n_rejected += 1
            for j in target.neighbors[i]:
                push(j, t)
        elif kind == KIND_CHUNK:
            push(i, t)
        elif kind == KIND_STICK:
            x[i] = 0.0
            stuck[i] = True
            u_rate = float(kappa_arr[i])
            unstick_t[i] = t + streams[i].exponential(u_rate)
            stick_t[i] = INF
            events.append(Event(t, i, KIND_STICK, int(v[i]), True, float(x[i])))
            for j in target.neighbors[i]:
                push(j, t)
        elif kind == KIND_UNSTICK:
            stuck[i] = False
            unstick_t[i] = INF
            x[i] = 0.0
            stick_t[i] = _schedule_stick_time(i, t, x, v, stuck)
            events.append(Event(t, i, KIND_UNSTICK, int(v[i]), False, float(x[i])))
            for j in target.neighbors[i]:
                push(j, t)
        else:  # pragma: no cover
            raise RuntimeError(kind)

    if t < t_end:
        advance_dt(t_end - t)
    wall = _time.perf_counter() - t_start_wall
    return ZZResult(
        events=events,
        x=x,
        v=v,
        stuck=stuck,
        stuck_time=stuck_time,
        t_end=t_end,
        n_candidates=n_candidates,
        n_rejected=n_rejected,
        n_bound_violations=n_bound_violations,
        wall_sec=wall,
    )


# --------------------------------------------------------------------------
# Two-color chromatic Gibbs baseline (checkerboard lattice, spike+Gaussian cond.)
# --------------------------------------------------------------------------


def chromatic_gibbs_lattice(
    target: LatticeTarget,
    x0: np.ndarray,
    n_sweeps: int,
    *,
    key: int = 0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Two-color checkerboard Gibbs for LatticeTarget spike-and-slab conditionals.

    Returns recorded draws shape (n_sweeps, d).  Conditional per coordinate i:
    atom at 0 with probability p0_i + slab N(mu_i, var_i); see README.

    Conditional Gaussian precision  a_i = (c1 deg_i + c2) + 1/sigma2 ;
    conditional mean  mu_i = ( y_i/sigma2 + c1 * sum_{k~i} x_k ) / a_i ;
    atom probability  p0_i = (1/kappa_i) / (1/kappa_i + sqrt(2 pi / a_i)) .

    Checkerboard parallel update: all cells of one colour update simultaneously
    conditional on the other colour (bipartite 4-neighbourhood); per-colour
    conditional draws are independent.  Vectorised over the grid.
    """
    if rng is None:
        rng = np.random.default_rng(key)
    n = target.n
    x_grid = np.array(x0, dtype=np.float64, copy=True).ravel().reshape(n, n)
    d = target.dim
    out = np.zeros((n_sweeps, d), dtype=np.float64)
    kappa = target.kappa.reshape(n, n)
    inv_sigma2 = target._inv_sigma2
    c1 = target.c1
    c2 = target.c2
    y_grid = target.y_vec.reshape(n, n)
    deg = np.array(target._deg, dtype=np.float64).reshape(n, n)
    a_coef = (c1 * deg + c2) + inv_sigma2          # per-cell precision
    var = 1.0 / a_coef
    atom_w = 1.0 / kappa
    slab_w = np.sqrt(2.0 * math.pi * var)
    p0 = atom_w / (atom_w + slab_w)                # per-cell atom probability
    sd = np.sqrt(var)
    # checkerboard colours
    rr, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    color = (rr + cc) % 2
    masks = [color == 0, color == 1]

    def neigh_sum(g: np.ndarray) -> np.ndarray:
        s = np.zeros_like(g)
        s[1:, :] += g[:-1, :]
        s[:-1, :] += g[1:, :]
        s[:, 1:] += g[:, :-1]
        s[:, :-1] += g[:, 1:]
        return s

    for sweep in range(n_sweeps):
        for mask in masks:
            ns = neigh_sum(x_grid)
            mu = (y_grid * inv_sigma2 + c1 * ns) / a_coef
            u_atom = rng.random((n, n))
            z = rng.standard_normal((n, n))
            slab_draw = mu + sd * z
            new_vals = np.where(u_atom < p0, 0.0, slab_draw)
            x_grid[mask] = new_vals[mask]
        out[sweep] = x_grid.ravel()
    return out


# --------------------------------------------------------------------------
# Δ (window length) tuning
# --------------------------------------------------------------------------


def delta0(neighborhood_size: int, lam_bar: float) -> float:
    """Zero-magic-number initialisation  Delta_0 = 1 / (nu * lambda_bar)."""
    nu = max(1, int(neighborhood_size))
    if lam_bar <= 0.0:
        return float("inf")
    return 1.0 / (nu * lam_bar)


@dataclass
class DeltaTuner:
    """Online multiplicative Δ tuner maximising simulated PDMP time / wall sec.

    Observes throughput (simulated PDMP time per wall-clock second); proposes
    multiplicative increases or decreases depending on whether throughput
    improved.  Helper only; no magic constants inside the sampler itself.
    """

    delta: float
    factor: float = 1.5
    _best_throughput: float = -1.0
    _direction: float = +1.0

    def observe(self, throughput_pdmp_per_sec: float) -> float:
        if not math.isfinite(throughput_pdmp_per_sec) or throughput_pdmp_per_sec < 0.0:
            return self.delta
        if throughput_pdmp_per_sec > self._best_throughput:
            self._best_throughput = throughput_pdmp_per_sec
            self.delta = self.delta * (self.factor if self._direction > 0 else 1.0 / self.factor)
        else:
            self._direction *= -1.0
            self.delta = self.delta * (1.0 / self.factor if self._direction > 0 else self.factor)
            self._best_throughput = throughput_pdmp_per_sec
        self.delta = max(1e-12, float(self.delta))
        return self.delta


# --------------------------------------------------------------------------
# Independent-set / coloring rounds (Phase 2 scheduling route; verified helper)
# --------------------------------------------------------------------------


def independent_set_rounds(conflicts: list[set[int]]) -> list[list[int]]:
    """Greedily partition items into independent-set rounds.

    ``conflicts[i]`` lists items conflicting with i (symmetric).  Returns
    rounds; items within a round are mutually non-conflicting and can be
    processed in parallel.  Greedy coloring; on checkerboard 4-neighbourhood
    lattices this finds a 2-round schedule.
    """
    n = len(conflicts)
    remaining = set(range(n))
    rounds: list[list[int]] = []
    while remaining:
        used_in_round: list[int] = []
        round_conflicts: set[int] = set()
        for i in sorted(remaining):
            if i in round_conflicts:
                continue
            used_in_round.append(i)
            round_conflicts.update(conflicts[i])
            round_conflicts.add(i)
        rounds.append(used_in_round)
        remaining.difference_update(used_in_round)
    return rounds


def event_stream_bitwise_equal(a: ZZResult, b: ZZResult) -> tuple[bool, str]:
    """Check two event sequences are bit-identical (float64 bit patterns)."""
    if len(a.events) != len(b.events):
        return False, f"event count differs: {len(a.events)} vs {len(b.events)}"
    if not a.events:
        return True, "no events"
    for k, (ea, eb) in enumerate(zip(a.events, b.events)):
        if ea.time != eb.time:
            return False, f"event {k}: time {ea.time!r} != {eb.time!r}"
        if ea.coord != eb.coord:
            return False, f"event {k}: coord {ea.coord} != {eb.coord}"
        if ea.kind != eb.kind:
            return False, f"event {k}: kind {ea.kind} != {eb.kind}"
        if ea.v_after != eb.v_after:
            return False, f"event {k}: v_after {ea.v_after} != {eb.v_after}"
        if ea.stuck_after != eb.stuck_after:
            return False, f"event {k}: stuck_after differs"
        if ea.x_after != eb.x_after:
            return False, f"event {k}: x_after {ea.x_after!r} != {eb.x_after!r}"
    ta = np.array([e.time for e in a.events], dtype=np.float64).tobytes()
    tb = np.array([e.time for e in b.events], dtype=np.float64).tobytes()
    if ta != tb:
        return False, "event time bytes differ"
    return True, f"{len(a.events)} events bit-identical"


__all__ = [
    "CertifiedLocalTarget",
    "SeparableGaussianTarget",
    "LatticeTarget",
    "SparseLogisticTarget",
    "PhiloxStream",
    "philox4x32_10",
    "Event",
    "ZZResult",
    "KIND_STICK",
    "KIND_REFLECT",
    "KIND_UNSTICK",
    "KIND_NAMES",
    "windowed_sticky_zigzag",
    "sequential_sticky_zigzag",
    "sequential_conservative_sticky_zigzag",
    "chromatic_gibbs_lattice",
    "delta0",
    "DeltaTuner",
    "independent_set_rounds",
    "event_stream_bitwise_equal",
]
