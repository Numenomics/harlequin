"""Windowed sticky Zig-Zag with certified lookahead (issue #16, proposal F3).

Sticky Zig-Zag (Bierkens, Grazzi, van der Meulen, Schauer 2023) targets

    mu(dx) ∝ exp(-Psi(x)) prod_i (dx_i + kappa_i^{-1} delta_0(dx_i)).

Coordinate i moves at speed v_i in {-1, +1}, reflects at rate [v_i d_i Psi(x)]^+,
sticks when it hits 0, and unsticks after an Exp(kappa_i) time with its old
velocity.  d_i Psi reads only the closed neighbourhood N(i).

Randomness protocol (shared by both samplers below).  Time is cut into windows
[k Delta, (k+1) Delta).  In window k coordinate i uses the dominating rate

    lam_bar_i = sup |d_i Psi| over the box x_j in [x_j(t0) - w, x_j(t0) + w], j in N(i),

where w is the window length; unit speed keeps every path inside that box, so
lam_bar_i dominates the true rate for every event history in the window.
Reflection candidates are the points of a rate-lam_bar_i Poisson process; the
j-th one uses the counter-keyed Philox block (k, j, i, REFLECT) and is accepted
iff u * lam_bar_i <= [v_i d_i Psi(x(tau))]^+.  The s-th unsticking delay of
coordinate i uses block (s, 0, i, UNSTICK).  Because every draw is addressed by
a counter, not by a stream position, the random numbers do not depend on the
order in which events are processed.

Two schedulers implement the same process:

* ``windowed_sticky_zigzag``: Phase 1 computes all bounds and candidates of a
  window at once (independent per coordinate).  Phase 2 resolves events in
  rounds: a coordinate whose earliest pending event (time, id) precedes the
  earliest pending event of every neighbour is causally safe, and all safe
  coordinates of a round form an independent set that could run in parallel.
* ``sequential_sticky_zigzag``: a textbook event-at-a-time sampler with one
  global priority queue, lazy candidate generation, and a bound refresh at
  every window boundary.  It shares no scheduling code with the windowed one.

Positions are stored lazily as (anchor time, anchor value, velocity), so both
compute x_i(s) = a_x + v (s - a_t) with the same floating-point operations and
can be compared bit for bit.  The PoC runs single-threaded; Phase 1 and the
rounds are written so they could be parallelised, not parallelised.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

# --------------------------------------------------------------------------
# Philox-4x32-10, counter-addressed
# --------------------------------------------------------------------------

_M32 = 0xFFFFFFFF
REFLECT_STREAM, UNSTICK_STREAM = 1, 2


def philox4x32_10(ctr: list[int], key: list[int]) -> list[int]:
    """Philox-4x32-10 block (Salmon et al. 2011)."""
    c0, c1, c2, c3 = (c & _M32 for c in ctr)
    k0, k1 = key[0] & _M32, key[1] & _M32
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & _M32, p1 & _M32, ((p0 >> 32) ^ c3 ^ k1) & _M32, p0 & _M32
        k0 = (k0 + 0x9E3779B9) & _M32
        k1 = (k1 + 0xBB67AE85) & _M32
    return [c0, c1, c2, c3]


def philox_uniforms(key: int, stream: int, coord: int, a: int, b: int) -> tuple[float, float]:
    """Two 53-bit uniforms in (0, 1) from the block addressed by (a, b, coord, stream)."""
    w = philox4x32_10([a, b, coord, stream], [key & _M32, (key >> 32) & _M32])
    s = 1.0 / 9007199254740992.0
    return (((w[0] >> 5) * 67108864.0 + (w[1] >> 6) + 0.5) * s,
            ((w[2] >> 5) * 67108864.0 + (w[3] >> 6) + 0.5) * s)


def next_candidate(key: int, coord: int, window: int, j: int, t_prev: float, lam: float) -> tuple[float, float]:
    """j-th reflection candidate (time, thinning uniform) of a coordinate in a window."""
    ue, ua = philox_uniforms(key, REFLECT_STREAM, coord, window, j)
    return t_prev + (-math.log(ue)) / lam, ua


def unstick_delay(key: int, coord: int, n_sticks: int, kappa: float) -> float:
    return -math.log(philox_uniforms(key, UNSTICK_STREAM, coord, n_sticks, 0)[0]) / kappa


# --------------------------------------------------------------------------
# Local targets with certified box bounds
# --------------------------------------------------------------------------


def _bound_linear(terms: list[tuple[int, float]], const: float, lo, hi) -> float:
    """sup over the box of |const + sum c_k x_k| (exact for a linear function)."""
    f_min = f_max = const
    for k, c in terms:
        if c > 0.0:
            f_max += c * hi[k]
            f_min += c * lo[k]
        else:
            f_max += c * lo[k]
            f_min += c * hi[k]
    return max(abs(f_min), abs(f_max))


@dataclass
class SeparableGaussianTarget:
    """Psi = sum x_i^2 / (2 sigma^2); kappa = p / ((1-p) sigma sqrt(2 pi)) gives inclusion p."""

    dim: int
    sigma: float = 1.0
    p_inclusion: float = 0.3

    def __post_init__(self) -> None:
        p, s = self.p_inclusion, self.sigma
        self.kappa = np.full(self.dim, p / ((1.0 - p) * s * math.sqrt(2.0 * math.pi)))
        self.neighbors = [[i] for i in range(self.dim)]

    def grad_i(self, i: int, x) -> float:
        return x[i] / self.sigma**2

    def grad_bound_i(self, i: int, lo, hi) -> float:
        return max(abs(lo[i]), abs(hi[i])) / self.sigma**2


@dataclass
class LatticeTarget:
    """Bierkens et al. §4.2 image denoising on an n x n grid (4-neighbourhood):

    Psi(x) = sum_p (x_p - y_p)^2 / (2 sigma2) + c1/2 sum_{p~q} (x_p - x_q)^2 + c2/2 |x|^2.
    d_p Psi is linear, so the box bound is the exact supremum."""

    n: int
    y: np.ndarray
    sigma2: float = 0.5
    c1: float = 2.0
    c2: float = 0.1
    kappa_value: float = 0.15

    def __post_init__(self) -> None:
        n = self.n
        self.dim = n * n
        self.y_vec = np.asarray(self.y, dtype=np.float64).ravel()
        self.kappa = np.full(self.dim, float(self.kappa_value))
        self.nbrs: list[list[int]] = []
        for r in range(n):
            for c in range(n):
                nb = [(r + dr) * n + (c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                      if 0 <= r + dr < n and 0 <= c + dc < n]
                self.nbrs.append(nb)
        self.neighbors = [[p, *nb] for p, nb in enumerate(self.nbrs)]
        self.inv_s2 = 1.0 / self.sigma2

    def diag(self, i: int) -> float:
        return self.inv_s2 + self.c1 * len(self.nbrs[i]) + self.c2

    def grad_i(self, i: int, x) -> float:
        s = 0.0
        for k in self.nbrs[i]:
            s += x[k]
        return self.diag(i) * x[i] - self.c1 * s - self.y_vec[i] * self.inv_s2

    def grad_bound_i(self, i: int, lo, hi) -> float:
        terms = [(i, self.diag(i))] + [(k, -self.c1) for k in self.nbrs[i]]
        return _bound_linear(terms, -self.y_vec[i] * self.inv_s2, lo, hi)

    def psi(self, x: np.ndarray) -> float:
        g = np.asarray(x, dtype=np.float64).reshape(self.n, self.n)
        edges = np.sum((g[1:, :] - g[:-1, :]) ** 2) + np.sum((g[:, 1:] - g[:, :-1]) ** 2)
        return float(np.sum((g.ravel() - self.y_vec) ** 2) * self.inv_s2 / 2
                     + self.c1 * edges / 2 + self.c2 * np.sum(g**2) / 2)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class SparseLogisticTarget:
    """Psi = sum_j [log(1 + e^{a_j.x}) - y_j a_j.x] + |x|^2 / (2 sigma0^2), full data.

    The box bound propagates an interval for each a_j.x, maps it through the
    monotone sigmoid, and sums the per-datum intervals."""

    A: np.ndarray
    y: np.ndarray
    sigma0: float = 5.0
    kappa_value: float = 1.0

    def __post_init__(self) -> None:
        A = np.asarray(self.A, dtype=np.float64)
        self.dim = A.shape[1]
        self.kappa = np.full(self.dim, float(self.kappa_value))
        self.rows = [[(int(k), float(A[j, k])) for k in np.flatnonzero(A[j])] for j in range(A.shape[0])]
        self.data_of = [[(j, float(A[j, i])) for j in np.flatnonzero(A[:, i])] for i in range(self.dim)]
        nb = [{i} for i in range(self.dim)]
        for row in self.rows:
            for i, _ in row:
                nb[i].update(k for k, _ in row)
        self.neighbors = [sorted(s) for s in nb]
        self.inv_s0 = 1.0 / self.sigma0**2

    def grad_i(self, i: int, x) -> float:
        g = x[i] * self.inv_s0
        for j, aji in self.data_of[i]:
            eta = 0.0
            for k, ajk in self.rows[j]:
                eta += ajk * x[k]
            g += aji * (_sigmoid(eta) - self.y[j])
        return g

    def grad_bound_i(self, i: int, lo, hi) -> float:
        g_lo, g_hi = lo[i] * self.inv_s0, hi[i] * self.inv_s0
        for j, aji in self.data_of[i]:
            e_lo = e_hi = 0.0
            for k, ajk in self.rows[j]:
                e_lo += ajk * (lo[k] if ajk > 0 else hi[k])
                e_hi += ajk * (hi[k] if ajk > 0 else lo[k])
            r_lo, r_hi = _sigmoid(e_lo) - self.y[j], _sigmoid(e_hi) - self.y[j]
            g_lo += aji * (r_lo if aji > 0 else r_hi)
            g_hi += aji * (r_hi if aji > 0 else r_lo)
        return max(abs(g_lo), abs(g_hi))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

STICK, REFLECT, UNSTICK = 0, 1, 2
KIND_NAMES = ("stick", "reflect", "unstick")


@dataclass(frozen=True)
class Event:
    time: float
    coord: int
    kind: int
    v_after: float
    x_after: float


@dataclass
class ZZResult:
    events: list[Event]
    anchor_x: np.ndarray
    anchor_t: np.ndarray
    v: np.ndarray
    stuck: np.ndarray
    stuck_time: np.ndarray       # total time spent at 0 in [0, t_end]
    t_end: float
    n_candidates: int = 0
    n_bound_violations: int = 0
    n_windows: int = 0
    n_rounds: int = 0            # windowed only: Phase-2 rounds summed over windows
    n_first_round: int = 0       # windowed only: events safe in the first round of their window
    wall_sec: float = 0.0

    def sorted_events(self) -> list[Event]:
        return sorted(self.events, key=lambda e: (e.time, e.coord, e.kind))

    def kind_counts(self) -> dict[str, int]:
        out = dict.fromkeys(KIND_NAMES, 0)
        for e in self.events:
            out[KIND_NAMES[e.kind]] += 1
        return out


def _windows(t_end: float, delta: float):
    k = 0
    while k * delta < t_end:
        yield k, k * delta, min((k + 1) * delta, t_end)
        k += 1


def _violates(lam: float, lam_bar: float) -> bool:
    return lam > lam_bar * (1.0 + 1e-12) + 1e-300


# --------------------------------------------------------------------------
# Windowed scheduler: Phase 1 + causal rounds
# --------------------------------------------------------------------------


def windowed_sticky_zigzag(target, x0, v0, t_end: float, delta: float, key: int, causal: bool = True) -> ZZResult:
    """``causal=False`` processes every pending event each round, ignoring
    neighbours (a deliberately wrong negative control for the identity check)."""
    import time as _time

    t_wall = _time.perf_counter()
    d = target.dim
    ax = np.array(x0, dtype=np.float64)
    at = np.zeros(d)
    v = np.array(v0, dtype=np.float64)
    stuck = np.zeros(d, dtype=bool)
    stick_start = np.zeros(d)
    unstick_at = np.full(d, np.inf)
    n_sticks = np.zeros(d, dtype=np.int64)
    stuck_time = np.zeros(d)
    nbrs = [[k for k in target.neighbors[i] if k != i] for i in range(d)]
    xbuf = np.zeros(d)
    events: list[Event] = []
    res = ZZResult(events, ax, at, v, stuck, stuck_time, t_end)

    for k, t0, t1 in _windows(t_end, delta):
        res.n_windows += 1
        w = t1 - t0
        # ---- Phase 1: per-coordinate bounds and candidates (independent over i)
        xt0 = np.where(stuck, ax, ax + v * (t0 - at))
        lo, hi = xt0 - w, xt0 + w
        lam_bar = np.zeros(d)
        cands: list[list[tuple[float, float]]] = [[] for _ in range(d)]
        for i in range(d):
            lam = target.grad_bound_i(i, lo, hi)
            lam_bar[i] = lam
            if lam > 0.0:
                t, j = t0, 0
                while True:
                    t, u = next_candidate(key, i, k, j, t, lam)
                    if t >= t1:
                        break
                    cands[i].append((t, u))
                    j += 1
        res.n_candidates += sum(len(c) for c in cands)
        ptr = [0] * d

        def pending(i: int):
            """Earliest own event of i inside the window as (time, kind), or None."""
            if stuck[i]:
                return (unstick_at[i], UNSTICK) if unstick_at[i] < t1 else None
            c = cands[i]
            while ptr[i] < len(c) and c[ptr[i]][0] <= at[i]:
                ptr[i] += 1             # candidates that fell into a stuck spell
            t_c = c[ptr[i]][0] if ptr[i] < len(c) else math.inf
            t_s = at[i] + abs(ax[i]) if v[i] * ax[i] < 0.0 else math.inf
            if t_s <= t_c:
                return (t_s, STICK) if t_s < t1 else None
            return (t_c, REFLECT) if t_c < t1 else None

        nxt = {i: e for i in range(d) if (e := pending(i)) is not None}
        first_round = True
        # ---- Phase 2: causal rounds
        while nxt:
            res.n_rounds += 1
            if causal:
                ready = [i for i, (t, _) in nxt.items()
                         if all(kk not in nxt or (t, i) < (nxt[kk][0], kk) for kk in nbrs[i])]
            else:
                ready = sorted(nxt)
            if first_round:
                res.n_first_round += len(ready)
                first_round = False
            for i in ready:
                tau, kind = nxt[i]
                if kind == REFLECT:
                    for kk in target.neighbors[i]:
                        xbuf[kk] = ax[kk] if stuck[kk] else ax[kk] + v[kk] * (tau - at[kk])
                    lam = max(0.0, v[i] * target.grad_i(i, xbuf))
                    res.n_bound_violations += _violates(lam, lam_bar[i])
                    u = cands[i][ptr[i]][1]
                    ptr[i] += 1
                    if u * lam_bar[i] <= lam:
                        ax[i], at[i], v[i] = xbuf[i], tau, -v[i]
                        events.append(Event(tau, i, REFLECT, float(v[i]), float(ax[i])))
                elif kind == STICK:
                    ax[i], at[i], stuck[i], stick_start[i] = 0.0, tau, True, tau
                    unstick_at[i] = tau + unstick_delay(key, i, int(n_sticks[i]), float(target.kappa[i]))
                    n_sticks[i] += 1
                    events.append(Event(tau, i, STICK, float(v[i]), 0.0))
                else:
                    ax[i], at[i], stuck[i] = 0.0, tau, False
                    stuck_time[i] += tau - stick_start[i]
                    unstick_at[i] = math.inf
                    events.append(Event(tau, i, UNSTICK, float(v[i]), 0.0))
                e = pending(i)
                if e is None:
                    del nxt[i]
                else:
                    nxt[i] = e
    stuck_time[stuck] += t_end - stick_start[stuck]
    res.wall_sec = _time.perf_counter() - t_wall
    return res


# --------------------------------------------------------------------------
# Sequential reference: one global event queue
# --------------------------------------------------------------------------


def sequential_sticky_zigzag(target, x0, v0, t_end: float, delta: float, key: int) -> ZZResult:
    import time as _time

    t_wall = _time.perf_counter()
    d = target.dim
    ax = [float(a) for a in x0]
    at = [0.0] * d
    v = [float(b) for b in v0]
    stuck = [False] * d
    stick_start = [0.0] * d
    unstick_at = [math.inf] * d
    n_sticks = [0] * d
    stuck_time = [0.0] * d
    events: list[Event] = []
    n_cand = n_viol = n_windows = 0

    lam_bar = [0.0] * d
    cand = [(math.inf, 0.0)] * d          # current candidate (time, u)
    cand_j = [0] * d
    version = [0] * d
    heap: list[tuple[float, int, int, int, int]] = []
    xbuf = [0.0] * d

    def pos(i: int, s: float) -> float:
        return ax[i] if stuck[i] else ax[i] + v[i] * (s - at[i])

    for k, t0, t1 in _windows(t_end, delta):
        n_windows += 1
        w = t1 - t0
        snap = np.array([pos(i, t0) for i in range(d)])
        lo, hi = snap - w, snap + w

        def advance_candidate(i: int) -> None:
            t_prev = cand[i][0] if cand_j[i] > 0 else t0
            t, u = next_candidate(key, i, k, cand_j[i], t_prev, lam_bar[i])
            cand_j[i] += 1
            cand[i] = (t, u) if t < t1 else (math.inf, 0.0)

        def schedule(i: int) -> None:
            version[i] += 1
            if stuck[i]:
                t, kind = unstick_at[i], UNSTICK
            else:
                while cand[i][0] <= at[i]:
                    advance_candidate(i)
                t_s = at[i] + abs(ax[i]) if v[i] * ax[i] < 0.0 else math.inf
                t, kind = (t_s, STICK) if t_s <= cand[i][0] else (cand[i][0], REFLECT)
            if t < t1:
                heapq.heappush(heap, (t, i, kind, version[i], 0))

        heap.clear()
        for i in range(d):
            lam_bar[i] = target.grad_bound_i(i, lo, hi)
            cand_j[i] = 0
            cand[i] = (math.inf, 0.0)
            if lam_bar[i] > 0.0:
                advance_candidate(i)
                n_cand += 1 if cand[i][0] < math.inf else 0
            schedule(i)

        while heap:
            tau, i, kind, ver, _ = heapq.heappop(heap)
            if ver != version[i]:
                continue
            if kind == REFLECT:
                for kk in target.neighbors[i]:
                    xbuf[kk] = pos(kk, tau)
                lam = max(0.0, v[i] * target.grad_i(i, xbuf))
                n_viol += _violates(lam, lam_bar[i])
                u = cand[i][1]
                advance_candidate(i)
                n_cand += 1 if cand[i][0] < math.inf else 0
                if u * lam_bar[i] <= lam:
                    ax[i], at[i], v[i] = xbuf[i], tau, -v[i]
                    events.append(Event(tau, i, REFLECT, v[i], ax[i]))
            elif kind == STICK:
                ax[i], at[i], stuck[i], stick_start[i] = 0.0, tau, True, tau
                unstick_at[i] = tau + unstick_delay(key, i, n_sticks[i], float(target.kappa[i]))
                n_sticks[i] += 1
                events.append(Event(tau, i, STICK, v[i], 0.0))
            else:
                ax[i], at[i], stuck[i] = 0.0, tau, False
                stuck_time[i] += tau - stick_start[i]
                unstick_at[i] = math.inf
                events.append(Event(tau, i, UNSTICK, v[i], 0.0))
            schedule(i)
    for i in range(d):
        if stuck[i]:
            stuck_time[i] += t_end - stick_start[i]
    return ZZResult(events, np.array(ax), np.array(at), np.array(v), np.array(stuck),
                    np.array(stuck_time), t_end, n_candidates=n_cand, n_bound_violations=n_viol,
                    n_windows=n_windows, wall_sec=_time.perf_counter() - t_wall)


def bitwise_identical(a: ZZResult, b: ZZResult) -> tuple[bool, str]:
    """Event lists (sorted by time, coord, kind) and final states equal bit for bit."""
    ea, eb = a.sorted_events(), b.sorted_events()
    if len(ea) != len(eb):
        return False, f"event count {len(ea)} vs {len(eb)}"
    for n, (p, q) in enumerate(zip(ea, eb)):
        if p != q:
            return False, f"first difference at event {n}: {p} vs {q}"
    for name in ("anchor_x", "anchor_t", "v", "stuck", "stuck_time"):
        if getattr(a, name).tobytes() != getattr(b, name).tobytes():
            return False, f"final {name} differs"
    return True, f"{len(ea)} events and final state bit-identical"


def delta0(nu: int, lam_bar: float) -> float:
    """Issue's initial window Delta_0 = 1 / (nu * lam_bar)."""
    return 1.0 / (max(1, nu) * lam_bar)


# --------------------------------------------------------------------------
# Baseline: two-colour chromatic Gibbs on the lattice
# --------------------------------------------------------------------------


def chromatic_gibbs_lattice(target: LatticeTarget, x0: np.ndarray, n_sweeps: int, seed: int) -> np.ndarray:
    """Checkerboard Gibbs with exact spike-and-slab conditionals; returns (n_sweeps, d).

    Given the rest, Psi in x_i is a_i x^2 / 2 - b_i x + const with
    a_i = 1/sigma2 + c1 deg_i + c2 and b_i = y_i/sigma2 + c1 sum_{k~i} x_k.
    Slab mass sqrt(2 pi / a_i) exp(b_i^2 / (2 a_i)), atom mass 1/kappa_i,
    slab law N(b_i / a_i, 1 / a_i)."""
    rng = np.random.default_rng(seed)
    n = target.n
    g = np.array(x0, dtype=np.float64).reshape(n, n)
    y = target.y_vec.reshape(n, n)
    a = np.array([target.diag(i) for i in range(target.dim)]).reshape(n, n)
    log_atom = -np.log(target.kappa.reshape(n, n))
    rr, cc = np.indices((n, n))
    masks = [(rr + cc) % 2 == 0, (rr + cc) % 2 == 1]
    out = np.zeros((n_sweeps, target.dim))
    for s in range(n_sweeps):
        for mask in masks:
            ns = np.zeros_like(g)
            ns[1:] += g[:-1]
            ns[:-1] += g[1:]
            ns[:, 1:] += g[:, :-1]
            ns[:, :-1] += g[:, 1:]
            b = y * target.inv_s2 + target.c1 * ns
            log_slab = 0.5 * np.log(2 * np.pi / a) + b**2 / (2 * a)
            p_atom = 1.0 / (1.0 + np.exp(log_slab - log_atom))
            draw = np.where(rng.random((n, n)) < p_atom, 0.0, b / a + rng.standard_normal((n, n)) / np.sqrt(a))
            g[mask] = draw[mask]
        out[s] = g.ravel()
    return out
