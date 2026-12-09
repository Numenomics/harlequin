"""[MUTABLE] Randomized bracket-level telescoping estimators for normalized posterior functionals.

Implements the Rhee-Glynn single-term randomized telescoping estimator

    H = a_0 + Delta_L / p_L,        Delta_l = a_l - a_{l-1},

on top of a deterministic interval-arithmetic bracket engine for the normalized
posterior ratio mu = int h f / int f, plus the event-probability (uniform-U)
variant that refines until a fixed uniform draw falls outside the bracket.

The bracket engine uses second-order panel enclosures: for a panel [x0, x1] of
width w, with g = h f,

    int_panel g  in  w g(c) +/- (w^2 / 2) sup_panel |g'|,

where the value at the midpoint c and the derivative enclosure come from
forward-mode interval automatic differentiation.  For a smooth integrand the
panel error is O(w^3) per panel and O(w^2) in total, so the bracket midpoint
converges at rate s = 2.  For a density with a square-root kink the panel that
contains the kink dominates with O(w^{3/2}) per panel and O(w^{3/2}) in total,
so s = 1.5.  With n_l = 2^(rho l) panels the bracket cost is O(2^(rho l)),
i.e. work exponent r = rho.

The arithmetic is float64 without outward rounding, so the enclosures are
numerical brackets, not machine-certified ones; the floating-point precision
floor is exactly the limitation the proposal calls out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

ArrayLike = float | np.ndarray


# ---------------------------------------------------------------------------
# Interval arithmetic (vectorised over numpy arrays, float64)
# ---------------------------------------------------------------------------


def _as_interval(x: "Interval | ArrayLike") -> "Interval":
    if isinstance(x, Interval):
        return x
    a = np.asarray(x, dtype=np.float64)
    return Interval(a, a)


@dataclass(frozen=True)
class Interval:
    """Closed interval [lo, hi], elementwise over numpy arrays."""

    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self) -> None:
        lo = np.asarray(self.lo, dtype=np.float64)
        hi = np.asarray(self.hi, dtype=np.float64)
        if np.any(lo > hi):
            raise ValueError("Invalid interval: lo > hi.")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    # -- constructors ------------------------------------------------------
    @classmethod
    def point(cls, x: ArrayLike) -> "Interval":
        a = np.asarray(x, dtype=np.float64)
        return cls(a, a)

    # -- arithmetic --------------------------------------------------------
    def __add__(self, other: "Interval | ArrayLike") -> "Interval":
        o = _as_interval(other)
        return Interval(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other: "Interval | ArrayLike") -> "Interval":
        return self + (-_as_interval(other))

    def __rsub__(self, other: "Interval | ArrayLike") -> "Interval":
        return _as_interval(other) - self

    def __mul__(self, other: "Interval | ArrayLike") -> "Interval":
        o = _as_interval(other)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Interval(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3])),
                        np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3])))

    __rmul__ = __mul__

    def __truediv__(self, other: "Interval | ArrayLike") -> "Interval":
        o = _as_interval(other)
        if np.any((o.lo <= 0.0) & (o.hi >= 0.0)):
            raise ZeroDivisionError("Interval division by an interval containing zero.")
        return self * Interval(1.0 / o.hi, 1.0 / o.lo)

    def reciprocal_unbounded(self) -> "Interval":
        """1 / self, returning an unbounded interval when self contains zero."""
        contains_zero = (self.lo <= 0.0) & (self.hi >= 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.where(contains_zero, -np.inf, 1.0 / self.hi)
            hi = np.where(contains_zero, np.inf, 1.0 / self.lo)
        return Interval(lo, hi)

    def __rtruediv__(self, other: "Interval | ArrayLike") -> "Interval":
        return _as_interval(other) / self

    # -- elementary functions ---------------------------------------------
    def exp(self) -> "Interval":
        return Interval(np.exp(self.lo), np.exp(self.hi))

    def sin(self) -> "Interval":
        return (self - 0.5 * np.pi).cos()

    def cos(self) -> "Interval":
        lo, hi = self.lo, self.hi
        two_pi = 2.0 * np.pi
        c_lo, c_hi = np.cos(lo), np.cos(hi)
        out_lo = np.minimum(c_lo, c_hi)
        out_hi = np.maximum(c_lo, c_hi)
        # max = 1 when the panel contains a multiple of 2*pi
        k_max = np.ceil(lo / two_pi)
        has_max = (k_max * two_pi) <= hi
        # min = -1 when the panel contains pi + 2*pi*k
        k_min = np.ceil((lo - np.pi) / two_pi)
        has_min = (k_min * two_pi + np.pi) <= hi
        out_hi = np.where(has_max, 1.0, out_hi)
        out_lo = np.where(has_min, -1.0, out_lo)
        return Interval(out_lo, out_hi)

    def sqrt(self) -> "Interval":
        if np.any(self.lo < 0.0):
            raise ValueError("sqrt of an interval with negative lower bound.")
        return Interval(np.sqrt(self.lo), np.sqrt(self.hi))

    def abs(self) -> "Interval":
        lo, hi = self.lo, self.hi
        out_lo = np.where(lo >= 0.0, lo, np.where(hi <= 0.0, -hi, 0.0))
        out_hi = np.maximum(np.abs(lo), np.abs(hi))
        return Interval(out_lo, out_hi)

    def sign(self) -> "Interval":
        lo, hi = self.lo, self.hi
        out_lo = np.where(lo > 0.0, 1.0, np.where(hi < 0.0, -1.0, -1.0))
        out_hi = np.where(hi < 0.0, -1.0, np.where(lo > 0.0, 1.0, 1.0))
        return Interval(out_lo, out_hi)

    def __pow__(self, p: float) -> "Interval":
        if float(p) == 0.5:
            return self.sqrt()
        if float(p).is_integer() and p >= 0:
            out = Interval.point(1.0)
            for _ in range(int(p)):
                out = out * self
            return out
        if np.any(self.lo < 0.0):
            raise ValueError("Non-integer power of an interval crossing zero.")
        log = Interval(np.log(self.lo), np.log(self.hi))
        return (log * float(p)).exp()


# ---------------------------------------------------------------------------
# Forward-mode jets over intervals
# ---------------------------------------------------------------------------


def _as_jet(x: "Jet | Interval | ArrayLike") -> "Jet":
    if isinstance(x, Jet):
        return x
    if isinstance(x, Interval):
        return Jet(x, Interval.point(0.0), Interval.point(0.0))
    a = np.asarray(x, dtype=np.float64)
    return Jet(Interval.point(a), Interval.point(0.0), Interval.point(0.0))


@dataclass(frozen=True)
class Jet:
    """Value, first and second derivative, all interval-valued (forward-mode AD)."""

    val: Interval
    der: Interval
    der2: Interval

    def __add__(self, other: "Jet | Interval | ArrayLike") -> "Jet":
        o = _as_jet(other)
        return Jet(self.val + o.val, self.der + o.der, self.der2 + o.der2)

    __radd__ = __add__

    def __neg__(self) -> "Jet":
        return Jet(-self.val, -self.der, -self.der2)

    def __sub__(self, other: "Jet | Interval | ArrayLike") -> "Jet":
        return self + (-_as_jet(other))

    def __rsub__(self, other: "Jet | Interval | ArrayLike") -> "Jet":
        return _as_jet(other) - self

    def __mul__(self, other: "Jet | Interval | ArrayLike") -> "Jet":
        o = _as_jet(other)
        return Jet(
            self.val * o.val,
            self.der * o.val + self.val * o.der,
            self.der2 * o.val + 2.0 * (self.der * o.der) + self.val * o.der2,
        )

    __rmul__ = __mul__

    def __truediv__(self, other: "Jet | Interval | ArrayLike") -> "Jet":
        o = _as_jet(other)
        val = self.val / o.val
        der = (self.der * o.val - self.val * o.der) / (o.val * o.val)
        der2 = (
            self.der2 / o.val
            - 2.0 * (self.der * o.der) / (o.val * o.val)
            + 2.0 * (self.val * (o.der * o.der)) / (o.val * o.val * o.val)
            - (self.val * o.der2) / (o.val * o.val)
        )
        return Jet(val, der, der2)

    def exp(self) -> "Jet":
        v = self.val.exp()
        return Jet(v, self.der * v, (self.der2 + self.der * self.der) * v)

    def cos(self) -> "Jet":
        c, s = self.val.cos(), self.val.sin()
        return Jet(c, -self.der * s, -self.der2 * s - (self.der * self.der) * c)

    def sin(self) -> "Jet":
        c, s = self.val.cos(), self.val.sin()
        return Jet(s, self.der * c, self.der2 * c - (self.der * self.der) * s)

    def sqrt(self) -> "Jet":
        v = self.val.sqrt()
        inv = v.reciprocal_unbounded()
        return Jet(v, 0.5 * (self.der * inv), 0.5 * (self.der2 * inv) - 0.25 * ((self.der * self.der) * (inv * inv * inv)))

    def abs(self) -> "Jet":
        s = self.val.sign()
        return Jet(self.val.abs(), self.der * s, self.der2 * s)

    def __pow__(self, p: float) -> "Jet":
        if float(p) == 0.5:
            return self.sqrt()
        v = self.val ** p
        d1 = p * (self.val ** (p - 1))
        d2 = p * (p - 1) * (self.val ** (p - 2))
        return Jet(v, d1 * self.der, d2 * (self.der * self.der) + d1 * self.der2)


# ---------------------------------------------------------------------------
# Deterministic bracket engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetFamily:
    """A normalized-functional test family on [0, 1]."""

    name: str
    f: Callable[[Jet], Jet]
    h: Callable[[Jet], Jet]
    true_mu: float
    analytic_s: float
    description: str


@dataclass(frozen=True)
class BracketLevel:
    level: int
    n_panels: int
    lo: float
    hi: float
    mid: float
    width: float
    den_lo: float
    work: int


def _panel_bounds(
    family: TargetFamily, x0: np.ndarray, x1: np.ndarray
) -> tuple[Interval, Interval]:
    """Panel enclosures of int h f and int f.

    Uses the second-order Taylor panel bound

        int_panel g in w g(c) +/- (w^3 / 24) sup_panel |g''|

    when the curvature enclosure is finite, and falls back to the plain
    interval enclosure ``w * g([x0, x1])`` on panels where it is not (the
    square-root kink, where the derivative is unbounded).
    """
    one = Interval.point(1.0)
    box = Interval(x0, x1)
    jf = family.f(Jet(box, one, Interval.point(0.0)))
    jh = family.h(Jet(box, one, Interval.point(0.0)))
    jg = jf * jh

    mid = 0.5 * (x0 + x1)
    f_c = family.f(Jet(Interval.point(mid), one, Interval.point(0.0))).val
    h_c = family.h(Jet(Interval.point(mid), one, Interval.point(0.0))).val
    g_c = f_c * h_c

    w = x1 - x0

    def _integrate(jv: Jet, point_val: Interval) -> Interval:
        d2 = np.maximum(np.abs(jv.der2.lo), np.abs(jv.der2.hi))
        finite = np.isfinite(d2)
        err2 = (w**3 / 24.0) * d2
        lo2 = np.where(finite, w * point_val.lo - err2, w * jv.val.lo)
        hi2 = np.where(finite, w * point_val.hi + err2, w * jv.val.hi)
        # Intersect with the plain interval enclosure: both enclose the integral,
        # and the plain lower bound stays positive for a positive density even
        # when the curvature bound is enormous near a near-singularity.
        lo = np.maximum(lo2, w * jv.val.lo)
        hi = np.minimum(hi2, w * jv.val.hi)
        return Interval(np.sum(lo), np.sum(hi))

    return _integrate(jg, g_c), _integrate(jf, f_c)


def build_levels(
    family: TargetFamily,
    rho: int = 1,
    lmax: int = 12,
    panel_offset: int = 0,
) -> list[BracketLevel]:
    """Build nested deterministic brackets for levels 0..lmax with n_l = 2^(panel_offset + rho*l) panels."""
    levels: list[BracketLevel] = []
    prev: BracketLevel | None = None
    for ell in range(lmax + 1):
        n = 1 << (int(panel_offset) + int(rho) * ell)
        edges = np.arange(n + 1, dtype=np.float64) / n
        num, den = _panel_bounds(family, edges[:-1], edges[1:])
        if not np.isfinite(float(den.lo)) or float(den.lo) <= 0.0:
            raise ValueError(
                f"{family.name}: denominator lower bound is not positive at level {ell} "
                f"(den_lo={float(den.lo):.3e})."
            )
        ratio = num / den
        lo, hi = float(ratio.lo), float(ratio.hi)
        if prev is not None:
            lo = max(lo, prev.lo)
            hi = min(hi, prev.hi)
            if lo > hi:
                raise ValueError(f"{family.name}: empty bracket intersection at level {ell}.")
        prev = BracketLevel(
            level=ell,
            n_panels=n,
            lo=lo,
            hi=hi,
            mid=0.5 * (lo + hi),
            width=hi - lo,
            den_lo=float(den.lo),
            work=2 * n,  # target evaluations: interval jet + midpoint per panel
        )
        levels.append(prev)
    return levels


def convergence_exponent(
    levels: list[BracketLevel], floor: float = 1e-12, min_level: int = 1
) -> float:
    """Estimate s from the geometric decay of bracket widths: width_l ~ 2^(-s l)."""
    ell = np.array([lv.level for lv in levels], dtype=np.float64)
    width = np.array([lv.width for lv in levels], dtype=np.float64)
    keep = (width > floor) & (ell >= min_level)
    if int(np.sum(keep)) < 3:
        return float("nan")
    slope = np.polyfit(ell[keep], np.log2(width[keep]), 1)[0]
    return float(-slope)


def work_exponent(levels: list[BracketLevel]) -> float:
    """Estimate r from the growth of per-level work: work_l ~ 2^(r l)."""
    ell = np.array([lv.level for lv in levels], dtype=np.float64)
    work = np.array([lv.work for lv in levels], dtype=np.float64)
    keep = ell > 0
    slope = np.polyfit(ell[keep], np.log2(work[keep]), 1)[0]
    return float(slope)


# ---------------------------------------------------------------------------
# Randomized telescoping estimators
# ---------------------------------------------------------------------------


def geometric_probs(gamma: float, lmax: int) -> np.ndarray:
    """p_l proportional to 2^(-gamma l) on l = 1..lmax."""
    logits = -float(gamma) * np.arange(1, lmax + 1, dtype=np.float64) * np.log(2.0)
    logits -= np.max(logits)
    p = np.exp(logits)
    return p / np.sum(p)


@dataclass(frozen=True)
class Replicates:
    values: np.ndarray
    work: np.ndarray
    level: np.ndarray
    censored: np.ndarray


def single_term_replicates(
    key: jax.Array,
    levels: list[BracketLevel],
    p: np.ndarray,
    n_rep: int,
) -> Replicates:
    """Rhee-Glynn single-term estimator H = a_0 + Delta_L / p_L with work for levels L-1 and L."""
    lmax = int(len(p))
    a = np.array([lv.mid for lv in levels[: lmax + 1]])
    work = np.array([lv.work for lv in levels[: lmax + 1]], dtype=np.float64)
    logits = jnp.asarray(np.log(np.maximum(p, 1e-300)))
    draws = np.asarray(jax.random.categorical(key, logits, shape=(n_rep,))) + 1  # in 1..lmax
    delta = a[draws] - a[draws - 1]
    values = a[0] + delta / p[draws - 1]
    works = work[draws] + work[draws - 1]
    censored = draws == lmax
    return Replicates(values, works, draws, censored)


def event_replicates(
    key: jax.Array,
    levels: list[BracketLevel],
    n_rep: int,
) -> Replicates:
    """Event-probability variant: draw U once, refine until U leaves the bracket.

    H = a_0 + sum_{l=1}^{tau} Delta_l / width_{l-1}, where tau is the first level
    whose bracket excludes U (or the cap).  Because the brackets are nested,
    P(tau >= l) = width_{l-1}, so E[H] = mu exactly and
    E[work] = work_0 + sum_{l>=1} work_l * width_{l-1}, finite iff s > r.
    """
    lmax = len(levels) - 1
    a = np.array([lv.mid for lv in levels])
    w = np.array([lv.width for lv in levels])
    work = np.array([lv.work for lv in levels], dtype=np.float64)

    u = np.asarray(jax.random.uniform(key, (n_rep,), dtype=jnp.float64))
    values = np.full(n_rep, a[0])
    works = np.full(n_rep, work[0])
    tau = np.zeros(n_rep, dtype=np.int64)
    inside0 = (u >= levels[0].lo) & (u <= levels[0].hi)
    stopped = ~inside0
    for ell in range(1, lmax + 1):
        add = ~stopped
        values = np.where(add, values + (a[ell] - a[ell - 1]) / w[ell - 1], values)
        works = np.where(add, works + work[ell], works)
        tau = np.where(add, ell, tau)
        inside = (u >= levels[ell].lo) & (u <= levels[ell].hi)
        stopped = stopped | (add & ~inside)
    censored = (~stopped) & (tau == lmax)
    return Replicates(values, works, tau, censored)


def expected_event_work(levels: list[BracketLevel], upto: int | None = None) -> np.ndarray:
    """Truncated E[work] = work_0 + sum_{l=1}^{K} work_l * width_{l-1} (a deterministic diagnostic)."""
    k = len(levels) - 1 if upto is None else int(upto)
    cum = np.empty(k + 1)
    cum[0] = float(levels[0].work)
    for ell in range(1, k + 1):
        cum[ell] = cum[ell - 1] + float(levels[ell].work) * float(levels[ell - 1].width)
    return cum


def tail_sums(levels: list[BracketLevel], gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Partial work and variance sums for the single-term estimator.

    work_tail(K) = sum_{l=K}^{lmax} p_l work_l   (finite iff gamma > r)
    var_tail(K)  = sum_{l=K}^{lmax} Delta_l^2 / p_l (finite iff gamma < 2 s)
    Returns cumulative-from-K arrays for K = 1..lmax.
    """
    lmax = len(levels) - 1
    p = geometric_probs(gamma, lmax)
    a = np.array([lv.mid for lv in levels])
    work = np.array([lv.work for lv in levels], dtype=np.float64)
    delta = a[1:] - a[:-1]
    work_terms = p * work[1:]
    var_terms = delta**2 / p
    work_tail = np.cumsum(work_terms[::-1])[::-1]
    var_tail = np.cumsum(var_terms[::-1])[::-1]
    return work_tail, var_tail


# ---------------------------------------------------------------------------
# Censoring-safe resumable replicate logger
# ---------------------------------------------------------------------------


class ReplicateLogger:
    """Append-only JSONL logger; censored replicates are recorded, never dropped."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append_many(
        self,
        estimator: str,
        values: np.ndarray,
        work: np.ndarray,
        level: np.ndarray,
        censored: np.ndarray,
        start_index: int | None = None,
    ) -> int:
        existing = self.completed()
        start = existing if start_index is None else int(start_index)
        with self.path.open("a", encoding="utf-8") as fh:
            for i in range(len(values)):
                fh.write(
                    json.dumps(
                        {
                            "index": start + i,
                            "estimator": estimator,
                            "value": float(values[i]),
                            "work": float(work[i]),
                            "level": int(level[i]),
                            "censored": bool(censored[i]),
                        }
                    )
                    + "\n"
                )
        return self.completed()

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def completed(self) -> int:
        return len(self.load())

    def censored_count(self) -> int:
        return int(sum(1 for r in self.load() if r["censored"]))


__all__ = [
    "Interval",
    "Jet",
    "TargetFamily",
    "BracketLevel",
    "Replicates",
    "ReplicateLogger",
    "build_levels",
    "convergence_exponent",
    "work_exponent",
    "geometric_probs",
    "single_term_replicates",
    "event_replicates",
    "expected_event_work",
    "tail_sums",
]
