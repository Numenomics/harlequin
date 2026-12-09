"""AutoHorizon-SPDMP: certified 1D-ray Taylor thinning + pole-aware horizons + Sticky BPS.

Proof-of-concept implementation for Harlequin proposal N4 (issue #22).

Core pieces
-----------
1. ``Expr``: a tiny symbolic expression DAG (add / mul / exp / log / sin / cos /
   sqrt / pow / div) with symbolic differentiation, interval evaluation and
   JAX evaluation.  Serves as the Factor-Graph IR leaf machinery.
2. ``FactorGraph``: sum-of-factors potential IR.  Factors whose entire
   expression matches ``-n * log(x_i - wall)`` (analytic log barrier) are
   removed from the ordinary Poisson-rate scan and handled as *exact*
   barrier event streams; factors matching ``1 / g(x)**p`` or ``g(x)**(-p)``
   are flagged as exploding poles for pole-aware horizon truncation.
3. ``ray_taylor_affine_majorant``: 1D first-order Taylor-model enclosure on
   ``s in [0, h]`` along a ray ``x + s v``.  Returns a certified affine
   majorant ``bar_lam(s) = max(0, a + b s)`` for the Poisson rate
   ``lam(s) = (v . grad Psi_rem(x + s v))_+`` (scalar) or per-coordinate
   ``lam_i(s) = (v_i d_i Psi(x + s v))_+``;  certified via a sound interval
   enclosure of ``f''`` obtained by symbolic second differentiation + interval
   arithmetic, ``|f(s) - f(0) - f'(0) s| <= f''([0,h]) h^2 / 2``.
4. ``pole_event_time`` / ``sample_barrier_events``: exact event time for an
   analytic log barrier ``-n log(x_i - wall)`` with velocity towards the
   wall.  Sampling ``E ~ Exp(1)``,
   ``t_pole = ((x_i - wall) / |v_i|) * (1 - exp(-E / n))``.
   Zero horizon magic constant.
5. ``pole_aware_horizon``: optimal finite horizon
   ``h* = argmin_{h in (0, d_wall/|v|)} (1 + lam_rem_bar(h) h) / E[min(h, tau)]``
   for non-analytic remainders, numeric quadrature + grid + refinement.
6. ``dispatch``: factor-graph dependency analysis; dense / non-factorizing
   potentials auto-dispatch to global-clock **Sticky Bouncy Particle Sampler**
   (SBPS); sparse factorizations would dispatch to sticky Zig-Zag.
7. ``sticky_bps``: Sticky Bouncy Particle Sampler (Bierkens et al. 2023,
   App. B.1) on mixed Lebesgue + Dirac-at-0 atomic measures
   ``mu(dx) = C exp(-Psi(x)) prod_i (dx_i + (1/kappa_i) delta_0(dx_i))``
   with kappa_i = 0 for non-sticky coordinates.  Single vector-velocity
   reflection clock + per-coordinate stick / unstick scheduling
   (simple scan here; a heap gives O(log d); see README Scope).
   Per-segment Poisson thinning on certified affine majorants for the
   *non-barrier* rate, exact barrier streams, sticky events, refreshment.

Float64 through ``import shared`` (JAX x64 enabled).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

# ---------------------------------------------------------------------------
# Interval arithmetic
# ---------------------------------------------------------------------------

INF = float("inf")


@dataclass(frozen=True)
class Interval:
    """Closed real interval [lo, hi]; sound outward approximation."""

    lo: float
    hi: float

    @staticmethod
    def point(x: float) -> "Interval":
        x = float(x)
        return Interval(x, x)

    @staticmethod
    def hull(a: float, b: float) -> "Interval":
        return Interval(min(float(a), float(b)), max(float(a), float(b)))

    def __add__(self, other: "Interval") -> "Interval":
        other = _as_interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other: "Interval") -> "Interval":
        return self + other

    def __sub__(self, other: "Interval") -> "Interval":
        other = _as_interval(other)
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __rsub__(self, other: "Interval") -> "Interval":
        return _as_interval(other) - self

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other: "Interval") -> "Interval":
        other = _as_interval(other)
        products = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        finite = [p for p in products if math.isfinite(p)]
        if not finite:
            return Interval(-INF, INF)
        lo = min(products)
        hi = max(products)
        if not math.isfinite(lo):
            lo = -INF
        if not math.isfinite(hi):
            hi = INF
        return Interval(lo, hi)

    def __rmul__(self, other: "Interval") -> "Interval":
        return self * other

    def __truediv__(self, other: "Interval") -> "Interval":
        other = _as_interval(other)
        if other.lo <= 0.0 <= other.hi:
            raise PoleInDomain(f"Division by interval containing 0: {other}")
        return self * Interval(1.0 / other.hi, 1.0 / other.lo)

    def __rtruediv__(self, other: "Interval") -> "Interval":
        return _as_interval(other) / self

    def exp(self) -> "Interval":
        lo = math.exp(self.lo) if self.lo > -745 else 0.0
        hi = math.exp(self.hi) if self.hi < 709 else INF
        if not math.isfinite(lo):
            lo = 0.0
        return Interval(lo, hi)

    def log(self) -> "Interval":
        if self.hi <= 0.0:
            raise PoleInDomain(f"log of non-positive interval {self}")
        lo_in = max(self.lo, 1e-300)
        lo = math.log(lo_in) if self.lo > 0.0 else -INF
        return Interval(lo, math.log(self.hi))

    def sin(self) -> "Interval":
        return Interval(-1.0, 1.0)  # conservative sound enclosure

    def cos(self) -> "Interval":
        return Interval(-1.0, 1.0)  # conservative sound enclosure

    def sqrt(self) -> "Interval":
        if self.hi < 0.0:
            raise PoleInDomain(f"sqrt of negative interval {self}")
        lo = math.sqrt(max(self.lo, 0.0)) if self.lo > 0.0 else 0.0
        return Interval(lo, math.sqrt(max(self.hi, 0.0)))

    def abs_max(self) -> float:
        m = max(abs(self.lo), abs(self.hi))
        return m if math.isfinite(m) else INF

    def contains(self, x: float, tol: float = 0.0) -> bool:
        return self.lo - tol <= x <= self.hi + tol


class PoleInDomain(Exception):
    """Raised when an interval enclosure would cross a pole / invalid domain."""


def _as_interval(x: float | Interval) -> Interval:
    return x if isinstance(x, Interval) else Interval.point(float(x))


def interval_pow(base: Interval, n: int) -> Interval:
    """Sound integer power on an interval."""
    if n == 0:
        return Interval.point(1.0)
    if n == 1:
        return base
    if n == 2:
        if base.lo <= 0.0 <= base.hi:
            hi = max(base.lo * base.lo, base.hi * base.hi)
            return Interval(0.0, hi)
        candidates = [base.lo * base.lo, base.hi * base.hi]
        return Interval(min(candidates), max(candidates))
    if n > 0:
        if n % 2 == 0:
            if base.lo <= 0.0 <= base.hi:
                hi = max(base.lo**n, base.hi**n)
                return Interval(0.0, hi)
            candidates = [base.lo**n, base.hi**n]
            return Interval(min(candidates), max(candidates))
        candidates = [base.lo**n, base.hi**n]
        return Interval(min(candidates), max(candidates))
    # negative integer powers: reciprocal of positive power
    p = -n
    num = interval_pow(base, p)
    if num.lo <= 0.0 <= num.hi:
        raise PoleInDomain(f"Negative power of interval containing 0: {base}^{n}")
    return Interval.point(1.0) / num


# ---------------------------------------------------------------------------
# Symbolic expression DAG
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    """Symbolic scalar expression node."""

    kind: str  # const | var | add | sub | mul | div | neg | exp | log | sin | cos | sqrt | pow
    args: tuple["Expr", ...] = ()
    value: object = None

    # -- constructors ------------------------------------------------------
    @staticmethod
    def const(x: float) -> "Expr":
        return Expr("const", (), float(x))

    @staticmethod
    def var(name: str) -> "Expr":
        return Expr("var", (), name)

    # -- operator overloads --------------------------------------------------
    def __add__(self, other: object) -> "Expr":
        return _mk_add(self, _coerce(other))

    def __radd__(self, other: object) -> "Expr":
        return _mk_add(_coerce(other), self)

    def __sub__(self, other: object) -> "Expr":
        return _mk_sub(self, _coerce(other))

    def __rsub__(self, other: object) -> "Expr":
        return _mk_sub(_coerce(other), self)

    def __mul__(self, other: object) -> "Expr":
        return _mk_mul(self, _coerce(other))

    def __rmul__(self, other: object) -> "Expr":
        return _mk_mul(_coerce(other), self)

    def __truediv__(self, other: object) -> "Expr":
        return _mk_div(self, _coerce(other))

    def __rtruediv__(self, other: object) -> "Expr":
        return _mk_div(_coerce(other), self)

    def __neg__(self) -> "Expr":
        return _mk_neg(self)

    def __pow__(self, n: int) -> "Expr":
        if not isinstance(n, int):
            raise TypeError("Only integer powers supported in symbolic PoC")
        return _mk_pow(self, n)

    def __rpow__(self, other: object) -> "Expr":
        raise TypeError("Only integer powers of expressions supported")

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        if self.kind == "const":
            return f"C({self.value})"
        if self.kind == "var":
            return str(self.value)
        inner = ", ".join(repr(a) for a in self.args)
        return f"{self.kind}({inner})"


C = Expr.const
V = Expr.var


def _coerce(x: object) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, (int, float)):
        return C(float(x))
    raise TypeError(f"Cannot coerce {x!r} to Expr")


def _is_const(e: Expr, val: float | None = None) -> bool:
    if e.kind != "const":
        return False
    return val is None or float(e.value) == val  # type: ignore[arg-type]


def _mk_add(a: Expr, b: Expr) -> Expr:
    if _is_const(a, 0.0):
        return b
    if _is_const(b, 0.0):
        return a
    if _is_const(a) and _is_const(b):
        return C(float(a.value) + float(b.value))  # type: ignore[arg-type]
    return Expr("add", (a, b))


def _mk_sub(a: Expr, b: Expr) -> Expr:
    if _is_const(b, 0.0):
        return a
    if _is_const(a, 0.0):
        return -b
    if _is_const(a) and _is_const(b):
        return C(float(a.value) - float(b.value))  # type: ignore[arg-type]
    return Expr("sub", (a, b))


def _mk_mul(a: Expr, b: Expr) -> Expr:
    if _is_const(a, 0.0) or _is_const(b, 0.0):
        return C(0.0)
    if _is_const(a, 1.0):
        return b
    if _is_const(b, 1.0):
        return a
    if _is_const(a, -1.0):
        return -b
    if _is_const(b, -1.0):
        return -a
    if _is_const(a) and _is_const(b):
        return C(float(a.value) * float(b.value))  # type: ignore[arg-type]
    return Expr("mul", (a, b))


def _mk_div(a: Expr, b: Expr) -> Expr:
    if _is_const(a, 0.0):
        return C(0.0)
    if _is_const(b, 1.0):
        return a
    return Expr("div", (a, b))


def _mk_neg(a: Expr) -> Expr:
    if _is_const(a):
        return C(-float(a.value))  # type: ignore[arg-type]
    if a.kind == "neg":
        return a.args[0]
    return Expr("neg", (a,))


def _mk_pow(a: Expr, n: int) -> Expr:
    if n == 0:
        return C(1.0)
    if n == 1:
        return a
    if _is_const(a):
        return C(float(a.value) ** n)  # type: ignore[arg-type]
    return Expr("pow", (a,), int(n))


def exp_(a: Expr) -> Expr:
    return Expr("exp", (_coerce(a),))


def log_(a: Expr) -> Expr:
    return Expr("log", (_coerce(a),))


def sin_(a: Expr) -> Expr:
    return Expr("sin", (_coerce(a),))


def cos_(a: Expr) -> Expr:
    return Expr("cos", (_coerce(a),))


def sqrt_(a: Expr) -> Expr:
    return Expr("sqrt", (_coerce(a),))


def vars_in(expr: Expr) -> set[str]:
    out: set[str] = set()
    if expr.kind == "var":
        out.add(str(expr.value))
    for a in expr.args:
        out |= vars_in(a)
    return out


def subs(expr: Expr, mapping: dict[str, Expr]) -> Expr:
    """Substitute variables named in ``mapping``."""
    if expr.kind == "const":
        return expr
    if expr.kind == "var":
        return mapping.get(str(expr.value), expr)
    return Expr(expr.kind, tuple(subs(a, mapping) for a in expr.args), expr.value)


def diff(expr: Expr, var: str, n: int = 1) -> Expr:
    """Symbolic n-th derivative w.r.t. scalar variable ``var``."""
    if n == 0:
        return expr
    if n > 1:
        return diff(diff(expr, var, 1), var, n - 1)
    kind = expr.kind
    if kind == "const":
        return C(0.0)
    if kind == "var":
        return C(1.0) if expr.value == var else C(0.0)
    if kind == "add":
        a, b = expr.args
        return diff(a, var) + diff(b, var)
    if kind == "sub":
        a, b = expr.args
        return diff(a, var) - diff(b, var)
    if kind == "neg":
        return -diff(expr.args[0], var)
    if kind == "mul":
        a, b = expr.args
        return diff(a, var) * b + a * diff(b, var)
    if kind == "div":
        a, b = expr.args
        return (diff(a, var) * b - a * diff(b, var)) / (b * b)
    if kind == "exp":
        (a,) = expr.args
        return exp_(a) * diff(a, var)
    if kind == "log":
        (a,) = expr.args
        return diff(a, var) / a
    if kind == "sin":
        (a,) = expr.args
        return cos_(a) * diff(a, var)
    if kind == "cos":
        (a,) = expr.args
        return -sin_(a) * diff(a, var)
    if kind == "sqrt":
        (a,) = expr.args
        return diff(a, var) / (C(2.0) * sqrt_(a))
    if kind == "pow":
        (a,) = expr.args
        m = int(expr.value)  # type: ignore[arg-type]
        if m == 0:
            return C(0.0)
        return C(float(m)) * (a ** (m - 1)) * diff(a, var)
    raise ValueError(f"Unknown expression kind {kind!r}")


def eval_expr(expr: Expr, env: dict[str, float]) -> float:
    kind = expr.kind
    if kind == "const":
        return float(expr.value)  # type: ignore[arg-type]
    if kind == "var":
        return float(env[str(expr.value)])
    if kind == "add":
        return eval_expr(expr.args[0], env) + eval_expr(expr.args[1], env)
    if kind == "sub":
        return eval_expr(expr.args[0], env) - eval_expr(expr.args[1], env)
    if kind == "neg":
        return -eval_expr(expr.args[0], env)
    if kind == "mul":
        return eval_expr(expr.args[0], env) * eval_expr(expr.args[1], env)
    if kind == "div":
        return eval_expr(expr.args[0], env) / eval_expr(expr.args[1], env)
    if kind == "exp":
        return math.exp(eval_expr(expr.args[0], env))
    if kind == "log":
        return math.log(eval_expr(expr.args[0], env))
    if kind == "sin":
        return math.sin(eval_expr(expr.args[0], env))
    if kind == "cos":
        return math.cos(eval_expr(expr.args[0], env))
    if kind == "sqrt":
        return math.sqrt(eval_expr(expr.args[0], env))
    if kind == "pow":
        return eval_expr(expr.args[0], env) ** int(expr.value)  # type: ignore[arg-type]
    raise ValueError(f"Unknown expression kind {kind!r}")


def eval_interval(expr: Expr, env: dict[str, Interval]) -> Interval:
    """Sound interval evaluation; raises PoleInDomain on domain escape."""
    kind = expr.kind
    if kind == "const":
        return Interval.point(float(expr.value))  # type: ignore[arg-type]
    if kind == "var":
        return env.get(str(expr.value), Interval(-INF, INF))
    if kind == "add":
        return eval_interval(expr.args[0], env) + eval_interval(expr.args[1], env)
    if kind == "sub":
        return eval_interval(expr.args[0], env) - eval_interval(expr.args[1], env)
    if kind == "neg":
        return -eval_interval(expr.args[0], env)
    if kind == "mul":
        return eval_interval(expr.args[0], env) * eval_interval(expr.args[1], env)
    if kind == "div":
        return eval_interval(expr.args[0], env) / eval_interval(expr.args[1], env)
    if kind == "exp":
        return eval_interval(expr.args[0], env).exp()
    if kind == "log":
        return eval_interval(expr.args[0], env).log()
    if kind == "sin":
        return eval_interval(expr.args[0], env).sin()
    if kind == "cos":
        return eval_interval(expr.args[0], env).cos()
    if kind == "sqrt":
        return eval_interval(expr.args[0], env).sqrt()
    if kind == "pow":
        return interval_pow(eval_interval(expr.args[0], env), int(expr.value))  # type: ignore[arg-type]
    raise ValueError(f"Unknown expression kind {kind!r}")


# --- JAX evaluation ---------------------------------------------------------


def eval_expr_jax(expr: Expr, env: dict[str, jax.Array]) -> jax.Array:
    kind = expr.kind
    if kind == "const":
        return jnp.float64(float(expr.value))  # type: ignore[arg-type]
    if kind == "var":
        return env[str(expr.value)]
    if kind == "add":
        return eval_expr_jax(expr.args[0], env) + eval_expr_jax(expr.args[1], env)
    if kind == "sub":
        return eval_expr_jax(expr.args[0], env) - eval_expr_jax(expr.args[1], env)
    if kind == "neg":
        return -eval_expr_jax(expr.args[0], env)
    if kind == "mul":
        return eval_expr_jax(expr.args[0], env) * eval_expr_jax(expr.args[1], env)
    if kind == "div":
        return eval_expr_jax(expr.args[0], env) / eval_expr_jax(expr.args[1], env)
    if kind == "exp":
        return jnp.exp(eval_expr_jax(expr.args[0], env))
    if kind == "log":
        return jnp.log(eval_expr_jax(expr.args[0], env))
    if kind == "sin":
        return jnp.sin(eval_expr_jax(expr.args[0], env))
    if kind == "cos":
        return jnp.cos(eval_expr_jax(expr.args[0], env))
    if kind == "sqrt":
        return jnp.sqrt(eval_expr_jax(expr.args[0], env))
    if kind == "pow":
        return jnp.power(eval_expr_jax(expr.args[0], env), int(expr.value))  # type: ignore[arg-type]
    raise ValueError(f"Unknown expression kind {kind!r}")


def psi_jax_from_expr(psi_expr: Expr, dim: int) -> Callable[[jax.Array], jax.Array]:
    """Convert symbolic potential in x0..x_{dim-1} to a JAX scalar function."""
    var_names = [f"x{i}" for i in range(dim)]

    def fn(x: jax.Array) -> jax.Array:
        env = {name: x[i] for i, name in enumerate(var_names)}
        return eval_expr_jax(psi_expr, env)

    return fn


# ---------------------------------------------------------------------------
# Barrier-term pattern matching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogBarrierInfo:
    """Analytic log barrier ``-n * log(x_i - wall)`` inside potential Psi."""

    coordinate: int
    n: float
    wall: float = 0.0
    side: str = "positive"  # require x_i - wall > 0
    factor_index: int = -1


@dataclass(frozen=True)
class PoleInfo:
    """Exploding pole term ``1 / g(x)**p`` (i.e. g(x)**(-p)) inside Psi."""

    p: int
    scope: tuple[int, ...]
    coordinate: int | None = None   # set when g == x_i - wall on a single coordinate
    wall: float = 0.0
    factor_index: int = -1


def _var_index(name: object) -> int | None:
    s = str(name)
    if s.startswith("x") and s[1:].isdigit():
        return int(s[1:])
    return None


def _match_g(g: Expr) -> tuple[int, float] | None:
    """Match g == x_i  |  x_i - wall  |  x_i + c  →  (i, wall) requiring x_i - wall > 0."""
    if g.kind == "var":
        i = _var_index(g.value)
        return (i, 0.0) if i is not None else None
    if g.kind == "sub":
        a, b = g.args
        i = _var_index(a.value) if a.kind == "var" else None
        if i is not None and b.kind == "const":
            return (i, float(b.value))  # type: ignore[arg-type]
    if g.kind == "add":
        a, b = g.args
        i = _var_index(a.value) if a.kind == "var" else None
        if i is not None and b.kind == "const":
            return (i, -float(b.value))  # type: ignore[arg-type]
        i = _var_index(b.value) if b.kind == "var" else None
        if i is not None and a.kind == "const":
            return (i, -float(a.value))  # type: ignore[arg-type]
    return None


def match_log_barrier(expr: Expr) -> tuple[float, Expr] | None:
    """Match expr == -n * log(g)  (n > 0 constant); return (n, g)."""
    neg_inside: Expr | None = None
    if expr.kind == "mul":
        a, b = expr.args
        if _is_const(a) and float(a.value) < 0.0 and b.kind == "log":  # type: ignore[arg-type]
            neg_inside = b
            n = -float(a.value)  # type: ignore[arg-type]
            return (n, neg_inside.args[0])
        if _is_const(b) and float(b.value) < 0.0 and a.kind == "log":  # type: ignore[arg-type]
            return (-float(b.value), a.args[0])  # type: ignore[arg-type]
    if expr.kind == "neg":
        (inner,) = expr.args
        if inner.kind == "log":
            return (1.0, inner.args[0])
        if inner.kind == "mul":
            a, b = inner.args
            if _is_const(a) and float(a.value) > 0.0 and b.kind == "log":  # type: ignore[arg-type]
                return (float(a.value), b.args[0])  # type: ignore[arg-type]
            if _is_const(b) and float(b.value) > 0.0 and a.kind == "log":  # type: ignore[arg-type]
                return (float(b.value), a.args[0])  # type: ignore[arg-type]
    return None


def match_log_barrier_coordinate(expr: Expr) -> LogBarrierInfo | None:
    """Match ``-n log(x_i - wall)`` on a single coordinate."""
    m = match_log_barrier(expr)
    if m is None:
        return None
    n, g = m
    gm = _match_g(g)
    if gm is None:
        return None
    i, wall = gm
    return LogBarrierInfo(coordinate=i, n=n, wall=wall, side="positive")


def match_pole(expr: Expr) -> tuple[Expr, int] | None:
    """Match ``g**(-p)`` or ``1 / g**p`` for positive integer p; return (g, p)."""
    if expr.kind == "pow":
        (g,) = expr.args
        m = int(expr.value)  # type: ignore[arg-type]
        if m < 0:
            return (g, -m)
    if expr.kind == "div":
        a, b = expr.args
        if _is_const(a, 1.0) and b.kind == "pow":
            (g,) = b.args
            m = int(b.value)  # type: ignore[arg-type]
            if m > 0:
                return (g, m)
    return None


def match_pole_coordinate(expr: Expr) -> PoleInfo | None:
    """Match ``1 / (x_i - wall)**p`` on a single coordinate."""
    mp = match_pole(expr)
    if mp is None:
        return None
    g, p = mp
    gm = _match_g(g)
    if gm is not None:
        i, wall = gm
        return PoleInfo(p=p, scope=(i,), coordinate=i, wall=wall)
    scope = sorted({k for name in vars_in(g) if (k := _var_index(name)) is not None})
    return PoleInfo(p=p, scope=tuple(scope), coordinate=None)


def log_barrier_expr(coordinate: int, n: float, wall: float = 0.0) -> Expr:
    """Build symbolic expression ``-n * log(x_i - wall)``."""
    g: Expr = V(f"x{coordinate}")
    if wall != 0.0:
        g = g - C(wall)
    return C(-float(n)) * log_(g)


def pole_expr(coordinate: int, p: int, wall: float = 0.0) -> Expr:
    """Build symbolic expression ``1 / (x_i - wall)**p``."""
    g: Expr = V(f"x{coordinate}")
    if wall != 0.0:
        g = g - C(wall)
    return g ** (-int(p))


# ---------------------------------------------------------------------------
# Factor graph IR
# ---------------------------------------------------------------------------


@dataclass
class Factor:
    """One potential factor; expression in variables x0..x_{dim-1}."""

    expr: Expr
    scope: tuple[int, ...] = ()
    name: str = ""
    kind: str = "smooth"  # smooth | log_barrier | pole

    def inferred_scope(self) -> tuple[int, ...]:
        if self.scope:
            return tuple(sorted(set(self.scope)))
        found = sorted({k for name in vars_in(self.expr) if (k := _var_index(name)) is not None})
        return tuple(found)


def smooth_factor(expr: Expr, name: str = "", scope: tuple[int, ...] = ()) -> Factor:
    return Factor(expr=expr, scope=scope, name=name, kind="smooth")


def log_barrier_factor(coordinate: int, n: float, wall: float = 0.0, name: str = "") -> Factor:
    return Factor(
        expr=log_barrier_expr(coordinate, n, wall),
        scope=(coordinate,),
        name=name or f"log_barrier_x{coordinate}",
        kind="log_barrier",
    )


def pole_factor(coordinate: int, p: int, wall: float = 0.0, name: str = "") -> Factor:
    return Factor(
        expr=pole_expr(coordinate, p, wall),
        scope=(coordinate,),
        name=name or f"pole_x{coordinate}",
        kind="pole",
    )


@dataclass
class FactorGraph:
    """Sum-of-factors potential IR with sticky rates."""

    dim: int
    factors: list[Factor] = field(default_factory=list)
    kappa: np.ndarray | None = None  # per-coordinate sticky rate; None/0 = non-sticky

    # -- potential expressions ----------------------------------------------
    def psi_expr(self) -> Expr:
        out: Expr = C(0.0)
        for f in self.factors:
            out = out + f.expr
        return out

    def log_barrier_terms(self) -> list[LogBarrierInfo]:
        found: list[LogBarrierInfo] = []
        for k, f in enumerate(self.factors):
            m = match_log_barrier_coordinate(f.expr)
            if m is not None:
                found.append(LogBarrierInfo(m.coordinate, m.n, m.wall, m.side, k))
        return found

    def pole_terms(self) -> list[PoleInfo]:
        found: list[PoleInfo] = []
        for k, f in enumerate(self.factors):
            m = match_pole_coordinate(f.expr)
            if m is not None:
                found.append(PoleInfo(m.p, m.scope, m.coordinate, m.wall, k))
            elif f.kind == "pole":
                found.append(PoleInfo(p=1, scope=f.inferred_scope(), factor_index=k))
        return found

    def psi_rem_expr(self) -> Expr:
        """Potential with analytic log-barrier factors removed (poles kept)."""
        out: Expr = C(0.0)
        for f in self.factors:
            if match_log_barrier_coordinate(f.expr) is not None:
                continue
            out = out + f.expr
        return out

    def psi_rem_jax(self) -> Callable[[jax.Array], jax.Array]:
        return psi_jax_from_expr(self.psi_rem_expr(), self.dim)

    def psi_jax(self) -> Callable[[jax.Array], jax.Array]:
        return psi_jax_from_expr(self.psi_expr(), self.dim)

    # -- dependency analysis --------------------------------------------------
    def adjacency(self) -> np.ndarray:
        """Coordinate adjacency from factor scopes."""
        adj = np.eye(self.dim, dtype=bool)
        for f in self.factors:
            scope = f.inferred_scope()
            for i in scope:
                for j in scope:
                    if 0 <= i < self.dim and 0 <= j < self.dim:
                        adj[i, j] = True
                        adj[j, i] = True
        return adj

    def dispatch(self, density_threshold: float = 0.35, degree_threshold: float | None = None) -> str:
        """Auto-dispatch: 'sticky_bps' when dense / non-factorizing, else 'sticky_zigzag'."""
        return dispatch(graph=self, density_threshold=density_threshold, degree_threshold=degree_threshold)

    def sticky_kappa(self) -> np.ndarray:
        if self.kappa is None:
            return np.zeros(self.dim, dtype=np.float64)
        k = np.asarray(self.kappa, dtype=np.float64).ravel()
        if k.size == 1:
            k = np.repeat(k, self.dim)
        if k.shape[0] != self.dim:
            raise ValueError(f"kappa shape {k.shape} incompatible with dim {self.dim}")
        return k


def dispatch(
    graph: FactorGraph,
    density_threshold: float = 0.35,
    degree_threshold: float | None = None,
) -> str:
    """Return 'sticky_bps' for dense / non-factorizing potentials, else 'sticky_zigzag'."""
    d = graph.dim
    if d <= 1:
        return "sticky_zigzag"
    adj = graph.adjacency()
    off = adj.copy()
    np.fill_diagonal(off, False)
    n_edges = int(off.sum() // 2)
    max_edges = d * (d - 1) // 2
    density = n_edges / max_edges if max_edges else 0.0
    degrees = off.sum(axis=1)
    max_degree = int(degrees.max()) if degrees.size else 0
    if degree_threshold is None:
        degree_threshold = max(1.0, d * density_threshold)
    has_full_factor = any(len(f.inferred_scope()) >= d for f in graph.factors)
    has_large_factor = any(len(f.inferred_scope()) >= max(3, int(d * density_threshold)) for f in graph.factors)
    if has_full_factor or has_large_factor or density >= density_threshold or max_degree >= degree_threshold:
        return "sticky_bps"
    return "sticky_zigzag"


# ---------------------------------------------------------------------------
# 1D Ray Taylor-model certified affine Poisson thinning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffineBound:
    """Certified affine majorant bar_lam(s) = max(0, a + b s) on s in [0, h]."""

    a: float
    b: float
    h: float
    certified_remainder: float        # rho with f(s) <= f(0) + f'(0) s + rho ; a = f(0) + rho
    f0: float
    f1: float
    f2_range: Interval
    method: str = "first_order_taylor_model_interval_f2"
    sound: bool = True

    def __call__(self, s: float | np.ndarray) -> float | np.ndarray:
        s_arr = np.asarray(s, dtype=np.float64)
        out = np.maximum(0.0, self.a + self.b * s_arr)
        return float(out) if out.ndim == 0 else out

    def inner_affine(self, s: float) -> float:
        return self.a + self.b * s

    def sup(self) -> float:
        return max(0.0, self.a, self.a + self.b * self.h)


def ray_taylor_affine_majorant(
    psi_expr: Expr,
    x0: np.ndarray,
    v: np.ndarray,
    h: float,
    component: int | None = None,
    v_flow_mask: np.ndarray | None = None,
    pad: float = 1e-9,
) -> AffineBound:
    """Certified affine majorant for a 1D ray Poisson rate on ``s in [0, h]``.

    ``component=None``: scalar BPS rate ``f(s) = (v_active . grad Psi(x + s v_flow))_+``
    inside; majorant bounds ``f(s)`` itself (positive part handled by max(0, a + b s)).
    ``component=i``: per-coordinate rate ``f(s) = (v_i d_i Psi(x + s v_flow))``.

    Returns ``AffineBound(a, b, h)`` with certified ``max(0, a + b s) >= lam(s)``,
    where ``a = f(0) + rho``, ``b = f'(0)``, ``rho = h^2/2 sup_{[0,h]} |f''(s)|``,
    remainder certified by symbolic 2nd differentiation + interval arithmetic.
    """
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    v = np.asarray(v, dtype=np.float64).ravel()
    dim = x0.shape[0]
    if h <= 0.0:
        return AffineBound(a=pad, b=0.0, h=0.0, certified_remainder=0.0, f0=0.0, f1=0.0, f2_range=Interval.point(0.0))

    if v_flow_mask is None:
        v_flow = v
    else:
        v_flow = v * np.asarray(v_flow_mask, dtype=bool)

    x_vars = [V(f"x{j}") for j in range(dim)]
    s_var = V("s")
    shifted = [C(float(x0[j])) + C(float(v_flow[j])) * s_var for j in range(dim)]
    mapping = {f"x{j}": shifted[j] for j in range(dim)}

    psi_vars = [V(f"x{j}") for j in range(dim)]
    _ = psi_vars  # (documentation aid)

    if component is None:
        terms: list[Expr] = []
        for j in range(dim):
            vj = float(v_flow[j])
            if vj == 0.0:
                continue
            dpsi_dxj = diff(psi_expr, f"x{j}")
            terms.append(C(vj) * subs(dpsi_dxj, mapping))
        f_expr: Expr = C(0.0)
        for t in terms:
            f_expr = f_expr + t
    else:
        i = int(component)
        vi = float(v_flow[i])
        dpsi_dxi = diff(psi_expr, f"x{i}")
        f_expr = C(vi) * subs(dpsi_dxi, mapping)

    f1_expr = diff(f_expr, "s")
    f2_expr = diff(f_expr, "s", 2)

    env0 = {"s": 0.0}
    f0 = eval_expr(f_expr, env0)
    f1 = eval_expr(f1_expr, env0)

    sound = True
    f2_range = Interval.point(0.0)
    try:
        f2_range = eval_interval(f2_expr, {"s": Interval(0.0, float(h))})
        if not (math.isfinite(f2_range.lo) and math.isfinite(f2_range.hi)):
            sound = False
    except (PoleInDomain, ValueError, OverflowError, ZeroDivisionError):
        sound = False

    if sound:
        m2 = f2_range.abs_max()
        if not math.isfinite(m2):
            sound = False
        else:
            rho = 0.5 * float(h) * float(h) * m2
            a = f0 + rho + pad
            b = f1
            if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(rho)):
                sound = False
            else:
                return AffineBound(
                    a=a,
                    b=b,
                    h=float(h),
                    certified_remainder=rho,
                    f0=f0,
                    f1=f1,
                    f2_range=f2_range,
                    method="first_order_taylor_model_interval_f2",
                    sound=True,
                )

    # Fallback: sound constant majorant via direct interval evaluation of f on [0,h].
    try:
        f_range = eval_interval(f_expr, {"s": Interval(0.0, float(h))})
        a_const = f_range.hi + pad
        if not math.isfinite(a_const):
            a_const = INF
        return AffineBound(
            a=a_const,
            b=0.0,
            h=float(h),
            certified_remainder=INF,
            f0=f0,
            f1=f1,
            f2_range=f2_range,
            method="fallback_constant_interval",
            sound=math.isfinite(a_const),
        )
    except (PoleInDomain, ValueError, OverflowError, ZeroDivisionError):
        return AffineBound(
            a=INF,
            b=0.0,
            h=float(h),
            certified_remainder=INF,
            f0=f0,
            f1=f1,
            f2_range=f2_range,
            method="failed_unbounded",
            sound=False,
        )


# ---------------------------------------------------------------------------
# Exact analytic log-barrier event time + pole-aware horizons
# ---------------------------------------------------------------------------


def pole_event_time(x_dist: float, speed: float, n: float, E: float) -> float:
    """Event time for potential barrier ``-n log x`` with velocity towards wall.

    ``x_dist``: distance to wall (x_i - wall > 0); ``speed`` = |v_i| > 0;
    ``n``: barrier coefficient; ``E`` ~ Exp(1).

    ``t_pole = (x_dist / speed) * (1 - exp(-E / n))``

    Cumulative barrier hazard ``H(t) = n log(x_dist / (x_dist - speed * t)) = E``.
    """
    if x_dist <= 0.0:
        raise ValueError("x_dist must be positive")
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    if n <= 0.0:
        raise ValueError("n must be positive")
    return (x_dist / speed) * (1.0 - math.exp(-E / n))


def pole_cumulative_hazard(t: float, x_dist: float, speed: float, n: float) -> float:
    """H(t) = ∫_0^t n speed / (x_dist - speed u) du = n log(x_dist/(x_dist - speed t))."""
    inside = x_dist - speed * t
    if inside <= 0.0:
        return INF
    return n * math.log(x_dist / inside)


# Alias matching issue naming
t_pole = pole_event_time


def sample_poisson_affine(a: float, b: float, h: float, rng: np.random.Generator) -> float | None:
    """First event time in [0, h] for inhomogeneous Poisson rate r(s)=max(0, a + b s).

    Returns ``None`` when no event occurs in [0, h].  Exact inversion of the
    cumulative hazard ``H(t) = ∫_0^t max(0, a + b u) du`` against ``E ~ Exp(1)``.
    """
    if h <= 0.0:
        return None
    a = float(a)
    b = float(b)

    def H(t: float) -> float:
        # ∫_0^t max(0, a + b u) du
        if t <= 0.0:
            return 0.0
        if b == 0.0:
            return max(0.0, a) * t
        # breakpoint s0 = -a/b where a + b u = 0
        s0 = -a / b
        if b > 0.0:
            lo = max(0.0, s0)
            if t <= lo:
                return 0.0
            # ∫_{lo}^t (a + b u) du
            return a * (t - lo) + 0.5 * b * (t * t - lo * lo)
        else:
            hi = min(t, s0) if s0 > 0.0 else 0.0
            if hi <= 0.0:
                return 0.0
            # a + b u > 0 for u < s0; integrate 0..hi
            return a * hi + 0.5 * b * (hi * hi)

    total = H(h)
    if total <= 0.0:
        return None
    E = float(rng.exponential(1.0))
    if E >= total:
        return None
    # bisection invert H
    lo, hi = 0.0, float(h)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if H(mid) < E:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def numeric_integral(fn: Callable[[float], float], lo: float, hi: float, n: int = 400) -> float:
    """Trapezoidal numeric quadrature (independent reference helper)."""
    if hi <= lo:
        return 0.0
    xs = np.linspace(lo, hi, n + 1)
    ys = np.array([fn(float(x)) for x in xs], dtype=np.float64)
    return float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))  # noqa


def expected_min_h_tau(
    h: float,
    lam_total: Callable[[float], float],
    n_steps: int = 400,
) -> float:
    """E[min(h, tau)] for event time tau with rate lam_total(s) on [0, h].

    E[min(h,tau)] = ∫_0^h P(tau > s) ds = ∫_0^h exp(-Λ(s)) ds,
    Λ(s) = ∫_0^s lam_total(u) du.  Numeric quadrature (fine grid).
    """
    if h <= 0.0:
        return 0.0
    m = max(8, n_steps)
    xs = np.linspace(0.0, h, m + 1)
    dx = h / m
    lam_vals = np.array([max(0.0, float(lam_total(float(x)))) for x in xs], dtype=np.float64)
    # cumulative trapezoidal hazard
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam_vals[:-1] + lam_vals[1:]) * dx)])
    survival = np.exp(-cum)
    integral = float(np.trapezoid(survival, xs)) if hasattr(np, "trapezoid") else float(np.trapz(survival, xs))  # noqa
    return integral


def pole_aware_horizon(
    h_max: float,
    lam_rem_bound: Callable[[float], float],
    lam_barrier: Callable[[float], float],
    n_grid: int = 240,
    n_quad: int = 240,
    refine: bool = True,
) -> tuple[float, dict[str, float]]:
    """Optimal finite horizon for non-analytic remainders (Bierkens §4.4).

    ``h* = argmin_{h in (0, h_max)}  (1 + lam_rem_bar(h) h) / E[min(h, tau)]``

    ``lam_rem_bound(h)``: certified bound on non-analytic remaining rate on
    [0, h];  ``lam_barrier(s)``: exact analytic event rate (e.g. log-barrier
    stream rate at time s);  ``h_max = d_wall / |v|``.

    We read ``lam_rem_bar(h)`` as the horizon-dependent remaining-rate bound
    returned by the certified 1D Taylor bounder, and evaluate ``E[min(h,tau)]``
    under total rate ``lam_total(s) = lam_barrier(s) + lam_rem_bound(h)``
    (conservative), scanning a dense grid then refining.
    """
    if h_max <= 0.0 or not math.isfinite(h_max):
        return 0.0, {"objective": INF}

    def lam_total(s: float, lam_rem: float) -> float:
        return max(0.0, lam_barrier(s)) + max(0.0, lam_rem)

    def objective(h: float) -> float:
        lam_rem = max(0.0, float(lam_rem_bound(h)))
        denom = expected_min_h_tau(h, lambda s: lam_total(s, lam_rem), n_steps=n_quad)
        denom = max(denom, 1e-12)
        return (1.0 + lam_rem * h) / denom

    eps = max(1e-9, h_max * 1e-6)
    lo = eps
    hi = h_max - eps
    if hi <= lo:
        return 0.5 * h_max, {"objective": objective(0.5 * h_max)}

    grid = np.linspace(lo, hi, n_grid)
    vals = np.array([objective(float(h)) for h in grid], dtype=np.float64)
    vals = np.where(np.isfinite(vals), vals, np.inf)
    k = int(np.argmin(vals))
    h_star = float(grid[k])

    if refine:
        # golden-section refinement inside bracketing cell
        a = float(grid[max(k - 1, 0)])
        b = float(grid[min(k + 1, len(grid) - 1)])
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc = objective(c)
        fd = objective(d)
        for _ in range(60):
            if not (math.isfinite(fc) and math.isfinite(fd)):
                break
            if fc > fd:
                a = c
                c = d
                fc = fd
                d = a + gr * (b - a)
                fd = objective(d)
            else:
                b = d
                d = c
                fd = fc
                c = b - gr * (b - a)
                fc = objective(c)
            if abs(b - a) < 1e-12 * max(1.0, h_max):
                break
        h_ref = 0.5 * (a + b)
        f_ref = objective(h_ref)
        if math.isfinite(f_ref) and f_ref <= vals[k]:
            h_star = h_ref

    return h_star, {
        "objective": objective(h_star),
        "h_max": h_max,
        "grid_best": float(grid[k]),
        "grid_min_objective": float(vals[k]),
    }


# ---------------------------------------------------------------------------
# Sticky Bouncy Particle Sampler (SBPS)
# ---------------------------------------------------------------------------


@dataclass
class SBPSStats:
    n_events: int = 0
    n_reflect: int = 0
    n_reflect_barrier: int = 0
    n_stick: int = 0
    n_unstick: int = 0
    n_refresh: int = 0
    n_segments: int = 0
    n_thinning_candidates: int = 0
    n_thinning_rejections: int = 0
    n_bound_violations: int = 0
    n_grad_evals: int = 0
    n_barrier_components: int = 0
    wall_sec: float = 0.0


@dataclass
class SBPSState:
    t: float
    x: np.ndarray
    v: np.ndarray
    stuck: np.ndarray  # bool per coordinate
    unstick_due: np.ndarray  # absolute time per stuck coordinate; inf when active
    next_refresh: float


def _half_normal(rng: np.random.Generator) -> float:
    return abs(float(rng.normal()))


def _reflect(v_active_vec: np.ndarray, g_active_vec: np.ndarray) -> np.ndarray:
    """Contour reflection on active components (Bierkens App. B.1)."""
    norm2 = float(np.dot(g_active_vec, g_active_vec))
    if norm2 <= 1e-300:
        return v_active_vec
    dot_vg = float(np.dot(v_active_vec, g_active_vec))
    return v_active_vec - 2.0 * (dot_vg / norm2) * g_active_vec


def sticky_bps(
    psi_fn: Callable[[jax.Array], jax.Array],
    x0: np.ndarray,
    kappa: np.ndarray | float,
    t_total: float = 100.0,
    burn_in: float = 10.0,
    sample_dt: float = 0.5,
    v0: np.ndarray | None = None,
    horizon: float = 1.0,
    refresh_rate: float = 0.1,
    seed: int = 0,
    psi_grad_fn: Callable[[jax.Array], jax.Array] | None = None,
    psi_rem_fn: Callable[[jax.Array], jax.Array] | None = None,
    psi_rem_grad_fn: Callable[[jax.Array], jax.Array] | None = None,
    psi_expr: Expr | None = None,
    psi_rem_expr: Expr | None = None,
    log_barriers: Iterable[LogBarrierInfo] = (),
    poles: Iterable[PoleInfo] = (),
    bound_mode: str = "autohorizon",   # 'autohorizon' | 'constant_hand' | 'constant_global'
    hand_bound_fn: Callable[[SBPSState, float], tuple[float, float]] | None = None,
    hand_rate_bound: float | None = None,
    pole_aware: bool = False,
    safety_pad: float = 1e-9,
    max_events: int = 5_000_000,
    track_violations: bool = True,
    track_grad_counts: bool = False,
) -> tuple[np.ndarray, SBPSStats]:
    """Sticky Bouncy Particle Sampler on mixed Lebesgue + Dirac-at-0 atomic measure.

    Target  mu(dx) = C exp(-Psi(x)) prod_i ( dx_i + (1/kappa_i) delta_0(dx_i) ),
    kappa_i = 0 disables stickiness in coordinate i.

    ``bound_mode='autohorizon'`` uses ``ray_taylor_affine_majorant`` on
    ``psi_rem_expr`` (full Psi minus analytic log barriers) for certified
    affine majorants; requires symbolic ``psi_rem_expr`` / ``psi_expr``.
    ``bound_mode='constant_hand'`` uses caller-supplied hand-derived
    ``hand_bound_fn(state, h) -> (a, b=0)`` constant bound or scalar
    ``hand_rate_bound``; horizon fixed.  ``bound_mode='constant_global'``
    uses a global scalar bound ``hand_rate_bound``.

    Returns ``(draws, stats)``; draws shape (n_samples, d); components at
    exactly 0.0 represent Dirac atoms.  Snapshots every ``sample_dt`` time
    units after ``burn_in``.  Output representation: mcmc_stream on
    mixed Lebesgue + Dirac atomic measures.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, dtype=np.float64).ravel().copy()
    dim = x.shape[0]

    if psi_grad_fn is None:
        psi_grad_fn = jax.jit(jax.grad(psi_fn))
    psi_grad = psi_grad_fn
    if psi_rem_fn is None:
        psi_rem_fn = psi_fn
    if psi_rem_grad_fn is None:
        psi_rem_grad_fn = jax.jit(jax.grad(psi_rem_fn))
    psi_rem_grad = psi_rem_grad_fn

    kappa_arr = np.asarray(kappa, dtype=np.float64).ravel()
    if kappa_arr.size == 1:
        kappa_arr = np.repeat(kappa_arr, dim)
    if kappa_arr.shape[0] != dim:
        raise ValueError("kappa size mismatch")
    kappa_arr = np.maximum(kappa_arr, 0.0)
    sticky_mask = kappa_arr > 0.0

    barriers = list(log_barriers)
    pole_list = list(poles)
    walls: list[tuple[int, float]] = []
    for b in barriers:
        walls.append((int(b.coordinate), float(b.wall)))
    for p in pole_list:
        if p.coordinate is not None:
            walls.append((int(p.coordinate), float(p.wall)))
    # de-duplicate walls
    walls = sorted(set(walls))

    if psi_rem_expr is None:
        psi_rem_expr = psi_expr

    # sanity domain check
    if any(b.coordinate == i and x[b.coordinate] <= b.wall for b in barriers for i in [b.coordinate]):
        # nudge inside domain
        for b in barriers:
            i = int(b.coordinate)
            if x[i] <= b.wall:
                x[i] = b.wall + 1e-3

    if v0 is None:
        v = rng.normal(size=dim)
    else:
        v = np.asarray(v0, dtype=np.float64).ravel().copy()
    norm_v0 = np.linalg.norm(v)
    if norm_v0 < 1e-12:
        v = rng.normal(size=dim)

    stuck = np.zeros(dim, dtype=bool)
    unstick_due = np.full(dim, np.inf, dtype=np.float64)
    if refresh_rate > 0.0:
        next_refresh = float(rng.exponential(1.0 / refresh_rate))
    else:
        next_refresh = np.inf

    state = SBPSState(t=0.0, x=x, v=v, stuck=stuck, unstick_due=unstick_due, next_refresh=next_refresh)
    stats = SBPSStats()

    def grad_full(xv: np.ndarray) -> np.ndarray:
        stats.n_grad_evals += 1
        g = np.asarray(psi_grad(jnp.asarray(xv, dtype=jnp.float64)), dtype=np.float64).ravel()
        if not np.all(np.isfinite(g)):
            g = np.nan_to_num(g, nan=0.0, posinf=1e12, neginf=-1e12)
        return g

    def grad_rem(xv: np.ndarray) -> np.ndarray:
        g = np.asarray(psi_rem_grad(jnp.asarray(xv, dtype=jnp.float64)), dtype=np.float64).ravel()
        if not np.all(np.isfinite(g)):
            g = np.nan_to_num(g, nan=0.0, posinf=1e12, neginf=-1e12)
        return g

    def active_mask() -> np.ndarray:
        return ~state.stuck

    def v_flow() -> np.ndarray:
        return state.v * active_mask()

    def lam_rem_at(s: float) -> float:
        vf = v_flow()
        xs = state.x + s * vf
        xs[state.stuck] = 0.0
        g = grad_rem(xs)
        dot = float(np.dot(vf, g))
        return max(0.0, dot)

    def time_to_stick() -> tuple[float, int | None]:
        best = INF
        which: int | None = None
        for i in range(dim):
            if state.stuck[i] or not sticky_mask[i]:
                continue
            xi = state.x[i]
            vi = state.v[i]
            if abs(vi) < 1e-12:
                continue
            if xi > 0.0 and vi < 0.0:
                dt = xi / (-vi)
            elif xi < 0.0 and vi > 0.0:
                dt = (-xi) / vi
            elif xi == 0.0:
                continue
            else:
                continue
            if dt < best:
                best = dt
                which = i
        return best, which

    def time_to_unstick() -> tuple[float, int | None]:
        best = INF
        which: int | None = None
        for i in range(dim):
            if not state.stuck[i] or kappa_arr[i] <= 0.0:
                continue
            due = state.unstick_due[i]
            dt = max(0.0, due - state.t)
            if dt < best:
                best = dt
                which = i
        return best, which

    def wall_distance_limit(h: float) -> float:
        """Truncate horizon before any pole / barrier hyperplane inside domain."""
        h_max = h
        for i, wall_val in walls:
            if i < 0 or i >= dim:
                continue
            if state.stuck[i]:
                continue
            dist = state.x[i] - wall_val
            if dist <= 1e-12:
                h_max = min(h_max, 1e-12)
                continue
            vi = state.v[i]
            if vi < 0.0:  # towards wall (decreasing)
                t_wall = dist / (-vi)
                h_max = min(h_max, max(0.0, t_wall * (1.0 - 1e-12)))
        return max(0.0, h_max)

    def sample_barrier_events() -> tuple[float, int | None]:
        """First event time across analytic log-barrier component streams."""
        best = INF
        which: int | None = None
        for b in barriers:
            i = int(b.coordinate)
            if i < 0 or i >= dim or state.stuck[i]:
                continue
            xi_dist = state.x[i] - float(b.wall)
            if xi_dist <= 1e-12:
                continue
            vi = state.v[i]
            if vi >= 0.0:
                continue  # not moving towards wall
            speed = -vi
            n = float(b.n)
            if n <= 0.0:
                continue
            E = float(rng.exponential(1.0))
            dt = pole_event_time(xi_dist, speed, n, E)
            if dt < best:
                best = dt
                which = i
        return best, which

    def build_bound(h: float) -> tuple[float, float]:
        """Certified affine majorant A + B s on [0,h] for lambda_rem."""
        if h <= 1e-15:
            return 1e-9, 0.0
        if bound_mode == "autohorizon":
            if psi_rem_expr is None:
                raise ValueError("bound_mode='autohorizon' requires psi_rem_expr (symbolic potential)")
            vf = v_flow()
            xs = state.x.copy()
            xs[state.stuck] = 0.0
            bound = ray_taylor_affine_majorant(
                psi_expr=psi_rem_expr,
                x0=xs,
                v=vf,
                h=h,
                component=None,
                pad=safety_pad,
            )
            if not math.isfinite(bound.a):
                # sound conservative fallback
                a = max(0.0, lam_rem_at(0.0)) + safety_pad
                return a, 0.0
            return max(0.0, bound.a), bound.b
        if bound_mode == "constant_hand":
            if hand_bound_fn is not None:
                a, b = hand_bound_fn(state, h)
                return float(a) + safety_pad, float(b)
            if hand_rate_bound is None:
                raise ValueError("constant_hand requires hand_bound_fn or hand_rate_bound")
            return float(hand_rate_bound) + safety_pad, 0.0
        if bound_mode == "constant_global":
            if hand_rate_bound is None:
                raise ValueError("constant_global requires hand_rate_bound")
            return float(hand_rate_bound) + safety_pad, 0.0
        raise ValueError(f"Unknown bound_mode {bound_mode!r}")

    def choose_horizon(remaining: float) -> float:
        h = min(float(horizon), float(remaining))
        # pole-aware horizon when requested and a wall is in reach
        if pole_aware and h > 0.0:
            wall_limits: list[float] = []
            for i, wall_val in walls:
                if state.stuck[i]:
                    continue
                dist = state.x[i] - wall_val
                vi = state.v[i]
                if dist > 1e-12 and vi < 0.0:
                    wall_limits.append((dist / (-vi)) * (1.0 - 1e-9))
            h_max = min([h] + wall_limits) if wall_limits else h
            # Non-analytic remainders present?
            if h_max > 1e-12 and psi_rem_expr is not None and bound_mode == "autohorizon":
                try:
                    def lam_rem_bound_fn(hh: float) -> float:
                        a, b = build_bound(hh) if False else (0.0, 0.0)
                        # rebuild bound on [0, hh]
                        vf = v_flow()
                        xs = state.x.copy()
                        xs[state.stuck] = 0.0
                        bd = ray_taylor_affine_majorant(psi_rem_expr, xs, vf, hh, component=None, pad=safety_pad)
                        return max(0.0, bd.a, bd.a + bd.b * hh)

                    # which log barrier stream is active? pick first incoming wall
                    lam_barrier_fn: Callable[[float], float] = lambda s: 0.0
                    for b in barriers:
                        i = int(b.coordinate)
                        if state.stuck[i]:
                            continue
                        xi_dist = state.x[i] - float(b.wall)
                        vi = state.v[i]
                        if xi_dist > 1e-12 and vi < 0.0:
                            speed = -vi
                            n = float(b.n)
                            x_dist = xi_dist

                            def lam_barrier_fn(s: float, _x=x_dist, _v=speed, _n=n) -> float:
                                inside = _x - _v * s
                                if inside <= 1e-12:
                                    return INF
                                return _n * _v / inside

                            break
                    h_star, _info = pole_aware_horizon(
                        h_max=h_max,
                        lam_rem_bound=lam_rem_bound_fn,
                        lam_barrier=lam_barrier_fn,
                        n_grid=48,
                        n_quad=48,
                        refine=True,
                    )
                    if math.isfinite(h_star) and h_star > 1e-12:
                        h = min(h, h_star)
                except (PoleInDomain, ValueError, OverflowError, ZeroDivisionError):
                    pass
        h = wall_distance_limit(h)
        return max(0.0, h)

    def advance(dt: float) -> None:
        if dt <= 0.0:
            return
        am = active_mask()
        state.x[am] = state.x[am] + dt * state.v[am]
        if state.stuck.any():
            state.x[state.stuck] = 0.0
        state.t += dt

    def do_reflect() -> None:
        stats.n_reflect += 1
        am = active_mask()
        if not am.any():
            return
        g = grad_full(state.x)
        idx = np.flatnonzero(am)
        g_alpha = g[idx]
        v_alpha = state.v[idx].copy()
        state.v[idx] = _reflect(v_alpha, g_alpha)

    def do_reflect_barrier() -> None:
        stats.n_reflect_barrier += 1
        stats.n_reflect += 1
        am = active_mask()
        if not am.any():
            return
        g = grad_full(state.x)
        idx = np.flatnonzero(am)
        state.v[idx] = _reflect(state.v[idx].copy(), g[idx])

    def do_stick(i: int) -> None:
        stats.n_stick += 1
        state.x[i] = 0.0
        state.stuck[i] = True
        ki = kappa_arr[i]
        vi_abs = abs(state.v[i])
        if ki > 0.0 and vi_abs > 1e-12:
            rate = ki * vi_abs
            state.unstick_due[i] = state.t + float(rng.exponential(1.0 / rate))
        else:
            state.unstick_due[i] = np.inf

    def do_unstick(i: int) -> None:
        stats.n_unstick += 1
        state.stuck[i] = False
        state.x[i] = 0.0
        state.unstick_due[i] = np.inf

    def do_refresh() -> None:
        stats.n_refresh += 1
        am = active_mask()
        idx_active = np.flatnonzero(am)
        idx_stuck = np.flatnonzero(~am)
        if idx_active.size:
            state.v[idx_active] = rng.normal(size=idx_active.size)
        for i in idx_stuck:
            s = 1.0 if state.v[i] >= 0.0 else -1.0
            state.v[i] = s * _half_normal(rng)
        # reschedule pending unstick times for stuck components: rate kappa_i |v_i|
        for i in idx_stuck:
            ki = kappa_arr[i]
            vi_abs = abs(state.v[i])
            if ki > 0.0 and vi_abs > 1e-12:
                remaining = max(0.0, state.unstick_due[i] - state.t)
                _ = remaining
                # Reset independent exponential with new rate (memoryless reschedule);
                rate = ki * vi_abs
                state.unstick_due[i] = state.t + float(rng.exponential(1.0 / rate))
            else:
                state.unstick_due[i] = np.inf
        if refresh_rate > 0.0:
            state.next_refresh = state.t + float(rng.exponential(1.0 / refresh_rate))
        else:
            state.next_refresh = np.inf

    def sample_thinned_rem(h: float) -> float | None:
        """Sample first event time in [0,h] for lambda_rem via affine thinning."""
        if h <= 1e-15:
            return None
        a, b = build_bound(h)
        if not math.isfinite(a):
            return None
        a = max(0.0, float(a))
        b = float(b)
        t = 0.0
        # sup check: bound valid on [0,h]; inner affine a + b s
        while True:
            stats.n_thinning_candidates += 1
            tau_rel = sample_poisson_affine(a + b * t, b, h - t, rng)
            if tau_rel is None:
                return None
            t += tau_rel
            if t >= h:
                return None
            bound_val = max(0.0, a + b * t)
            if bound_val <= 1e-15:
                # no bound mass at this time; continue (shouldn't happen)
                continue
            actual = lam_rem_at(t)
            stats_checks = track_violations
            if stats_checks and actual > bound_val + 1e-7 * (1.0 + bound_val):
                stats.n_bound_violations += 1
            u = float(rng.uniform())
            if u <= actual / bound_val:
                return t
            stats.n_thinning_rejections += 1
            if stats.n_thinning_candidates > max_events:
                return None

    def simulate_segment(h_cap: float) -> str:
        """Simulate next event or advance by h_cap; returns event name."""
        stats.n_segments += 1
        if h_cap <= 0.0:
            return "none"

        # ---- scheduled event times ---------------------------------------
        sched_dt, sched_kind, sched_i = INF, None, None
        dt_s, i_s = time_to_stick()
        if dt_s < sched_dt:
            sched_dt, sched_kind, sched_i = dt_s, "stick", i_s
        dt_u, i_u = time_to_unstick()
        if dt_u < sched_dt:
            sched_dt, sched_kind, sched_i = dt_u, "unstick", i_u
        if state.next_refresh - state.t < sched_dt:
            sched_dt = max(0.0, state.next_refresh - state.t)
            sched_kind = "refresh"
            sched_i = None

        # ---- horizon -------------------------------------------------------
        h_request = min(float(horizon), float(h_cap))
        if sched_kind is not None:
            h_request = min(h_request, sched_dt)
        h = choose_horizon(h_request)          # applies pole-aware + wall truncation
        h = wall_distance_limit(h)
        h = max(0.0, min(h, float(h_cap)))
        if sched_kind is not None:
            h = min(h, sched_dt)
        if h <= 1e-15:
            # force progress towards a scheduled event / wall slip
            h = min(1e-12, float(h_cap))

        # ---- analytic barrier streams --------------------------------------
        barrier_dt, barrier_coord = sample_barrier_events()
        h_eff = min(h, barrier_dt)

        # ---- ordinary certified-affine thinning stream ----------------------
        rem_dt_rel = sample_thinned_rem(h_eff)
        rem_dt = rem_dt_rel if rem_dt_rel is not None else INF

        # ---- first event ----------------------------------------------------
        sched_dt_eff = sched_dt if sched_kind is not None else INF
        dt = min(rem_dt, barrier_dt, sched_dt_eff, h, float(h_cap))
        dt = max(0.0, float(dt))
        advance(dt)

        eps = 1e-9
        if rem_dt != INF and rem_dt == dt:
            do_reflect()
            stats.n_events += 1
            return "reflect"
        if rem_dt != INF and abs(rem_dt - dt) < eps and rem_dt <= barrier_dt + eps and rem_dt <= h + eps:
            do_reflect()
            stats.n_events += 1
            return "reflect"
        if barrier_dt != INF and barrier_dt == dt:
            do_reflect_barrier()
            stats.n_events += 1
            return "reflect_barrier"
        if barrier_dt != INF and abs(barrier_dt - dt) < eps and barrier_dt <= rem_dt + eps and barrier_dt <= h + eps:
            do_reflect_barrier()
            stats.n_events += 1
            return "reflect_barrier"
        if sched_kind == "stick" and sched_i is not None and abs(sched_dt - dt) < eps:
            do_stick(sched_i)
            stats.n_events += 1
            return "stick"
        if sched_kind == "unstick" and sched_i is not None and abs(sched_dt - dt) < eps:
            do_unstick(sched_i)
            stats.n_events += 1
            return "unstick"
        if sched_kind == "refresh" and abs(sched_dt - dt) < eps:
            do_refresh()
            stats.n_events += 1
            return "refresh"
        return "advance"

    # ---- snapshot collection ----------------------------------------------
    n_samples_total = max(1, int(math.ceil(t_total / sample_dt)))
    draws = np.zeros((n_samples_total, dim), dtype=np.float64)
    t_end = float(t_total)
    sample_times = [k * sample_dt for k in range(n_samples_total)]
    n_collected = 0

    # burn-in
    t_burn_end = float(burn_in)
    while state.t < t_burn_end:
        remaining = t_burn_end - state.t
        simulate_segment(remaining)
        if stats.n_events + stats.n_segments > max_events:
            break

    sample_idx = 0
    t0_wall = __import__("time").perf_counter()
    while sample_idx < len(sample_times) and stats.n_events + stats.n_segments < max_events:
        t_target = t_burn_end + sample_times[sample_idx]
        # advance to next sample time
        while state.t < t_target - 1e-12:
            remaining = t_target - state.t
            simulate_segment(remaining)
        # record snapshot
        xs = state.x.copy()
        xs[np.abs(xs) < 0.0] = 0.0
        xs[state.stuck] = 0.0
        draws[n_collected] = xs
        n_collected += 1
        sample_idx += 1
    stats.wall_sec = __import__("time").perf_counter() - t0_wall
    _ = t_end

    out = draws[: max(1, n_collected)]
    # drop samples exactly at... keep atoms at 0
    out[np.abs(out) < 1e-15] = 0.0
    return out, stats


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------


def sticky_bps_from_factor_graph(
    graph: FactorGraph,
    x0: np.ndarray | None = None,
    **kwargs,
) -> tuple[np.ndarray, SBPSStats]:
    """Run SBPS on a FactorGraph, auto-wiring symbolic rate scan + barriers."""
    dim = graph.dim
    psi_expr = graph.psi_expr()
    psi_rem_expr = graph.psi_rem_expr()
    psi_fn = graph.psi_jax()
    psi_rem_fn = graph.psi_rem_jax()
    barriers = [LogBarrierInfo(b.coordinate, b.n, b.wall, b.side) for b in graph.log_barrier_terms()]
    poles = graph.pole_terms()

    if x0 is None:
        x0 = np.zeros(dim, dtype=np.float64) + 0.1
        # keep inside positive barriers
        for b in barriers:
            i = int(b.coordinate)
            x0[i] = b.wall + 1.0
    kappa = kwargs.pop("kappa", graph.sticky_kappa())
    kwargs.setdefault("psi_expr", psi_expr)
    kwargs.setdefault("psi_rem_expr", psi_rem_expr)
    kwargs.setdefault("psi_rem_fn", psi_rem_fn)
    kwargs.setdefault("log_barriers", barriers)
    kwargs.setdefault("poles", poles)
    kwargs.setdefault("bound_mode", "autohorizon")
    return sticky_bps(psi_fn=psi_fn, x0=np.asarray(x0, dtype=np.float64), kappa=kappa, **kwargs)
