"""AutoHorizon-SPDMP: certified 1D-ray Taylor thinning, pole-aware horizons, Sticky BPS.

PoC for Harlequin proposal N4 (issue #22).

1. ``Expr``: scalar expression DAG with symbolic differentiation, interval
   evaluation and JAX evaluation; ``FactorGraph`` sums factors into Psi.
2. Barrier parsing: factors ``-n log(x_i - wall)`` become exact event clocks
   and leave the thinned remainder Psi_rem; ``1 / (x_i - wall)**p`` factors are
   flagged as poles so that no bound segment reaches their wall.
3. ``RayTaylorModel``: f(s) = v . grad Psi_rem(x + s v) is differentiated
   symbolically once per potential; along each ray the remainder of the
   first-order Taylor model is enclosed by interval evaluation of f'' on
   [0, h], giving a certified majorant max(0, a + b s).
4. ``pole_event_time``: exact barrier event, t = (d / |v_i|)(1 - exp(-E / n)).
   ``pole_aware_horizon``: h* = argmin (1 + lam_rem_bar(h) h) / E[min(h, tau)]
   on (0, d_wall / |v|), used by the sampler when a wall is in reach.
5. ``dispatch``: classifies a factor graph as dense (``sticky_bps``) or sparse
   (``sticky_zigzag``); only Sticky BPS is implemented.
6. ``sticky_bps``: Sticky Bouncy Particle Sampler (Bierkens et al. 2023,
   App. B.1) with a remainder clock and one exact clock per barrier, each
   reflecting off its own gradient.

Float64 through ``import shared``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import BudgetExceededError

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
    """Certified majorant bar_lam(s) = max(0, a + b s) on s in [0, h]."""

    a: float
    b: float
    h: float
    f0: float
    f1: float
    f2_range: Interval
    method: str  # taylor1_interval_f2 | constant_interval | unbounded

    def __call__(self, s: float | np.ndarray) -> float | np.ndarray:
        out = np.maximum(0.0, self.a + self.b * np.asarray(s, dtype=np.float64))
        return float(out) if out.ndim == 0 else out

    @property
    def sound(self) -> bool:
        return math.isfinite(self.a) and math.isfinite(self.b)

    def sup(self) -> float:
        return max(0.0, self.a, self.a + self.b * self.h)


class RayTaylorModel:
    """BPS rate along a ray, compiled once per potential.

    Each coordinate x_j is replaced by ``p_j + q_j s`` with symbolic ray origin
    ``p`` and direction ``q``, so f(s) = q . grad Psi(p + q s) (or the single
    component q_i d_i Psi) and its first two s-derivatives are differentiated
    symbolically once.  Per ray only point values of p, q are plugged in; the
    remainder enclosure evaluates f'' with s as the single interval variable.
    """

    def __init__(self, psi_expr: Expr, dim: int, component: int | None = None) -> None:
        self.dim = dim
        s = V("s")
        mapping = {f"x{j}": V(f"p{j}") + V(f"q{j}") * s for j in range(dim)}
        coords = range(dim) if component is None else (int(component),)
        f: Expr = C(0.0)
        for j in coords:
            f = f + V(f"q{j}") * subs(diff(psi_expr, f"x{j}"), mapping)
        self.f, self.f1, self.f2 = f, diff(f, "s"), diff(f, "s", 2)

    def bound(self, x0: np.ndarray, v: np.ndarray, h: float, pad: float = 1e-9) -> AffineBound:
        """a = f(0) + (h^2/2) sup|f''([0,h])| + pad, b = f'(0); constant interval fallback."""
        env = {f"p{j}": float(x0[j]) for j in range(self.dim)}
        env.update({f"q{j}": float(v[j]) for j in range(self.dim)})
        f0 = eval_expr(self.f, {**env, "s": 0.0})
        f1 = eval_expr(self.f1, {**env, "s": 0.0})
        ienv = {k: Interval.point(val) for k, val in env.items()}
        ienv["s"] = Interval(0.0, float(h))
        f2 = Interval(-INF, INF)
        try:
            f2 = eval_interval(self.f2, ienv)
            rho = 0.5 * h * h * f2.abs_max()
            if math.isfinite(rho):
                return AffineBound(f0 + rho + pad, f1, h, f0, f1, f2, "taylor1_interval_f2")
            hi = eval_interval(self.f, ienv).hi  # sound constant majorant of f on [0, h]
            if math.isfinite(hi):
                return AffineBound(hi + pad, 0.0, h, f0, f1, f2, "constant_interval")
        except (PoleInDomain, ValueError, OverflowError, ZeroDivisionError):
            pass
        return AffineBound(INF, 0.0, h, f0, f1, f2, "unbounded")


_MODEL_CACHE: dict[tuple[int, int, int | None], tuple[Expr, RayTaylorModel]] = {}


def ray_taylor_model(psi_expr: Expr, dim: int, component: int | None = None) -> RayTaylorModel:
    key = (id(psi_expr), dim, component)
    hit = _MODEL_CACHE.get(key)
    if hit is None or hit[0] is not psi_expr:
        hit = (psi_expr, RayTaylorModel(psi_expr, dim, component))
        _MODEL_CACHE[key] = hit
    return hit[1]


def ray_taylor_affine_majorant(
    psi_expr: Expr,
    x0: np.ndarray,
    v: np.ndarray,
    h: float,
    component: int | None = None,
    pad: float = 1e-9,
) -> AffineBound:
    """Certified affine majorant of (v . grad Psi(x0 + s v))^+ (or of component i) on [0, h]."""
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    return ray_taylor_model(psi_expr, x0.size, component).bound(x0, np.asarray(v, dtype=np.float64).ravel(), h, pad)


# ---------------------------------------------------------------------------
# Exact analytic log-barrier event time + pole-aware horizons
# ---------------------------------------------------------------------------


def pole_event_time(x_dist: float, speed: float, n: float, E: float) -> float:
    """First event of the barrier -n log x moving towards the wall.

    The rate is n speed / (x_dist - speed s); its hazard
    n log(x_dist / (x_dist - speed t)) equals E at
    t_pole = (x_dist / speed) (1 - exp(-E / n)), always before the wall.
    """
    if x_dist <= 0.0 or speed <= 0.0 or n <= 0.0:
        raise ValueError("x_dist, speed and n must be positive")
    return (x_dist / speed) * (1.0 - math.exp(-E / n))


def pole_cumulative_hazard(t: float, x_dist: float, speed: float, n: float) -> float:
    inside = x_dist - speed * t
    return INF if inside <= 0.0 else n * math.log(x_dist / inside)


def sample_poisson_affine(a: float, b: float, h: float, rng: np.random.Generator) -> float | None:
    """First event in [0, h] of a Poisson process with rate max(0, a + b s), or None.

    Exact inversion of H(t) = int_0^t max(0, a + b u) du = E ~ Exp(1).
    """
    if h <= 0.0:
        return None
    s0 = 0.0
    if a < 0.0:
        if b <= 0.0:
            return None
        s0, a = -a / b, 0.0  # rate is zero until s0
    E = float(rng.exponential())
    disc = a * a + 2.0 * b * E
    if disc < 0.0:  # decreasing rate whose total mass is below E
        return None
    denom = a + math.sqrt(disc)
    if denom <= 0.0:
        return None
    t = s0 + 2.0 * E / denom
    return t if t < h else None


def expected_min_h_tau(h: float, lam_total: Callable[[np.ndarray], np.ndarray], n_steps: int = 64) -> float:
    """E[min(h, tau)] = int_0^h exp(-Lambda(s)) ds for an event clock of rate lam_total (vectorised)."""
    if h <= 0.0:
        return 0.0
    s = np.linspace(0.0, h, n_steps + 1)
    lam = np.maximum(0.0, np.asarray(lam_total(s), dtype=np.float64))
    lam = np.where(np.isfinite(lam), lam, 1e300)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[:-1] + lam[1:]) * np.diff(s))])
    return float(np.trapezoid(np.exp(-cum), s))


def pole_aware_horizon(
    h_max: float,
    lam_rem_bound: Callable[[float], float],
    lam_barrier: Callable[[np.ndarray], np.ndarray],
    n_grid: int = 24,
    n_quad: int = 64,
    n_refine: int = 30,
) -> tuple[float, float]:
    """h* = argmin_{h in (0, h_max)} (1 + lam_rem_bar(h) h) / E[min(h, tau)].

    ``lam_rem_bound(h)`` is the certified sup of the remaining (non-analytic)
    rate on [0, h]; tau is the first event of lam_barrier(s) + lam_rem_bound(h).
    The objective is the expected cost (one bound plus expected thinning
    candidates) per unit of simulated time.  Grid search, then golden section.
    Returns (h*, objective(h*)).
    """
    if not (0.0 < h_max < INF):
        return h_max, INF

    def objective(h: float) -> float:
        lam_rem = max(0.0, float(lam_rem_bound(h)))
        denom = expected_min_h_tau(h, lambda s: lam_barrier(s) + lam_rem, n_quad)
        return (1.0 + lam_rem * h) / max(denom, 1e-300)

    grid = np.linspace(h_max / n_grid, h_max * (1.0 - 1e-9), n_grid)
    vals = [objective(float(h)) for h in grid]
    k = int(np.argmin(vals))
    lo, hi = float(grid[max(k - 1, 0)]) if k > 0 else 1e-9 * h_max, float(grid[min(k + 1, n_grid - 1)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = objective(c), objective(d)
    for _ in range(n_refine):
        if fc > fd:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = objective(d)
        else:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = objective(c)
    h_ref = 0.5 * (lo + hi)
    f_ref = objective(h_ref)
    return (h_ref, f_ref) if f_ref <= vals[k] else (float(grid[k]), float(vals[k]))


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
    n_pole_aware_horizons: int = 0
    n_horizon_halvings: int = 0


@dataclass
class SBPSState:
    t: float
    x: np.ndarray
    v: np.ndarray
    stuck: np.ndarray  # bool per coordinate
    unstick_due: np.ndarray  # absolute unstick time; inf when active
    next_refresh: float


def _reflect(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    norm2 = float(g @ g)
    return v if norm2 <= 1e-300 else v - 2.0 * (float(v @ g) / norm2) * g


def sticky_bps(
    grad_rem_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    kappa: np.ndarray | float,
    t_total: float = 100.0,
    burn_in: float = 10.0,
    sample_dt: float = 0.5,
    horizon: float = 1.0,
    refresh_rate: float = 0.1,
    seed: int = 0,
    psi_rem_expr: Expr | None = None,
    log_barriers: Iterable[LogBarrierInfo] = (),
    poles: Iterable[PoleInfo] = (),
    bound_mode: str = "autohorizon",
    hand_bound_fn: Callable[[SBPSState, float], tuple[float, float]] | None = None,
    pole_aware: bool = False,
    safety_pad: float = 1e-9,
    max_events: int = 5_000_000,
) -> tuple[np.ndarray, SBPSStats]:
    """Sticky BPS targeting mu(dx) = C exp(-Psi(x)) prod_i (dx_i + delta_0(dx_i) / kappa_i).

    Psi = Psi_rem + sum of analytic coordinate log barriers.  The event rate is
    the superposition of two clocks, each with its own reflection:

    * remainder clock, rate (v_a . grad_a Psi_rem)^+, simulated by thinning a
      certified affine bound; it reflects v_a off grad_a Psi_rem;
    * barrier clock of -n log(x_i - wall), rate n |v_i| / (x_i - wall) while
      v_i < 0, sampled exactly by ``pole_event_time``; its gradient is along
      e_i, so the reflection flips v_i.

    ``bound_mode='autohorizon'`` builds the bound with ``RayTaylorModel`` on
    ``psi_rem_expr``; ``'constant_hand'`` calls ``hand_bound_fn(state, h)``.
    With ``pole_aware`` the horizon towards a wall is ``pole_aware_horizon``.
    kappa_i = 0 makes coordinate i non-sticky; a stuck coordinate unsticks at
    rate kappa_i |v_i|.  Returns snapshots every ``sample_dt`` after
    ``burn_in`` (``t_total`` time units); exact zeros are Dirac atoms.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, dtype=np.float64).ravel().copy()
    dim = x.size
    kappa_arr = np.maximum(np.broadcast_to(np.asarray(kappa, dtype=np.float64), (dim,)).copy(), 0.0)
    sticky = kappa_arr > 0.0
    barriers = list(log_barriers)
    walls = sorted({(b.coordinate, b.wall) for b in barriers} | {(p.coordinate, p.wall) for p in poles if p.coordinate is not None})
    if bound_mode == "autohorizon":
        if psi_rem_expr is None:
            raise ValueError("bound_mode='autohorizon' needs psi_rem_expr")
        model = ray_taylor_model(psi_rem_expr, dim)
    elif bound_mode != "constant_hand" or hand_bound_fn is None:
        raise ValueError("bound_mode must be 'autohorizon' or 'constant_hand' with hand_bound_fn")
    for b in barriers:
        if x[b.coordinate] <= b.wall:
            raise ValueError(f"x0[{b.coordinate}] must lie inside the log barrier")

    state = SBPSState(
        t=0.0,
        x=x,
        v=rng.normal(size=dim),
        stuck=np.zeros(dim, dtype=bool),
        unstick_due=np.full(dim, INF),
        next_refresh=float(rng.exponential(1.0 / refresh_rate)) if refresh_rate > 0 else INF,
    )
    stats = SBPSStats()

    def v_flow() -> np.ndarray:
        return np.where(state.stuck, 0.0, state.v)

    def grad_rem(xv: np.ndarray) -> np.ndarray:
        stats.n_grad_evals += 1
        return np.array(grad_rem_fn(xv), dtype=np.float64).ravel()

    def wall_time(i: int, wall: float) -> float:
        dist, vi = state.x[i] - wall, state.v[i]
        return dist / -vi if (not state.stuck[i] and vi < 0.0 and dist > 0.0) else INF

    def build_bound(h: float) -> tuple[float, float, float]:
        """(a, b, h') with a certified bound on [0, h'], halving h until the enclosure is finite."""
        for _ in range(60):
            if bound_mode == "constant_hand":
                a, b = hand_bound_fn(state, h)  # type: ignore[misc]
                return a + safety_pad, b, h
            bd = model.bound(state.x, v_flow(), h, safety_pad)
            if bd.sound:
                return bd.a, bd.b, h
            h *= 0.5
            stats.n_horizon_halvings += 1
        raise PoleInDomain("no finite certified bound even on a tiny horizon")

    def choose_horizon(h: float) -> float:
        wall_limits = [wall_time(i, w) for i, w in walls]
        t_wall = min(wall_limits, default=INF)
        if pole_aware and bound_mode == "autohorizon" and t_wall < h:
            # A wall is in reach before the default horizon: minimise cost per unit time.
            lam_barrier: Callable[[np.ndarray], np.ndarray] = lambda s: np.zeros_like(s)  # noqa: E731
            for bar in barriers:
                if wall_time(bar.coordinate, bar.wall) < INF:
                    dist, spd, n = state.x[bar.coordinate] - bar.wall, -state.v[bar.coordinate], bar.n
                    lam_barrier = lambda s, d=dist, sp=spd, n=n: n * sp / np.maximum(d - sp * s, 1e-300)  # noqa: E731
                    break
            xv, vf = state.x.copy(), v_flow()
            h_star, _ = pole_aware_horizon(t_wall, lambda hh: model.bound(xv, vf, hh, safety_pad).sup(), lam_barrier)
            stats.n_pole_aware_horizons += 1
            return min(h, h_star)
        return min(h, t_wall * (1.0 - 1e-9))  # never let a bound segment touch a wall

    def sample_thinned(h: float) -> tuple[float, np.ndarray | None, float]:
        """First accepted remainder event in [0, h'] (relative time), its gradient, and h' <= h,
        the horizon actually certified (build_bound may halve h)."""
        a, b, h = build_bound(h)
        t = 0.0
        vf = v_flow()
        while True:
            dt = sample_poisson_affine(a + b * t, b, h - t, rng)
            if dt is None:
                return INF, None, h
            t += dt
            stats.n_thinning_candidates += 1
            bound_val = max(0.0, a + b * t)
            g = grad_rem(state.x + t * vf)
            g[state.stuck] = 0.0
            lam = max(0.0, float(vf @ g))
            if lam > bound_val * (1.0 + 1e-9) + 1e-12:
                stats.n_bound_violations += 1
            if rng.uniform() * bound_val <= lam:
                return t, g, h
            stats.n_thinning_rejections += 1

    def advance(dt: float) -> None:
        state.x = state.x + dt * v_flow()
        state.t += dt

    def stick_event() -> tuple[float, int]:
        best, which = INF, -1
        for i in np.flatnonzero(sticky & ~state.stuck):
            xi, vi = state.x[i], state.v[i]
            if xi * vi < 0.0 and -xi / vi < best:
                best, which = -xi / vi, int(i)
        return best, which

    def segment(h_cap: float) -> None:
        stats.n_segments += 1
        # Scheduled clocks: stick (x_i reaches 0), unstick, refreshment.
        events = [(*stick_event(), "stick")]
        if state.stuck.any():
            i = int(np.argmin(np.where(state.stuck, state.unstick_due, INF)))
            events.append((state.unstick_due[i] - state.t, i, "unstick"))
        events.append((state.next_refresh - state.t, -1, "refresh"))
        # The horizon is chosen before the barrier clocks are drawn: h* accounts
        # for them only through E[min(h, tau)].
        h = choose_horizon(min(horizon, h_cap, min(e[0] for e in events)))
        t_bar = INF
        for bar in barriers:
            if wall_time(bar.coordinate, bar.wall) < INF:
                dist, spd = state.x[bar.coordinate] - bar.wall, -state.v[bar.coordinate]
                t_b = pole_event_time(dist, spd, bar.n, float(rng.exponential()))
                events.append((t_b, bar.coordinate, "barrier"))
                t_bar = min(t_bar, t_b)
        h_req = min(h, t_bar)
        t_rem, g, h_cert = sample_thinned(h_req)
        events.append((t_rem, -1, "reflect"))
        # Remainder events beyond h_cert were not simulated: stop there and rebuild the bound.
        events.append((h if h_cert >= h_req else h_cert, -1, "none"))
        dt, i, kind = min(events, key=lambda e: e[0])
        advance(max(0.0, dt))
        if kind == "none":
            return
        stats.n_events += 1
        if stats.n_events > max_events:
            raise BudgetExceededError(f"sticky_bps: more than {max_events} events")
        if kind == "reflect":
            stats.n_reflect += 1
            state.v = np.where(state.stuck, state.v, _reflect(v_flow(), g))  # type: ignore[arg-type]
        elif kind == "barrier":
            stats.n_reflect_barrier += 1
            state.v[i] = -state.v[i]
        elif kind == "stick":
            stats.n_stick += 1
            state.x[i] = 0.0
            state.stuck[i] = True
            state.unstick_due[i] = state.t + rng.exponential() / (kappa_arr[i] * abs(state.v[i]))
        elif kind == "unstick":
            stats.n_unstick += 1
            state.stuck[i] = False
            state.unstick_due[i] = INF
        else:  # refresh: active v ~ N(0, I); stuck components keep their sign
            stats.n_refresh += 1
            mag = np.abs(rng.normal(size=dim))
            state.v = np.where(state.stuck, np.sign(state.v) * mag, rng.normal(size=dim))
            for k in np.flatnonzero(state.stuck):
                state.unstick_due[k] = state.t + rng.exponential() / (kappa_arr[k] * abs(state.v[k]))
            state.next_refresh = state.t + rng.exponential(1.0 / refresh_rate)

    n_samples = max(1, int(math.ceil(t_total / sample_dt)))
    draws = np.zeros((n_samples, dim))
    for k in range(n_samples):
        t_target = burn_in + k * sample_dt
        while state.t < t_target - 1e-12:
            segment(t_target - state.t)
        draws[k] = np.where(state.stuck, 0.0, state.x)
    return draws, stats


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------


def jax_grad_fn(psi_expr: Expr, dim: int) -> Callable[[np.ndarray], np.ndarray]:
    """Jitted JAX gradient of a symbolic potential, as a NumPy function."""
    grad = jax.jit(jax.grad(psi_jax_from_expr(psi_expr, dim)))
    return lambda x: np.asarray(grad(jnp.asarray(x, dtype=jnp.float64)))


def sticky_bps_from_factor_graph(graph: FactorGraph, x0: np.ndarray, **kwargs) -> tuple[np.ndarray, SBPSStats]:
    """Run SBPS on a FactorGraph: barriers become exact clocks, the rest is thinned."""
    psi_rem = graph.psi_rem_expr()
    kwargs.setdefault("kappa", graph.sticky_kappa())
    kwargs.setdefault("psi_rem_expr", psi_rem)
    kwargs.setdefault("log_barriers", graph.log_barrier_terms())
    kwargs.setdefault("poles", graph.pole_terms())
    return sticky_bps(jax_grad_fn(psi_rem, graph.dim), np.asarray(x0, dtype=np.float64), **kwargs)
