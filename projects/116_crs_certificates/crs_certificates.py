"""CRS proof of concept: randomised certificates from O(1)-gap residual enclosures.

The target is a compact box B with an unnormalised density p~.  Each cell A_k of a
partition of B (midpoint m_k, half-widths rho_k, volume V_k) carries a
*cell-local exponential reference*

    phi_k(u) = exp(g_k . (u - m_k)) / C_k  on A_k,   C_k = prod_j 2 sinh(g_kj rho_kj) / g_kj,

with g_k = grad log p~(m_k).  The normalised reference on B is the mixture
phi = sum_k Q_k phi_k with analytic cell masses Q_k = V_k / Vol(B), and it has a
closed-form inverse-CDF sampler.  The cell weight of a draw u ~ phi_k,

    W_k(u) = p~(u) / phi_k(u),   log W_k(u) = log p~(u) - g_k . (u - m_k) + log C_k,

is an unbiased estimate of the cell integral Z_k.  log W_k has zero gradient at
m_k, so Taylor's theorem with an interval bound H_k >= sup_{A_k} |d^2 log p~ / du_i du_j|
gives the O(h^2) enclosure

    |log W_k(u) - log W_k(m_k)| <= 0.5 sum_ij H_k,ij rho_ki rho_kj.

Hence W_k(u) lies in [a_k, b_k] for every u in A_k, Z_lo = sum a_k <= Z <= Z_hi =
sum b_k, and stratified sampling admits the Hoeffding certificate of Theorem B.

The Hessian bounds H_k come from interval arithmetic over the whole cell (no
sampling or probing).  The arithmetic uses round-to-nearest floats with a 1e-9
relative outward inflation instead of directed rounding.  ``import shared``
enables float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import shared  # noqa: F401  # float64
from scipy.special import logsumexp, ndtr

# ---------------------------------------------------------------------------
# Minimal interval arithmetic (numpy, elementwise over cells)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Iv:
    lo: np.ndarray
    hi: np.ndarray

    def __add__(self, o: "Iv | float") -> "Iv":
        return Iv(self.lo + o.lo, self.hi + o.hi) if isinstance(o, Iv) else Iv(self.lo + o, self.hi + o)

    __radd__ = __add__

    def __neg__(self) -> "Iv":
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o: "Iv | float") -> "Iv":
        return self + (-o)

    def __mul__(self, o: "Iv | float") -> "Iv":
        if not isinstance(o, Iv):
            return Iv(np.minimum(self.lo * o, self.hi * o), np.maximum(self.lo * o, self.hi * o))
        p = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi])
        return Iv(p.min(axis=0), p.max(axis=0))

    __rmul__ = __mul__

    def __truediv__(self, o: "Iv") -> "Iv":
        if np.any(o.lo <= 0.0):
            raise ValueError("interval division by an interval that is not strictly positive")
        return self * Iv(1.0 / o.hi, 1.0 / o.lo)

    def sq(self) -> "Iv":
        lo2, hi2 = self.lo**2, self.hi**2
        straddle = (self.lo <= 0.0) & (self.hi >= 0.0)
        return Iv(np.where(straddle, 0.0, np.minimum(lo2, hi2)), np.maximum(lo2, hi2))

    def mag(self) -> np.ndarray:
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


def _icos(lo: np.ndarray, hi: np.ndarray) -> Iv:
    c_lo, c_hi = np.cos(lo), np.cos(hi)
    two_pi = 2.0 * np.pi
    has_max = np.floor(hi / two_pi) >= np.ceil(lo / two_pi)
    has_min = np.floor((hi - np.pi) / two_pi) >= np.ceil((lo - np.pi) / two_pi)
    return Iv(np.where(has_min, -1.0, np.minimum(c_lo, c_hi)), np.where(has_max, 1.0, np.maximum(c_lo, c_hi)))


def _isin(lo: np.ndarray, hi: np.ndarray) -> Iv:
    return _icos(lo - 0.5 * np.pi, hi - 0.5 * np.pi)


def _inflate(h: np.ndarray) -> np.ndarray:
    """Outward inflation covering round-to-nearest error in the interval evaluation."""
    return h * (1.0 + 1e-9) + 1e-300


# ---------------------------------------------------------------------------
# Targets (compact-support synthetic cores with independent ground truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxTarget:
    """Unnormalised density on a compact box B = [lo, hi].

    ``hessian_bound(lo, hi)`` returns a rigorous (K, d, d) bound on |Hessian of
    log_prob| over each cell.  ``log_tail_bound(lo, hi)`` returns a per-cell bound on
    |log p_true - log_prob| when ``log_prob`` is a truncated series (zero otherwise).
    """

    name: str
    dim: int
    lo: np.ndarray
    hi: np.ndarray
    log_prob: Callable[[jax.Array], jax.Array]
    hessian_bound: Callable[[np.ndarray, np.ndarray], np.ndarray]
    true_z: float | None = None
    log_tail_bound: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None


Y_SCHOOLS = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
S2_SCHOOLS = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64) ** 2


def _eight_schools_lp(u: jax.Array) -> jax.Array:
    """Analytic collapsed Eight Schools core in (mu, log tau), all eta integrated out."""
    mu, lam = u[0], u[1]
    q = jnp.exp(2.0 * lam)
    v = S2_SCHOOLS + q
    return (
        -(mu / 5.0) ** 2 / 2.0
        - jnp.log1p(q / 25.0)
        + lam
        - 0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * v) + (Y_SCHOOLS - mu) ** 2 / v)
    )


def _eight_schools_hess_bound(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Interval bound on |H| of the collapsed Eight Schools core over each cell.

    With q = exp(2 lam), v_i = s_i^2 + q and d_i = y_i - mu:
      H_11 = -1/25 - sum 1/v_i
      H_12 = -2 sum q d_i / v_i^2
      H_22 = -100 q/(25+q)^2 + sum [-2 q s_i^2 / v_i^2 + 2 d_i^2 q (s_i^2 - q) / v_i^3]
    """
    q = Iv(np.exp(2.0 * lo[:, 1:2]), np.exp(2.0 * hi[:, 1:2]))  # (K,1)
    v = q + S2_SCHOOLS[None, :]  # (K,8)
    d = Iv(Y_SCHOOLS[None, :] - hi[:, 0:1], Y_SCHOOLS[None, :] - lo[:, 0:1])
    inv_v = Iv(np.ones_like(v.lo), np.ones_like(v.hi)) / v
    v2, v3 = v.sq(), v.sq() * v
    h11 = Iv(-inv_v.hi.sum(1) - 0.04, -inv_v.lo.sum(1) - 0.04)
    t12 = (q * d) / v2
    h12 = Iv(-2.0 * t12.hi.sum(1), -2.0 * t12.lo.sum(1))
    t22 = (q * S2_SCHOOLS[None, :]) / v2 * (-2.0) + (d.sq() * q * (q * -1.0 + S2_SCHOOLS[None, :])) / v3 * 2.0
    q1 = Iv(q.lo[:, 0], q.hi[:, 0])
    h22 = (q1 * -100.0) / (q1 + 25.0).sq() + Iv(t22.lo.sum(1), t22.hi.sum(1))
    out = np.empty((lo.shape[0], 2, 2))
    out[:, 0, 0], out[:, 1, 1] = h11.mag(), h22.mag()
    out[:, 0, 1] = out[:, 1, 0] = h12.mag()
    return _inflate(out)


def make_eight_schools_core() -> BoxTarget:
    """Collapsed Eight Schools core on [-15,35] x [-6,4] (99.9%+ of the mass)."""
    return BoxTarget(
        name="eight_schools_core_2d",
        dim=2,
        lo=np.array([-15.0, -6.0]),
        hi=np.array([35.0, 4.0]),
        log_prob=_eight_schools_lp,
        hessian_bound=_eight_schools_hess_bound,
    )


WIENER_SCALES = np.array([1.0, 0.8, 1.2])
WIENER_RATIO = 0.2


def make_wiener_block(n_terms: int = 8) -> BoxTarget:
    """3D Wiener-like block: Gaussian times 1 + S(v), S = sum_n r^(n-1) prod_j cos(n v_j).

    ``log_prob`` keeps the first ``n_terms`` terms S_N.  The omitted terms obey
    |S - S_N| <= T = r^N / (1 - r), so on a cell where 1 + S_N >= F_lo > T,
    |log(1+S) - log(1+S_N)| <= -log(1 - T/F_lo).  That bound enters the enclosure.
    """
    r = WIENER_RATIO
    coef = r ** np.arange(n_terms)
    ns = np.arange(1, n_terms + 1, dtype=np.float64)
    tail = r**n_terms / (1.0 - r)

    def lp(v: jax.Array) -> jax.Array:
        series = jnp.sum(coef * jnp.prod(jnp.cos(ns[:, None] * v[None, :]), axis=-1))
        return -0.5 * jnp.sum((v / WIENER_SCALES) ** 2) + jnp.log1p(series)

    def series_intervals(lo: np.ndarray, hi: np.ndarray) -> tuple[Iv, list[Iv], dict[tuple[int, int], Iv]]:
        k = lo.shape[0]
        zero = Iv(np.zeros(k), np.zeros(k))
        s, s1, s2 = zero, [zero] * 3, {(i, j): zero for i in range(3) for j in range(i, 3)}
        for n, c in zip(ns, coef):
            cos = [_icos(n * lo[:, j], n * hi[:, j]) for j in range(3)]
            sin = [_isin(n * lo[:, j], n * hi[:, j]) for j in range(3)]
            prod_c = cos[0] * cos[1] * cos[2]
            s = s + prod_c * c
            for i in range(3):
                o1, o2 = [j for j in range(3) if j != i]
                s1[i] = s1[i] + sin[i] * cos[o1] * cos[o2] * (-n * c)
                s2[(i, i)] = s2[(i, i)] + prod_c * (-n * n * c)
            for i, j in ((0, 1), (0, 2), (1, 2)):
                o = 3 - i - j
                s2[(i, j)] = s2[(i, j)] + sin[i] * sin[j] * cos[o] * (n * n * c)
        return s, s1, s2

    def hessian_bound(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """H_ij = -delta_ij / sigma_i^2 + S_ij / F - S_i S_j / F^2 with F = 1 + S_N."""
        s, s1, s2 = series_intervals(lo, hi)
        f = s + 1.0
        f2 = f.sq()
        out = np.empty((lo.shape[0], 3, 3))
        for i in range(3):
            for j in range(i, 3):
                grad_term = s1[i].sq() if i == j else s1[i] * s1[j]
                h = s2[(i, j)] / f - grad_term / f2
                if i == j:
                    h = h - 1.0 / WIENER_SCALES[i] ** 2
                out[:, i, j] = out[:, j, i] = h.mag()
        return _inflate(out)

    def log_tail_bound(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        f_lo = series_intervals(lo, hi)[0].lo + 1.0
        if np.any(f_lo <= tail):
            raise ValueError("series remainder not controlled: 1 + S_N may be <= tail on some cell")
        return _inflate(-np.log1p(-tail / f_lo))

    return BoxTarget(
        name="wiener_block_3d",
        dim=3,
        lo=np.full(3, -2.0),
        hi=np.full(3, 2.0),
        log_prob=lp,
        hessian_bound=hessian_bound,
        log_tail_bound=log_tail_bound,
    )


def make_quadratic_core(dim: int, curv: float = 1.0) -> BoxTarget:
    """Factorised core exp(-curv |z|^2 / 2) on [-1,1]^d with analytic normalising constant."""

    def lp(z: jax.Array) -> jax.Array:
        return -0.5 * curv * jnp.sum(z**2)

    root_z = float(np.sqrt(2.0 * np.pi / curv) * (ndtr(np.sqrt(curv)) - ndtr(-np.sqrt(curv))))
    return BoxTarget(
        name=f"quadratic_{dim}d",
        dim=dim,
        lo=np.full(dim, -1.0),
        hi=np.full(dim, 1.0),
        log_prob=lp,
        hessian_bound=lambda lo, hi: np.broadcast_to(curv * np.eye(dim), (lo.shape[0], dim, dim)).copy(),
        true_z=root_z**dim,
    )


# ---------------------------------------------------------------------------
# Cost rule (zero magic numbers)
# ---------------------------------------------------------------------------


def root_remainder_bound(target: BoxTarget) -> tuple[float, float]:
    """(R, M_2) for the root cell: R = max half-width and the order-2 remainder
    bound |r(u) - r(m)| <= M_2 h^2 / 2! with M_2 = sum_ij sup |H_ij| (h = max half-width)."""
    lo, hi = target.lo[None, :], target.hi[None, :]
    return float(0.5 * np.max(hi - lo)), float(np.sum(target.hessian_bound(lo, hi)[0]))


def eligibility(
    target: BoxTarget, epsilon: float, budget: float, order: int = 2, c_cell: float = 1.0, c_eval: float = 1.0
) -> dict[str, float | bool]:
    """Minimise C(h) = (R/h)^d c_cell + (M_p h^p / (2 p! eps))^2 c_eval in closed form.

    Setting C'(h) = 0 gives h*^(d+2p) = d c_cell R^d / (2p c_eval coef^2), and at h*
    the enclosure work / sampling work = 2p / d.  Admit iff C(h*) <= budget.
    """
    d = target.dim
    radius, remainder = root_remainder_bound(target)
    coef = remainder / (2.0 * factorial(order) * epsilon)
    h = (d * c_cell * radius**d / (2.0 * order * c_eval * coef**2)) ** (1.0 / (d + 2 * order))
    enclosure = (radius / h) ** d * c_cell
    sampling = (coef * h**order) ** 2 * c_eval
    cost = enclosure + sampling
    return {
        "h": float(h),
        "cost": float(cost),
        "remainder": remainder,
        "work_ratio": float(enclosure / sampling),
        "cost_fn": lambda hh: (radius / hh) ** d * c_cell + (coef * hh**order) ** 2 * c_eval,
        "budget": float(budget),
        "admit": bool(cost <= budget),
    }


# ---------------------------------------------------------------------------
# Partition + Taylor enclosures
# ---------------------------------------------------------------------------


@dataclass
class Partition:
    """Fixed box partition with O(1)-gap enclosures of the cell weights W_k."""

    target: BoxTarget
    lo: np.ndarray
    hi: np.ndarray
    mid: np.ndarray
    rho: np.ndarray
    grad: np.ndarray
    log_c: np.ndarray
    log_a: np.ndarray  # log of the lower weight bound a_k
    log_b: np.ndarray  # log of the upper weight bound b_k

    @property
    def n_cells(self) -> int:
        return int(self.lo.shape[0])

    @property
    def z_lo(self) -> float:
        return float(np.exp(logsumexp(self.log_a)))

    @property
    def z_hi(self) -> float:
        return float(np.exp(logsumexp(self.log_b)))

    @property
    def log_widths(self) -> np.ndarray:
        """log(b_k - a_k), computed without cancellation or overflow."""
        return self.log_b + np.log(-np.expm1(self.log_a - self.log_b))

    @property
    def widths(self) -> np.ndarray:
        return np.exp(self.log_widths)

    @property
    def ratio(self) -> float:
        with np.errstate(over="ignore"):
            return float(np.exp(logsumexp(self.log_b) - logsumexp(self.log_a)))

    def log_weight(self, u: np.ndarray, cell_ids: np.ndarray, log_p: np.ndarray | None = None) -> np.ndarray:
        """log W_k(u) = log p~(u) - g_k . (u - m_k) + log C_k (``log_p`` overrides p~)."""
        if log_p is None:
            log_p = np.asarray(_vmap_lp(self.target)(jnp.asarray(u)), dtype=np.float64)
        return log_p - np.sum(self.grad[cell_ids] * (u - self.mid[cell_ids]), axis=-1) + self.log_c[cell_ids]


def _vmap_lp(target: BoxTarget) -> Callable:
    return jax.jit(jax.vmap(target.log_prob))


def _log_c(grad: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """log C_k = sum_j log(2 sinh(g rho) / g), with the g -> 0 limit log(2 rho)."""
    x = np.abs(grad * rho)
    safe = np.maximum(x, 1e-300)
    log_sinh_ratio = np.where(x > 1e-8, safe + np.log(-np.expm1(-2.0 * safe)) - np.log(safe), np.log(2.0))
    return np.sum(log_sinh_ratio + np.log(rho), axis=-1)


def _fill_partition(target: BoxTarget, lo: np.ndarray, hi: np.ndarray) -> Partition:
    mid, rho = 0.5 * (lo + hi), 0.5 * (hi - lo)
    lp_mid = np.asarray(_vmap_lp(target)(jnp.asarray(mid)), dtype=np.float64)
    grad = np.asarray(jax.jit(jax.vmap(jax.grad(target.log_prob)))(jnp.asarray(mid)), dtype=np.float64)
    log_c = _log_c(grad, rho)
    log_w_mid = lp_mid + log_c
    slack = 0.5 * np.einsum("kij,ki,kj->k", target.hessian_bound(lo, hi), rho, rho)
    slack = slack + 1e-10 * (1.0 + np.abs(log_w_mid))  # rounding in log p~ and log C_k
    if target.log_tail_bound is not None:
        slack = slack + target.log_tail_bound(lo, hi)
    return Partition(target, lo, hi, mid, rho, grad, log_c, log_w_mid - slack, log_w_mid + slack)


def uniform_partition(target: BoxTarget, counts: tuple[int, ...]) -> Partition:
    """Uniform tensor grid; counts has one entry per dimension."""
    edges = [np.linspace(target.lo[j], target.hi[j], counts[j] + 1) for j in range(target.dim)]
    lo = np.stack([g.ravel() for g in np.meshgrid(*[e[:-1] for e in edges], indexing="ij")], axis=1)
    hi = np.stack([g.ravel() for g in np.meshgrid(*[e[1:] for e in edges], indexing="ij")], axis=1)
    return _fill_partition(target, lo, hi)


def adaptive_partition(target: BoxTarget, max_cells: int = 4096, ratio_goal: float = 1.5) -> Partition:
    """Gap-driven bisection: split the cells with the largest weight gap b_k - a_k."""
    part = uniform_partition(target, (2,) * target.dim)
    while part.n_cells < max_cells and part.ratio > ratio_goal:
        n_split = min(max(1, part.n_cells // 2), (max_cells - part.n_cells) // 2)
        if n_split == 0:
            break
        idx = np.argsort(part.log_widths)[-n_split:]
        keep = np.ones(part.n_cells, dtype=bool)
        keep[idx] = False
        axis = np.argmax(part.hi[idx] - part.lo[idx], axis=1)
        rows = np.arange(len(idx))
        cut = part.mid[idx, axis]
        first_hi, second_lo = part.hi[idx].copy(), part.lo[idx].copy()
        first_hi[rows, axis] = cut
        second_lo[rows, axis] = cut
        lo = np.concatenate([part.lo[keep], part.lo[idx], second_lo])
        hi = np.concatenate([part.hi[keep], first_hi, part.hi[idx]])
        part = _fill_partition(target, lo, hi)
    return part


# ---------------------------------------------------------------------------
# Stratified estimator + certificate, exact rejection draws, baseline
# ---------------------------------------------------------------------------


def _tilted_cell_samples(part: Partition, cell_ids: np.ndarray, u01: np.ndarray) -> np.ndarray:
    """Inverse-CDF draws from phi_k restricted to each cell."""
    g, rho, mid = part.grad[cell_ids], part.rho[cell_ids], part.mid[cell_ids]
    x = g * rho
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(x) < 1e-8, (2.0 * u01 - 1.0) * rho, (np.log1p(u01 * np.expm1(2.0 * x)) - x) / g)
    return mid + delta


def allocate_width_proportional(part: Partition, n_total: int) -> np.ndarray:
    """n_k proportional to b_k - a_k, with at least one draw per cell."""
    w = np.exp(part.log_widths - np.max(part.log_widths))
    n = np.ones(part.n_cells, dtype=np.int64)
    quota = max(0, n_total - part.n_cells) * w / np.sum(w)
    n += np.floor(quota).astype(np.int64)
    left = n_total - int(n.sum())
    if left > 0:
        n[np.argsort(-(quota - np.floor(quota)))[:left]] += 1
    return n


def stratified_estimate(part: Partition, seed: int, n_total: int, alpha: float = 0.01) -> dict[str, float]:
    """Unbiased Z-hat from independent draws u ~ phi_k with n_k ~ b_k - a_k.

    Z_hat = sum_k mean_i W_k(u_ki) is a sum of independent terms W_k/n_k in
    [a_k/n_k, b_k/n_k], so for the realised allocation
      sd(Z_hat) <= 0.5 sqrt(sum_k (b_k-a_k)^2 / n_k)
      Pr(|Z_hat - Z| >= t) <= 2 exp(-2 t^2 / sum_k (b_k-a_k)^2 / n_k).
    Under exact proportional allocation the sum equals Delta^2 / n (Theorem B).
    """
    n_k = allocate_width_proportional(part, n_total)
    ids = np.repeat(np.arange(part.n_cells), n_k)
    rng = np.random.default_rng(seed)
    u = _tilted_cell_samples(part, ids, rng.random((ids.size, part.target.dim)))
    log_w = part.log_weight(u, ids)
    shift = float(np.max(log_w))
    sums = np.bincount(ids, weights=np.exp(log_w - shift), minlength=part.n_cells)
    z_hat = float(np.sum(sums / n_k) * np.exp(shift))
    width_sq = float(np.sum(part.widths**2 / n_k))
    return {
        "z_hat": z_hat,
        "n": int(ids.size),
        "sd_bound": 0.5 * np.sqrt(width_sq),
        "radius": float(np.sqrt(0.5 * np.log(2.0 / alpha) * width_sq)),
        "theorem_b_radius": float((part.z_hi - part.z_lo) * np.sqrt(np.log(2.0 / alpha) / (2.0 * ids.size))),
    }


def rejection_draws(part: Partition, n_target: int, seed: int) -> dict[str, object]:
    """Exact draws from p~ restricted to B: propose from the envelope sum_k b_k phi_k,
    accept with probability W_k(u)/b_k.  For a truncated-series target the draws
    are exact for the truncated density ``target.log_prob``."""
    rng = np.random.default_rng(seed)
    probs = np.exp(part.log_b - logsumexp(part.log_b))
    ids = rng.choice(part.n_cells, size=n_target, p=probs)
    u = _tilted_cell_samples(part, ids, rng.random((n_target, part.target.dim)))
    log_acc = part.log_weight(u, ids) - part.log_b[ids]
    acc = rng.random(n_target) < np.exp(np.minimum(log_acc, 0.0))
    return {
        "draws": u[acc],
        "accept_rate": float(np.mean(acc)),
        "violations": int(np.sum(log_acc > 0.0)),
    }


def uniform_importance_estimate(target: BoxTarget, n: int, seed: int) -> dict[str, object]:
    """Named baseline: plain importance sampling from the uniform box."""
    rng = np.random.default_rng(seed)
    u = target.lo + rng.random((n, target.dim)) * (target.hi - target.lo)
    log_w = np.asarray(_vmap_lp(target)(jnp.asarray(u)), dtype=np.float64) + np.log(np.prod(target.hi - target.lo))
    return {"z_hat": float(np.exp(logsumexp(log_w) - np.log(n))), "log_w": log_w}


__all__ = [
    "BoxTarget",
    "Partition",
    "make_eight_schools_core",
    "make_wiener_block",
    "make_quadratic_core",
    "uniform_partition",
    "adaptive_partition",
    "stratified_estimate",
    "rejection_draws",
    "uniform_importance_estimate",
    "root_remainder_bound",
    "eligibility",
]
