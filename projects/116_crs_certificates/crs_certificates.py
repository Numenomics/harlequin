"""CRS proof of concept: randomised certificates from O(1)-gap residual enclosures.

The target is a compact box B with an unnormalised density p~.  Each cell A_k of a
partition of B carries a *cell-local exponential transport*

    phi(u | A_k) = exp(g_k . (u - m_k) - log C_k) / Vol(B),
    C_k = prod_j 2*sinh(g_kj * rho_kj) / g_kj,

where m_k is the cell midpoint, rho_k its half-width and g_k = grad log p~(m_k).
This reference has analytic cell masses Q_k = 1/Vol(B) and an analytic inverse-CDF
sampler.  The transported residual

    r(u) = log p~(u) + log Vol(B) - g_k . (u - m_k) + log C_k

has zero gradient at m_k, so a second-order Taylor model with a (conservative)
Hessian bound gives an O(h^2) enclosure [rlo_k, rhi_k].  Hence the weights
Q_k exp(r(u)) lie in [a_k, b_k] with Delta = sum_k (b_k - a_k), and stratified
sampling admits the Popoviciu/Hoeffding finite-sample certificate of Theorem B.

Only dependencies already present in pyproject.toml are used.  ``import shared``
enables float64, as required by every Harlequin project.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial, log
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import shared  # noqa: F401  # float64
from scipy.special import ndtr

# ---------------------------------------------------------------------------
# Targets (compact-support synthetic cores with independent ground truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxTarget:
    """Unnormalised density on a compact box B = [lo, hi]."""

    name: str
    dim: int
    lo: np.ndarray
    hi: np.ndarray
    log_prob: Callable[[jax.Array], jax.Array]
    true_z: float
    hessian_bound: Callable[[np.ndarray, np.ndarray], np.ndarray]  # |H_ij| upper bound, (K,d,d)
    mean: np.ndarray | None = None
    var: np.ndarray | None = None
    series_tail: float = 0.0

    @property
    def vol_box(self) -> float:
        return float(np.prod(self.hi - self.lo))


def _eight_schools_lp(u: jax.Array) -> jax.Array:
    """Analytic collapsed Eight Schools core in (mu, log tau), all eta integrated out."""
    y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=jnp.float64)
    sigma2 = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=jnp.float64) ** 2
    mu, lam = u[0], u[1]
    q = jnp.exp(2.0 * lam)
    v = sigma2 + q
    return (
        -(mu / 5.0) ** 2 / 2.0
        - jnp.log1p(q / 25.0)
        + lam
        - 0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * v) + (y - mu) ** 2 / v)
    )


def _eight_schools_hess_np(u: np.ndarray) -> np.ndarray:
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
    sigma2 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64) ** 2
    mu, lam = u[..., 0], u[..., 1]
    q = np.exp(2.0 * lam)
    v = sigma2 + q[..., None]
    d = y - mu[..., None]
    h11 = -1.0 / 25.0 - np.sum(1.0 / v, axis=-1)
    h12 = -2.0 * np.sum(q[..., None] * d / v**2, axis=-1)
    h22 = -100.0 * q / (25.0 + q) ** 2 + np.sum(
        -2.0 * q[..., None] * sigma2 / v**2
        + 2.0 * d**2 * q[..., None] * (sigma2 - q[..., None]) / v**3,
        axis=-1,
    )
    out = np.empty(u.shape[:-1] + (2, 2), dtype=np.float64)
    out[..., 0, 0], out[..., 0, 1] = h11, h12
    out[..., 1, 0], out[..., 1, 1] = h12, h22
    return out


def make_eight_schools_core(true_z: float, mean: np.ndarray, var: np.ndarray) -> BoxTarget:
    """Collapsed Eight Schools core on [-15,35] x [-6,4] (99.95%+ of the mass)."""
    return BoxTarget(
        name="eight_schools_core_2d",
        dim=2,
        lo=np.array([-15.0, -6.0], dtype=np.float64),
        hi=np.array([35.0, 4.0], dtype=np.float64),
        log_prob=_eight_schools_lp,
        true_z=float(true_z),
        hessian_bound=lambda lo, hi: _corner_entry_bound(lo, hi, _eight_schools_hess_np),
        mean=np.asarray(mean, dtype=np.float64),
        var=np.asarray(var, dtype=np.float64),
    )


def _wiener_series(v: jax.Array, n_terms: int) -> jax.Array:
    """Alternating, geometrically damped 3D Wiener/DDM block series."""
    total = jnp.zeros(v.shape[:-1], dtype=v.dtype)
    for n in range(1, n_terms + 1):
        total = total + (0.2 ** (n - 1)) * jnp.cos(n * v[..., 0]) * jnp.cos(n * v[..., 1]) * jnp.cos(n * v[..., 2])
    return jnp.log1p(total)


def make_wiener_block(true_z: float, mean: np.ndarray, var: np.ndarray, n_terms: int = 8) -> BoxTarget:
    """3D Wiener block with a rigorous geometric series-truncation remainder."""
    tail = 0.2**n_terms / (1.0 - 0.2)

    def lp(v: jax.Array) -> jax.Array:
        quad = -0.5 * jnp.sum((v / jnp.array([1.0, 0.8, 1.2], dtype=jnp.float64)) ** 2, axis=-1)
        return quad + _wiener_series(v, n_terms)

    hess_jax = jax.jit(jax.vmap(jax.jacfwd(jax.grad(lp))))

    return BoxTarget(
        name="wiener_block_3d",
        dim=3,
        lo=np.array([-2.0, -2.0, -2.0], dtype=np.float64),
        hi=np.array([2.0, 2.0, 2.0], dtype=np.float64),
        log_prob=lp,
        true_z=float(true_z),
        hessian_bound=lambda lo, hi: _corner_entry_bound(
            lo, hi, lambda pts: np.asarray(hess_jax(jnp.asarray(pts.reshape(-1, 3))), dtype=np.float64).reshape(pts.shape[:-1] + (3, 3))
        ),
        mean=np.asarray(mean, dtype=np.float64),
        var=np.asarray(var, dtype=np.float64),
        series_tail=float(tail),
    )


def make_smooth_quadratic(dim: int, curv: float = 1.0) -> BoxTarget:
    """Factorised smooth core on [-1,1]^d with analytic normalising constant."""
    a = jnp.asarray(np.full(dim, curv, dtype=np.float64), dtype=jnp.float64)

    def lp(z: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(a * z**2, axis=-1)

    root_z = float(np.sqrt(2.0 * np.pi / curv) * (ndtr(np.sqrt(curv)) - ndtr(-np.sqrt(curv))))
    return BoxTarget(
        name=f"smooth_quadratic_{dim}d",
        dim=dim,
        lo=np.full(dim, -1.0, dtype=np.float64),
        hi=np.full(dim, 1.0, dtype=np.float64),
        log_prob=lp,
        true_z=root_z**dim,
        hessian_bound=lambda lo, hi: np.broadcast_to(
            np.diag(np.full(dim, curv, dtype=np.float64)), (lo.shape[0], dim, dim)
        ).copy(),
    )


def _corner_entry_bound(
    lo: np.ndarray, hi: np.ndarray, hess_fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Entrywise |H_ij| upper bound per cell from corners plus midpoint.

    A 50% cushion and a small additive margin cover intra-cell variation.  The
    harness independently probes every enclosure with dense random/corner points,
    so any unsound cell is reported as a FAIL rather than silently trusted.
    """
    n, d = lo.shape
    corners = np.stack(
        [
            np.where(np.asarray(mask, dtype=int)[None, :] == 0, lo, hi)
            for mask in np.ndindex(*(2,) * d)
        ],
        axis=1,
    )  # (n, 2^d, d)
    mid = 0.5 * (lo + hi)
    pts = np.concatenate([corners, mid[:, None, :]], axis=1).reshape(-1, d)
    h = np.abs(np.asarray(hess_fn(pts), dtype=np.float64)).reshape(n, -1, d, d)
    return 1.5 * np.max(h, axis=1) + 0.02


# ---------------------------------------------------------------------------
# Cost rule (zero magic numbers)
# ---------------------------------------------------------------------------


def optimal_cost(
    dim: int,
    radius: float,
    remainder: float,
    order: int,
    epsilon: float,
    c_cell: float = 1.0,
    c_eval: float = 1.0,
) -> dict[str, float]:
    """Minimise C(h) = (R/h)^d c_cell + (M_p h^p / (2 p! eps))^2 c_eval over h>0."""
    from scipy.optimize import minimize_scalar

    coef = remainder / (2.0 * factorial(order) * epsilon)

    def cost(log_h: float) -> float:
        h = float(np.exp(log_h))
        return (radius / h) ** dim * c_cell + (coef * h**order) ** 2 * c_eval

    opt = minimize_scalar(cost, bounds=(-6.0, 6.0), method="bounded", options={"xatol": 1e-12})
    h = float(np.exp(opt.x))
    enclosure = (radius / h) ** dim * c_cell
    sampling = (coef * h**order) ** 2 * c_eval
    return {
        "h": h,
        "cost": float(opt.fun),
        "enclosure_work": float(enclosure),
        "sampling_work": float(sampling),
        "work_ratio": float(enclosure / max(sampling, 1e-300)),
    }


def eligibility(
    dim: int,
    radius: float,
    remainder: float,
    order: int,
    epsilon: float,
    budget: float,
    c_cell: float = 1.0,
    c_eval: float = 1.0,
) -> dict[str, float | bool]:
    cost = optimal_cost(dim, radius, remainder, order, epsilon, c_cell, c_eval)
    return {**cost, "budget": float(budget), "admit": bool(cost["cost"] <= budget)}


# ---------------------------------------------------------------------------
# Partition + Taylor enclosures
# ---------------------------------------------------------------------------


@dataclass
class Partition:
    """Fixed partition with O(1)-gap Taylor enclosures on a cell-local transport."""

    target: BoxTarget
    lo: np.ndarray
    hi: np.ndarray
    mid: np.ndarray
    rho: np.ndarray
    vol: np.ndarray
    grad: np.ndarray
    c_norm: np.ndarray
    r_mid: np.ndarray
    r_lo: np.ndarray
    r_hi: np.ndarray
    a: np.ndarray
    b: np.ndarray
    shift: float

    @property
    def n_cells(self) -> int:
        return int(self.lo.shape[0])

    @property
    def z_lo(self) -> float:
        return float(np.sum(self.a) * np.exp(self.shift) / self.target.vol_box)

    @property
    def z_hi(self) -> float:
        return float(np.sum(self.b) * np.exp(self.shift) / self.target.vol_box)

    @property
    def gap(self) -> float:
        return self.z_hi - self.z_lo

    @property
    def ratio(self) -> float:
        return self.z_hi / max(self.z_lo, 1e-300)

    def cell_residual(self, u: np.ndarray, cell_ids: np.ndarray) -> np.ndarray:
        """Point residual r(u) under the cell-local transport (numpy)."""
        lp = np.asarray(jax.jit(jax.vmap(self.target.log_prob))(jnp.asarray(u)), dtype=np.float64)
        delta = u - self.mid[cell_ids]
        return (
            lp
            + np.log(self.target.vol_box)
            - np.sum(self.grad[cell_ids] * delta, axis=-1)
            + np.log(self.c_norm[cell_ids])
        )


def _fill_partition(target: BoxTarget, lo: np.ndarray, hi: np.ndarray) -> Partition:
    mid = 0.5 * (lo + hi)
    rho = 0.5 * (hi - lo)
    vol = np.prod(hi - lo, axis=1)
    lp_vmap = jax.jit(jax.vmap(target.log_prob))
    grad_vmap = jax.jit(jax.vmap(jax.grad(target.log_prob)))
    lp_mid = np.asarray(lp_vmap(jnp.asarray(mid)), dtype=np.float64)
    grad = np.asarray(grad_vmap(jnp.asarray(mid)), dtype=np.float64)

    g_rho = grad * rho
    # log C_k = log(2*sinh(g*rho)/g), with the g -> 0 limit log(2*rho).
    x = np.abs(g_rho)
    log_two_sinh = np.where(
        x > 1e-8,
        x + np.log(-np.expm1(-2.0 * np.maximum(x, 1e-300))),
        np.log(2.0 * np.maximum(x, 1e-300)),
    )
    safe_g = np.where(np.abs(grad) < 1e-12, 1.0, np.abs(grad))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.sum(
            np.where(np.abs(grad) < 1e-12, np.log(2.0 * rho), log_two_sinh - np.log(safe_g)),
            axis=-1,
        )
    c_norm = np.exp(log_c)

    r_mid = lp_mid + np.log(target.vol_box) + log_c
    hb = np.asarray(target.hessian_bound(lo, hi), dtype=np.float64)
    slack = 0.5 * np.einsum("kij,ki,kj->k", hb, rho, rho) + 1e-10 * (1.0 + np.abs(r_mid))
    r_lo, r_hi = r_mid - slack, r_mid + slack
    shift = float(np.max(r_hi))
    a = np.exp(r_lo - shift)
    b = np.exp(r_hi - shift)
    return Partition(
        target=target,
        lo=lo,
        hi=hi,
        mid=mid,
        rho=rho,
        vol=vol,
        grad=grad,
        c_norm=c_norm,
        r_mid=r_mid,
        r_lo=r_lo,
        r_hi=r_hi,
        a=a,
        b=b,
        shift=shift,
    )


def uniform_partition(target: BoxTarget, counts: tuple[int, ...]) -> Partition:
    """Uniform tensor grid; counts has one entry per dimension."""
    edges = [np.linspace(target.lo[j], target.hi[j], counts[j] + 1) for j in range(target.dim)]
    grids = np.meshgrid(*[0.5 * (e[:-1] + e[1:]) for e in edges], indexing="ij")
    mids = np.stack([g.ravel() for g in grids], axis=1)
    halfs = np.stack(
        [np.full(mids.shape[0], 0.5 * (edges[j][1] - edges[j][0])) for j in range(target.dim)],
        axis=1,
    )
    return _fill_partition(target, mids - halfs, mids + halfs)


def adaptive_partition(
    target: BoxTarget, max_cells: int = 4096, ratio_goal: float = 1.5, seed_counts: int = 4
) -> Partition:
    """Gap-driven bisection: repeatedly split the cells with the largest weight gap."""
    k0 = int(round(seed_counts ** (1.0 / target.dim)))
    part = uniform_partition(target, (max(2, k0),) * target.dim)
    contrib = part.vol * (part.b - part.a)
    while part.n_cells < max_cells and part.ratio > ratio_goal:
        n_split = min(max(1, part.n_cells // 2), max_cells - part.n_cells)
        idx = np.argsort(contrib)[-n_split:]
        lo, hi = part.lo.copy(), part.hi.copy()
        keep = np.ones(part.n_cells, dtype=bool)
        new_lo, new_hi = [], []
        for i in idx:
            axis = int(np.argmax(hi[i] - lo[i]))
            cut = 0.5 * (hi[i, axis] + lo[i, axis])
            first_lo, first_hi = lo[i].copy(), hi[i].copy()
            second_lo, second_hi = lo[i].copy(), hi[i].copy()
            first_hi[axis] = cut
            second_lo[axis] = cut
            new_lo.extend([first_lo, second_lo])
            new_hi.extend([first_hi, second_hi])
            keep[i] = False
        lo = np.concatenate([lo[keep], np.asarray(new_lo)], axis=0)
        hi = np.concatenate([hi[keep], np.asarray(new_hi)], axis=0)
        part = _fill_partition(target, lo, hi)
        contrib = part.vol * (part.b - part.a)
    return part


# ---------------------------------------------------------------------------
# Stratified estimator, exact rejection draws, diagnostics
# ---------------------------------------------------------------------------


def _tilted_cell_samples(part: Partition, cell_ids: np.ndarray, u01: np.ndarray) -> np.ndarray:
    """Inverse-CDF draws from the tilted reference restricted to each cell."""
    g, rho, mid = part.grad[cell_ids], part.rho[cell_ids], part.mid[cell_ids]
    x = g * rho
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(
            np.abs(x) < 1e-8,
            (2.0 * u01 - 1.0) * rho,
            (np.log1p(u01 * np.expm1(2.0 * x)) - x) / g,
        )
    return mid + delta


def allocate_width_proportional(part: Partition, n_total: int) -> np.ndarray:
    """n_k proportional to the cell width b_k - a_k, with at least one draw/cell."""
    w = part.b - part.a
    w = np.maximum(w, 1e-300)
    n = np.ones(part.n_cells, dtype=np.int64)
    remaining = max(0, n_total - part.n_cells)
    quota = remaining * w / np.sum(w)
    n += np.floor(quota).astype(np.int64)
    left = n_total - int(n.sum())
    if left > 0:
        extra = np.argsort(-(quota - np.floor(quota)))[:left]
        n[extra] += 1
    return n


def stratified_estimate(
    part: Partition, key: jax.Array, n_total: int, width_proportional: bool = True
) -> dict[str, object]:
    """Unbiased Z-hat from independent draws phi|_{A_k}; returns the certificate too."""
    n_k = (
        allocate_width_proportional(part, n_total)
        if width_proportional
        else np.full(part.n_cells, max(1, n_total // part.n_cells), dtype=np.int64)
    )
    total = int(n_k.sum())
    ids = np.repeat(np.arange(part.n_cells), n_k)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    u = _tilted_cell_samples(part, ids, rng.random((total, part.target.dim)))
    delta = u - part.mid[ids]
    lp = np.asarray(
        jax.jit(jax.vmap(part.target.log_prob))(jnp.asarray(u)), dtype=np.float64
    )
    log_w = lp - np.sum(part.grad[ids] * delta, axis=-1) + np.log(part.c_norm[ids])
    shift = float(np.max(log_w))
    exp_w = np.exp(log_w - shift)
    sums = np.bincount(ids, weights=exp_w, minlength=part.n_cells)
    # Q_k exp(r) = exp(log_w): the Vol(B) factors cancel exactly.
    z_hat = float(np.sum(sums / n_k) * np.exp(shift))
    w_norm = exp_w / np.sum(exp_w)
    ess = float(1.0 / np.sum(w_norm**2))
    return {
        "z_hat": z_hat,
        "n_k": n_k,
        "log_w": log_w,
        "ess": ess,
        "z_lo": part.z_lo,
        "z_hi": part.z_hi,
        "delta": part.gap,
        "sd_bound": part.gap / (2.0 * np.sqrt(total)),
    }


def hoeffding_radius(part: Partition, total_draws: int, alpha: float = 0.01) -> float:
    """Pr(|Z_hat - Z| >= t) <= 2 exp(-2 n t^2 / Delta^2)."""
    return float(part.gap * np.sqrt(np.log(2.0 / alpha) / (2.0 * total_draws)))


def rejection_draws(part: Partition, n_target: int, key: jax.Array) -> dict[str, object]:
    """Exact draws from p~ restricted to B via envelope phi_k exp(r_hi_k)."""
    envelope = part.b
    probs = envelope / np.sum(envelope)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    ids = rng.choice(part.n_cells, size=n_target, p=probs)
    u = _tilted_cell_samples(part, ids, rng.random((n_target, part.target.dim)))
    delta = u - part.mid[ids]
    r = part.cell_residual(u, ids)
    log_acc = r - part.r_hi[ids]
    violations = int(np.sum(log_acc > 1e-9))
    acc = rng.random(n_target) < np.exp(np.minimum(log_acc, 0.0))
    return {
        "draws": u[acc],
        "n_proposed": int(n_target),
        "n_accepted": int(np.sum(acc)),
        "accept_rate": float(np.mean(acc)),
        "envelope_mass": float(np.sum(part.b) * np.exp(part.shift) / part.target.vol_box),
        "violations": violations,
    }


def uniform_importance_estimate(target: BoxTarget, n: int, key: jax.Array) -> dict[str, object]:
    """Named baseline: plain importance sampling from the uniform box."""
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    u = target.lo[None, :] + rng.random((n, target.dim)) * (target.hi - target.lo)[None, :]
    lp = np.asarray(jax.jit(jax.vmap(target.log_prob))(jnp.asarray(u)), dtype=np.float64)
    z_hat = float(target.vol_box * np.mean(np.exp(lp - np.max(lp))) * np.exp(np.max(lp)))
    return {"z_hat": z_hat, "log_w": lp + np.log(target.vol_box)}


__all__ = [
    "BoxTarget",
    "Partition",
    "make_eight_schools_core",
    "make_wiener_block",
    "make_smooth_quadratic",
    "uniform_partition",
    "adaptive_partition",
    "stratified_estimate",
    "hoeffding_radius",
    "rejection_draws",
    "uniform_importance_estimate",
    "optimal_cost",
    "eligibility",
]
