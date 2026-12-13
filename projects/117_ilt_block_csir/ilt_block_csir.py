"""
projects/117_ilt_block_csir/ilt_block_csir.py
Project #117: Implicit Laplace Transport (ILT) with block conditional SIR.

This module implements the central pieces of the ILT proposal (GitHub issue #15):

1. ``BoxChart`` -- a domain-derived wall chart.  Bounded or one-sided latents are
   mapped to R with an exact, monotone bijection and an exact log-Jacobian.
2. ``build_ilt`` -- the implicit Laplace transport
       T_phi(eps) = x_hat_K(phi) + L(phi)^{-T} eps,
   where x_hat_K is K Newton ascent steps on log p and L L^T = SoftAbs(H).  It is an
   exact bijection for every K and every Hessian sign pattern, with
       log |det D T_phi| = - sum_j log L_jj.
3. ``FrozenILT`` -- the linearised variant: after warm-up the anchor is
   linearised in phi and L is frozen.  Still an exact bijection per phi, and a
   new phi needs no Hessian (so no third derivatives under autodiff).
4. ``block_conditional_sir`` -- per-block SIR with a heavy-tailed Student-t
   proposal and the incumbent state in the candidate pool, plus the
   Rao-Blackwellised mean and the chi-square diagnostic.
5. ``sqrt_allocation`` -- the Square-Root Allocation Law
       K_i^* = 1 + ceil(sqrt(2 (1 + chi_i^2) C)).
6. ``sampler_a`` -- interweaved Gibbs on the pullback: HMC on phi with eps held
   fixed, then parallel block conditional SIR on every block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

import shared  # noqa: F401  # Ensures jax_enable_x64=True

Array = jax.Array

# =============================================================================
# 1. Domain-wall charts
# =============================================================================


@dataclass(frozen=True)
class BoxChart:
    """Exact monotone chart from an interval/ray product to R.

    ``lo`` and ``hi`` are broadcastable arrays; ``hi`` may be ``+inf`` and
    ``lo`` may be ``-inf``.  ``forward`` maps unconstrained h to x, ``inverse``
    maps x back, and ``log_det`` is log |dx/dh|.
    """

    lo: Array
    hi: Array

    def forward(self, h: Array) -> Array:
        # Sanitize infinite bounds before arithmetic so autodiff never sees
        # inf * 0 (which would produce a NaN gradient for a selected branch).
        safe_lo = jnp.where(jnp.isfinite(self.lo), self.lo, 0.0)
        safe_hi = jnp.where(jnp.isfinite(self.hi), self.hi, 0.0)
        finite_hi = jnp.isfinite(self.hi)
        finite_lo = jnp.isfinite(self.lo)
        both = finite_hi & finite_lo
        upper_only = finite_hi & (~finite_lo)
        lower_only = finite_lo & (~finite_hi)
        sig = jax.nn.sigmoid(h)
        x_both = safe_lo + (safe_hi - safe_lo) * sig
        x_upper = safe_hi - jnp.exp(h)
        x_lower = safe_lo + jnp.exp(h)
        return jnp.where(both, x_both, jnp.where(upper_only, x_upper, jnp.where(lower_only, x_lower, h)))

    def inverse(self, x: Array) -> Array:
        lo, hi = self.lo, self.hi
        finite_hi = jnp.isfinite(hi)
        finite_lo = jnp.isfinite(lo)
        both = finite_hi & finite_lo
        upper_only = finite_hi & (~finite_lo)
        lower_only = finite_lo & (~finite_hi)
        frac = jnp.clip((x - lo) / jnp.where(both, hi - lo, 1.0), 1e-12, 1.0 - 1e-12)
        h_both = jnp.log(frac) - jnp.log1p(-frac)
        h_upper = jnp.log(jnp.maximum(hi - x, 1e-300))
        h_lower = jnp.log(jnp.maximum(x - lo, 1e-300))
        return jnp.where(both, h_both, jnp.where(upper_only, h_upper, jnp.where(lower_only, h_lower, x)))

    def log_det(self, h: Array) -> Array:
        safe_lo = jnp.where(jnp.isfinite(self.lo), self.lo, 0.0)
        safe_hi = jnp.where(jnp.isfinite(self.hi), self.hi, 0.0)
        finite_hi = jnp.isfinite(self.hi)
        finite_lo = jnp.isfinite(self.lo)
        both = finite_hi & finite_lo
        upper_only = finite_hi & (~finite_lo)
        lower_only = finite_lo & (~finite_hi)
        ld_both = jnp.log(safe_hi - safe_lo) + jax.nn.log_sigmoid(h) + jax.nn.log_sigmoid(-h)
        # x = hi - exp(h) or lo + exp(h): |dx/dh| = exp(h)
        ld_ray = h
        return jnp.where(both, ld_both, jnp.where(upper_only | lower_only, ld_ray, 0.0))

    def log_prob_chart(self, log_prob_x: Callable[[Array], Array]) -> Callable[[Array], Array]:
        """Return the target density in chart coordinates, Jacobian included."""

        def log_prob_h(h: Array) -> Array:
            return log_prob_x(self.forward(h)) + self.log_det(h)

        return log_prob_h


def log_concavity_fraction(
    log_prob_x: Callable[[Array], Array],
    draws_x: Array,
    chart: BoxChart | None = None,
) -> float:
    """Fraction of draws at which the Hessian of log p is negative definite.

    With ``chart`` the Hessian is taken in chart coordinates including the exact
    Jacobian term; otherwise it is taken in the raw x coordinates.
    """
    draws_x = jnp.asarray(draws_x, dtype=jnp.float64)
    if chart is None:

        def f(x: Array) -> Array:
            return log_prob_x(x)

        pts = draws_x
    else:

        def f(h: Array) -> Array:
            return log_prob_x(chart.forward(h)) + chart.log_det(h)

        pts = chart.inverse(draws_x)

    hess = jax.vmap(jax.hessian(f))(pts)
    if hess.ndim == 1:  # one-dimensional target: the Hessian is a scalar per point
        max_eig = hess
    else:
        hess = 0.5 * (hess + jnp.swapaxes(hess, -1, -2))
        max_eig = jnp.max(jnp.linalg.eigvalsh(hess), axis=-1)
    return float(jnp.mean(max_eig < 0.0))


# =============================================================================
# 2. SoftAbs and the Implicit Laplace Transport
# =============================================================================


def _softabs_eigen(lam: Array, floor: float) -> Array:
    """SoftAbs eigenvalue map f(lam) = lam * coth(lam / floor).

    Even and smooth, f(0) = floor, f(lam) >= max(|lam|, floor), and
    f(lam) -> |lam| once |lam| >> floor.
    """
    t = lam / floor
    small = jnp.abs(t) < 1e-6
    safe = jnp.where(small, 1.0, t)
    return floor * jnp.where(small, 1.0 + t**2 / 3.0, safe / jnp.tanh(safe))


def softabs_factor(hessian: Array, floor: float = 1e-4) -> Array:
    """Lower Cholesky factor L of SoftAbs(H), whose eigenvalues are floored at ``floor``.

    ``floor`` plays the role of the block's prior precision.
    """
    hess = 0.5 * (hessian + jnp.swapaxes(hessian, -1, -2))
    lam, q = jnp.linalg.eigh(hess)
    mat = (q * _softabs_eigen(lam, floor)[None, :]) @ q.T
    return jnp.linalg.cholesky(0.5 * (mat + mat.T))


def newton_anchor(
    log_prob: Callable[[Array], Array],
    x0: Array,
    n_steps: int,
    max_step: float = 2.0,
    floor: float = 1e-6,
) -> Array:
    """K Newton ascent steps on log p, with a trust-region cap on the step length.

    The step is ``x - H^{-1} g`` for H, g the Hessian and gradient of log p.
    H's eigenvalues are replaced by ``-max(|lam|, floor)`` (saddle-free Newton),
    which is exactly Newton where H is negative definite and stays an ascent
    direction elsewhere.
    """
    x0 = jnp.asarray(x0, dtype=jnp.float64)

    def step(x: Array, _: None) -> tuple[Array, None]:
        g = jax.grad(log_prob)(x)
        lam, q = jnp.linalg.eigh(jax.hessian(log_prob)(x))
        delta = q @ ((q.T @ g) / jnp.maximum(jnp.abs(lam), floor))
        delta = delta * jnp.minimum(1.0, max_step / jnp.maximum(jnp.linalg.norm(delta), 1e-12))
        return x + delta, None

    x_hat, _ = jax.lax.scan(step, x0, None, length=int(n_steps))
    return x_hat


@dataclass(frozen=True)
class ILT:
    """Implicit Laplace Transport T(eps) = x_hat + L^{-T} eps for a fixed target."""

    x_hat: Array
    L: Array
    log_det: Array
    n_newton: int

    def forward(self, eps: Array) -> Array:
        return self.x_hat + jax.scipy.linalg.solve_triangular(
            self.L.T, eps, lower=False, unit_diagonal=False
        )

    def inverse(self, x: Array) -> Array:
        return self.L.T @ (x - self.x_hat)


def build_ilt(
    log_prob: Callable[[Array], Array],
    x0: Array,
    n_newton: int = 1,
    floor: float = 1e-4,
) -> ILT:
    x_hat = newton_anchor(log_prob, x0, n_newton)
    hess = jax.hessian(log_prob)(x_hat)
    L = softabs_factor(hess, floor)
    log_det = -jnp.sum(jnp.log(jnp.diag(L)))
    return ILT(x_hat=x_hat, L=L, log_det=log_det, n_newton=int(n_newton))


@dataclass(frozen=True)
class FrozenILT:
    """Linearised-anchor, frozen-metric ILT.

    x_hat(phi) = x_hat(phi_bar) + J (phi - phi_bar),  L fixed.
    Exact bijection in eps for every phi, with a constant log-determinant.
    """

    phi_bar: Array
    x_bar: Array
    J: Array
    L: Array
    log_det: Array

    def anchor(self, phi: Array) -> Array:
        return self.x_bar + self.J @ (phi - self.phi_bar)

    def forward(self, eps: Array, phi: Array) -> Array:
        return self.anchor(phi) + jax.scipy.linalg.solve_triangular(
            self.L.T, eps, lower=False, unit_diagonal=False
        )

    def inverse(self, x: Array, phi: Array) -> Array:
        return self.L.T @ (x - self.anchor(phi))


def build_frozen_ilt(
    make_log_prob: Callable[[Array], Callable[[Array], Array]],
    phi_bar: Array,
    x0: Array,
    n_newton: int = 1,
    floor: float = 1e-4,
) -> FrozenILT:
    phi_bar = jnp.asarray(phi_bar, dtype=jnp.float64)
    lp_bar = make_log_prob(phi_bar)
    x_bar = newton_anchor(lp_bar, x0, n_newton)
    hess = jax.hessian(lp_bar)(x_bar)
    L = softabs_factor(hess, floor)
    J = jax.jacfwd(lambda phi: newton_anchor(make_log_prob(phi), x0, n_newton))(phi_bar)
    log_det = -jnp.sum(jnp.log(jnp.diag(L)))
    return FrozenILT(phi_bar=phi_bar, x_bar=x_bar, J=J, L=L, log_det=log_det)


# =============================================================================
# 3. Block conditional SIR
# =============================================================================


def student_t_log_prob(x: Array, loc: Array, scale: Array, df: float = 5.0) -> Array:
    z = (x - loc) / scale
    return (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * jnp.log(df * jnp.pi)
        - jnp.log(scale)
        - 0.5 * (df + 1.0) * jnp.log1p(z**2 / df)
    )


def block_conditional_sir(
    key: Array,
    log_targets: Sequence[Callable[[Array], Array]],
    x_current: Array,
    loc: Array,
    scale: Array,
    n_candidates: int = 16,
    df: float = 5.0,
) -> tuple[Array, dict[str, Array]]:
    """One parallel block-conditional SIR sweep.

    For block i the candidate pool is the incumbent x_i plus K_i - 1 fresh
    Student-t draws from t_df(loc_i, scale_i).  All candidates are weighted by
    p_i(x) / t_df(x; loc_i, scale_i).  Returns the resampled state plus the
    Rao-Blackwellised conditional mean and the chi-square diagnostic
    chi_i^2 = K_i * sum_j w_ij^2 - 1 (so ESS_i = K_i / (1 + chi_i^2)).
    """
    n_blocks = len(log_targets)
    k = int(n_candidates)
    if k < 2:
        raise ValueError("n_candidates must be at least 2 to include the incumbent.")
    keys = jax.random.split(key, 2 * n_blocks)

    rb_means = []
    chi2 = []
    ess = []
    new_x = []
    for i, lp in enumerate(log_targets):
        fresh = loc[i] + scale[i] * jax.random.t(keys[2 * i], df, shape=(k - 1,))
        pool = jnp.concatenate([x_current[i][None], fresh], axis=0)
        log_w = jax.vmap(lambda z: lp(z) - student_t_log_prob(z, loc[i], scale[i], df))(pool)
        log_w = log_w - jax.scipy.special.logsumexp(log_w)
        w = jnp.exp(log_w)
        s2 = jnp.sum(w**2)
        ess_i = 1.0 / s2
        chi2_i = k * s2 - 1.0
        rb_i = jnp.sum(w * pool)
        idx = jax.random.categorical(keys[2 * i + 1], log_w)
        new_x.append(pool[idx])
        rb_means.append(rb_i)
        chi2.append(chi2_i)
        ess.append(ess_i)

    return jnp.stack(new_x), {
        "rb_mean": jnp.stack(rb_means),
        "chi2": jnp.stack(chi2),
        "ess": jnp.stack(ess),
    }


def block_conditional_sir_batched(
    key: Array,
    batched_log_target: Callable[[Array], Array],
    x_current: Array,
    loc: Array,
    scale: Array,
    n_candidates: int = 16,
    df: float = 5.0,
) -> tuple[Array, dict[str, Array]]:
    """Vectorised block conditional SIR for N equal-size blocks.

    ``x_current``, ``loc`` and ``scale`` have shape ``(N,)`` (or ``(N, d)`` for
    d-dimensional blocks with a batched log-target taking ``(N, K, d)``).
    ``batched_log_target`` evaluates every block's target on its own candidate
    pool at once.  This is the parallel form used by sampler A.
    """
    k = int(n_candidates)
    k_prop, k_pick = jax.random.split(key)
    x_current = jnp.asarray(x_current)
    loc = jnp.asarray(loc)
    scale = jnp.asarray(scale)
    extra = x_current.shape[1:]
    shape = (x_current.shape[0], k - 1) + extra
    fresh = loc[:, None] + scale[:, None] * jax.random.t(k_prop, df, shape=shape)
    pool = jnp.concatenate([x_current[:, None], fresh], axis=1)

    loc_b = loc.reshape((loc.shape[0],) + (1,) * (len(extra) + 1))
    scale_b = scale.reshape((scale.shape[0],) + (1,) * (len(extra) + 1))

    log_w = batched_log_target(pool) - student_t_log_prob(pool, loc_b, scale_b, df)
    log_w = log_w - jax.scipy.special.logsumexp(log_w, axis=1, keepdims=True)
    w = jnp.exp(log_w)
    s2 = jnp.sum(w**2, axis=1)
    ess = 1.0 / s2
    chi2 = k * s2 - 1.0
    rb = jnp.sum(w * pool, axis=tuple(range(1, pool.ndim)))
    idx = jax.random.categorical(k_pick, log_w, axis=1)
    gather = jnp.broadcast_to(idx.reshape((idx.shape[0], 1) + (1,) * len(extra)), (idx.shape[0], 1) + extra)
    new_x = jnp.take_along_axis(pool, gather, axis=1)[:, 0]
    return new_x, {"rb_mean": rb, "chi2": chi2, "ess": ess}


def sqrt_allocation(chi2: Array, c_work: float) -> Array:
    """Square-Root Allocation Law K_i = 1 + ceil(sqrt(2 (1 + chi_i^2) C))."""
    chi2 = jnp.asarray(chi2, dtype=jnp.float64)
    return 1 + jnp.ceil(jnp.sqrt(2.0 * (1.0 + chi2) * float(c_work))).astype(jnp.int32)


# =============================================================================
# 4. Sampler A: interweaved pullback Gibbs
# =============================================================================


def hmc_on_phi(
    key: Array,
    phi: Array,
    potential: Callable[[Array], Array],
    n_leapfrog: int = 8,
    step_size: float = 0.1,
) -> tuple[Array, Array]:
    """One Metropolis-corrected leapfrog HMC step on phi (R^m) for a scalar potential."""
    k_mom, k_acc = jax.random.split(key)
    grad_u = jax.grad(potential)
    p0 = jax.random.normal(k_mom, phi.shape, dtype=jnp.float64)

    def leap(state: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        q, p = state
        p = p - 0.5 * step_size * grad_u(q)
        q = q + step_size * p
        p = p - 0.5 * step_size * grad_u(q)
        return (q, p), None

    (phi_new, p_new), _ = jax.lax.scan(leap, (phi, p0), None, length=int(n_leapfrog))
    log_acc = (potential(phi) + 0.5 * jnp.sum(p0**2)) - (potential(phi_new) + 0.5 * jnp.sum(p_new**2))
    accept = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64)) < log_acc
    return jnp.where(accept, phi_new, phi), accept


def sampler_a(
    key: Array,
    phi_init: Array,
    eps_init: Array,
    log_joint_phi_x: Callable[[Array, Array], Array],
    make_log_prob_x_given_phi: Callable[[Array], Callable[[Array], Array]],
    make_block_targets: Callable[[Array], Sequence[Callable[[Array], Array]]],
    x0: Array,
    n_candidates: int = 16,
    n_newton: int = 1,
    floor: float = 1e-4,
    n_sweeps: int = 200,
    n_leapfrog: int = 8,
    hmc_step: float = 0.1,
) -> dict[str, Array]:
    """Interweaved sampler A on (phi, eps), returning a trace.

    A sweep is: HMC on phi holding eps fixed on the ILT pullback, then block SIR
    on x | phi, then recomputing eps from the new x.
    """

    def sweep(carry: tuple[Array, Array], key: Array) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        phi, eps = carry
        k_hmc, k_sir = jax.random.split(key)

        def potential(ph: Array) -> Array:
            lp_x = make_log_prob_x_given_phi(ph)
            ilt = build_ilt(lp_x, x0, n_newton, floor)
            x = ilt.forward(eps)
            return -(log_joint_phi_x(ph, x) + ilt.log_det)

        phi_new, _ = hmc_on_phi(k_hmc, phi, potential, n_leapfrog, hmc_step)
        log_prob_x = make_log_prob_x_given_phi(phi_new)
        ilt = build_ilt(log_prob_x, x0, n_newton, floor)
        x = ilt.forward(eps)
        # Covariance of the ILT pushforward is SoftAbs(H)^{-1} = (L L^T)^{-1}.
        cov_x = jnp.linalg.inv(ilt.L @ ilt.L.T)
        scale = jnp.sqrt(jnp.diag(cov_x))
        loc = ilt.x_hat
        targets = make_block_targets(phi_new)
        x_new, diag = block_conditional_sir(k_sir, targets, x, loc, scale, n_candidates)
        eps_new = ilt.inverse(x_new)
        return (phi_new, eps_new), (phi_new, diag["ess"])

    (phi_final, eps_final), (phi_trace, ess_trace) = jax.lax.scan(
        sweep, (phi_init, eps_init), jax.random.split(key, n_sweeps)
    )
    return {"phi": phi_trace, "ess": ess_trace, "phi_final": phi_final, "eps_final": eps_final}


__all__ = [
    "BoxChart",
    "log_concavity_fraction",
    "softabs_factor",
    "newton_anchor",
    "ILT",
    "build_ilt",
    "FrozenILT",
    "build_frozen_ilt",
    "student_t_log_prob",
    "block_conditional_sir",
    "block_conditional_sir_batched",
    "sqrt_allocation",
    "hmc_on_phi",
    "sampler_a",
]
