"""Gradient-free exact kernels shared by every ET-GESS engine.

* ``suwa_todo_step``: weight-preserving, rejection-free index move over a fixed slot set.
* ``angle_template``: the ordered multiscale angle set Phi on the circle (micro to macro).
* ``ellipse_st``: the shifted-ellipse Suwa-Todo move (Upgrade 1). It replaces the GESS
  shrinkage ``while_loop`` with one fixed-width batch of P forward calls.
* ``t_scale_gibbs``: per-coordinate Student-t scale Gibbs step (Upgrade 2), zero target calls.
* ``csir_step``: conditional SIR over Q proposal candidates with a Suwa-Todo index move.

All kernels act on a single chain and are meant to be ``vmap``-ed over particles.

Why ``ellipse_st`` is exact. The extended target is L(z) N(z | 0, S) N(nu | 0, S) with
L = pi_z / q_ref and slot a ~ Unif{0..P-1}. For each a, (z, nu) -> (u, w) is a rotation by
-theta_a in every (z_l, nu_l) plane, so it has unit Jacobian and keeps N(.|0,S) x N(.|0,S).
Given (u, w), slot a is therefore distributed proportional to L(z^(a)), and any move on
slots that preserves those weights keeps the extended target invariant.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

Array = jax.Array


# ----------------------------------------------------------------------------- index moves


def suwa_todo_step(log_w: Array, a: Array, key: Array) -> Array:
    """Exact weight-preserving slot move a -> b (shift of the stacked-weight circle).

    Stack the slots on a circle of length sum(W). Draw x uniformly inside slot a, shift by
    max(W) and read off the slot that x lands in. The shift keeps the uniform measure on the
    circle, so sum_a W_a T(a -> b) = W_b. The move never rejects when max(W) <= sum(W) / 2.
    """
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -jnp.inf)
    w = jnp.exp(log_w - jnp.max(log_w))  # max(W) == 1
    cum = jnp.concatenate([jnp.zeros(1, w.dtype), jnp.cumsum(w)])
    total = cum[-1]
    x = jnp.mod(cum[a] + jax.random.uniform(key, dtype=w.dtype) * w[a] + 1.0, total)
    b = jnp.searchsorted(cum[1:], x, side="right")
    return jnp.clip(b, 0, w.shape[0] - 1)


def angle_template(P: int = 32, theta_min: float = 1e-6) -> np.ndarray:
    """Multiscale angle set Phi in *stack order* for ``suwa_todo_step``.

    Half the slots are macro angles evenly spaced on the circle; the other half are
    +-geomspace(theta_min, pi / P) micro angles for kinks, necks and boundaries. The slots
    alternate macro / micro in stack order. With flat weights the Suwa-Todo shift moves to
    the next stack slot, so every move then rotates by a macro angle. (A sorted log template
    would step micro -> micro, which gave lag-1 autocorrelation 0.75-0.88 on a whitened
    Gaussian.) Any fixed slot order keeps the move exact.
    """
    assert P % 4 == 0 and P >= 8
    M = P // 2
    macro = -np.pi + 2.0 * np.pi * (np.arange(M) + 0.5) / M
    mags = np.geomspace(theta_min, np.pi / P, M // 2)
    micro = np.concatenate([mags, -mags])
    micro = micro[np.random.default_rng(12345).permutation(M)]
    macro = macro[np.random.default_rng(54321).permutation(M)]
    out = np.empty(P)
    out[0::2], out[1::2] = macro, micro
    return out


# ----------------------------------------------------------------------------- reference


def log_t1(z: Array, nu: float) -> Array:
    """Elementwise log density of the standard 1-D Student-t_nu."""
    return (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * jnp.log(nu * jnp.pi)
        - 0.5 * (nu + 1.0) * jnp.log1p(z * z / nu)
    )


def t_scale_gibbs(key: Array, z: Array, nu: float) -> Array:
    """s_l | z_l ~ InvGamma((nu + 1) / 2, (nu + z_l^2) / 2), independently per coordinate."""
    g = jax.random.gamma(key, 0.5 * (nu + 1.0), z.shape, dtype=z.dtype)
    return 0.5 * (nu + z * z) / g


# ----------------------------------------------------------------------------- shifted ellipse


def ellipse_st(
    key: Array,
    z: Array,
    ell_z: Array,
    aux_z,
    S: Array,
    theta: Array,
    log_L_batch,
    mask: Array | None = None,
):
    """One shifted-ellipse Suwa-Todo move of a single chain.

    ``log_L_batch(Z) -> (ell, aux)`` maps candidates (P, d) to log L = log pi_z - log q_ref,
    shape (P,), plus any per-candidate pytree ``aux`` worth caching (e.g. log p at x).
    ``ell_z`` / ``aux_z`` belong to the current z and fill the anchor slot, so a move costs
    P - 1 fresh evaluations in a fixed-width batch of P. ``mask`` restricts the ellipse to a
    coordinate block. Returns (z_new, ell_new, aux_new, angle_moved).
    """
    k_nu, k_a, k_st = jax.random.split(key, 3)
    P = theta.shape[0]
    nu = jnp.sqrt(S) * jax.random.normal(k_nu, z.shape, z.dtype)
    a = jax.random.randint(k_a, (), 0, P)
    ca, sa = jnp.cos(theta[a]), jnp.sin(theta[a])
    u = z * ca - nu * sa
    w = z * sa + nu * ca
    Z = u[None, :] * jnp.cos(theta)[:, None] + w[None, :] * jnp.sin(theta)[:, None]
    if mask is not None:
        Z = jnp.where(mask[None, :], Z, z[None, :])
    Z = Z.at[a].set(z)
    ell, aux = log_L_batch(Z)
    ell = jnp.where(jnp.isfinite(ell), ell, -jnp.inf).at[a].set(ell_z)
    aux = jax.tree.map(lambda A, a0: A.at[a].set(a0), aux, aux_z)
    b = suwa_todo_step(ell, a, k_st)
    return Z[b], ell[b], jax.tree.map(lambda A: A[b], aux), jnp.abs(theta[b] - theta[a])


def ellipse_candidates(key: Array, z: Array, S: Array, theta: Array, mask: Array | None = None):
    """The (u, w, a) frame of ``ellipse_st`` without evaluating anything (for hoisted kernels)."""
    k_nu, k_a = jax.random.split(key)
    P = theta.shape[0]
    nu = jnp.sqrt(S) * jax.random.normal(k_nu, z.shape, z.dtype)
    a = jax.random.randint(k_a, (), 0, P)
    ca, sa = jnp.cos(theta[a]), jnp.sin(theta[a])
    u = z * ca - nu * sa
    w = z * sa + nu * ca
    if mask is not None:
        u = jnp.where(mask, u, z)
        w = jnp.where(mask, w, 0.0)
    return u, w, a


# ----------------------------------------------------------------------------- conditional SIR


def csir_step(key: Array, x: Array, ell_x: Array, propose, log_q, log_f_batch, Q: int):
    """Conditional SIR with Q - 1 fresh proposals and a Suwa-Todo index move.

    ``propose(key, n) -> (n, d)`` draws iid from q; ``log_q(X)`` and ``log_f_batch(X)`` are
    batched. The current point sits in slot 0; slot weights are f / q. Since the other slots
    are iid from q, the slot set is exchangeable and the move keeps f invariant.
    ``ell_x`` is log f(x) - log q(x) of the current point.
    """
    k_p, k_st = jax.random.split(key)
    cand = propose(k_p, Q - 1)
    X = jnp.concatenate([x[None], cand], axis=0)
    ell = log_f_batch(cand) - log_q(cand)
    ell = jnp.concatenate([ell_x[None], jnp.where(jnp.isfinite(ell), ell, -jnp.inf)])
    b = suwa_todo_step(ell, 0, k_st)
    return X[b], ell[b], b != 0


# ----------------------------------------------------------------------------- resampling


def systematic_resample(key: Array, log_w: Array, n: int | None = None) -> Array:
    n = log_w.shape[0] if n is None else n
    w = jnp.exp(log_w - jax.scipy.special.logsumexp(log_w))
    u = (jax.random.uniform(key) + jnp.arange(n)) / n
    return jnp.clip(jnp.searchsorted(jnp.cumsum(w), u), 0, log_w.shape[0] - 1)


def ess_of(log_w) -> float:
    lw = np.asarray(log_w, np.float64)
    lw = lw - lw.max()
    w = np.exp(lw)
    return float(w.sum() ** 2 / (w * w).sum())
