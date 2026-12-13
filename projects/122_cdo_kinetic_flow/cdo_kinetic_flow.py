"""CDO-Kinetic Flow: symplectically split continuous-discrete-ordinal kernel (issue #20).

The state is z = (x, k, c): x in R^dc, ordinal/count k_j in {0, ..., K_j - 1},
categorical c_m in {0, ..., C_m - 1}, stored as one float64 vector.  It is
augmented with continuous momentum p and persistent ordinal momentum
m in {-1, +1}^do.  One step is the symmetric Strang split

    Phi_cont  o  Phi_cat  o  Phi_ord  o  Phi_cont,

and every factor preserves pi(x, k, c) N(p) 2^{-do}, so (x, k, c) is exact (T2).

Ordinal glide (the central mechanism).  For each j, propose k_j + m_j and
accept with probability min(1, pi'/pi); a proposal outside {0..K_j-1} has
pi' = 0 and is rejected.  Accept keeps m_j, reject bounces m_j -> -m_j.  This
is the lifted (skew-detailed-balance) form of the +-1 Metropolis kernel under
S(k, m) = (k, -m); afterwards m_j flips with probability eta_ord.  With
eta_ord = 1/2 the momentum is uniform before every proposal and the kernel is
the reversible +-1 Metropolis-within-HMC baseline.

Continuous block: fixed-L leapfrog with persistent momentum (generalised HMC:
reject flips p) and full refresh with probability p_refresh.
Categorical block: exact conditional Gibbs.
Optional conditional centering moves x by mu(k', c) - mu(k, c) together with
k (a unit-Jacobian involution), for strongly coupled (x, k).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True


def lattice_involution(k: jax.Array, m: jax.Array) -> tuple[jax.Array, jax.Array]:
    """phi(k, m) = (k + m, -m); phi(phi(k, m)) = (k, m)."""
    return k + m, -m


def hmc_half_step(z, p, dc, logp, vag, key, L, h, p_refresh):
    """Fixed-L leapfrog on x (unit mass) with MH correction; reject flips p."""
    k_ref, k_noise, k_acc = jax.random.split(key, 3)
    p = jnp.where(jax.random.uniform(k_ref) < p_refresh, jax.random.normal(k_noise, (dc,)), p)
    rest = z[dc:]
    h_old = logp(z) - 0.5 * jnp.sum(p * p)
    x_cur, p_cur, z_cur = z[:dc], p + 0.5 * h * vag(z)[1][:dc], z
    for ell in range(L):
        x_cur = x_cur + h * p_cur
        z_cur = jnp.concatenate([x_cur, rest])
        if ell < L - 1:
            p_cur = p_cur + h * vag(z_cur)[1][:dc]
    p_cur = p_cur + 0.5 * h * vag(z_cur)[1][:dc]
    accept = jnp.log(jax.random.uniform(k_acc)) < logp(z_cur) - 0.5 * jnp.sum(p_cur * p_cur) - h_old
    return jnp.where(accept, z_cur, z), jnp.where(accept, p_cur, -p)


def ordinal_glide_step(z, m, u_acc, u_ref, dc, do, sizes, eta_ord, logp, conditional_mean=None):
    """Persistent ordinal glide over all do coordinates, given uniforms u_acc, u_ref (shape (do,)).

    Returns (z, m, n_accepted).  Uses 1 + do target evaluations.
    """
    lp_cur = logp(z)
    n_acc = jnp.zeros((), dtype=jnp.int32)
    for j in range(do):
        kj_new = z[dc + j] + m[j]
        inside = (kj_new >= 0) & (kj_new <= sizes[j] - 1)
        z_prop = z.at[dc + j].set(jnp.clip(kj_new, 0, sizes[j] - 1))
        if conditional_mean is not None:
            c = z[dc + do :]
            shift = conditional_mean(z_prop[dc : dc + do], c) - conditional_mean(z[dc : dc + do], c)
            z_prop = z_prop.at[:dc].add(shift)
        lp_prop = logp(z_prop)
        accept = inside & (jnp.log(u_acc[j]) < lp_prop - lp_cur)
        z = jnp.where(accept, z_prop, z)
        lp_cur = jnp.where(accept, lp_prop, lp_cur)
        m = m.at[j].set(jnp.where(accept, m[j], -m[j]))
        n_acc = n_acc + accept.astype(jnp.int32)
    return z, jnp.where(u_ref < eta_ord, -m, m), n_acc


def categorical_gibbs_step(z, dc, do, cat_sizes, logp, key):
    """Exact conditional Gibbs on each small categorical block (C_m evaluations each)."""
    for jm, km in enumerate(cat_sizes):
        idx = dc + do + jm
        lps = jnp.stack([logp(z.at[idx].set(float(v))) for v in range(km)])
        key, k_draw = jax.random.split(key)
        z = z.at[idx].set(jax.random.categorical(k_draw, lps).astype(z.dtype))
    return z


def cdo_step(z, m, p, key, *, dc, do, sizes, cat_sizes, logp, vag, L, h, eta_ord, p_refresh, conditional_mean=None):
    """One symmetric Strang-split CDO kinetic step; returns (z, m, p, n_ordinal_accepts)."""
    k0, k1, k2, k3 = jax.random.split(key, 4)
    u_acc, u_ref = jax.random.uniform(k1, (2, do))
    z, p = hmc_half_step(z, p, dc, logp, vag, k0, L, h, p_refresh)
    z, m, n_acc = ordinal_glide_step(z, m, u_acc, u_ref, dc, do, sizes, eta_ord, logp, conditional_mean)
    z = categorical_gibbs_step(z, dc, do, cat_sizes, logp, k2)
    z, p = hmc_half_step(z, p, dc, logp, vag, k3, L, h, p_refresh)
    return z, m, p, n_acc


def evals_per_step(do: int, cat_sizes: tuple[int, ...], L: int) -> int:
    """Target calls per step: 2 (L + 1) value_and_grad + 4 + (1 + do) + sum(C_m) log_prob."""
    return 2 * (L + 1) + 5 + do + sum(cat_sizes)


def sample_chain(z0, m0, key, *, n_steps: int, burn: int, **step_kwargs) -> tuple[np.ndarray, float]:
    """Jitted lax.scan chain; returns (draws after burn-in, ordinal acceptance rate)."""
    dc, do = step_kwargs["dc"], step_kwargs["do"]

    def one(carry, _):
        z, m, p, kk, n_acc, t = carry
        kk, k_step = jax.random.split(kk)
        z, m, p, na = cdo_step(z, m, p, k_step, **step_kwargs)
        return (z, m, p, kk, n_acc + jnp.where(t >= burn, na, 0), t + 1), z

    init = (z0, m0, jnp.zeros(dc), key, jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32))
    carry, traj = jax.jit(lambda c: jax.lax.scan(one, c, None, length=n_steps))(init)
    return np.asarray(traj[burn:], dtype=np.float64), float(carry[4]) / max((n_steps - burn) * do, 1)
