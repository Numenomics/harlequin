"""
projects/122_cdo_kinetic_flow/cdo_kinetic_flow.py

Proposal N2: Symplectically Split Continuous-Discrete-Ordinal Kinetic Flow.

The state is (x, k, c) in R^dc x prod_j Z_{period_j} x prod_m {1..K_m}.  It is
augmented with continuous momentum p in R^dc and a *persistent* ordinal momentum
m in {-1,+1}^do.  One kernel step is the symmetric Strang split

    Phi_{h/2}^{cont}  o  Phi^{cat}  o  Phi^{ord}  o  Phi_{h/2}^{cont}.

Each factor is measure preserving for the augmented product measure
    tilde_pi(x,k,c,m) = pi(x,k,c) * (1/2)^{do},
so the (x,k,c) marginal is exact (Tier 2) and the three coordinate blocks can
be updated branchlessly over a batch of chains / particles.

Ordinal glide (the central mechanism).  For coordinate j the signed move
(k_j, m_j) -> (k_j + m_j, m_j) on acceptance and (k_j, m_j) -> (k_j, -m_j) on
rejection is the skew-detailed-balance lifting of the +/-1 Metropolis kernel:
it preserves tilde_pi because the momentum-flip involution S(k,m)=(k,-m)
satisfies tilde_pi(s) P(s,s') = tilde_pi(S s') P(S s', S s).  Keeping m on
acceptance and bouncing it on rejection gives ballistic (persistent-direction)
traversal of wide count lattices; eta_ord is the small probability of an
extra momentum flip that prevents irreversible trapping.  Setting eta_ord=1/2
makes m uniform again before every proposal and recovers the reversible +/-1
Metropolis-within-HMC baseline.

Continuous flow: fixed-L leapfrog (ChEES-style persistent momentum: flip p on
an MH rejection, otherwise continue it) with an exact MH correction on the
true potential, holding (k,c) fixed.

Categorical update: exact conditional Gibbs over each small categorical block
(the sqrt(t) Suwa-Todo variant is intentionally not used in this PoC).

Optional conditional centering: when a proposal k_j -> k_j' shifts the
conditional mode of x by a large amount, a caller-supplied conditional_mean
function can translate x -> x + mu(k',c) - mu(k,c) inside the same MH step;
the translation has unit Jacobian and the full target ratio keeps exactness.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

assert jax.config.jax_enable_x64, "cdo_kinetic_flow.py requires jax_enable_x64=True."


@dataclass(frozen=True)
class CDOState:
    """Mixed state plus persistent ordinal momentum."""

    x: jax.Array  # (dc,)
    k: jax.Array  # (do,) integer-valued, stored float64
    c: jax.Array  # (dcat,) integer-valued, stored float64
    m: jax.Array  # (do,) in {-1,+1}


def flatten_state(s: CDOState) -> jax.Array:
    return jnp.concatenate([s.x, s.k, s.c])


def lattice_involution(k: jax.Array, m: jax.Array, periods: jax.Array) -> tuple[jax.Array, jax.Array]:
    """phi(k,m) = ((k+m) mod period, -m).  Algebraically phi(phi(k,m)) == (k,m)."""
    return (k + m) % periods, -m


def _kinetic(p: jax.Array, mass_inv: jax.Array) -> jax.Array:
    return 0.5 * jnp.sum(p * p * mass_inv)


def hmc_half_step(
    z: jax.Array,
    p: jax.Array,
    dc: int,
    logp,
    vag,
    key: jax.Array,
    L: int,
    h: float,
    mass_inv: jax.Array,
    p_refresh: float,
) -> tuple[jax.Array, jax.Array]:
    """One fixed-L leapfrog half-step on x with an exact MH correction.

    ``logp`` maps a flat state (x,k,c) to a scalar; ``vag`` returns
    (logp, full flat grad).  Only the continuous block of the grad is used.
    """
    k_ref, k_noise = jax.random.split(key)
    refresh = jax.random.uniform(k_ref) < p_refresh
    # p ~ N(0, M) with M^{-1} == mass_inv
    p_fresh = jax.random.normal(k_noise, (dc,)) / jnp.sqrt(mass_inv)
    p = jnp.where(refresh, p_fresh, p)

    rest = z[dc:]
    h_old = logp(z) - _kinetic(p, mass_inv)

    p_cur = p - 0.5 * h * vag(z)[1][:dc]
    x_cur = z[:dc]
    z_cur = z
    for ell in range(L):
        x_cur = x_cur + h * mass_inv * p_cur
        z_cur = jnp.concatenate([x_cur, rest])
        if ell < L - 1:
            p_cur = p_cur - h * vag(z_cur)[1][:dc]
    p_cur = p_cur - 0.5 * h * vag(z_cur)[1][:dc]

    h_new = logp(z_cur) - _kinetic(p_cur, mass_inv)
    k_acc = jax.random.split(k_noise)[0]
    accept = jnp.log(jax.random.uniform(k_acc)) < (h_new - h_old)
    z_out = jnp.where(accept, z_cur, z)
    # ChEES-style momentum flip on rejection (keeps the conditional exact).
    p_out = jnp.where(accept, p_cur, -p)
    return z_out, p_out


def ordinal_glide_step(
    z: jax.Array,
    m: jax.Array,
    dc: int,
    do: int,
    periods: jax.Array,
    eta_ord: float,
    logp,
    key: jax.Array,
    conditional_mean=None,
) -> tuple[jax.Array, jax.Array, int]:
    """Persistent ordinal lattice glide over all do integer coordinates.

    Accept (k_j -> k_j + m_j, keep m_j) with Metropolis probability; bounce
    m_j -> -m_j on rejection; then flip m_j with probability eta_ord.
    ``conditional_mean(k,c) -> mu_x`` optionally re-centers x by the shift of
    the conditional mode of x under the proposed k change.
    """
    k_u = jax.random.split(key, 3)
    u_acc = jax.random.uniform(k_u[0], (do,))
    u_ref = jax.random.uniform(k_u[1], (do,))

    lp_cur = logp(z)
    n_accept = jnp.zeros((), dtype=jnp.int32)
    for j in range(do):
        mj = m[j]
        kj_new = (z[dc + j] + mj) % periods[j]
        z_prop = z.at[dc + j].set(kj_new)

        if conditional_mean is not None:
            k_old = z[dc : dc + do]
            k_new = z_prop[dc : dc + do]
            c_new = z_prop[dc + do :]
            shift = conditional_mean(k_new, c_new) - conditional_mean(k_old, c_new)
            z_prop = z_prop.at[:dc].set(z_prop[:dc] + shift)

        lp_prop = logp(z_prop)
        delta = lp_prop - lp_cur
        accept = jnp.log(u_acc[j]) < jnp.minimum(jnp.asarray(0.0, dtype=delta.dtype), delta)
        z = jnp.where(accept, z_prop, z)
        lp_cur = jnp.where(accept, lp_prop, lp_cur)
        # accept: keep m_j (persistent direction); reject: bounce m_j.
        m = jnp.where(accept, m, m.at[j].set(-mj))
        n_accept = n_accept + accept.astype(jnp.int32)

    flip = u_ref < eta_ord
    m = jnp.where(flip, -m, m)
    return z, m, n_accept


def categorical_gibbs_step(
    z: jax.Array,
    dc: int,
    do: int,
    cat_sizes: tuple[int, ...],
    logp,
    keys: jax.Array,
) -> jax.Array:
    """Exact conditional Gibbs on each (small) unordered categorical block."""
    for jm, km in enumerate(cat_sizes):
        vals = jnp.arange(km, dtype=z.dtype)
        idx = dc + do + jm
        lps = jnp.stack([logp(z.at[idx].set(v)) for v in vals])
        keys, k_draw = jax.random.split(keys)
        z = z.at[idx].set(jax.random.categorical(k_draw, lps))
    return z



def cdo_step(
    z: jax.Array,
    m: jax.Array,
    p: jax.Array,
    dc: int,
    do: int,
    periods: jax.Array,
    cat_sizes: tuple[int, ...],
    logp,
    vag,
    key: jax.Array,
    L: int,
    h: float,
    mass_inv: jax.Array,
    eta_ord: float,
    p_refresh: float = 0.0,
    conditional_mean=None,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """A single symmetric Strang-split CDO kinetic kernel step."""
    k0, k1, k2, k3 = jax.random.split(key, 4)
    z, p = hmc_half_step(z, p, dc, logp, vag, k0, L, h, mass_inv, p_refresh)
    z, m, n_acc = ordinal_glide_step(
        z, m, dc, do, periods, eta_ord, logp, k1, conditional_mean=conditional_mean
    )
    z = categorical_gibbs_step(z, dc, do, cat_sizes, logp, k2)
    z, p = hmc_half_step(z, p, dc, logp, vag, k3, L, h, mass_inv, p_refresh)
    return z, m, p, n_acc


def sample_chain(
    z0: jax.Array,
    m0: jax.Array,
    *,
    dc: int,
    do: int,
    periods: jax.Array,
    cat_sizes: tuple[int, ...],
    logp,
    vag,
    key: jax.Array,
    n_steps: int,
    burn: int,
    L: int,
    h: float,
    mass_inv: jax.Array,
    eta_ord: float,
    p_refresh: float = 0.0,
    conditional_mean=None,
) -> tuple[np.ndarray, float]:
    """Run one metered chain and return (kept draws, ordinal acceptance rate)."""
    z = z0
    m = m0
    p = jnp.zeros((dc,), dtype=z0.dtype)
    dim = dc + do + len(cat_sizes)
    kept = np.empty((n_steps - burn, dim), dtype=np.float64)
    n_acc = 0
    for t in range(n_steps):
        key, k_step = jax.random.split(key)
        z, m, p, na = cdo_step(
            z,
            m,
            p,
            dc,
            do,
            periods,
            cat_sizes,
            logp,
            vag,
            k_step,
            L,
            h,
            mass_inv,
            eta_ord,
            p_refresh,
            conditional_mean,
        )
        if t >= burn:
            n_acc += na
            kept[t - burn] = np.asarray(z)
    n_possible = (n_steps - burn) * do
    acc_rate = float(n_acc) / max(n_possible, 1)
    return kept, acc_rate


def evals_per_step(do: int, cat_sizes: tuple[int, ...], L: int) -> int:
    """Exact number of target calls per kernel step (2 halves + glide + Gibbs).

    2*(L+1) value_and_grad calls and (4 + 1 + do + sum(K_m)) log_prob calls.
    Verified against CountedTarget by the harness on a short metered chain.
    """
    return 2 * (L + 1) + (5 + do + sum(cat_sizes))


def sample_chain_jit(
    z0: jax.Array,
    m0: jax.Array,
    *,
    dc: int,
    do: int,
    periods: jax.Array,
    cat_sizes: tuple[int, ...],
    logp,
    vag,
    key: jax.Array,
    n_steps: int,
    burn: int,
    L: int,
    h: float,
    mass_inv: jax.Array,
    eta_ord: float,
    p_refresh: float = 0.0,
    conditional_mean=None,
) -> np.ndarray:
    """Compiled multi-chain sampler: one jitted ``lax.scan`` over the kernel.

    Target evaluations are counted analytically (``evals_per_step``), which
    the harness validates against a metered CountedTarget audit run.  Returns
    (kept draws, ordinal acceptance rate).
    """
    p0 = jnp.zeros((dc,), dtype=z0.dtype)

    def one_step(carry, _):
        z, m, p, kk, n_acc, step = carry
        k0, k1, k2, k3 = jax.random.split(kk, 4)
        z, p = hmc_half_step(z, p, dc, logp, vag, k0, L, h, mass_inv, p_refresh)
        z, m, na = ordinal_glide_step(
            z, m, dc, do, periods, eta_ord, logp, k1, conditional_mean=conditional_mean
        )
        z = categorical_gibbs_step(z, dc, do, cat_sizes, logp, k2)
        z, p = hmc_half_step(z, p, dc, logp, vag, k3, L, h, mass_inv, p_refresh)
        n_acc = n_acc + jnp.where(step >= burn, na, 0)
        return (z, m, p, k0, n_acc, step + 1), z

    def run(z_init, m_init, k_init):
        init = (z_init, m_init, p0, k_init, jnp.zeros((), dtype=jnp.int32), jnp.zeros((), dtype=jnp.int32))
        return jax.lax.scan(one_step, init, None, length=n_steps)

    carry, traj = jax.jit(run)(z0, m0, key)
    acc = float(carry[4]) / max((n_steps - burn) * do, 1)
    return np.asarray(traj[burn:], dtype=np.float64), acc


__all__ = [
    "CDOState",
    "flatten_state",
    "lattice_involution",
    "hmc_half_step",
    "ordinal_glide_step",
    "categorical_gibbs_step",
    "cdo_step",
    "sample_chain",
    "evals_per_step",
    "sample_chain_jit",
]
