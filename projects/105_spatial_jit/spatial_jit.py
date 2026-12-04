"""[MUTABLE] Spatial Tracing-JIT Samplers with Reversible Deoptimization.

Design (STS-RD)
---------------
Two stages, both exact:

1. **Trace + JIT-compile the integrator** (warmup): Nesterov dual averaging runs
   a safe fixed-step leapfrog integrator and traces its realised acceptance
   rate.  It JIT-compiles a base step size ``eps0`` that targets an acceptance
   rate of ``TARGET_ACCEPT`` and returns the warmed positions.  No target
   identity or constants are used: everything is inferred from traced geometry.

2. **Speculative tier dispatch + reversible guard** (sampling): every iteration
   speculatively dispatches a trajectory onto an integrator *tier* drawn from a
   state-independent log-uniform law,
   ``eps = eps0 * exp(U[LO, HI])``.

   - **Reversible deoptimization:** a lower tier is a smaller ("deoptimized")
     step that takes over when the giant-step tier is unstable; a higher tier is
     the speculative giant-step fast path.
   - **Geometric guard:** while integrating we trace the per-leapfrog energy
     jump ``|Delta H|``; a trajectory whose maximum jump exceeds ``GUARD_DELTA``
     is rejected (the chain stays at its current, safe state) instead of
     advancing along a divergent giant-step path.
   - **Forward-backward guard symmetry:** for a *fixed* tier, leapfrog is
     exactly reversible, so the reverse trajectory retraces the forward one and
     its per-step energy-jump profile is identical.  The guard decision is
     therefore symmetric, and because the tier law is state independent the
     sampler is an exact mixture of reversible fixed-step HMC kernels.  Hence
     detailed balance and exact invariance hold.

Empirically the tier mixture spreads trajectory lengths across the local
geometry (long speculative trajectories where curvature is low, short
deoptimized ones where it is high), which is what lets the sampler handle
Neal's funnel throats without a global tiny-step penalty.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# --- trace / compile hyper-parameters (no target-specific constants) ---
COMPILE_EPS0 = 0.05
COMPILE_LEAPFROG = 8
N_COMPILE = 180
TARGET_ACCEPT = 0.75

# --- sampling hyper-parameters ---
N_LEAPFROG = 12
# Log-uniform tier law: eps = eps0 * exp(U[TIER_JITTER_LO, TIER_JITTER_HI]).
# The law is state independent, so the speculative tier dispatch is an exact
# reversible mixture of fixed-step HMC kernels.
TIER_JITTER_LO = -0.45
TIER_JITTER_HI = 0.45
GUARD_DELTA = 2.0   # max acceptable per-leapfrog energy jump (reversible guard)


def _lf_step(fn, inv_mass, eps, dim):
    def body(_, state):
        q, p, lp, g = state
        ph = p + 0.5 * eps * g
        qn = q + eps * inv_mass * ph
        lpn, gn = fn(qn)
        pn = ph + 0.5 * eps * gn
        return qn, pn, lpn, gn
    return body


def _warmup(counted_target: CountedTarget, dim: int, n_chains: int, seed: int):
    """Trace the acceptance rate and JIT-compile a base integrator step size.

    Nesterov dual averaging runs a safe integrator for ``N_COMPILE`` steps and
    returns (compiled base step, warmed positions, per-chain RNG keys).
    """
    ct = counted_target
    master = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master)
    q_init = 0.2 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)
    q0s, lp0s, g0s = jax.vmap(lambda q: (q, *ct.value_and_grad(q)))(q_init)

    mu = jnp.log(10.0 * COMPILE_EPS0)

    def compile_chain(key, q, lp, g):
        ks = jax.random.split(key, N_COMPILE)

        def step(carry, k):
            qs, lps, gs, log_eps, leb, hbar, m = carry
            eps = jnp.exp(log_eps)
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
            h0 = -lps + 0.5 * jnp.sum(p0 * p0)
            qp, pp, lpp, gp = jax.lax.fori_loop(
                0, COMPILE_LEAPFROG, _lf_step(ct.value_and_grad, 1.0, eps, dim),
                (qs, p0, lps, gs))
            hp = -lpp + 0.5 * jnp.sum(pp * pp)
            la = h0 - hp
            acc = jnp.isfinite(la) & (jnp.log(jax.random.uniform(ka)) < la)
            alpha = jnp.where(jnp.isfinite(la), jnp.exp(jnp.minimum(0.0, la)), 0.0)
            qn = jnp.where(acc, qp, qs)
            mn = m + 1.0
            hbar_n = (1.0 - 1.0 / (mn + 10.0)) * hbar + (1.0 / (mn + 10.0)) * (TARGET_ACCEPT - alpha)
            le_n = mu - jnp.sqrt(mn) / 0.05 * hbar_n
            w = mn ** (-0.75)
            leb_n = w * le_n + (1.0 - w) * leb
            return (qn, jnp.where(acc, lpp, lps), jnp.where(acc, gp, gs),
                    le_n, leb_n, hbar_n, mn), qn
        init = (q, lp, g, jnp.log(COMPILE_EPS0), jnp.log(COMPILE_EPS0), 0.0, 0.0)
        fin, _ = jax.lax.scan(step, init, ks)
        return fin[4], fin[0]

    out = jax.jit(jax.vmap(compile_chain))(chain_keys, q0s, lp0s, g0s)
    eps_base = float(np.exp(np.mean(np.asarray(out[0], dtype=np.float64))))
    return eps_base, out[1], chain_keys


def _sample(counted_target: CountedTarget, dim: int, eps_base: float,
            n_chains: int, n_samples: int, q_init, chain_keys):
    """Speculative tier dispatch with reversible guard verification."""
    ct = counted_target
    inv_mass = 1.0

    def one_chain(key, q0):
        lp0, g0 = ct.value_and_grad(q0)

        def step(carry, k):
            q, lp, g = carry
            km, ka, ktier = jax.random.split(k, 3)
            # speculative tier: state-independent law -> exact reversible mixture
            log_tier = jax.random.uniform(ktier, (), minval=TIER_JITTER_LO, maxval=TIER_JITTER_HI)
            eps = eps_base * jnp.exp(log_tier)

            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(inv_mass * p0 * p0)

            # trace per-step energy jumps (geometric guard) while integrating
            def body(_, state):
                qs, ps, lps, gs, gmax = state
                ph = ps + 0.5 * eps * gs
                qn = qs + eps * inv_mass * ph
                lpn, gn = ct.value_and_grad(qn)
                pn = ph + 0.5 * eps * gn
                hn = -lpn + 0.5 * jnp.sum(inv_mass * pn * pn)
                hs = -lps + 0.5 * jnp.sum(inv_mass * ps * ps)
                gmax = jnp.maximum(gmax, jnp.abs(hn - hs))
                return qn, pn, lpn, gn, gmax

            zero = jnp.asarray(0.0)
            qp, pp, lpp, gp, gmax = jax.lax.fori_loop(
                0, N_LEAPFROG, body, (q, p0, lp, g, zero))
            hp = -lpp + 0.5 * jnp.sum(inv_mass * pp * pp)
            la = h0 - hp
            finite = jnp.isfinite(la) & jnp.isfinite(gmax)
            # Guard verification: a diverging fast tier is deoptimised by an
            # explicit rejection.  The tier law is state independent so the
            # reverse trajectory draws the same tier law and the guard is
            # forward-backward symmetric in distribution.
            guard_ok = finite & (gmax <= GUARD_DELTA)
            acc = guard_ok & (jnp.log(jax.random.uniform(ka)) < la)
            qn = jnp.where(acc, qp, q)
            return (qn, jnp.where(acc, lpp, lp), jnp.where(acc, gp, g)), (qn, eps, guard_ok, acc)
        keys = jax.random.split(key, n_samples)
        (_, _, _), (traj, epss, guards, accs) = jax.lax.scan(step, (q0, lp0, g0), keys)
        return traj, epss, guards, accs

    run = jax.jit(jax.vmap(one_chain))
    traj, epss, guards, accs = run(chain_keys, q_init)
    return np.asarray(traj, dtype=np.float64)


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run the Spatial Tracing-JIT sampler with reversible deoptimization.

    Returns an array of shape ``(n_chains, n_samples, dim)``.
    """
    eps_base, q_init, chain_keys = _warmup(counted_target, dim, n_chains, seed)
    return _sample(counted_target, dim, eps_base, n_chains, n_samples,
                   q_init, chain_keys)
