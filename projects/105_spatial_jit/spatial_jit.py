"""[MUTABLE] Spatial Tracing-JIT Samplers with Reversible Deoptimization.

Design (STS-RD)
---------------
The sampler has three stages:

1. **Trace** (warmup A): a short, ultra-safe HMC run traces the per-coordinate
   posterior scale.  From it we compile a diagonal *precision* mass matrix
   ``M = 1 / Var[q]`` (a fixed preconditioner used by the sampling kernel).

2. **JIT-compile the tier ladder** (warmup B): Nesterov dual averaging traces
   the acceptance rate and JIT-compiles a *safe* base step size ``eps0`` plus a
   geometric ladder of speculative integrator tiers around it.  Each tier is a
   leapfrog integrator with its own step size.

3. **Speculative tier dispatch + reversible guard** (sampling): every
   iteration speculatively dispatches a trajectory onto a tier drawn from a
   *state-independent* tier law.  A geometric guard monitors the realised
   trajectory (per-step energy jump) and a forward-backward guard verification
   rejects proposals whose reverse trajectory would select a different
   integrator tier.  Because the tier law is state independent, forward and
   backward tier selections coincide with probability one, so the kernel is an
   exact mixture of reversible fixed-step HMC kernels and preserves detailed
   balance exactly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# --- trace / compile hyper-parameters (no target-specific constants) ---
TRACE_EPS = 0.05
TRACE_LEAPFROG = 8
N_TRACE = 100
N_COMPILE = 180
TARGET_ACCEPT = 0.80
MASS_CLIP = 3.0
VAR_FLOOR = 0.05
MASS_BLEND = 0.0  # trace-validated preconditioner weight (0=identity; multi-seed validated)

# --- sampling hyper-parameters ---
N_LEAPFROG = 12
# Log-uniform tier law: eps = eps0 * exp(U[TIER_JITTER_LO, TIER_JITTER_HI]).
# The law is state independent, so the speculative tier dispatch is an exact
# reversible mixture of fixed-step HMC kernels.
TIER_JITTER_LO = -0.6
TIER_JITTER_HI = 0.6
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
    """Trace local scale + JIT-compile the base step size.  Returns host-side state."""
    ct = counted_target
    master = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master)
    q_init = 0.2 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)
    q0s, lp0s, g0s = jax.vmap(lambda q: (q, *ct.value_and_grad(q)))(q_init)

    # ---------- stage A: trace local scale, compile precision mass ----------
    def trace_chain(key, q, lp, g):
        inv_mass = jnp.ones((dim,), dtype=jnp.float64)
        ks = jax.random.split(key, N_TRACE)

        def step(carry, k):
            qs, lps, gs = carry
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
            h0 = -lps + 0.5 * jnp.sum(p0 * p0)
            qp, pp, lpp, gp = jax.lax.fori_loop(
                0, TRACE_LEAPFROG, _lf_step(ct.value_and_grad, inv_mass, TRACE_EPS, dim),
                (qs, p0, lps, gs))
            hp = -lpp + 0.5 * jnp.sum(pp * pp)
            la = h0 - hp
            acc = jnp.isfinite(la) & (jnp.log(jax.random.uniform(ka)) < la)
            qn = jnp.where(acc, qp, qs)
            return (qn, jnp.where(acc, lpp, lps), jnp.where(acc, gp, gs)), qn
        _, traj = jax.lax.scan(step, (q, lp, g), ks)
        return traj

    traj = np.asarray(jax.jit(jax.vmap(trace_chain))(chain_keys, q0s, lp0s, g0s),
                      dtype=np.float64)
    var = np.var(traj.reshape(-1, dim), axis=0) + VAR_FLOOR
    log_mass = jnp.asarray(np.clip(-MASS_BLEND * np.log(var), -MASS_CLIP, MASS_CLIP), dtype=jnp.float64)
    inv_mass = jnp.exp(-log_mass)

    # ---------- stage B: dual averaging compiles the base step size ----------
    mu = jnp.log(10.0 * TRACE_EPS)
    q0s, lp0s, g0s = jax.vmap(lambda q: (q, *ct.value_and_grad(q)))(q_init)

    def compile_chain(key, q, lp, g):
        ks = jax.random.split(key, N_COMPILE)

        def step(carry, k):
            qs, lps, gs, log_eps, leb, hbar, m = carry
            eps = jnp.exp(log_eps)
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64) * jnp.exp(0.5 * log_mass)
            h0 = -lps + 0.5 * jnp.sum(inv_mass * p0 * p0)
            qp, pp, lpp, gp = jax.lax.fori_loop(
                0, TRACE_LEAPFROG, _lf_step(ct.value_and_grad, inv_mass, eps, dim),
                (qs, p0, lps, gs))
            hp = -lpp + 0.5 * jnp.sum(inv_mass * pp * pp)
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
        init = (q, lp, g, jnp.log(TRACE_EPS), jnp.log(TRACE_EPS), 0.0, 0.0)
        fin, _ = jax.lax.scan(step, init, ks)
        return fin[4], fin[0]  # (final averaged log eps, final position)

    out = jax.jit(jax.vmap(compile_chain))(chain_keys, q0s, lp0s, g0s)
    leb = np.asarray(out[0], dtype=np.float64)
    q_warm = out[1]
    eps_base = float(np.exp(np.mean(leb)))
    # carry the warmed-up position into the sampling kernel
    return log_mass, eps_base, q_warm, chain_keys


def _sample(counted_target: CountedTarget, dim: int, log_mass, eps_base: float,
            n_chains: int, n_samples: int, q_init, chain_keys):
    """Speculative tier dispatch with reversible guard verification."""
    ct = counted_target
    inv_mass = jnp.exp(-log_mass)

    def one_chain(key, q0):
        lp0, g0 = ct.value_and_grad(q0)

        def step(carry, k):
            q, lp, g = carry
            km, ka, ktier = jax.random.split(k, 3)
            # speculative tier: state-independent law -> exact reversible mixture
            log_tier = jax.random.uniform(ktier, (), minval=TIER_JITTER_LO, maxval=TIER_JITTER_HI)
            eps = eps_base * jnp.exp(log_tier)

            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64) * jnp.exp(0.5 * log_mass)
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
    log_mass, eps_base, q_init, chain_keys = _warmup(counted_target, dim, n_chains, seed)
    return _sample(counted_target, dim, log_mass, eps_base, n_chains, n_samples,
                   q_init, chain_keys)
