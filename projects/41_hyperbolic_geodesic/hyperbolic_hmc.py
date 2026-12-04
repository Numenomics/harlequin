"""[MUTABLE] Hyperbolic / geometric HMC sampler for 41_hyperbolic_geodesic.

Geometric adaptive HMC with exact Metropolis-Hastings detailed balance:

* **Windowed metric adaptation** (a flat "hyperbolic embedding" preconditioner):
  during warmup the chain streams per-dimension (or full covariance) second
  moments via Welford and turns them into a mass metric ``M = Sigma^-1`` that
  flattens the funnel's exponential scale bands before integration.
* **Dual-averaging step size** (Nesterov / Hoffman-Gelman): two regimes, the
  second one re-initialised after the metric update so the step size is
  calibrated against the *final* metric and the *final* trajectory length.
* **Fixed-length leapfrog trajectories**: deterministic cost, keeping gradient
  evaluations far below the 120k/target budget.

Everything runs inside a single JIT-compiled kernel per target (cached across
the harness's repeated ``run_chain`` calls for the same target).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from shared.gates import CountedTarget

# ---------------------------- tunables ----------------------------
N_INIT_BUFFER = 75       # step-size-only warmup iterations before variance collection
N_TERM_BUFFER = 100      # post-metric-update iterations (calibrated at L_SAMPLE)
L_WARMUP = 10            # leapfrog steps during init/collect phases
L_SAMPLE = 16            # leapfrog steps during term phase and sampling
TARGET_ACCEPT = 0.80     # dual-averaging accept-stat target
EPS_INIT = 0.10
USE_DENSE = False        # False: diagonal metric; True: full covariance metric

_DA_GAMMA = 0.05
_DA_T0 = 10.0
_DA_KAPPA = 0.75
_LOG_EPS_LO, _LOG_EPS_HI = -12.0, 6.0

# Compiled-chain cache: key -> (strong ref to target so id() is never reused, fn)
_CACHE: dict[int, tuple[object, Callable[[jax.Array], jax.Array]]] = {}


def _build_chain(
    lp_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    dim: int,
    n_warmup: int,
    n_samples: int,
) -> Callable[[jax.Array], jax.Array]:
    n_stage1 = n_warmup - N_TERM_BUFFER          # init buffer + collect window
    n_init = N_INIT_BUFFER

    # ---------------- metric representation ----------------
    if USE_DENSE:

        def momentum(z, mass):
            # p ~ N(0, M) with M = Sigma^-1 = L^-T L^-1, so p = L^-T z
            p = jax.scipy.linalg.solve_triangular(mass[0], z, lower=True, trans="T")
            return p, 0.5 * jnp.sum(z**2)

        def kinetic(p, mass):
            z = mass[0].T @ p
            return 0.5 * jnp.sum(z**2)

        def drift(p, mass, eps):
            return eps * (mass[1] @ p)

        init_mass = (jnp.eye(dim, dtype=jnp.float64), jnp.eye(dim, dtype=jnp.float64))

        def wf_init():
            return (0.0, jnp.zeros((dim,), jnp.float64), jnp.zeros((dim, dim), jnp.float64))

        def wf_update(wf, q, active):
            n, mean, m2 = wf
            n1 = n + active
            delta = q - mean
            mean1 = mean + active * delta / jnp.maximum(n1, 1.0)
            m2 = m2 + active * jnp.outer(q - mean1, delta)
            return (n1, mean1, m2)

        def finalize_mass(wf):
            n, _, m2 = wf
            n_safe = jnp.maximum(n, 2.0)
            sigma = m2 / (n_safe - 1.0)
            sigma = 0.5 * (sigma + sigma.T)
            sigma = (n_safe / (n_safe + 5.0)) * sigma + (5.0 / (n_safe + 5.0)) * 1e-3 * jnp.eye(
                dim, dtype=sigma.dtype
            )
            sigma = sigma + 1e-6 * jnp.eye(dim, dtype=sigma.dtype)
            achol = jnp.linalg.cholesky(sigma)
            return (achol, sigma)

    else:

        def momentum(z, m_inv):
            p = z / jnp.sqrt(m_inv)
            return p, 0.5 * jnp.sum(m_inv * p**2)

        def kinetic(p, m_inv):
            return 0.5 * jnp.sum(m_inv * p**2)

        def drift(p, m_inv, eps):
            return eps * m_inv * p

        init_mass = jnp.ones((dim,), dtype=jnp.float64)

        def wf_init():
            return (0.0, jnp.zeros((dim,), jnp.float64), jnp.zeros((dim,), jnp.float64))

        def wf_update(wf, q, active):
            n, mean, m2 = wf
            n1 = n + active
            delta = q - mean
            mean1 = mean + active * delta / jnp.maximum(n1, 1.0)
            m2 = m2 + active * (q - mean1) * delta
            return (n1, mean1, m2)

        def finalize_mass(wf):
            n, _, m2 = wf
            n_safe = jnp.maximum(n, 2.0)
            var = m2 / (n_safe - 1.0)
            var = (n_safe / (n_safe + 5.0)) * var + (5.0 / (n_safe + 5.0)) * 1e-3
            return jnp.maximum(var, 1e-8)

    # ---------------- dual averaging ----------------
    def da_init(eps):
        return (0.0, 0.0, jnp.log(eps), jnp.log(10.0 * eps), jnp.log(eps))

    def da_update(state, a_prob):
        m, h_bar, log_eps_bar, mu, log_eps = state
        m1 = m + 1.0
        w = 1.0 / (m1 + _DA_T0)
        h_bar1 = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - a_prob)
        log_eps1 = mu - jnp.sqrt(m1) / _DA_GAMMA * h_bar1
        log_eps1 = jnp.clip(log_eps1, _LOG_EPS_LO, _LOG_EPS_HI)
        eta = m1 ** (-_DA_KAPPA)
        log_eps_bar1 = eta * log_eps1 + (1.0 - eta) * log_eps_bar
        return (m1, h_bar1, log_eps_bar1, mu, log_eps1)

    # ---------------- HMC transition (exact MH) ----------------
    def transition(q, lp, g, eps, mass, key, n_steps):
        k_mom, k_mh = jax.random.split(key)
        z0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        p0, kin0 = momentum(z0, mass)

        def body(i, carry):
            qc, pc, lpc, gc = carry
            p_half = pc + 0.5 * eps * gc
            qn = qc + drift(p_half, mass, eps)
            lpn, gn = lp_grad(qn)
            pn = p_half + 0.5 * eps * gn
            return qn, pn, lpn, gn

        q1, p1, lp1, g1 = jax.lax.fori_loop(0, n_steps, body, (q, p0, lp, g))
        log_a = (lp1 - kinetic(p1, mass)) - (lp - kin0)
        log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_a
        a_prob = jnp.exp(jnp.minimum(log_a, 0.0))
        return (
            jnp.where(accept, q1, q),
            jnp.where(accept, lp1, lp),
            jnp.where(accept, g1, g),
            a_prob,
        )

    # ---------------- warmup stage 1: buffers + metric window ----------------
    def stage1_body(carry, key):
        q, lp, g, wf, da, mass, i = carry
        eps = jnp.exp(da[4])
        q1, lp1, g1, a = transition(q, lp, g, eps, mass, key, L_WARMUP)
        da1 = da_update(da, a)
        active = jnp.where(i >= n_init, 1.0, 0.0)
        wf1 = wf_update(wf, q1, active)
        return (q1, lp1, g1, wf1, da1, mass, i + 1.0), None

    # ---------------- warmup stage 2: step size on final metric ----------------
    def stage2_body(carry, key):
        q, lp, g, da, mass = carry
        eps = jnp.exp(da[4])
        q1, lp1, g1, a = transition(q, lp, g, eps, mass, key, L_SAMPLE)
        da1 = da_update(da, a)
        return (q1, lp1, g1, da1, mass), None

    def sample_body(carry, key):
        q, lp, g, eps, mass = carry
        q1, lp1, g1, _ = transition(q, lp, g, eps, mass, key, L_SAMPLE)
        return (q1, lp1, g1, eps, mass), q1

    def chain(key: jax.Array) -> jax.Array:
        k_init, k_run = jax.random.split(key)
        q0 = 0.2 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        lp0, g0 = lp_grad(q0)
        keys = jax.random.split(k_run, n_warmup + n_samples)

        # Stage 1: step-size adaptation + metric window
        c1 = (q0, lp0, g0, wf_init(), da_init(EPS_INIT), init_mass, 0.0)
        (q1, lp1, g1, wf1, da1, _, _), _ = jax.lax.scan(stage1_body, c1, keys[:n_stage1])

        # Metric update + dual-averaging reset
        mass1 = finalize_mass(wf1)
        eps_reset = jnp.exp(da1[4])
        da2 = da_init(eps_reset)

        # Stage 2: step-size calibration at the sampling trajectory length
        c2 = (q1, lp1, g1, da2, mass1)
        (q2, lp2, g2, da3, _), _ = jax.lax.scan(stage2_body, c2, keys[n_stage1:n_warmup])

        eps_final = jnp.exp(da3[2])

        # Sampling
        c3 = (q2, lp2, g2, eps_final, mass1)
        _, draws = jax.lax.scan(sample_body, c3, keys[n_warmup:])
        return draws

    return chain


def run_chain(
    target: CountedTarget,
    dim: int,
    rng_key: jax.Array,
    n_warmup: int,
    n_samples: int,
) -> jax.Array:
    """Run a single HMC chain and return samples of shape ``(n_samples, dim)``."""
    entry = _CACHE.get(id(target))
    if entry is None or entry[0] is not target:
        fn = jax.jit(lambda key: _build_chain(target.value_and_grad, dim, n_warmup, n_samples)(key))
        # Strong ref keeps `target` alive so id() cannot be recycled onto it.
        _CACHE[id(target)] = (target, fn)
        entry = (target, fn)
    return entry[1](rng_key)
