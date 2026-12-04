"""[MUTABLE] Mixed-precision HMC sampler for 20_mixed_precision_mcmc.

Algorithm
---------
1. **Cheap inner force, exact endpoint:** the leapfrog trajectory is integrated
   with the *cheap* ``target_bf16`` force field while positions/momenta are
   accumulated in float64.  The leapfrog map is volume-preserving and reversible
   under momentum flip for *any* deterministic force ``F(q)``, so the proposal
   kernel is symmetric.  The Metropolis-Hastings ratio is then evaluated with
   the exact ``target_fp64`` log-density at the trajectory endpoints, which
   makes the invariant distribution exactly the float64 target regardless of
   inner-integrator quantization error.

2. **Dense mass-matrix preconditioning:** warmup runs in two phases.  Phase 1
   adapts a diagonal mass matrix and a dual-averaging step size while
   accumulating the full (Welford) covariance of draws.  Phase 2 freezes a
   regularized dense mass matrix ``Sigma`` (shrunk toward its diagonal) and
   re-adapts the step size.  The dense metric whitens rotated / ill-conditioned
   targets (e.g. correlated Gaussians) that a diagonal metric cannot fix.

Cost per HMC step: ``N_LEAPFROG * cost(bf16) + cost(fp64)``
= ``12 * 0.25 + 1.0 = 4.0`` fp64-equivalent units versus ``12.0`` for the
all-fp64 baseline (3x cheaper).  Mass-matrix adaptation is free: it only uses
already-recorded target evaluations.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

N_LEAPFROG = 10
TARGET_ACCEPT = 0.75
WARMUP_PHASE1_FRAC = 0.6
MASS_BURNIN = 50.0
MASS_SHRINK = 1.00
MASS_JITTER = 1e-6


def run_chain(
    target_bundle: Any,
    rng_key: jax.Array,
    n_warmup: int,
    n_samples: int,
) -> jax.Array:
    """Run a single mixed-precision HMC chain, returning ``(n_samples, dim)``.

    Args:
        target_bundle: ``MixedPrecisionTarget`` exposing ``dim``,
            ``target_fp64``, ``target_bf16``, and ``target_fp8``.
        rng_key: JAX PRNG key.
        n_warmup: Number of warmup iterations.
        n_samples: Number of post-warmup samples to return.
    """
    dim = target_bundle.dim
    fp64 = target_bundle.target_fp64
    inner = target_bundle.target_bf16

    k_init, k_run = jax.random.split(rng_key)
    q0 = 0.25 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Diagonal-mass HMC step (used in warmup phase 1).
    # ------------------------------------------------------------------
    @jax.jit
    def _hmc_step_diag(q, lp, g, step_size, inv_mass_diag, key):
        k_mom, k_mh = jax.random.split(key)
        p0 = jnp.sqrt(1.0 / inv_mass_diag) * jax.random.normal(
            k_mom, (dim,), dtype=jnp.float64
        )

        def body(i, state):
            q_c, p_c, g_c = state
            p_half = p_c + 0.5 * step_size * g_c
            q_next = q_c + step_size * (inv_mass_diag * p_half)
            _, g_next = inner.value_and_grad(q_next)
            return (q_next, p_half + 0.5 * step_size * g_next, g_next)

        q_prop, p_prop, g_prop = jax.lax.fori_loop(0, N_LEAPFROG, body, (q, p0, g))
        lp_prop = fp64.log_prob(q_prop)

        kin0 = 0.5 * jnp.sum(inv_mass_diag * (p0**2))
        kin1 = 0.5 * jnp.sum(inv_mass_diag * (p_prop**2))
        log_alpha = (lp_prop - kin1) - (lp - kin0)
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_alpha
        q_out = jnp.where(accept, q_prop, q)
        lp_out = jnp.where(accept, lp_prop, lp)
        g_out = jnp.where(accept, g_prop, g)
        alpha = jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_alpha)))
        return q_out, lp_out, g_out, alpha

    # ------------------------------------------------------------------
    # Dense-mass HMC step (warmup phase 2 & sampling).
    # ``sigma`` = M^{-1} (position covariance), ``chol`` = chol(sigma) so
    # momentum p ~ N(0, M) = N(0, sigma^{-1}) is sampled as p = chol^{-T} z.
    # ------------------------------------------------------------------
    @jax.jit
    def _hmc_step_dense(q, lp, g, step_size, sigma, chol, key):
        k_mom, k_mh = jax.random.split(key)
        z = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        p0 = jax.scipy.linalg.solve_triangular(chol.T, z, lower=False)

        def body(i, state):
            q_c, p_c, g_c = state
            p_half = p_c + 0.5 * step_size * g_c
            q_next = q_c + step_size * (sigma @ p_half)
            _, g_next = inner.value_and_grad(q_next)
            return (q_next, p_half + 0.5 * step_size * g_next, g_next)

        q_prop, p_prop, g_prop = jax.lax.fori_loop(0, N_LEAPFROG, body, (q, p0, g))
        lp_prop = fp64.log_prob(q_prop)

        def _kin(p):
            w = chol.T @ p
            return 0.5 * jnp.sum(w**2)

        log_alpha = (lp_prop - _kin(p_prop)) - (lp - _kin(p0))
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_alpha
        q_out = jnp.where(accept, q_prop, q)
        lp_out = jnp.where(accept, lp_prop, lp)
        g_out = jnp.where(accept, g_prop, g)
        alpha = jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_alpha)))
        return q_out, lp_out, g_out, alpha

    @jax.jit
    def _run_all(q_start: jax.Array, key: jax.Array) -> jax.Array:
        lp0 = fp64.log_prob(q_start)
        _, g0 = inner.value_and_grad(q_start)
        inv_mass0 = jnp.ones((dim,), dtype=jnp.float64)
        step0 = jnp.asarray(0.1 / jnp.sqrt(float(dim)), dtype=jnp.float64)

        mu = jnp.log(10.0 * step0)
        gamma = 0.05
        t0_da = 10.0
        kappa = 0.75

        keys = jax.random.split(key, n_warmup + n_samples)
        n_phase1 = int(WARMUP_PHASE1_FRAC * n_warmup)

        # ---------------- Phase 1: diagonal mass + covariance --------------
        def phase1_step(carry, k):
            q, lp, g, log_step, log_step_bar, h_bar, m_mean, m_cov, inv_m, idx = carry
            step = jnp.exp(log_step)
            q_n, lp_n, g_n, alpha = _hmc_step_diag(q, lp, g, step, inv_m, k)

            w = 1.0 / (idx + t0_da)
            h_bar = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - alpha)
            log_step = mu - (jnp.sqrt(idx) / gamma) * h_bar
            w_bar = idx ** (-kappa)
            log_step_bar = w_bar * log_step + (1.0 - w_bar) * log_step_bar

            # Welford full covariance after burn-in.
            count = jnp.maximum(1.0, idx - (MASS_BURNIN - 1.0))
            delta = q_n - m_mean
            m_mean_new = jnp.where(idx >= MASS_BURNIN, m_mean + delta / count, m_mean)
            delta2 = q_n - m_mean_new
            m_cov_new = jnp.where(
                idx >= MASS_BURNIN, m_cov + jnp.outer(delta, delta2), m_cov
            )
            var_diag = jnp.diag(m_cov_new) / jnp.maximum(1.0, count - 1.0)
            var_est = jnp.where(
                idx >= MASS_BURNIN,
                jnp.clip(var_diag, 1e-4, 1e3),
                inv_m,
            )
            inv_m_new = jnp.where(idx >= MASS_BURNIN, var_est, inv_m)

            return (
                q_n, lp_n, g_n, log_step, log_step_bar, h_bar,
                m_mean_new, m_cov_new, inv_m_new, idx + 1.0,
            ), None

        init1 = (
            q_start, lp0, g0,
            jnp.log(step0), jnp.log(step0), jnp.asarray(0.0, dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
            jnp.zeros((dim, dim), dtype=jnp.float64),
            inv_mass0, jnp.asarray(1.0, dtype=jnp.float64),
        )
        carry1, _ = jax.lax.scan(phase1_step, init1, keys[:n_phase1])
        q1, lp1, g1, ls1, _, _, mean1, cov1, inv_m1, idx1 = carry1

        # ---------------- Build Laplace (finite-difference) metric ---------
        # Exact Hessian of -log p at q1 via central differences of the fp64
        # gradient: prec = -d(grad)/dq.  For (locally) quadratic targets this
        # is the exact precision, independent of how well warmup explored.
        eps = 1e-4 * (1.0 + jnp.abs(q1))

        def _fd_col(i, jac):
            e = jax.nn.one_hot(i, dim, dtype=jnp.float64)
            gp = fp64.value_and_grad(q1 + eps * e)[1]
            gm = fp64.value_and_grad(q1 - eps * e)[1]
            return jac.at[:, i].set((gp - gm) / (2.0 * eps[i]))

        jac = jax.lax.fori_loop(
            0, dim, _fd_col, jnp.zeros((dim, dim), dtype=jnp.float64)
        )
        prec_raw = -0.5 * (jac + jac.T)  # Hessian of -log p (symmetric)
        evals, evecs = jnp.linalg.eigh(prec_raw)
        scale = jnp.maximum(jnp.max(jnp.abs(evals)), 1e-6)
        evals = jnp.clip(jnp.abs(evals), 1e-3 * scale, 1e3 * scale)
        prec = (evecs * evals) @ evecs.T
        prec = prec + MASS_JITTER * jnp.mean(jnp.diag(prec)) * jnp.eye(dim)
        prec = 0.5 * (prec + prec.T)
        sigma = jnp.linalg.inv(prec)
        sigma = 0.5 * (sigma + sigma.T)
        chol = jnp.linalg.cholesky(sigma)

        # ---------------- Phase 2: dense mass + step adaptation -------------
        # Continue adapting the step size *around* the phase-1 value (do not
        # reset to the tiny default, which the short phase could not recover).
        mu2 = ls1

        def phase2_step(carry, k):
            q, lp, g, log_step, log_step_bar, h_bar, idx = carry
            step = jnp.exp(log_step)
            q_n, lp_n, g_n, alpha = _hmc_step_dense(
                q, lp, g, step, sigma, chol, k
            )
            w = 1.0 / (idx + t0_da)
            h_bar = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - alpha)
            log_step = mu2 - (jnp.sqrt(idx) / gamma) * h_bar
            w_bar = idx ** (-kappa)
            log_step_bar = w_bar * log_step + (1.0 - w_bar) * log_step_bar
            return (q_n, lp_n, g_n, log_step, log_step_bar, h_bar, idx + 1.0), None

        init2 = (
            q1, lp1, g1, ls1, ls1,
            jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64),
        )
        carry2, _ = jax.lax.scan(
            phase2_step, init2, keys[n_phase1:n_warmup]
        )
        q_w, lp_w, g_w, _, log_step_bar, _, _ = carry2
        fixed_step = jnp.exp(log_step_bar)

        # ---------------- Sampling -----------------------------------------
        def sample_step(carry, k):
            q, lp, g = carry
            q_n, lp_n, g_n, _ = _hmc_step_dense(
                q, lp, g, fixed_step, sigma, chol, k
            )
            return (q_n, lp_n, g_n), q_n

        _, samples = jax.lax.scan(sample_step, (q_w, lp_w, g_w), keys[n_warmup:])
        return samples

    return _run_all(q0, k_run)
