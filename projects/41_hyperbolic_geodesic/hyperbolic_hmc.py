"""[MUTABLE] Hyperbolic / geometric HMC sampler for 41_hyperbolic_geodesic.

Adaptive HMC on a **learned hyperbolic-scale warp** of the target, with exact
Metropolis-Hastings detailed balance:

* **Hyperbolic-scale diffeomorphism** (learned during warmup, target-agnostic):
  hierarchical funnels induce constant negative curvature because a location
  coordinate's scale is log-coupled to upstream scale coordinates,
  ``Var(x_i | x_{<i}) ~ exp(2 w_i . x_{<i})``.  We fit ``w`` online from warmup
  draws (per-coordinate ridge regression of ``log x_i^2`` on standardised
  predecessors, R^2-gated) and define the lower-triangular diffeomorphism
  ``u_i = x_i * exp(-w_i . x_{<i})``.  Its log-Jacobian is exact and analytic:
  ``log|det dx/du| = s(u) = sum_i w_i . x_{<i}(u)``, so the warped density is
  ``lp_u(u) = lp_x(x(u)) + s(u)``.  For a funnel this straightens the
  exponential scale bands into a flat chart where HMC mixes freely.
* **Dual-averaging step size** (Nesterov / Hoffman-Gelman), re-initialised
  after the warp/metric update and calibrated at the sampling trajectory length.
* **Diagonal metric adaptation** in the warped chart, computed from the
  *exactly transformed* warmup draws (no extra target evaluations).
* **Fixed-length leapfrog trajectories**: deterministic cost, keeping gradient
  evaluations far below the 120k/target budget.

All target log-density evaluations flow through ``CountedTarget``; the warp and
its Jacobian are analytic JAX on our own coordinates (never applied around
target calls).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from shared.gates import CountedTarget

# ---------------------------- tunables ----------------------------
N_INIT_BUFFER = 75       # step-size-only warmup iterations before draw collection
N_MID_UPDATE = 150       # mid-stage-1 metric update iteration (better stage-1 mixing)
N_TERM_BUFFER = 100      # post-warp iterations (step size calibrated at L_SAMPLE)
L_WARMUP = 16            # leapfrog steps during stage-1 (warp learning) phase
L_SAMPLE = 6             # leapfrog steps during term phase and sampling
TARGET_ACCEPT = 0.85     # dual-averaging accept-stat target
EPS_INIT = 0.10

# warp-learning hyperparameters (single-anchor log-scale coupling per coordinate)
WARP_R2_LO = 0.05        # shrinkage gate: no warp below this R^2
WARP_R2_HI = 0.30        # full warp at or above this R^2
WARP_BETA_CLIP = 2.0     # bound on regression coefficients (exponent safety)
WARP_SAFETY = 0.85       # scale-down factor: undershoot beats overshoot
W_W_MAX = 0.45           # cap below the critical 0.5 overshoot of scale couplings

_DA_GAMMA = 0.05
_DA_T0 = 10.0
_DA_KAPPA = 0.75
_LOG_EPS_LO, _LOG_EPS_HI = -12.0, 6.0

import os as _os
_DBG = _os.environ.get("HMC_DEBUG", "") == "1"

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
    n_collect = n_stage1 - n_init

    # ---------------- metric representation ----------------
    def momentum(z, m_inv):
        p = z / jnp.sqrt(m_inv)
        return p, 0.5 * jnp.sum(m_inv * p**2)

    def kinetic(p, m_inv):
        return 0.5 * jnp.sum(m_inv * p**2)

    def drift(p, m_inv, eps):
        return eps * m_inv * p

    init_mass = jnp.ones((dim,), dtype=jnp.float64)

    def wf_init():
        return (0.0, jnp.zeros((dim,), dtype=jnp.float64), jnp.zeros((dim,), dtype=jnp.float64))

    def wf_update(wf, q, active):
        n, mean, m2 = wf
        n1 = n + active
        delta = q - mean
        mean1 = mean + active * delta / jnp.maximum(n1, 1.0)
        m2 = m2 + active * (q - mean1) * delta
        return (n1, mean1, m2)

    def finalize_mass(wf):
        """Regularised diagonal metric (Stan-style shrinkage toward 1e-3)."""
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
    def transition(logp_fn, q, lp, g, eps, mass, key, n_steps):
        k_mom, k_mh = jax.random.split(key)
        z0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        p0, kin0 = momentum(z0, mass)

        def body(i, carry):
            qc, pc, lpc, gc = carry
            p_half = pc + 0.5 * eps * gc
            qn = qc + drift(p_half, mass, eps)
            lpn, gn = logp_fn(qn)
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

    # ---------------- warp learning (single-anchor, lower-triangular) ----------------
    def learn_warp(buf: jax.Array) -> jax.Array:
        """Fit w from draws (n_collect, dim); w[i, j] nonzero only for j < i.

        For each coordinate i we fit the univariate log-scale coupling against
        its single best predecessor anchor j* = argmax_j corr(log x_i^2, x_j):
        ``Var(x_i | x_j) ~ exp(2 beta x_j)`` -> warp ``u_i = x_i exp(-beta x_j)``.
        Restricting to one anchor avoids collinear proxy couplings (all
        ``log |x_i|`` share the funnel's latent scale) and keeps the exponent
        bounded.  R^2-gated shrinkage zeroes rows without real structure.
        """
        mean_x = jnp.mean(buf, axis=0)
        sd_x = jnp.std(buf, axis=0) + 1e-8
        zeta = (buf - mean_x) / sd_x                                   # (n, dim)
        var_x = jnp.var(buf, axis=0)
        y_all = jnp.log(buf**2 + var_x * 1e-6 + 1e-12)                 # log second moment
        mean_y = jnp.mean(y_all, axis=0)
        sd_y = jnp.std(y_all, axis=0) + 1e-8
        y_hat = (y_all - mean_y) / sd_y                                # standardised

        # correlation matrix between standardised predictors and log-moments
        corr = (zeta.T @ y_hat) / zeta.shape[0]                        # (dim, dim)
        r2 = corr**2                                                   # univariate R^2

        rows = [jnp.zeros((dim,), dtype=buf.dtype)]
        for i in range(1, dim):
            # best anchor among predecessors
            r2_row = r2[:i, i]
            j_star = jnp.argmax(r2_row)
            r2_star = r2_row[j_star]
            slope = corr[j_star, i] * sd_y[i] / sd_x[j_star]           # in x-scale
            shrink = jnp.clip((r2_star - WARP_R2_LO) / (WARP_R2_HI - WARP_R2_LO), 0.0, 1.0)
            beta = jnp.clip(slope, -WARP_BETA_CLIP, WARP_BETA_CLIP) * WARP_SAFETY
            row = jnp.zeros((dim,), dtype=buf.dtype)
            rows.append(row.at[j_star].set(jnp.clip(0.5 * shrink * beta, -W_W_MAX, W_W_MAX)))
        return jnp.stack(rows, axis=0)

    # ---------------- warp maps (analytic, exact) ----------------
    def _x_and_s(u, w):
        """Inverse diffeomorphism: u -> x, plus s(u) = log|det dx/du| (exact)."""

        def body(i, carry):
            x, s = carry
            coeff = jnp.dot(w[i], x)               # w[i] is zero for j >= i
            xi = u[i] * jnp.exp(coeff)
            s = s + coeff
            x = x.at[i].set(xi)
            return x, s

        x0 = jnp.zeros((dim,), dtype=u.dtype)
        x, s = jax.lax.fori_loop(0, dim, body, (x0, 0.0))
        return x, s

    def _u_forward(x, w):
        """Forward diffeomorphism: x -> u (used to enter the warped chart)."""

        def body(i, carry):
            u, s = carry
            coeff = jnp.dot(w[i], x)               # w[i] is zero for j >= i
            ui = x[i] * jnp.exp(-coeff)
            s = s + coeff
            u = u.at[i].set(ui)
            return u, s

        u0 = jnp.zeros((dim,), dtype=x.dtype)
        u, s = jax.lax.fori_loop(0, dim, body, (u0, 0.0))
        return u, s

    def make_warped_logp(w):
        jac_fn = jax.jacfwd(lambda uu: _x_and_s(uu, w))

        def warped_logp(u):
            x, s = _x_and_s(u, w)
            jac_x, grad_s = jac_fn(u)
            lp_x, g_x = lp_grad(x)                 # counted: 1 evaluation
            lp_u = lp_x + s                        # exact log|det dx/du| correction
            g_u = jac_x.T @ g_x + grad_s
            return lp_u, g_u

        return warped_logp

    def warp_draws(draws, w):
        """Map (n, dim) u-draws back to x-space exactly (pure function)."""
        return jax.vmap(lambda uu: _x_and_s(uu, w)[0])(draws)

    def forward_draws(draws, w):
        """Map (n, dim) x-draws into the warped chart (pure function)."""
        return jax.vmap(lambda xx: _u_forward(xx, w)[0])(draws)

    # ---------------- warmup stage 1: x-space, learn the warp ----------------
    def stage1_body(carry, key):
        q, lp, g, da, wf, mass, buf, i = carry
        eps = jnp.exp(da[4])
        q1, lp1, g1, a = transition(lp_grad, q, lp, g, eps, mass, key, L_WARMUP)
        da1 = da_update(da, a)
        wf1 = wf_update(wf, q1, jnp.where(i >= n_init, 1.0, 0.0))
        # mid-stage-1 metric refresh from the first collection window
        mass1 = jnp.where(i == N_MID_UPDATE, finalize_mass(wf1), mass)
        idx = jnp.clip(i - n_init, 0, n_collect - 1).astype(jnp.int32)
        buf_new = buf.at[idx].set(q1)
        buf1 = jnp.where(i >= n_init, buf_new, buf)
        return (q1, lp1, g1, da1, wf1, mass1, buf1, i + 1.0), None

    # ---------------- warmup stage 2 / sampling in u-space ----------------

    def chain(key: jax.Array) -> jax.Array:
        k_init, k_run = jax.random.split(key)
        q0 = 0.2 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        lp0, g0 = lp_grad(q0)
        keys = jax.random.split(k_run, n_warmup + n_samples)

        # Stage 1: x-space warmup (metric refresh mid-window) + warp-learning draws
        buf0 = jnp.zeros((n_collect, dim), dtype=jnp.float64)
        c1 = (q0, lp0, g0, da_init(EPS_INIT), wf_init(), init_mass, buf0, 0.0)
        (q1, lp1, g1, da1, _, _, buf, _), _ = jax.lax.scan(stage1_body, c1, keys[:n_stage1])

        # Learn warp; transform draws exactly to u-space; metric there
        w = learn_warp(buf)
        warped_logp = make_warped_logp(w)
        u_buf = forward_draws(buf, w)
        var_u = jnp.var(u_buf, axis=0)
        m_inv = finalize_mass((jnp.asarray(u_buf.shape[0], dtype=jnp.float64),
                               jnp.zeros((dim,), dtype=jnp.float64),
                               var_u * (u_buf.shape[0] - 1)))
        m_inv = jnp.maximum(m_inv, 1e-8)

        if _DBG:
            jax.debug.print("[chain] w0={w0} m_inv={mi} ustd={us}",
                            w0=w[1, 0], mi=m_inv[0], us=jnp.std(u_buf, axis=0)[1])

        def stage2_body(carry, key):
            q, lp, g, da, mass = carry
            eps = jnp.exp(da[4])
            q1, lp1, g1, a = transition(warped_logp, q, lp, g, eps, mass, key, L_SAMPLE)
            da1 = da_update(da, a)
            return (q1, lp1, g1, da1, mass), None

        def sample_body(carry, key):
            q, lp, g, eps, mass = carry
            q1, lp1, g1, _ = transition(warped_logp, q, lp, g, eps, mass, key, L_SAMPLE)
            return (q1, lp1, g1, eps, mass), q1

        # Enter the warped chart consistently: map the stage-1 position through
        # the forward diffeomorphism and evaluate the warped density there.
        u_start, _ = _u_forward(q1, w)
        lp_start, g_start = warped_logp(u_start)

        # Stage 2: recalibrate step size in u-space at the sampling length
        eps_reset = jnp.exp(da1[4])
        c2 = (u_start, lp_start, g_start, da_init(eps_reset), m_inv)
        (q2, lp2, g2, da3, _), _ = jax.lax.scan(stage2_body, c2, keys[n_stage1:n_warmup])
        eps_final = jnp.exp(da3[2])

        if _DBG:
            jax.debug.print("[chain] eps_reset={er} eps_final={ef} lp_start={lp}",
                            er=eps_reset, ef=eps_final, lp=lp_start)

        # Sampling in u-space, then exact map back to x-space
        c3 = (q2, lp2, g2, eps_final, m_inv)
        _, u_draws = jax.lax.scan(sample_body, c3, keys[n_warmup:])

        if _DBG:
            jax.debug.print(
                "[samp] u2_0={u20} ustd0={us0} ustd1={us1} xstd0={xs0} xstd1={xs1} lp2={lp}",
                u20=q2[0], us0=jnp.std(u_draws, axis=0)[0], us1=jnp.std(u_draws, axis=0)[1],
                xs0=jnp.std(warp_draws(u_draws, w), axis=0)[0],
                xs1=jnp.std(warp_draws(u_draws, w), axis=0)[1], lp=lp2,
            )
        return warp_draws(u_draws, w)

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
