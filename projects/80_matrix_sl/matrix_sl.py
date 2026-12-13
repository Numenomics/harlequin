"""[MUTABLE] Matrix-Controlled Stochastic Localization with Exact Girsanov Weights.

Implements finite-horizon Matrix-Controlled Stochastic Localization (SL) with
exact discrete-time path-space Radon-Nikodym (Girsanov) weights:

1. Tractable defensive prior `p_0`:
   Starts `N` particles from an isotropic heavy-tailed multivariate Student-t
   prior `p_0(x) = t_nu(0, sigma_0^2 I_d)` so initial particles span separated
   modes and heavy tails without mode-search bias.
2. Cross-Ensemble Online Matrix Control `C_k`:
   Splits the `N` particles into two independent halves (A and B) so that
   Half A's covariance control matrix `C_k^(A)` is adapted purely from Half B's
   weighted ensemble covariance (and vice versa). This eliminates
   self-conditioning bias in the discrete-time Girsanov weights while still
   aligning `C_k` online with multimodal separation axes (global covariance at
   early `beta`) and local intra-mode curvature (nearest-neighbor covariance at
   late `beta`).
3. Exact Discrete-Time Girsanov / Path-Space Radon-Nikodym Weights:
   Every step advances `X_{k+1} = X_k + b_k(X_k) + sqrt(eta_k) L_k xi_k`
   (using exact `L_k @ xi_k` so noise covariance is `eta_k C_k`) and accumulates
       delta_k = log gamma_{k+1}(X_{k+1}) - log gamma_k(X_k)
                 + 0.5 * (||xi_k||^2 - ||eps_rev_k||^2)
   where `eps_rev_k` is the whitened reverse-time residual. After intermediate
   adaptive resampling, an exact MH-corrected matrix-controlled MALA sweep
   (with `+0.5 * (||xi||^2 - ||eps_rev||^2)` proposal ratio) refreshes particle
   diversity.
4. Genuine Path-Space Weights:
   Adaptive resampling runs only within each half on intermediate steps when
   `ESS < ESS_RESAMPLE_FRAC * (N/2)` and never on the final step, returning
   genuine un-faked path-space `log_w` and unbiased `log_z_hat`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget

# Generic algorithm constants (no target-specific tuning)
PRIOR_STD = 3.0
PRIOR_DF = 5.0
N_STEPS = 56
BETA_POWER = 1.8
ESS_RESAMPLE_FRAC = 0.45
BASE_ETA = 0.18
MAX_DRIFT = 2.0
EIG_FLOOR_FRAC = 1e-3
EIG_MIN = 1e-4
EIG_MAX = 25.0


@jax.jit
def _student_t_logpdf_and_grad(
    x: jax.Array,
    scale: float = PRIOR_STD,
    df: float = PRIOR_DF,
) -> tuple[jax.Array, jax.Array]:
    """Exact log-density and gradient of isotropic Student-t(df, 0, scale^2 I_d)."""
    dim = x.shape[-1]
    inv_var = 1.0 / (scale * scale)
    quad = jnp.sum(x * x, axis=-1) * inv_var
    log_norm = (
        jax.scipy.special.gammaln(0.5 * (df + dim))
        - jax.scipy.special.gammaln(0.5 * df)
        - 0.5 * dim * jnp.log(df * jnp.pi * scale * scale)
    )
    lp = log_norm - 0.5 * (df + dim) * jnp.log1p(quad / df)
    coef = ((df + dim) / df) * inv_var / (1.0 + quad / df)
    grad = -coef[:, None] * x
    return lp, grad


@jax.jit
def _systematic_resample(log_w: jax.Array, key: jax.Array) -> jax.Array:
    """Systematic resampling from normalized log-weights."""
    n = log_w.shape[0]
    w = jnp.exp(log_w - jax.scipy.special.logsumexp(log_w))
    cdf = jnp.cumsum(w)
    cdf = cdf / jnp.maximum(cdf[-1], 1e-30)
    u = (jnp.arange(n, dtype=jnp.float64) + jax.random.uniform(key, (), dtype=jnp.float64)) / n
    return jnp.clip(jnp.searchsorted(cdf, u), 0, n - 1)


def _adapt_control_matrix_impl(
    x: jax.Array,
    log_w: jax.Array,
    beta: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Adapt SPD control matrix C_k from global and local ensemble covariances."""
    n, dim = x.shape
    w = jnp.exp(log_w - jax.scipy.special.logsumexp(log_w))
    mean = jnp.sum(w[:, None] * x, axis=0)
    centered = x - mean[None, :]
    cov_glob = (centered * w[:, None]).T @ centered

    # Local intra-mode covariance via nearest-neighbor pairs
    sq_norms = jnp.sum(x * x, axis=1)
    dists2 = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (x @ x.T)
    dists2 = dists2 + jnp.eye(n, dtype=jnp.float64) * 1e18
    nn_idx = jnp.argmin(dists2, axis=1)
    diffs = x - x[nn_idx]
    cov_loc = 0.5 * ((diffs * w[:, None]).T @ diffs)

    blend = jnp.clip(beta**1.5, 0.0, 0.85)
    cov_raw = (1.0 - blend) * cov_glob + blend * cov_loc
    iso = (jnp.trace(cov_raw) / float(dim)) * jnp.eye(dim, dtype=jnp.float64)
    cov_sym = 0.9 * (0.5 * (cov_raw + cov_raw.T)) + 0.1 * iso

    evals, evecs = jnp.linalg.eigh(cov_sym)
    max_eig = jnp.maximum(jnp.max(evals), 1e-4)
    floor = jnp.maximum(EIG_FLOOR_FRAC * max_eig, EIG_MIN)
    evals_clipped = jnp.clip(evals, floor, EIG_MAX)
    cov_c = (evecs * evals_clipped[None, :]) @ evecs.T
    cov_c = 0.5 * (cov_c + cov_c.T)
    chol_c = jnp.linalg.cholesky(cov_c)
    invchol_c = jnp.linalg.inv(chol_c)
    return cov_c, chol_c, invchol_c


def _capped_drift(
    grad: jax.Array,
    cov_c: jax.Array,
    invchol_c: jax.Array,
    eta: jax.Array,
) -> jax.Array:
    """Compute trust-region-capped preconditioned drift `0.5 * eta * C @ grad`."""
    drift = 0.5 * eta * (grad @ cov_c.T)
    whitened = drift @ invchol_c.T
    w_norm = jnp.sqrt(jnp.sum(whitened * whitened, axis=1, keepdims=True) + 1e-24)
    scale = jnp.minimum(1.0, (MAX_DRIFT * jnp.sqrt(eta)) / w_norm)
    return drift * scale


@jax.jit
def _propose_sl_step(
    x: jax.Array,
    g_t: jax.Array,
    g_0: jax.Array,
    log_w_a: jax.Array,
    log_w_b: jax.Array,
    beta_prev: jax.Array,
    beta_next: jax.Array,
    eta: jax.Array,
    key_step: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cross-adapt C_k^(A), C_k^(B) and propose one controlled SL step for both halves."""
    n_a = log_w_a.shape[0]
    x_a, x_b = x[:n_a], x[n_a:]
    g_t_a, g_t_b = g_t[:n_a], g_t[n_a:]
    g_0_a, g_0_b = g_0[:n_a], g_0[n_a:]

    cov_a, chol_a, invchol_a = _adapt_control_matrix_impl(x_b, log_w_b, beta_prev)
    cov_b, chol_b, invchol_b = _adapt_control_matrix_impl(x_a, log_w_a, beta_prev)

    grad_a = (1.0 - beta_next) * g_0_a + beta_next * g_t_a
    grad_b = (1.0 - beta_next) * g_0_b + beta_next * g_t_b
    mean_f_a = x_a + _capped_drift(grad_a, cov_a, invchol_a, eta)
    mean_f_b = x_b + _capped_drift(grad_b, cov_b, invchol_b, eta)

    xi_all = jax.random.normal(key_step, x.shape, dtype=jnp.float64)
    xi_a, xi_b = xi_all[:n_a], xi_all[n_a:]
    x_next_a = mean_f_a + jnp.sqrt(eta) * jnp.einsum("ij,nj->ni", chol_a, xi_a)
    x_next_b = mean_f_b + jnp.sqrt(eta) * jnp.einsum("ij,nj->ni", chol_b, xi_b)
    x_next = jnp.concatenate([x_next_a, x_next_b], axis=0)
    return x_next, xi_all, cov_a, chol_a, invchol_a, cov_b, chol_b, invchol_b


@jax.jit
def _girsanov_weights_halves(
    x: jax.Array,
    lp_t: jax.Array,
    lp_0: jax.Array,
    x_next: jax.Array,
    lp_t_next: jax.Array,
    g_t_next: jax.Array,
    lp_0_next: jax.Array,
    g_0_next: jax.Array,
    xi_all: jax.Array,
    beta_prev: jax.Array,
    beta_next: jax.Array,
    cov_a: jax.Array,
    invchol_a: jax.Array,
    cov_b: jax.Array,
    invchol_b: jax.Array,
    eta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact discrete-time Girsanov log-weight increments for both halves."""
    n_a = x.shape[0] // 2

    def _one_half(x_h, lpt_h, lp0_h, xn_h, lptn_h, gtn_h, lp0n_h, g0n_h, xi_h, cov_h, inv_h):
        grad_prev_at_next = (1.0 - beta_prev) * g0n_h + beta_prev * gtn_h
        mean_r = xn_h + _capped_drift(grad_prev_at_next, cov_h, inv_h, eta)
        eps_rev = jnp.einsum("ij,nj->ni", inv_h, x_h - mean_r) / jnp.sqrt(eta)
        log_gamma_prev = (1.0 - beta_prev) * lp0_h + beta_prev * lpt_h
        log_gamma_next = (1.0 - beta_next) * lp0n_h + beta_next * lptn_h
        log_ratio_kernel = 0.5 * (jnp.sum(xi_h * xi_h, axis=1) - jnp.sum(eps_rev * eps_rev, axis=1))
        delta_lw = (log_gamma_next - log_gamma_prev) + log_ratio_kernel
        finite_mask = jnp.isfinite(delta_lw) & jnp.all(jnp.isfinite(xn_h), axis=1)
        return jnp.where(finite_mask, delta_lw, -1e30)

    delta_a = _one_half(
        x[:n_a], lp_t[:n_a], lp_0[:n_a],
        x_next[:n_a], lp_t_next[:n_a], g_t_next[:n_a], lp_0_next[:n_a], g_0_next[:n_a],
        xi_all[:n_a], cov_a, invchol_a,
    )
    delta_b = _one_half(
        x[n_a:], lp_t[n_a:], lp_0[n_a:],
        x_next[n_a:], lp_t_next[n_a:], g_t_next[n_a:], lp_0_next[n_a:], g_0_next[n_a:],
        xi_all[n_a:], cov_b, invchol_b,
    )
    return delta_a, delta_b


@jax.jit
def _propose_mh_halves(
    x: jax.Array,
    g_t: jax.Array,
    g_0: jax.Array,
    beta: jax.Array,
    cov_a: jax.Array,
    chol_a: jax.Array,
    invchol_a: jax.Array,
    cov_b: jax.Array,
    chol_b: jax.Array,
    invchol_b: jax.Array,
    eta_mh: jax.Array,
    key_prop: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Propose one matrix-preconditioned MALA rejuvenation step for both halves."""
    n_a = x.shape[0] // 2
    grad_a = (1.0 - beta) * g_0[:n_a] + beta * g_t[:n_a]
    grad_b = (1.0 - beta) * g_0[n_a:] + beta * g_t[n_a:]
    mf_a = x[:n_a] + _capped_drift(grad_a, cov_a, invchol_a, eta_mh)
    mf_b = x[n_a:] + _capped_drift(grad_b, cov_b, invchol_b, eta_mh)
    xi_mh = jax.random.normal(key_prop, x.shape, dtype=jnp.float64)
    xp_a = mf_a + jnp.sqrt(eta_mh) * jnp.einsum("ij,nj->ni", chol_a, xi_mh[:n_a])
    xp_b = mf_b + jnp.sqrt(eta_mh) * jnp.einsum("ij,nj->ni", chol_b, xi_mh[n_a:])
    return jnp.concatenate([xp_a, xp_b], axis=0), xi_mh


@jax.jit
def _accept_mh_halves(
    x: jax.Array,
    lp_t: jax.Array,
    g_t: jax.Array,
    lp_0: jax.Array,
    g_0: jax.Array,
    x_prop: jax.Array,
    lp_t_p: jax.Array,
    g_t_p: jax.Array,
    lp_0_p: jax.Array,
    g_0_p: jax.Array,
    xi_mh: jax.Array,
    beta: jax.Array,
    cov_a: jax.Array,
    invchol_a: jax.Array,
    cov_b: jax.Array,
    invchol_b: jax.Array,
    eta_mh: jax.Array,
    key_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact MH acceptance for both halves with +0.5 * (||xi||^2 - ||eps_rev||^2)."""
    n_a = x.shape[0] // 2
    k_a, k_b = jax.random.split(key_acc)

    def _one_half(x_h, lpt_h, gt_h, lp0_h, g0_h, xp_h, lptp_h, gtp_h, lp0p_h, g0p_h, xi_h, cov_h, inv_h, k_h):
        grad_p = (1.0 - beta) * g0p_h + beta * gtp_h
        mean_r = xp_h + _capped_drift(grad_p, cov_h, inv_h, eta_mh)
        eps_rev = jnp.einsum("ij,nj->ni", inv_h, x_h - mean_r) / jnp.sqrt(eta_mh)
        log_gamma_cur = (1.0 - beta) * lp0_h + beta * lpt_h
        log_gamma_prop = (1.0 - beta) * lp0p_h + beta * lptp_h
        log_acc = (log_gamma_prop - log_gamma_cur) + 0.5 * (
            jnp.sum(xi_h * xi_h, axis=1) - jnp.sum(eps_rev * eps_rev, axis=1)
        )
        valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(xp_h), axis=1)
        u = jax.random.uniform(k_h, (x_h.shape[0],), dtype=jnp.float64)
        acc = valid & (jnp.log(u) < log_acc)
        return (
            jnp.where(acc[:, None], xp_h, x_h),
            jnp.where(acc, lptp_h, lpt_h),
            jnp.where(acc[:, None], gtp_h, gt_h),
            jnp.where(acc, lp0p_h, lp0_h),
            jnp.where(acc[:, None], g0p_h, g0_h),
        )

    a_out = _one_half(
        x[:n_a], lp_t[:n_a], g_t[:n_a], lp_0[:n_a], g_0[:n_a],
        x_prop[:n_a], lp_t_p[:n_a], g_t_p[:n_a], lp_0_p[:n_a], g_0_p[:n_a],
        xi_mh[:n_a], cov_a, invchol_a, k_a,
    )
    b_out = _one_half(
        x[n_a:], lp_t[n_a:], g_t[n_a:], lp_0[n_a:], g_0[n_a:],
        x_prop[n_a:], lp_t_p[n_a:], g_t_p[n_a:], lp_0_p[n_a:], g_0_p[n_a:],
        xi_mh[n_a:], cov_b, invchol_b, k_b,
    )
    return tuple(jnp.concatenate([a_i, b_i], axis=0) for a_i, b_i in zip(a_out, b_out))


def sample_and_weight(
    counted_target: CountedTarget,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Matrix-Controlled Stochastic Localization with exact Girsanov weights.

    Returns `(particles, log_w, log_z_hat)` with genuine path-space log-weights
    (no artificial final resampling).
    """
    key = jax.random.PRNGKey(int(seed))
    k_init, k_loop = jax.random.split(key)

    n_a = n_particles // 2
    n_b = n_particles - n_a

    # Smooth localization schedule beta_0 = 0 < beta_1 < ... < beta_K = 1
    u_grid = np.linspace(0.0, 1.0, N_STEPS + 1)
    betas = jnp.asarray(u_grid**BETA_POWER, dtype=jnp.float64)
    eta_base = BASE_ETA / max(1.0, (dim / 10.0) ** 0.5)

    # Single-JIT batched value_and_grad (accurately metered via custom_vmap)
    vag_batch = jax.jit(jax.vmap(counted_target.value_and_grad))

    # 1. Sample initial ensemble X_0 ~ Student-t(PRIOR_DF, 0, PRIOR_STD^2 I_d)
    k_z, k_chi = jax.random.split(k_init)
    z0 = jax.random.normal(k_z, (n_particles, dim), dtype=jnp.float64)
    chi2 = jnp.sum(
        jax.random.normal(k_chi, (n_particles, int(PRIOR_DF)), dtype=jnp.float64) ** 2,
        axis=1,
    )
    t_scale = jnp.sqrt(PRIOR_DF / jnp.maximum(chi2, 1e-12))
    x = PRIOR_STD * z0 * t_scale[:, None]

    lp_t, g_t = vag_batch(x)
    lp_0, g_0 = _student_t_logpdf_and_grad(x)

    log_w_a = jnp.zeros(n_a, dtype=jnp.float64)
    log_w_b = jnp.zeros(n_b, dtype=jnp.float64)
    log_z_a = jnp.float64(0.0)
    log_z_b = jnp.float64(0.0)

    # 2. Controlled Stochastic Localization path with cross-ensemble C_k & Girsanov weights
    for k in range(N_STEPS):
        beta_prev = betas[k]
        beta_next = betas[k + 1]
        k_loop, k_step, k_re_a, k_re_b, k_mh_prop, k_mh_acc = jax.random.split(k_loop, 6)
        eta = jnp.float64(eta_base * (1.0 - 0.45 * float(beta_next)))

        x_next, xi_all, cov_a, chol_a, invchol_a, cov_b, chol_b, invchol_b = _propose_sl_step(
            x, g_t, g_0, log_w_a, log_w_b, beta_prev, beta_next, eta, k_step
        )
        lp_t_next, g_t_next = vag_batch(x_next)
        lp_0_next, g_0_next = _student_t_logpdf_and_grad(x_next)

        delta_a, delta_b = _girsanov_weights_halves(
            x, lp_t, lp_0, x_next, lp_t_next, g_t_next, lp_0_next, g_0_next,
            xi_all, beta_prev, beta_next, cov_a, invchol_a, cov_b, invchol_b, eta,
        )

        x = x_next
        lp_t, g_t = lp_t_next, g_t_next
        lp_0, g_0 = lp_0_next, g_0_next
        log_w_a = log_w_a + delta_a
        log_w_b = log_w_b + delta_b

        # Adaptive resampling independently per half ONLY on intermediate steps
        if k < N_STEPS - 1:
            lse_a = jax.scipy.special.logsumexp(log_w_a)
            w_a = jnp.exp(log_w_a - lse_a)
            ess_a = float(1.0 / jnp.sum(w_a * w_a))

            lse_b = jax.scipy.special.logsumexp(log_w_b)
            w_b = jnp.exp(log_w_b - lse_b)
            ess_b = float(1.0 / jnp.sum(w_b * w_b))

            did_resample = False
            if ess_a < ESS_RESAMPLE_FRAC * n_a:
                idx_a = _systematic_resample(log_w_a, k_re_a)
                log_z_a = log_z_a + (lse_a - jnp.log(float(n_a)))
                x = x.at[:n_a].set(x[:n_a][idx_a])
                lp_t = lp_t.at[:n_a].set(lp_t[:n_a][idx_a])
                g_t = g_t.at[:n_a].set(g_t[:n_a][idx_a])
                lp_0 = lp_0.at[:n_a].set(lp_0[:n_a][idx_a])
                g_0 = g_0.at[:n_a].set(g_0[:n_a][idx_a])
                log_w_a = jnp.zeros(n_a, dtype=jnp.float64)
                did_resample = True

            if ess_b < ESS_RESAMPLE_FRAC * n_b:
                idx_b = _systematic_resample(log_w_b, k_re_b)
                log_z_b = log_z_b + (lse_b - jnp.log(float(n_b)))
                x = x.at[n_a:].set(x[n_a:][idx_b])
                lp_t = lp_t.at[n_a:].set(lp_t[n_a:][idx_b])
                g_t = g_t.at[n_a:].set(g_t[n_a:][idx_b])
                lp_0 = lp_0.at[n_a:].set(lp_0[n_a:][idx_b])
                g_0 = g_0.at[n_a:].set(g_0[n_a:][idx_b])
                log_w_b = jnp.zeros(n_b, dtype=jnp.float64)
                did_resample = True

            if did_resample:
                eta_mh = jnp.float64(1.4 * float(eta))
                x_prop, xi_mh = _propose_mh_halves(
                    x, g_t, g_0, beta_next,
                    cov_a, chol_a, invchol_a, cov_b, chol_b, invchol_b,
                    eta_mh, k_mh_prop,
                )
                lp_t_p, g_t_p = vag_batch(x_prop)
                lp_0_p, g_0_p = _student_t_logpdf_and_grad(x_prop)
                x, lp_t, g_t, lp_0, g_0 = _accept_mh_halves(
                    x, lp_t, g_t, lp_0, g_0,
                    x_prop, lp_t_p, g_t_p, lp_0_p, g_0_p,
                    xi_mh, beta_next, cov_a, invchol_a, cov_b, invchol_b,
                    eta_mh, k_mh_acc,
                )

    # 3. Combine both independent halves with exact relative normalizing offsets
    log_w_combined = jnp.concatenate([log_w_a + log_z_a, log_w_b + log_z_b], axis=0)
    particles_np = np.asarray(x, dtype=np.float64)
    log_w_np = np.asarray(log_w_combined, dtype=np.float64)
    log_z_hat = float(logsumexp(log_w_np) - np.log(n_particles))
    log_w_out = log_w_np - float(np.max(log_w_np))
    return particles_np, log_w_out, log_z_hat
