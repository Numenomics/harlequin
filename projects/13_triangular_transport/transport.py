"""Sparse Knothe-Rosenblatt triangular transport maps with exact analytical Jacobians.

Two map families (four reference variants) are fitted from metered target
evaluations:

* A lower-triangular affine map T_aff(z) = mu + L z fitted by ELBO ascent,
  evaluated with both a Gaussian reference and a heavy-tailed Student-t (nu=2.5)
  reference.
* A nonlinear Knothe-Rosenblatt map warm-started identically at T_aff(z):
      h_i(z_<i) = c_i + sum_j a_ij z_j + sum_j b_ij (z_j^2 - 1)      (Hermite-2)
      v_i       = z_i + h_i
      x_i       = mu_i + exp(r_i) * [ beta_i v_i
                    + sum_k (w_ik / lam) (softplus(lam(v_i - t_k)) - softplus(-lam t_k))
                    + pi_i sinh_ext(kappa_i v_i) / kappa_i ]
  where sinh_ext(u) equals sinh(u) for |u| <= 10 and continues linearly with
  slope cosh(10) for |u| > 10, so its derivative is cosh(clip(u, -10, 10))
  identically on R. Because beta, w, pi > 0, J is lower triangular with
  strictly positive diagonal and log det J = sum_i (r_i + log slope_i) is exact.

Candidates are selected by IS-ESS on an independent validation batch, and fresh
independent draws of size n_samples are returned from the frozen winner.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from jax.scipy.special import expit
from scipy.special import gammaln

import numpy as np

N_KNOTS = 6
KNOT_LAM = 1.0
_SINH_MAX = 10.0
_KNOTS_NP = np.linspace(-3.0, 3.0, N_KNOTS)
_KNOTS_JNP = jnp.asarray(_KNOTS_NP, dtype=jnp.float64)
_SP0_JNP = jnp.logaddexp(0.0, -KNOT_LAM * _KNOTS_JNP)


def _sinh_ext(u: jax.Array) -> tuple[jax.Array, jax.Array]:
    """C^1-smooth linear continuation of sinh(u) beyond |u| > _SINH_MAX."""
    u_c = jnp.clip(u, -_SINH_MAX, _SINH_MAX)
    excess = jnp.maximum(jnp.abs(u) - _SINH_MAX, 0.0)
    val = jnp.sinh(u_c) + jnp.sign(u) * jnp.cosh(_SINH_MAX) * excess
    deriv = jnp.cosh(u_c)
    return val, deriv


def _unpack(theta: jax.Array, dim: int):
    ii, jj = np.tril_indices(dim, k=-1)
    n_tri = len(ii)
    mu = theta[0:dim]
    c = theta[dim : 2 * dim]
    r = theta[2 * dim : 3 * dim]
    beta_raw = theta[3 * dim : 4 * dim]
    a = theta[4 * dim : 4 * dim + n_tri]
    b = theta[4 * dim + n_tri : 4 * dim + 2 * n_tri]
    g = theta[4 * dim + 2 * n_tri : 4 * dim + 2 * n_tri + dim * N_KNOTS].reshape(dim, N_KNOTS)
    off = 4 * dim + 2 * n_tri + dim * N_KNOTS
    pi = theta[off : off + dim]
    kap = theta[off + dim : off + 2 * dim]
    A = jnp.zeros((dim, dim), dtype=theta.dtype).at[ii, jj].set(a)
    B = jnp.zeros((dim, dim), dtype=theta.dtype).at[ii, jj].set(b)
    return mu, c, r, beta_raw, A, B, g, pi, kap


def _map_logdet_core(theta: jax.Array, z: jax.Array, dim: int):
    shape = z.shape
    zb = jnp.reshape(z, (-1, dim))
    mu, c, r, beta_raw, A, B, g, pi, kap = _unpack(theta, dim)
    h = c[None, :] + zb @ A.T + (zb * zb - 1.0) @ B.T
    v = zb + h
    beta = jax.nn.softplus(beta_raw)
    coef = jnp.exp(g)
    arg = KNOT_LAM * (v[..., None] - _KNOTS_JNP[None, None, :])
    coef_b = coef[None, :, :]
    pv = jnp.exp(pi)
    kv = 0.5 + jax.nn.softplus(kap)
    u_raw = kv[None, :] * v
    sh_val, sh_deriv = _sinh_ext(u_raw)
    slope = beta[None, :] + (coef_b * expit(arg)).sum(axis=2) + pv[None, :] * sh_deriv
    S = (
        beta[None, :] * v
        + ((coef_b / KNOT_LAM) * (jnp.logaddexp(0.0, arg) - _SP0_JNP[None, None, :])).sum(axis=2)
        + pv[None, :] * sh_val / kv[None, :]
    )
    xb = mu[None, :] + jnp.exp(r)[None, :] * S
    ldb = jnp.sum(r[None, :] + jnp.log(slope), axis=1)
    return jnp.reshape(xb, shape), jnp.reshape(ldb, shape[:-1])


@partial(jax.jit, static_argnums=(2,))
def _map_logdet_jit(theta: jax.Array, z: jax.Array, dim: int):
    return _map_logdet_core(theta, z, dim)


@partial(jax.jit, static_argnums=(3,))
def _elbo_vjp_jit(theta: jax.Array, zb: jax.Array, gx: jax.Array, dim: int):
    def _surr(th):
        x, ld = _map_logdet_core(th, zb, dim)
        return jnp.sum(x * jax.lax.stop_gradient(gx)) + jnp.sum(ld)

    return jax.grad(_surr)(theta)


def _init_theta_from_affine(mu_a: np.ndarray, L_a: np.ndarray) -> jax.Array:
    """Warm-start nonlinear KR map identically at the converged affine map."""
    d = mu_a.shape[0]
    ii, jj = np.tril_indices(d, k=-1)
    n_tri = len(ii)
    diag = np.maximum(np.diag(L_a), 1e-4)
    theta = np.zeros(4 * d + 2 * n_tri + d * N_KNOTS + 2 * d, dtype=np.float64)
    theta[0:d] = mu_a
    theta[2 * d : 3 * d] = np.log(diag)
    theta[3 * d : 4 * d] = np.log(np.expm1(1.0))  # softplus(beta_raw) == 1.0
    theta[4 * d : 4 * d + n_tri] = L_a[ii, jj] / diag[ii]
    theta[4 * d + 2 * n_tri : 4 * d + 2 * n_tri + d * N_KNOTS] = np.log(1e-3)
    theta[4 * d + 2 * n_tri + d * N_KNOTS : 4 * d + 2 * n_tri + d * N_KNOTS + d] = np.log(1e-4)
    theta[4 * d + 2 * n_tri + d * N_KNOTS + d :] = -1.5
    return jnp.asarray(theta, dtype=jnp.float64)


def _gaussian_sampler(rng, n, dim):
    return rng.standard_normal((n, dim))


def _student_sampler(rng, n, dim, nu):
    z = rng.standard_normal((n, dim))
    return z / np.sqrt(rng.chisquare(nu, (n, 1)) / nu)


def _log_gaussian(z, dim):
    return -0.5 * np.sum(z * z, axis=1) - 0.5 * dim * np.log(2.0 * np.pi)


def _log_student(z, dim, nu):
    return (
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * np.log(nu * np.pi)
        - 0.5 * (nu + dim) * np.log1p(np.sum(z * z, axis=1) / nu)
    )


def _fit_affine(vag_batch, dim, seed, n_steps=80, batch_size=32, lr=0.055):
    """ELBO fit of a lower-triangular affine map using batched value_and_grad."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim)
    raw_tril = np.zeros((dim, dim))
    log_diag = np.zeros(dim)
    m_mu = np.zeros_like(mu); v_mu = np.zeros_like(mu)
    m_tr = np.zeros_like(raw_tril); v_tr = np.zeros_like(raw_tril)
    m_ld = np.zeros_like(log_diag); v_ld = np.zeros_like(log_diag)
    tril_mask = np.tril(np.ones((dim, dim)), k=-1)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, n_steps + 1):
        diag = np.exp(np.clip(log_diag, -6.0, 4.0))
        L = raw_tril * tril_mask + np.diag(diag)
        zb = rng.normal(size=(batch_size, dim))
        xb = mu[None, :] + zb @ L.T
        _, gx_j = vag_batch(jnp.asarray(xb, dtype=jnp.float64))
        gx = np.nan_to_num(np.asarray(gx_j, dtype=np.float64))
        g_mu = np.clip(gx.mean(0), -10.0, 10.0)
        g_L = (gx.T @ zb) / batch_size
        g_tr = np.clip(g_L * tril_mask, -10.0, 10.0)
        g_ld = np.clip(np.diag(g_L) * diag + 1.0, -10.0, 10.0)
        m_mu = b1 * m_mu + (1 - b1) * g_mu; v_mu = b2 * v_mu + (1 - b2) * g_mu**2
        m_tr = b1 * m_tr + (1 - b1) * g_tr; v_tr = b2 * v_tr + (1 - b2) * g_tr**2
        m_ld = b1 * m_ld + (1 - b1) * g_ld; v_ld = b2 * v_ld + (1 - b2) * g_ld**2
        mu += lr * (m_mu / (1 - b1**step)) / (np.sqrt(v_mu / (1 - b2**step)) + eps)
        raw_tril += lr * (m_tr / (1 - b1**step)) / (np.sqrt(v_tr / (1 - b2**step)) + eps)
        log_diag = np.clip(
            log_diag + lr * (m_ld / (1 - b1**step)) / (np.sqrt(v_ld / (1 - b2**step)) + eps),
            -6.0, 4.0,
        )
    L = raw_tril * tril_mask + np.diag(np.exp(log_diag))
    return mu, L, float(np.sum(log_diag))


def _fit_nonlinear_kr(
    vag_batch,
    mu_a: np.ndarray,
    L_a: np.ndarray,
    dim: int,
    seed: int,
    n_steps: int = 85,
    batch_size: int = 32,
    lr: float = 0.025,
) -> jax.Array:
    """Warm-started nonlinear KR map trained by chain-rule ELBO ascent."""
    rng = np.random.default_rng(seed)
    theta = _init_theta_from_affine(mu_a, L_a)

    b1, b2, eps = 0.9, 0.999, 1e-8
    m = jnp.zeros_like(theta)
    v = jnp.zeros_like(theta)
    for step in range(1, n_steps + 1):
        zb = jnp.asarray(_gaussian_sampler(rng, batch_size, dim), dtype=jnp.float64)
        xb, _ = _map_logdet_jit(theta, zb, dim)
        _, gx_j = vag_batch(xb)
        gx = jnp.where(jnp.isfinite(gx_j), gx_j, 0.0)
        g_elbo = _elbo_vjp_jit(theta, zb, gx, dim) / float(batch_size)
        g_elbo = jnp.clip(jnp.where(jnp.isfinite(g_elbo), g_elbo, 0.0), -5.0, 5.0)
        m = b1 * m + (1.0 - b1) * g_elbo
        v = b2 * v + (1.0 - b2) * g_elbo * g_elbo
        theta = theta + lr * (m / (1.0 - b1**step)) / (jnp.sqrt(v / (1.0 - b2**step)) + eps)
    return theta


def fit_and_sample(
    counted_target,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
    n_steps: int = 85,
    batch_size: int = 32,
    lr: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    vag_batch = jax.jit(jax.vmap(counted_target.value_and_grad))

    def logprob_batch(x):
        lp, _ = vag_batch(jnp.asarray(x, dtype=jnp.float64))
        return np.asarray(lp, dtype=np.float64)

    # ---- affine map (Gaussian & Student-t references) --------------------------
    mu_a_np, L_a_np, ld_a = _fit_affine(vag_batch, dim, seed)
    mu_a = jnp.asarray(mu_a_np, dtype=jnp.float64)
    L_a = jnp.asarray(L_a_np, dtype=jnp.float64)
    nu_aff = 2.5
    nu_nl = 2.5

    # ---- warm-started nonlinear KR map (Gaussian & Student-t references) -------
    theta = _fit_nonlinear_kr(
        vag_batch, mu_a_np, L_a_np, dim, seed=seed + 1, n_steps=n_steps, batch_size=batch_size, lr=lr
    )

    def _affine_map(z):
        return mu_a + L_a @ z

    def _affine_ld(z):
        return ld_a + 0.0 * jnp.sum(z)

    # ---- validation: select winning candidate on a separate validation batch ---
    def _ess(lw):
        lw = np.where(np.isfinite(lw), lw, -1e30)
        lw = lw - np.max(lw)
        w = np.exp(lw)
        return float(np.sum(w) ** 2 / np.maximum(np.sum(w * w), 1e-300))

    val_rng = np.random.default_rng(seed + 77)
    n_val = 192

    z_nl_v = _gaussian_sampler(val_rng, n_val, dim)
    x_nl_v, ld_nl_v = _map_logdet_jit(theta, jnp.asarray(z_nl_v, dtype=jnp.float64), dim)
    logq_nl_v = _log_gaussian(z_nl_v, dim) - np.asarray(ld_nl_v)
    ess_nl_g = _ess(logprob_batch(x_nl_v) - logq_nl_v)

    z_nlt_v = _student_sampler(val_rng, n_val, dim, nu_nl)
    x_nlt_v, ld_nlt_v = _map_logdet_jit(theta, jnp.asarray(z_nlt_v, dtype=jnp.float64), dim)
    logq_nlt_v = _log_student(z_nlt_v, dim, nu_nl) - np.asarray(ld_nlt_v)
    ess_nl_t = _ess(logprob_batch(x_nlt_v) - logq_nlt_v)

    z_ag_v = _gaussian_sampler(val_rng, n_val, dim)
    x_ag_v = mu_a_np[None, :] + z_ag_v @ L_a_np.T
    logq_ag_v = _log_gaussian(z_ag_v, dim) - ld_a
    ess_ag = _ess(logprob_batch(x_ag_v) - logq_ag_v)

    z_af_v = _student_sampler(val_rng, n_val, dim, nu_aff)
    x_af_v = mu_a_np[None, :] + z_af_v @ L_a_np.T
    logq_af_v = _log_student(z_af_v, dim, nu_aff) - ld_a
    ess_af = _ess(logprob_batch(x_af_v) - logq_af_v)

    # ---- fresh independent draws from the frozen winning candidate --------------
    out_rng = np.random.default_rng(seed + 9999)
    best = int(np.argmax([ess_nl_g, ess_nl_t, ess_ag, ess_af]))

    if best in (0, 1):
        if best == 0:
            z_out = _gaussian_sampler(out_rng, n_samples, dim)
            x_out, ld_out = _map_logdet_jit(theta, jnp.asarray(z_out, dtype=jnp.float64), dim)
            logq_out = _log_gaussian(z_out, dim) - np.asarray(ld_out)
        else:
            z_out = _student_sampler(out_rng, n_samples, dim, nu_nl)
            x_out, ld_out = _map_logdet_jit(theta, jnp.asarray(z_out, dtype=jnp.float64), dim)
            logq_out = _log_student(z_out, dim, nu_nl) - np.asarray(ld_out)

        def map_fn(zz: jax.Array) -> jax.Array:
            return _map_logdet_core(theta, zz, dim)[0]

        def log_det_fn(zz: jax.Array) -> jax.Array:
            return _map_logdet_core(theta, zz, dim)[1]

        return np.asarray(x_out, dtype=np.float64), np.asarray(logq_out, dtype=np.float64), map_fn, log_det_fn

    def map_fn(zz: jax.Array) -> jax.Array:
        return _affine_map(zz)

    def log_det_fn(zz: jax.Array) -> jax.Array:
        return _affine_ld(zz)

    if best == 2:
        z_out = _gaussian_sampler(out_rng, n_samples, dim)
        x_out = mu_a_np[None, :] + z_out @ L_a_np.T
        logq_out = _log_gaussian(z_out, dim) - ld_a
        return np.asarray(x_out, dtype=np.float64), np.asarray(logq_out, dtype=np.float64), map_fn, log_det_fn

    z_out = _student_sampler(out_rng, n_samples, dim, nu_aff)
    x_out = mu_a_np[None, :] + z_out @ L_a_np.T
    logq_out = _log_student(z_out, dim, nu_aff) - ld_a
    return np.asarray(x_out, dtype=np.float64), np.asarray(logq_out, dtype=np.float64), map_fn, log_det_fn
