"""[IMMUTABLE] Frozen library of 6 vetted inference & audit primitives for 102_bayessort."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import MeteredTarget
from shared.metrics import is_ess, pareto_khat


def _weighted_moments(draws: np.ndarray, log_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted mean and diagonal variance from draws and log-weights."""
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    mean = np.sum(w[:, None] * draws, axis=0)
    diff = draws - mean[None, :]
    var = np.sum(w[:, None] * (diff**2), axis=0) + 1e-6
    return mean, var


def prim_scout_lbfgs(
    target: MeteredTarget,
    key: jax.Array,
    n_starts: int = 24,
    max_steps: int = 75,
    lr: float = 0.2,
) -> dict[str, Any]:
    """Fast multi-start Adam/quasi-Newton mode scout with cosine LR decay.

    Returns discovered modes, log-probs, diagonal inverse-Hessian proxy,
    estimated basin count, and best residual gradient norm.
    """
    dim = target.dim
    k_init, _ = jax.random.split(key)
    half = max(1, n_starts // 2)
    z_half = 2.5 * jax.random.normal(k_init, (half, dim), dtype=jnp.float64)
    # Low-discrepancy octant coverage on first 4 pairs (8 antithetic starts)
    n_qmc = min(4, half)
    if dim >= 3 and n_qmc == 4:
        signs = jnp.array(
            [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0]],
            dtype=jnp.float64,
        )
        z_half = z_half.at[:4, :3].set(2.5 * signs)
    x0 = jnp.concatenate([z_half, -z_half], axis=0)[:n_starts]

    def _run_scout(starts: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def step_fn(carry: tuple[jax.Array, jax.Array, jax.Array], t: jax.Array):
            x, m, v = carry
            lps, grads = jax.vmap(target.value_and_grad)(x)
            # Clip gradients for funnel/stiff stability
            g_norm = jnp.linalg.norm(grads, axis=-1, keepdims=True)
            grads_clipped = jnp.where(g_norm > 50.0, grads * (50.0 / (g_norm + 1e-12)), grads)

            b1, b2, eps = 0.9, 0.99, 1e-8
            m_new = b1 * m + (1.0 - b1) * grads_clipped
            v_new = b2 * v + (1.0 - b2) * (grads_clipped**2)
            m_hat = m_new / (1.0 - b1 ** (t + 1.0))
            v_hat = v_new / (1.0 - b2 ** (t + 1.0))
            lr_t = lr * 0.5 * (1.0 + jnp.cos(jnp.pi * t / float(max_steps)))
            step = lr_t * m_hat / (jnp.sqrt(v_hat) + eps)
            x_new = x + step
            return (x_new, m_new, v_new), (lps, grads)

        init_carry = (starts, jnp.zeros_like(starts), jnp.zeros_like(starts))
        (x_final, _, v_final), _ = jax.lax.scan(
            step_fn, init_carry, jnp.arange(max_steps, dtype=jnp.float64)
        )
        final_lps, final_grads = jax.vmap(target.value_and_grad)(x_final)
        return x_final, final_lps, final_grads, v_final

    x_fin, lps_fin, grads_fin, v_fin = jax.jit(_run_scout)(x0)
    x_np = np.asarray(x_fin, dtype=np.float64)
    lps_np = np.asarray(lps_fin, dtype=np.float64)
    grads_np = np.asarray(grads_fin, dtype=np.float64)
    v_np = np.asarray(v_fin, dtype=np.float64)

    # Filter finite endpoints and sort by log_prob descending
    valid = np.isfinite(lps_np) & np.all(np.isfinite(x_np), axis=1)
    if not np.any(valid):
        return {
            "modes": np.zeros((1, dim), dtype=np.float64),
            "mode_lps": np.array([-np.inf], dtype=np.float64),
            "inv_hess_diag": np.ones(dim, dtype=np.float64),
            "n_basins": 1,
            "grad_norm": float("inf"),
        }

    x_v = x_np[valid]
    lp_v = lps_np[valid]
    g_v = grads_np[valid]
    v_v = v_np[valid]
    order = np.argsort(-lp_v)
    x_v, lp_v, g_v, v_v = x_v[order], lp_v[order], g_v[order], v_v[order]

    # Greedy basin clustering with midpoint barrier & stationarity check
    tol_dist = max(1.5, 0.6 * np.sqrt(dim))
    modes: list[np.ndarray] = []
    mode_lps: list[float] = []
    for xi, lpi, gi in zip(x_v, lp_v, g_v):
        if modes and np.linalg.norm(gi) > 1.5:
            continue
        is_new = True
        for m, mlp in zip(modes, mode_lps):
            if np.linalg.norm(xi - m) <= tol_dist:
                is_new = False
                break
            mid = 0.5 * (xi + m)
            mid_lp = float(target.log_prob(jnp.asarray(mid)))
            if np.isfinite(mid_lp) and mid_lp >= min(float(lpi), mlp) - 4.0:
                is_new = False
                break
        if is_new:
            modes.append(xi)
            mode_lps.append(float(lpi))

    # Diagonal inverse-Hessian proxy via 2-point central secant around best mode
    best_x = x_v[0]
    best_grad_norm = float(np.linalg.norm(g_v[0]))
    eps_fd = 1e-3
    g_plus = np.asarray(target.grad_log_prob(jnp.asarray(best_x + eps_fd)))
    g_minus = np.asarray(target.grad_log_prob(jnp.asarray(best_x - eps_fd)))
    neg_hess_diag = -(g_plus - g_minus) / (2.0 * eps_fd)
    # Fallback to RMSProp proxy where curvature is non-positive
    fallback = np.sqrt(v_v[0] + 1e-4)
    curv = np.where(neg_hess_diag > 1e-4, neg_hess_diag, fallback)
    inv_hess_diag = np.clip(1.0 / np.maximum(curv, 1e-4), 1e-3, 100.0)

    return {
        "modes": np.asarray(modes, dtype=np.float64),
        "mode_lps": np.asarray(mode_lps, dtype=np.float64),
        "inv_hess_diag": inv_hess_diag,
        "n_basins": len(modes),
        "grad_norm": best_grad_norm,
    }


def prim_pathfinder_is(
    target: MeteredTarget,
    key: jax.Array,
    mode: np.ndarray,
    inv_hess_diag: np.ndarray,
    n_draws: int = 400,
) -> dict[str, Any]:
    """Fast Laplace / diagonal-Gaussian Importance Sampling around ``mode``."""
    dim = target.dim
    loc = np.asarray(mode, dtype=np.float64).ravel()
    var = np.clip(np.asarray(inv_hess_diag, dtype=np.float64).ravel(), 1e-4, 100.0)
    scale = np.sqrt(var)

    z = jax.random.normal(key, (n_draws, dim), dtype=jnp.float64)
    draws_j = jnp.asarray(loc)[None, :] + z * jnp.asarray(scale)[None, :]
    log_q = -0.5 * np.sum((np.asarray(z) ** 2), axis=-1) - 0.5 * dim * np.log(2.0 * np.pi) - np.sum(np.log(scale))

    log_p = np.asarray(jax.jit(jax.vmap(target.log_prob))(draws_j), dtype=np.float64)
    draws = np.asarray(draws_j, dtype=np.float64)

    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    log_z = float(logsumexp(log_w) - np.log(n_draws))
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    mean, cov = _weighted_moments(draws, log_w)

    return {
        "draws": draws,
        "log_w": log_w,
        "log_Z": log_z,
        "k_hat": k_hat,
        "ess": ess,
        "mean": mean,
        "cov": cov,
    }


def prim_stein_audit(
    target: MeteredTarget,
    draws: np.ndarray,
    log_w: np.ndarray | None = None,
    max_audit: int = 40,
) -> dict[str, float | int]:
    """Lightweight IMQ Kernelized Stein Discrepancy (KSD) audit (#50-inspired)."""
    d = np.asarray(draws, dtype=np.float64)
    n = len(d)
    if n > max_audit:
        if log_w is not None:
            lw = np.asarray(log_w, dtype=np.float64) - logsumexp(log_w)
            w = np.exp(lw)
            idx = np.random.default_rng(0).choice(n, size=max_audit, replace=True, p=w)
        else:
            idx = np.linspace(0, n - 1, max_audit, dtype=int)
        sub = d[idx]
    else:
        sub = d

    grads = np.asarray(jax.jit(jax.vmap(target.grad_log_prob))(jnp.asarray(sub)), dtype=np.float64)
    grads = np.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)

    # IMQ kernel k(x,y) = (1 + ||x-y||^2 / h^2)^(-1/2)
    diff = sub[:, None, :] - sub[None, :, :]  # (M, M, D)
    sq_dist = np.sum(diff**2, axis=-1)  # (M, M)
    med_sq = float(np.median(sq_dist))
    h2 = max(med_sq, 1.0)
    dim = target.dim

    base = 1.0 + sq_dist / h2
    k = base ** (-0.5)
    # grad_x k = -(x-y) / h^2 * base^(-3/2)
    # trace(grad_x grad_y k) = D / h^2 * base^(-3/2) - 3 ||x-y||^2 / h^4 * base^(-5/2)
    inv_b32 = base ** (-1.5)
    inv_b52 = base ** (-2.5)

    term1 = (grads @ grads.T) * k
    # grad_x k . s(y)
    g_dot_diff_y = np.einsum("ijd,jd->ij", diff, grads)
    g_dot_diff_x = np.einsum("ijd,id->ij", diff, grads)
    term2 = -(g_dot_diff_y / h2) * inv_b32
    term3 = (g_dot_diff_x / h2) * inv_b32
    term4 = (dim / h2) * inv_b32 - 3.0 * (sq_dist / (h2**2)) * inv_b52

    u = term1 + term2 + term3 + term4
    m = len(sub)
    # Unbiased V-statistic / U-statistic
    np.fill_diagonal(u, 0.0)
    ksd_sq = float(np.sum(u) / max(m * (m - 1), 1))
    ksd = float(np.sqrt(max(ksd_sq, 0.0)))

    return {
        "ksd": ksd,
        "mean_score_norm": float(np.mean(np.linalg.norm(grads, axis=-1))),
        "score_bias": float(np.linalg.norm(np.mean(grads, axis=0))),
        "n_audited": m,
    }


def prim_tail_repair(
    target: MeteredTarget,
    key: jax.Array,
    mean: np.ndarray,
    cov: np.ndarray,
    n_draws: int = 500,
    df: float = 4.0,
) -> dict[str, Any]:
    """Defensive Student-t mixture tail-repair Importance Sampling (#23-inspired)."""
    dim = target.dim
    loc = np.asarray(mean, dtype=np.float64).ravel()
    var = np.clip(np.asarray(cov, dtype=np.float64).ravel(), 1e-4, 200.0)
    scale1 = np.sqrt(var)
    scale2 = 2.0 * scale1

    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**30)))
    comp = rng.random(n_draws) < 0.7
    n1 = int(np.sum(comp))
    n2 = n_draws - n1

    def _sample_mvt(n: int, nu: float, sc: np.ndarray) -> np.ndarray:
        if n == 0:
            return np.empty((0, dim), dtype=np.float64)
        g = rng.normal(size=(n, dim))
        chi2 = rng.chisquare(df=nu, size=(n, 1))
        return loc[None, :] + g * np.sqrt(nu / chi2) * sc[None, :]

    def _log_mvt(x: np.ndarray, nu: float, sc: np.ndarray) -> np.ndarray:
        z2 = np.sum(((x - loc[None, :]) / sc[None, :]) ** 2, axis=-1)
        c = (
            gammaln(0.5 * (nu + dim))
            - gammaln(0.5 * nu)
            - 0.5 * dim * np.log(nu * np.pi)
            - np.sum(np.log(sc))
        )
        return c - 0.5 * (nu + dim) * np.log1p(z2 / nu)

    draws = np.vstack([_sample_mvt(n1, df, scale1), _sample_mvt(n2, 2.5, scale2)])
    rng.shuffle(draws)

    lq1 = np.log(0.7) + _log_mvt(draws, df, scale1)
    lq2 = np.log(0.3) + _log_mvt(draws, 2.5, scale2)
    log_q = np.logaddexp(lq1, lq2)

    log_p = np.asarray(jax.jit(jax.vmap(target.log_prob))(jnp.asarray(draws)), dtype=np.float64)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)

    log_z = float(logsumexp(log_w) - np.log(n_draws))
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    new_mean, new_cov = _weighted_moments(draws, log_w)

    return {
        "draws": draws,
        "log_w": log_w,
        "log_Z": log_z,
        "k_hat": k_hat,
        "ess": ess,
        "mean": new_mean,
        "cov": new_cov,
    }


def prim_geom_hmc(
    target: MeteredTarget,
    key: jax.Array,
    init_pos: np.ndarray,
    inv_hess_diag: np.ndarray | None = None,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 240,
    step_size: float = 0.15,
    n_leapfrog: int = 14,
) -> dict[str, Any]:
    """Warm-started preconditioned HMC (#20/#41-inspired) with warmup mass-matrix adaptation."""
    dim = target.dim
    if inv_hess_diag is None:
        m_inv_init = jnp.ones(dim, dtype=jnp.float64)
    else:
        m_inv_init = jnp.asarray(np.clip(inv_hess_diag, 1e-3, 100.0), dtype=jnp.float64)

    init_arr = np.asarray(init_pos, dtype=np.float64)
    if init_arr.ndim == 1:
        init_arr = np.tile(init_arr[None, :], (n_chains, 1))
    elif len(init_arr) < n_chains:
        idx = np.arange(n_chains) % len(init_arr)
        init_arr = init_arr[idx]
    else:
        init_arr = init_arr[:n_chains]

    k_jit, k_run = jax.random.split(key)
    q0 = jnp.asarray(init_arr) + 0.1 * jax.random.normal(
        k_jit, (n_chains, dim), dtype=jnp.float64
    )

    def _run_phase(
        q_starts: jax.Array,
        m_inv: jax.Array,
        eps_init: jax.Array,
        n_steps: int,
        adapt_eps: bool,
        run_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        sqrt_m = jnp.sqrt(1.0 / m_inv)

        def _chain(q_s: jax.Array, e_s: jax.Array, c_key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            def one_step(carry: tuple[jax.Array, jax.Array, jax.Array], _: Any):
                q, eps, rng_k = carry
                rng_k, k_mom, k_jit_e, k_acc = jax.random.split(rng_k, 4)
                p0 = sqrt_m * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
                lp0, grad0 = target.value_and_grad(q)
                ke0 = 0.5 * jnp.sum((p0**2) * m_inv)
                eps_j = eps * jax.random.uniform(k_jit_e, minval=0.8, maxval=1.2, dtype=jnp.float64)

                def lf_step(lf_carry: tuple[jax.Array, jax.Array, jax.Array], _: Any):
                    ql, pl, gl = lf_carry
                    pl_half = pl + 0.5 * eps_j * gl
                    ql_new = ql + eps_j * (m_inv * pl_half)
                    _, gl_new = target.value_and_grad(ql_new)
                    pl_new = pl_half + 0.5 * eps_j * gl_new
                    return (ql_new, pl_new, gl_new), None

                (q1, p1, _), _ = jax.lax.scan(lf_step, (q, p0, grad0), None, length=n_leapfrog)
                lp1 = target.log_prob(q1)
                ke1 = 0.5 * jnp.sum((p1**2) * m_inv)
                log_alpha = (lp1 - ke1) - (lp0 - ke0)
                log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
                accept = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64)) < log_alpha
                q_next = jnp.where(accept, q1, q)
                acc_prob = jnp.minimum(1.0, jnp.exp(log_alpha))
                eps_next = (
                    jnp.clip(eps * jnp.exp(0.06 * (acc_prob - 0.70)), 1e-3, 1.5)
                    if adapt_eps
                    else eps
                )
                return (q_next, eps_next, rng_k), q_next

            (q_fin, eps_fin, _), traj = jax.lax.scan(one_step, (q_s, e_s, c_key), None, length=n_steps)
            return q_fin, eps_fin, traj

        ckeys = jax.random.split(run_key, n_chains)
        return jax.vmap(_chain)(q_starts, eps_init, ckeys)

    k_w1, k_w2, k_samp = jax.random.split(k_run, 3)
    w1 = n_warmup // 2
    w2 = n_warmup - w1
    eps0 = jnp.full((n_chains,), step_size, dtype=jnp.float64)

    q1, eps1, traj1 = jax.jit(_run_phase, static_argnums=(3, 4))(q0, m_inv_init, eps0, w1, True, k_w1)
    # Update diagonal mass matrix from first warmup phase
    var1 = jnp.var(traj1.reshape(-1, dim), axis=0) + 1e-3
    m_inv_2 = jnp.clip(var1, 1e-3, 150.0)
    q2, eps2, traj2 = jax.jit(_run_phase, static_argnums=(3, 4))(q1, m_inv_2, eps1, w2, True, k_w2)
    var2 = jnp.var(traj2.reshape(-1, dim), axis=0) + 1e-3
    m_inv_3 = jnp.clip(var2, 1e-3, 150.0)
    _, _, chains = jax.jit(_run_phase, static_argnums=(3, 4))(q2, m_inv_3, eps2, n_samples, False, k_samp)

    draws = np.asarray(chains, dtype=np.float64).reshape(-1, dim)
    log_w = np.zeros(len(draws), dtype=np.float64)

    return {
        "draws": draws,
        "log_w": log_w,
        "log_Z": float("nan"),
        "k_hat": 0.0,
        "ess": float(len(draws)),
    }


def prim_global_smc(
    target: MeteredTarget,
    key: jax.Array,
    n_particles: int = 512,
    n_temps: int = 24,
    n_mh_steps: int = 2,
    n_leapfrog: int = 3,
    prior_scale: float = 3.5,
    init_modes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tempered SMC with adaptive ESS stepping, systematic resampling, and HMC rejuvenation."""
    dim = target.dim
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**30)))

    has_modes = init_modes is not None and len(init_modes) > 0
    if has_modes:
        modes_np = np.asarray(init_modes, dtype=np.float64)
        modes_j = jnp.asarray(modes_np, dtype=jnp.float64)
        k_modes = len(modes_np)
        mode_scale = 0.75

        def log_prior(x: jax.Array) -> jax.Array:
            lp_broad = -0.5 * jnp.sum((x / prior_scale) ** 2) - dim * jnp.log(
                prior_scale * jnp.sqrt(2.0 * jnp.pi)
            )
            diff = (x[None, :] - modes_j) / mode_scale
            lp_comps = -0.5 * jnp.sum(diff**2, axis=-1) - dim * jnp.log(
                mode_scale * jnp.sqrt(2.0 * jnp.pi)
            )
            lp_mix = jax.scipy.special.logsumexp(lp_comps) - jnp.log(float(k_modes))
            return jnp.logaddexp(jnp.log(0.2) + lp_broad, jnp.log(0.8) + lp_mix)

        # Sample from exact mixture prior
        is_broad = rng.random(n_particles) < 0.2
        n_b = int(np.sum(is_broad))
        n_m = n_particles - n_b
        p_b = rng.normal(0.0, prior_scale, size=(n_b, dim))
        m_idx = rng.integers(0, k_modes, size=n_m)
        p_m = modes_np[m_idx] + rng.normal(0.0, mode_scale, size=(n_m, dim))
        particles = np.vstack([p_b, p_m])
        rng.shuffle(particles)
    else:
        def log_prior(x: jax.Array) -> jax.Array:
            return -0.5 * jnp.sum((x / prior_scale) ** 2) - dim * jnp.log(
                prior_scale * jnp.sqrt(2.0 * jnp.pi)
            )

        particles = rng.normal(0.0, prior_scale, size=(n_particles, dim))

    @jax.jit
    def eval_prior_and_target(xs: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(log_prior)(xs), jax.vmap(target.log_prob)(xs)

    @jax.jit
    def hmc_rejuv_step(xs: jax.Array, beta: jax.Array, step_vec: jax.Array, k_step: jax.Array) -> jax.Array:
        m_inv = step_vec**2
        inv_m = 1.0 / m_inv
        sqrt_m = jnp.sqrt(inv_m)

        def tempered_vag(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            lp_t, g_t = target.value_and_grad(x)
            lp_0, g_0 = jax.value_and_grad(log_prior)(x)
            lp = (1.0 - beta) * lp_0 + beta * lp_t
            g = (1.0 - beta) * g_0 + beta * g_t
            g_norm = jnp.linalg.norm(g)
            g = jnp.where(g_norm > 50.0, g * (50.0 / (g_norm + 1e-12)), g)
            return lp, g

        def single(x: jax.Array, k_i: jax.Array) -> jax.Array:
            k_mom, k_u = jax.random.split(k_i)
            p0 = sqrt_m * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            lp0, g0 = tempered_vag(x)
            ke0 = 0.5 * jnp.sum((p0**2) * m_inv)

            def lf_step(carry: tuple[jax.Array, jax.Array, jax.Array], _: Any):
                ql, pl, gl = carry
                pl_half = pl + 0.5 * gl
                ql_new = ql + m_inv * pl_half
                _, gl_new = tempered_vag(ql_new)
                pl_new = pl_half + 0.5 * gl_new
                return (ql_new, pl_new, gl_new), None

            (q1, p1, _), _ = jax.lax.scan(lf_step, (x, p0, g0), None, length=n_leapfrog)
            lp1, _ = tempered_vag(q1)
            ke1 = 0.5 * jnp.sum((p1**2) * m_inv)
            log_acc = (lp1 - ke1) - (lp0 - ke0)
            log_acc = jnp.where(jnp.isfinite(log_acc), log_acc, -jnp.inf)
            acc = jnp.log(jax.random.uniform(k_u, dtype=jnp.float64)) < log_acc
            return jnp.where(acc, q1, x)

        ks = jax.random.split(k_step, xs.shape[0])
        return jax.vmap(single)(xs, ks)

    def _systematic_resample(w: np.ndarray) -> np.ndarray:
        n = len(w)
        positions = (rng.random() + np.arange(n)) / n
        cumsum = np.cumsum(w)
        cumsum[-1] = 1.0
        return np.searchsorted(cumsum, positions)

    log_w = np.full(n_particles, -np.log(n_particles), dtype=np.float64)
    log_z = 0.0

    lp0_arr, lpt_arr = eval_prior_and_target(jnp.asarray(particles))
    lp0_np = np.asarray(lp0_arr, dtype=np.float64)
    lpt_np = np.asarray(lpt_arr, dtype=np.float64)

    beta = 0.0
    k_cur = key
    step_idx = 0
    while beta < 1.0 and step_idx < n_temps:
        step_idx += 1

        def _ess_at(b: float) -> float:
            inc_b = (b - beta) * (lpt_np - lp0_np)
            lw_b = log_w + np.where(np.isfinite(inc_b), inc_b, -1e12)
            lw_b -= float(logsumexp(lw_b))
            return float(1.0 / np.sum(np.exp(2.0 * lw_b)))

        if _ess_at(1.0) >= 0.60 * n_particles or step_idx == n_temps:
            b_next = 1.0
        else:
            lo, hi = beta, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if _ess_at(mid) >= 0.60 * n_particles:
                    lo = mid
                else:
                    hi = mid
            b_next = lo

        inc = (b_next - beta) * (lpt_np - lp0_np)
        inc = np.where(np.isfinite(inc), inc, -1e12)
        log_w_unnorm = log_w + inc
        lse = float(logsumexp(log_w_unnorm))
        log_z += lse
        log_w = log_w_unnorm - lse
        beta = b_next

        ess_cur = float(1.0 / np.sum(np.exp(2.0 * log_w)))
        if ess_cur < 0.75 * n_particles:
            w = np.exp(log_w)
            w /= np.sum(w)
            idx = _systematic_resample(w)
            particles = particles[idx]
            log_w = np.full(n_particles, -np.log(n_particles), dtype=np.float64)

        emp_std = np.std(particles, axis=0)
        step_vec = np.clip(0.2 * np.minimum(emp_std, 1.5), 0.03, 0.5)
        p_j = jnp.asarray(particles)
        step_j = jnp.asarray(step_vec, dtype=jnp.float64)
        for _ in range(n_mh_steps):
            k_cur, k_sub = jax.random.split(k_cur)
            p_j = hmc_rejuv_step(p_j, jnp.asarray(beta), step_j, k_sub)
        particles = np.asarray(p_j, dtype=np.float64)
        lp0_arr, lpt_arr = eval_prior_and_target(p_j)
        lp0_np = np.asarray(lp0_arr, dtype=np.float64)
        lpt_np = np.asarray(lpt_arr, dtype=np.float64)

    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    return {
        "draws": particles,
        "log_w": log_w,
        "log_Z": float(log_z),
        "k_hat": k_hat,
        "ess": ess,
    }


__all__ = [
    "prim_scout_lbfgs",
    "prim_pathfinder_is",
    "prim_stein_audit",
    "prim_tail_repair",
    "prim_geom_hmc",
    "prim_global_smc",
]
