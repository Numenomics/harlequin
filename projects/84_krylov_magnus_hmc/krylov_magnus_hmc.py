"""[MUTABLE] Matrix-free Krylov-Magnus Exponential Symplectic HMC (Project 84).

Splits the whitened Hamiltonian H(z, p) = U_tilde(z) + 0.5 |p|^2 (where
q = mu + D z, D = diag(ims)) into a rank-m Krylov harmonic part plus a
nonlinear residual:

    U_tilde(z) = U_krylov(z) + R(z),
    U_krylov(z) = 0.5 * sum_{j=1}^m w_j^2 (v_j^T z)^2 + 0.5 * w_perp^2 |z_perp|^2,
    R(z) = U_tilde(z) - U_krylov(z),

where (V_m, w_m^2) are the top-m Ritz pairs of the whitened negative Hessian
A_z v = -D (Hess log p(mu)) (D v), computed matrix-free in O(m d) using
exactly m = min(d, 12) metered Hessian-vector products via symmetric Lanczos
iteration with full reorthogonalization (``jax.jvp(grad_log_prob, ...)``).

The linear flow exp(dt * J_krylov) is integrated analytically in O(m d) using
exact harmonic cos/sin rotations on the m-dimensional Krylov subspace and the
orthogonal complement z_perp = z - V_m (V_m^T z). Only the nonlinear residual
R(z) is stepped explicitly via symmetric Strang half-kicks:

    p += 0.5 * dt * F_R(z);  (z, p) <- exp(dt * J_krylov)(z, p);  p += 0.5 * dt * F_R(z).

Per-substep i.i.d. uniform step-size jitter yields an exact involutive mixture
of symplectic, volume-preserving, time-reversible kernels; standard
Metropolis-Hastings acceptance gives exact detailed balance on all targets.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

INIT_STEP_SIZE = 0.12
N_LEAPFROG_WARM = 5
N_SUB_EXP = 6
KRYLOV_MAX_RANK = 12
TARGET_ACCEPT_WARM = 0.70
TARGET_ACCEPT_EXP = 0.75
EPS_JITTER = 0.35
MAX_EXP_EPS = 1.50


def _mh_accept(q, lp, g, h0, q2, lp2, g2, h1, k_acc):
    """Exact Metropolis-Hastings accept/reject for a reversible symplectic proposal."""
    log_acc = h0 - h1
    valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q2))
    acc_prob = jnp.where(
        valid, jnp.minimum(1.0, jnp.exp(jnp.clip(log_acc, -30.0, 0.0))), 0.0
    )
    accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)
    qn = jnp.where(accept, q2, q)
    lpn = jnp.where(accept, lp2, lp)
    gn = jnp.where(accept, g2, g)
    return (qn, lpn, gn), acc_prob


def _build_lanczos_subspace(counted_target, mu, ims, dim, rank, key):
    """Matrix-free symmetric Lanczos via m metered HVPs in whitened z-space.

    Computes rank-m orthonormal Krylov basis V_m (d x m) and positive Ritz
    curvatures lam (m,) using exactly ``min(dim, rank)`` metered HVPs.
    """
    m = int(min(dim, rank))

    def matvec(v):
        _, hv = jax.jvp(counted_target.grad_log_prob, (mu,), (ims * v,))
        return -ims * hv

    v0 = jax.random.normal(key, (dim,), dtype=jnp.float64)
    v0 = v0 / jnp.maximum(jnp.linalg.norm(v0), 1e-12)

    Q = jnp.zeros((dim, m), dtype=jnp.float64)
    alphas = jnp.zeros((m,), dtype=jnp.float64)
    betas = jnp.zeros((max(m - 1, 1),), dtype=jnp.float64)

    def body(i, carry):
        Q_c, al_c, be_c, q_cur, q_prev, beta_prev = carry
        Q_c = Q_c.at[:, i].set(q_cur)
        w = matvec(q_cur)
        w = jnp.where(jnp.isfinite(w), w, 0.0)
        w = w - jnp.where(i > 0, beta_prev * q_prev, 0.0)
        alpha = jnp.dot(q_cur, w)
        w = w - alpha * q_cur
        # Full modified Gram-Schmidt reorthogonalization against stored Krylov basis
        w = w - Q_c @ (Q_c.T @ w)
        beta = jnp.linalg.norm(w)
        safe_beta = jnp.where(beta > 1e-10, beta, 1.0)
        q_next = jnp.where(beta > 1e-10, w / safe_beta, jnp.zeros_like(q_cur))
        al_c = al_c.at[i].set(alpha)
        be_c = jnp.where(i < m - 1, be_c.at[jnp.minimum(i, max(m - 2, 0))].set(beta), be_c)
        return (Q_c, al_c, be_c, q_next, q_cur, beta)

    Q, alphas, betas, _, _, _ = jax.lax.fori_loop(
        0,
        m,
        body,
        (Q, alphas, betas, v0, jnp.zeros((dim,), dtype=jnp.float64), jnp.float64(0.0)),
    )

    T = jnp.diag(alphas)
    if m > 1:
        off = betas[: m - 1]
        T = T + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
    T = 0.5 * (T + T.T)
    evals, evecs = jnp.linalg.eigh(T)

    V_m = Q @ evecs
    norms = jnp.linalg.norm(V_m, axis=0)
    valid_vec = norms > 0.5
    V_m = jnp.where(valid_vec[None, :], V_m / jnp.maximum(norms[None, :], 1e-12), 0.0)
    lam = jnp.where(valid_vec, jnp.clip(evals, 0.0, 1e4), 0.0)

    pos_lam = jnp.where(lam > 1e-4, lam, 1.0)
    lam_perp = jnp.clip(jnp.median(pos_lam), 0.0, 1.0)
    lam_perp = jnp.where(dim > m, lam_perp, 0.0)
    return V_m, lam, lam_perp


def _make_krylov_flow(mu, ims, V_m, lam, lam_perp):
    """Build O(m d) exact exponential flow exp(dt * J_krylov) and residual force."""
    w = jnp.sqrt(lam)
    w_perp = jnp.sqrt(lam_perp)

    def exp_flow(z, p, dt):
        c = V_m.T @ z
        b = V_m.T @ p
        z_perp = z - V_m @ c
        p_perp = p - V_m @ b

        wt = dt * w
        cw = jnp.cos(wt)
        sw = jnp.sin(wt)
        sinc_dt = jnp.where(w > 1e-6, sw / jnp.maximum(w, 1e-6), dt)
        c_new = cw * c + sinc_dt * b
        b_new = -w * sw * c + cw * b

        wtp = dt * w_perp
        cwp = jnp.cos(wtp)
        swp = jnp.sin(wtp)
        sinc_p = jnp.where(w_perp > 1e-6, swp / jnp.maximum(w_perp, 1e-6), dt)
        z_perp_new = cwp * z_perp + sinc_p * p_perp
        p_perp_new = -w_perp * swp * z_perp + cwp * p_perp

        return V_m @ c_new + z_perp_new, V_m @ b_new + p_perp_new

    def residual_force(z, g_q):
        c = V_m.T @ z
        z_perp = z - V_m @ c
        grad_u_krylov = V_m @ (lam * c) + lam_perp * z_perp
        return ims * g_q + grad_u_krylov

    return exp_flow, residual_force


def _stage1_warmup(counted_target, dim, n_steps, n_chains, seed):
    """Short diagonal-mass leapfrog warm-up to locate typical set and diagonal scale."""

    def one_chain(key, q0):
        lp0, g0 = counted_target.value_and_grad(q0)

        def leapfrog(q, p, lp, g, eps, ims):
            def body(_, state):
                q_s, p_s, g_s, lp_s = state
                p_half = p_s + 0.5 * eps * g_s
                q_next = q_s + eps * (ims * ims) * p_half
                lp_next, g_next = counted_target.value_and_grad(q_next)
                p_next = p_half + 0.5 * eps * g_next
                return q_next, p_next, g_next, lp_next

            return jax.lax.fori_loop(0, N_LEAPFROG_WARM, body, (q, p, g, lp))

        def step(carry, k):
            q, lp, g, eps, log_eps_avg, h_bar, step_idx, mean_q, m2_q, ims = carry
            k_mom, k_acc = jax.random.split(k)
            p0 = (1.0 / ims) * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum((ims * p0) ** 2)
            q_p, p_p, g_p, lp_p = leapfrog(q, p0, lp, g, eps, ims)
            h1 = -lp_p + 0.5 * jnp.sum((ims * p_p) ** 2)
            (qn, lpn, gn), acc = _mh_accept(q, lp, g, h0, q_p, lp_p, g_p, h1, k_acc)

            t = step_idx + 1.0
            w = 1.0 / (t + 10.0)
            h_bar_n = (1.0 - w) * h_bar + w * (TARGET_ACCEPT_WARM - acc)
            log_eps = jnp.clip(
                jnp.log(INIT_STEP_SIZE) - (jnp.sqrt(t) / 0.05) * h_bar_n,
                jnp.log(1e-4),
                jnp.log(1.5),
            )
            m_t = t ** (-0.75)
            log_eps_avg_n = m_t * log_eps + (1.0 - m_t) * log_eps_avg
            delta = qn - mean_q
            mean_q_n = mean_q + delta / t
            m2_q_n = m2_q + delta * (qn - mean_q_n)
            var_est = jnp.clip(m2_q_n / jnp.maximum(t - 1.0, 1.0), 1e-3, 100.0)
            ims_n = jnp.where(t > 20.0, jnp.sqrt(var_est), ims)
            return (qn, lpn, gn, jnp.exp(log_eps), log_eps_avg_n, h_bar_n, t, mean_q_n, m2_q_n, ims_n), qn

        carry0 = (
            q0, lp0, g0, jnp.float64(INIT_STEP_SIZE),
            jnp.float64(jnp.log(INIT_STEP_SIZE)), jnp.float64(0.0), jnp.float64(0.0),
            jnp.zeros((dim,), dtype=jnp.float64), jnp.ones((dim,), dtype=jnp.float64),
            jnp.ones((dim,), dtype=jnp.float64),
        )
        end, qs = jax.lax.scan(step, carry0, jax.random.split(key, n_steps))
        return end[0], end[1], end[2], qs

    master = jax.random.PRNGKey(seed)
    k_init, k_chains, k_lanczos, k_stage2, k_samp = jax.random.split(master, 5)
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)
    q_w, lp_w, g_w, qs = jax.jit(jax.vmap(one_chain))(chain_keys, q_init)

    tail = qs[:, max(n_steps // 2, 1) :, :].reshape(-1, dim)
    mu = jnp.mean(tail, axis=0)
    ims = jnp.sqrt(jnp.clip(jnp.var(tail, axis=0), 1e-3, 100.0))
    return q_w, lp_w, g_w, mu, ims, k_lanczos, k_stage2, k_samp


def _stage2_and_sample(
    counted_target, dim, q_w, lp_w, g_w, mu, ims, V_m, lam, lam_perp,
    n_adapt, n_samples, k_stage2, k_samp,
):
    """Adapt Krylov-Magnus exponential step size, then draw exact MH samples."""
    exp_flow, residual_force = _make_krylov_flow(mu, ims, V_m, lam, lam_perp)

    def exp_proposal(q, lp, g, eps, k):
        k_mom, k_acc, k_jit = jax.random.split(k, 3)
        z0 = (q - mu) / ims
        p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        h0 = -lp + 0.5 * jnp.sum(p0 * p0)
        # Per-substep i.i.d. uniform jitter: exact involutive mixture kernel
        dts = eps * (1.0 + EPS_JITTER * (2.0 * jax.random.uniform(k_jit, (N_SUB_EXP,)) - 1.0))

        def body(i, state):
            z_s, lp_s, g_s, p_s = state
            dt = dts[i]
            p_half = p_s + 0.5 * dt * residual_force(z_s, g_s)
            z_next, p_rot = exp_flow(z_s, p_half, dt)
            q_next = mu + ims * z_next
            lp_next, g_next = counted_target.value_and_grad(q_next)
            p_next = p_rot + 0.5 * dt * residual_force(z_next, g_next)
            return z_next, lp_next, g_next, p_next

        z2, lp2, g2, p2 = jax.lax.fori_loop(0, N_SUB_EXP, body, (z0, lp, g, p0))
        q2 = mu + ims * z2
        h1 = -lp2 + 0.5 * jnp.sum(p2 * p2)
        return _mh_accept(q, lp, g, h0, q2, lp2, g2, h1, k_acc)

    def one_chain(q_i, lp_i, g_i, k_ad, k_sp):
        eps0 = jnp.float64(0.30)

        def adapt_step(carry, k):
            q, lp, g, eps, log_eps_avg, h_bar, step_idx = carry
            (qn, lpn, gn), acc = exp_proposal(q, lp, g, eps, k)
            t = step_idx + 1.0
            w = 1.0 / (t + 10.0)
            h_bar_n = (1.0 - w) * h_bar + w * (TARGET_ACCEPT_EXP - acc)
            log_eps = jnp.clip(
                jnp.log(eps0) - (jnp.sqrt(t) / 0.05) * h_bar_n,
                jnp.log(1e-3),
                jnp.log(MAX_EXP_EPS),
            )
            m_t = t ** (-0.75)
            log_eps_avg_n = m_t * log_eps + (1.0 - m_t) * log_eps_avg
            return (qn, lpn, gn, jnp.exp(log_eps), log_eps_avg_n, h_bar_n, t), None

        ad_carry0 = (
            q_i, lp_i, g_i, eps0, jnp.log(eps0), jnp.float64(0.0), jnp.float64(0.0)
        )
        ad_end, _ = jax.lax.scan(adapt_step, ad_carry0, jax.random.split(k_ad, n_adapt))
        q_s, lp_s, g_s, _, log_eps_final, _, _ = ad_end
        eps_fixed = jnp.clip(jnp.exp(log_eps_final), 1e-3, MAX_EXP_EPS)

        def sample_step(carry, k):
            q, lp, g = carry
            (qn, lpn, gn), _ = exp_proposal(q, lp, g, eps_fixed, k)
            return (qn, lpn, gn), qn

        _, traj = jax.lax.scan(sample_step, (q_s, lp_s, g_s), jax.random.split(k_sp, n_samples))
        return traj

    n_chains = q_w.shape[0]
    ad_keys = jax.random.split(k_stage2, n_chains)
    sp_keys = jax.random.split(k_samp, n_chains)
    chains = jax.jit(jax.vmap(one_chain))(q_w, lp_w, g_w, ad_keys, sp_keys)
    return np.asarray(chains, dtype=np.float64)


def run_chains(
    counted_target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run matrix-free Krylov-Magnus exponential symplectic HMC across all targets."""
    n_w1 = max(40, int(0.40 * n_warmup))
    n_w2 = max(30, int(0.40 * n_warmup))

    q_w, lp_w, g_w, mu, ims, k_lanczos, k_stage2, k_samp = _stage1_warmup(
        counted_target, dim, n_w1, n_chains, seed
    )

    V_m, lam, lam_perp = jax.jit(
        lambda m_u, i_ms, k: _build_lanczos_subspace(
            counted_target, m_u, i_ms, dim, KRYLOV_MAX_RANK, k
        )
    )(mu, ims, k_lanczos)

    return _stage2_and_sample(
        counted_target,
        dim,
        q_w,
        lp_w,
        g_w,
        mu,
        ims,
        V_m,
        lam,
        lam_perp,
        n_w2,
        n_samples,
        k_stage2,
        k_samp,
    )
