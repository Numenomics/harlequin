"""[MUTABLE] Delayed-Acceptance Hutch++ Block-Lanczos SLQ + CG MCMC.

Combines a cheap matvec-only Krylov-Lanczos surrogate with exact Delayed
Acceptance (Christen & Fox 2005) so the Markov chain has strictly exact
detailed balance for the true GP hyperparameter posterior (zero Jensen bias
from exponentiating noisy log-likelihood estimates, zero Krylov truncation bias):
1. Stage 1 (matvec-only Hutch++ Block-Lanczos SLQ + CG screen): using a fixed
   frozen probe basis (S, G) and target.matvec(theta, V) only, evaluates a fast
   deterministic surrogate log-posterior hat_lp(theta) (~21 matvecs) and screens
   proposals with alpha_1 = min(1, exp(hat_lp(theta') - hat_lp(theta))).
2. Stage 2 (exact correction, only on Stage-1 accepts): evaluates the exact
   target.log_prob(theta') and accepts with
   alpha_2 = min(1, exp((lp(theta') - lp(theta)) - (hat_lp(theta') - hat_lp(theta)))).
   Because (S, G) is frozen before production sampling, hat_lp(theta) is a
   deterministic state-dependent surrogate and alpha_1 * alpha_2 preserves exact
   detailed balance for the true GP posterior pi(theta).
3. Warmup adapts a pooled multi-chain Cholesky covariance and proposal scale,
   then freezes (chol, scale, S, G) strictly before production sampling begins.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

_N_SKETCH = 3    # S columns for Block-Lanczos range finder (b1 = 1 + 3 = 4)
_N_PROBES = 1    # G column for deflated Stiefel SLQ on complement
_M1 = 6          # Block-Lanczos depth (24-dim Krylov subspace, 24 matvecs)
_M2 = 2          # Lanczos depth on deflated complement (2 matvecs)
_R_DEFLATE = 20  # top Ritz modes deflated (Hutch++)
_EIG_FLOOR = 1e-10


def _eval_block_cg_and_top(
    h_sub: np.ndarray,
    r0_y: np.ndarray,
    b1: int,
    r_deflate: int,
) -> tuple[float, float, np.ndarray]:
    """Evaluate Block-CG quadratic form and top-r Ritz log-det from H_sub."""
    m_dim = h_sub.shape[0]
    evals, evecs = np.linalg.eigh(h_sub)
    evals = np.maximum(evals, _EIG_FLOOR)

    proj_y = evecs[:b1].T @ r0_y
    quad = float(np.sum((proj_y * proj_y) / evals))

    r = min(r_deflate, m_dim)
    ld_top = float(np.sum(np.log(evals[-r:])))
    return quad, ld_top, evecs[:, -r:]


def _deflated_slq(
    target,
    theta: np.ndarray,
    v_top: np.ndarray,
    probes: np.ndarray,
    n_obs: int,
) -> float:
    """Stiefel SLQ estimate of Tr((I - V_r V_r^T) log K(theta)) on frozen probes."""
    r = v_top.shape[1]
    rem_dim = n_obs - r
    if rem_dim <= 0:
        return 0.0

    g_perp = probes - v_top @ (v_top.T @ probes)
    q_perp, r_mat = np.linalg.qr(g_perp, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    q_perp = q_perp * signs[None, :]
    p2 = q_perp.shape[1]

    q_hist = np.empty((_M2, n_obs, p2), dtype=np.float64)
    q_hist[0] = q_perp
    al = np.empty((_M2, p2), dtype=np.float64)
    be = np.empty((_M2, p2), dtype=np.float64)

    for k in range(_M2):
        q_cur = q_hist[k]
        w = np.asarray(target.matvec(theta, q_cur), dtype=np.float64)
        a_k = np.sum(q_cur * w, axis=0)
        al[k] = a_k
        w -= a_k[None, :] * q_cur
        if k > 0:
            w -= be[k - 1][None, :] * q_hist[k - 1]
            for j in range(k + 1):
                qj = q_hist[j]
                w -= np.sum(qj * w, axis=0)[None, :] * qj
        b_k = np.linalg.norm(w, axis=0)
        be[k] = b_k
        if k + 1 < _M2:
            safe_b = np.where(b_k > 1e-14, b_k, 1.0)
            q_hist[k + 1] = np.where((b_k > 1e-14)[None, :], w / safe_b[None, :], 0.0)

    ld_perp = 0.0
    for p in range(p2):
        wp, vp = eigh_tridiagonal(al[:, p], be[: _M2 - 1, p], check_finite=False)
        wp = np.maximum(wp, _EIG_FLOOR)
        ld_perp += float(rem_dim * np.sum((vp[0] ** 2) * np.log(wp)))
    return ld_perp / p2


def _hutchpp_surrogate_log_post(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
    probes: np.ndarray,
) -> float:
    """Deterministic matvec-only Hutch++ Block-Lanczos SLQ + CG surrogate."""
    lp_prior = float(target.log_prior(theta))
    n_obs = y.shape[0]
    b1 = 1 + sketch.shape[1]

    v0 = np.empty((n_obs, b1), dtype=np.float64)
    v0[:, 0] = y
    v0[:, 1:] = sketch
    u0, r0 = np.linalg.qr(v0, mode="reduced")

    u_mat = np.empty((n_obs, _M1 * b1), dtype=np.float64)
    u_mat[:, :b1] = u0
    h_full = np.zeros((_M1 * b1, _M1 * b1), dtype=np.float64)

    actual_depth = _M1
    b_prev: np.ndarray | None = None
    for k in range(_M1):
        s_k = slice(k * b1, (k + 1) * b1)
        u_k = u_mat[:, s_k]
        w = np.asarray(target.matvec(theta, u_k), dtype=np.float64)
        if k > 0 and b_prev is not None:
            w -= u_mat[:, (k - 1) * b1 : k * b1] @ b_prev.T
        ak = u_k.T @ w
        ak = 0.5 * (ak + ak.T)
        h_full[s_k, s_k] = ak
        w -= u_k @ ak

        u_prev = u_mat[:, : (k + 1) * b1]
        w -= u_prev @ (u_prev.T @ w)

        if k + 1 < _M1:
            uk1, bk = np.linalg.qr(w, mode="reduced")
            if float(np.max(np.abs(bk))) < 1e-12:
                actual_depth = k + 1
                break
            s_next = slice((k + 1) * b1, (k + 2) * b1)
            u_mat[:, s_next] = uk1
            h_full[s_next, s_k] = bk
            h_full[s_k, s_next] = bk.T
            b_prev = bk

    r0_y = r0[:, 0]
    quad, ld_top, top_evecs = _eval_block_cg_and_top(
        h_full[: actual_depth * b1, : actual_depth * b1], r0_y, b1, _R_DEFLATE
    )
    v_top = u_mat[:, : actual_depth * b1] @ top_evecs
    ld_perp = _deflated_slq(target, theta, v_top, probes, n_obs)
    ll = -0.5 * quad - 0.5 * (ld_top + ld_perp) - 0.5 * n_obs * np.log(2.0 * np.pi)
    if not np.isfinite(ll):
        return -np.inf
    return lp_prior + float(ll)


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Run exact Delayed-Acceptance Hutch++ Block-Lanczos SLQ + CG MCMC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(target.y, dtype=np.float64)
    n_obs = y.shape[0]
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    # Fixed deterministic probes (S, G) per chain so Stage-1 surrogate is strictly
    # state-dependent and Stage-1/Stage-2 delayed acceptance satisfies exact DB.
    thetas = rng.normal(0.0, 0.3, size=(n_chains, dim))
    sketches = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_SKETCH))
    probes = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_PROBES))

    surr_lps = np.array(
        [
            _hutchpp_surrogate_log_post(target, thetas[c], y, sketches[c], probes[c])
            for c in range(n_chains)
        ],
        dtype=np.float64,
    )
    exact_lps = np.array(
        [float(target.log_prob(thetas[c])) for c in range(n_chains)],
        dtype=np.float64,
    )

    scale = 2.38 / np.sqrt(max(dim, 1)) * 0.60
    chol = np.eye(dim, dtype=np.float64)
    warm_hist = np.zeros((n_chains, n_warmup, dim), dtype=np.float64)
    total = n_warmup + n_samples

    # Lockstep warmup adapts pooled covariance and step scale, then freezes both.
    for it in range(total):
        acc_sum = 0.0
        for c in range(n_chains):
            prop_theta = thetas[c] + scale * (chol @ rng.normal(size=dim))
            surr_prop = _hutchpp_surrogate_log_post(
                target, prop_theta, y, sketches[c], probes[c]
            )
            log_a1 = surr_prop - surr_lps[c]

            # Stage 1: cheap matvec-only Lanczos/SLQ screen.
            if np.isfinite(log_a1) and np.log(rng.uniform()) < log_a1:
                # Stage 2: exact delayed-acceptance correction (zero Jensen bias).
                exact_prop = float(target.log_prob(prop_theta))
                log_a2 = (exact_prop - exact_lps[c]) - (surr_prop - surr_lps[c])
                if np.isfinite(log_a2) and np.log(rng.uniform()) < log_a2:
                    thetas[c] = prop_theta
                    surr_lps[c] = surr_prop
                    exact_lps[c] = exact_prop
                    acc_sum += 1.0

            if it < n_warmup:
                warm_hist[c, it] = thetas[c]
            else:
                chains[c, it - n_warmup] = thetas[c]

        if it < n_warmup:
            mean_acc = acc_sum / n_chains
            scale *= float(np.exp(0.10 * (mean_acc - 0.32)))
            scale = float(np.clip(scale, 1e-3, 3.0))

            if it in (n_warmup // 3 - 1, (2 * n_warmup) // 3 - 1):
                start = max(15, it // 3)
                pooled = warm_hist[:, start : it + 1, :].reshape(-1, dim)
                if pooled.shape[0] > dim + 10:
                    emp_cov = np.cov(pooled.T)
                    if emp_cov.ndim == 0:
                        emp_cov = np.array([[float(emp_cov)]])
                    reg = 0.03 * float(np.trace(emp_cov) / dim + 1e-4) * np.eye(dim)
                    cov = 0.5 * (emp_cov + emp_cov.T) + reg
                    try:
                        chol = np.linalg.cholesky(cov)
                        scale = 2.38 / np.sqrt(max(dim, 1))
                    except np.linalg.LinAlgError:
                        pass

    return chains
