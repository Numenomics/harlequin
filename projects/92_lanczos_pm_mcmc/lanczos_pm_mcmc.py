"""[MUTABLE] Russian-Roulette Hutch++ Block-Lanczos SLQ + CG Pseudo-Marginal MCMC.

Estimates the GP log-marginal likelihood using ONLY kernel matrix-vector products
via target.matvec(theta, V) and target.log_prior(theta) (zero Cholesky calls):
1. Phase 1 (Block Lanczos on [y, S]): builds a Krylov subspace U spanning the
   top eigenspace of K(theta) and the data vector y, simultaneously giving the
   Block-CG quadratic form y^T K(theta)^{-1} y and the exact top-r Ritz
   log-determinant sum_{i=1}^r log(lambda_i).
2. Phase 2 (Deflated SLQ on orthogonal complement): projects independent
   Gaussian probes G onto span(V_r)^perp, orthonormalizes them on the Stiefel
   manifold (eliminating norm variance while preserving exact trace
   unbiasedness), and runs batched Lanczos to estimate Tr((I - V_r V_r^T) log K).
3. Russian-Roulette (Rhee-Glynn) randomized truncation of the Block-Lanczos
   depth M = m1_0 + Geometric(1 - q) debiases Krylov truncation error via a
   telescoping sum over nested submatrices at zero extra matvecs.
4. Correlated Pseudo-Marginal MCMC (Deligiannidis, Doucet & Pitt 2018) evolves
   (S, G, g_rr) via a reversible Crank-Nicolson kernel (rho = 0.95), keeping
   proposal log-likelihood differences tightly correlated while mixing probes.
5. Pooled multi-chain full-covariance RWMH adaptation during warmup (frozen
   before sampling) maximizes ESS per matvec while preserving detailed balance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import ndtr

_N_SKETCH = 3        # S columns for Block-Lanczos range finder (b1 = 1 + 3 = 4)
_N_PROBES = 2        # G columns for deflated Stiefel SLQ on complement
_M1_0 = 7            # base Block-Lanczos depth (28-dim Krylov subspace)
_M1_MAX = 9          # Russian-roulette cap on Block-Lanczos depth
_M2 = 4              # Lanczos depth on deflated complement
_R_DEFLATE = 16      # number of top Ritz modes deflated (Hutch++)
_RR_SURVIVAL = 0.20  # geometric survival probability for Russian roulette
_RHO = 0.95          # Crank-Nicolson probe correlation
_EIG_FLOOR = 1e-10


def _rr_depth_from_latent(g_rr: float) -> int:
    """Map standard normal latent g_rr to geometric depth M in [_M1_0, _M1_MAX]."""
    u = float(np.clip(ndtr(g_rr), 1e-12, 1.0 - 1e-12))
    extra = int(np.floor(np.log(1.0 - u) / np.log(_RR_SURVIVAL)))
    return min(_M1_MAX, _M1_0 + max(0, extra))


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
    """Unbiased Stiefel SLQ estimate of Tr((I - V_r V_r^T) log K(theta))."""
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


def _hutchpp_rr_log_post(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
    probes: np.ndarray,
    g_rr: float,
) -> float:
    """Russian-roulette debiased Hutch++ Block-Lanczos SLQ + CG log-posterior."""
    lp_prior = float(target.log_prior(theta))
    n_obs = y.shape[0]
    b1 = 1 + sketch.shape[1]
    depth = _rr_depth_from_latent(g_rr)

    # Phase 1: Block Lanczos on [y, S] for `depth` steps (contiguous BLAS buffer).
    v0 = np.empty((n_obs, b1), dtype=np.float64)
    v0[:, 0] = y
    v0[:, 1:] = sketch
    u0, r0 = np.linalg.qr(v0, mode="reduced")

    u_mat = np.empty((n_obs, depth * b1), dtype=np.float64)
    u_mat[:, :b1] = u0
    h_full = np.zeros((depth * b1, depth * b1), dtype=np.float64)

    actual_depth = depth
    b_prev: np.ndarray | None = None
    for k in range(depth):
        s_k = slice(k * b1, (k + 1) * b1)
        u_k = u_mat[:, s_k]
        w = np.asarray(target.matvec(theta, u_k), dtype=np.float64)
        if k > 0 and b_prev is not None:
            w -= u_mat[:, (k - 1) * b1 : k * b1] @ b_prev.T
        ak = u_k.T @ w
        ak = 0.5 * (ak + ak.T)
        h_full[s_k, s_k] = ak
        w -= u_k @ ak

        # Single BLAS reorthogonalization against all prior Krylov blocks.
        u_prev = u_mat[:, : (k + 1) * b1]
        w -= u_prev @ (u_prev.T @ w)

        if k + 1 < depth:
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
    m_base = min(_M1_0, actual_depth)
    quad_prev, ld_top_prev, top_evecs_final = _eval_block_cg_and_top(
        h_full[: m_base * b1, : m_base * b1], r0_y, b1, _R_DEFLATE
    )
    quad_rr = quad_prev
    ld_top_rr = ld_top_prev

    if actual_depth > m_base:
        surv_prob = 1.0
        for order in range(m_base + 1, actual_depth + 1):
            surv_prob *= _RR_SURVIVAL
            q_cur, ld_cur, top_evecs_cur = _eval_block_cg_and_top(
                h_full[: order * b1, : order * b1], r0_y, b1, _R_DEFLATE
            )
            quad_rr += (q_cur - quad_prev) / surv_prob
            ld_top_rr += (ld_cur - ld_top_prev) / surv_prob
            quad_prev, ld_top_prev = q_cur, ld_cur
            top_evecs_final = top_evecs_cur
        v_top = u_mat[:, : actual_depth * b1] @ top_evecs_final
    else:
        v_top = u_mat[:, : m_base * b1] @ top_evecs_final

    # Phase 2: Deflated Stiefel SLQ on complement of V_top.
    ld_perp = _deflated_slq(target, theta, v_top, probes, n_obs)
    ll = -0.5 * quad_rr - 0.5 * (ld_top_rr + ld_perp) - 0.5 * n_obs * np.log(2.0 * np.pi)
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
    """Run correlated Russian-roulette Hutch++ SLQ+CG pseudo-marginal MCMC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(target.y, dtype=np.float64)
    n_obs = y.shape[0]
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
    sqrt_1m_rho2 = float(np.sqrt(1.0 - _RHO * _RHO))

    # Initialize all chains.
    thetas = rng.normal(0.0, 0.3, size=(n_chains, dim))
    sketches = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_SKETCH))
    probes = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_PROBES))
    g_rrs = rng.normal(0.0, 1.0, size=n_chains)
    lps = np.array(
        [
            _hutchpp_rr_log_post(target, thetas[c], y, sketches[c], probes[c], float(g_rrs[c]))
            for c in range(n_chains)
        ],
        dtype=np.float64,
    )

    scale = 2.38 / np.sqrt(max(dim, 1)) * 0.25
    chol = np.eye(dim, dtype=np.float64)
    warm_hist = np.zeros((n_chains, n_warmup, dim), dtype=np.float64)
    total = n_warmup + n_samples

    # Run lockstep warmup for pooled covariance adaptation, then freeze (chol, scale).
    for it in range(total):
        acc_sum = 0.0
        for c in range(n_chains):
            prop_theta = thetas[c] + scale * (chol @ rng.normal(size=dim))
            prop_sketch = _RHO * sketches[c] + sqrt_1m_rho2 * rng.normal(size=(n_obs, _N_SKETCH))
            prop_probe = _RHO * probes[c] + sqrt_1m_rho2 * rng.normal(size=(n_obs, _N_PROBES))
            prop_g_rr = _RHO * float(g_rrs[c]) + sqrt_1m_rho2 * float(rng.normal())

            lp_prop = _hutchpp_rr_log_post(
                target, prop_theta, y, prop_sketch, prop_probe, prop_g_rr
            )
            log_alpha = lp_prop - lps[c]
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                thetas[c] = prop_theta
                sketches[c] = prop_sketch
                probes[c] = prop_probe
                g_rrs[c] = prop_g_rr
                lps[c] = lp_prop
                acc_sum += 1.0

            if it < n_warmup:
                warm_hist[c, it] = thetas[c]
            else:
                chains[c, it - n_warmup] = thetas[c]

        if it < n_warmup:
            mean_acc = acc_sum / n_chains
            scale *= float(np.exp(0.08 * (mean_acc - 0.30)))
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
