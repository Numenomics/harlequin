"""Ultrametric / p-adic tree-space mode-jump MCMC for Project 70.

During burn-in the sampler discovers local modes by multi-start gradient ascent,
estimates each mode's local covariance from finite-difference Hessians of
``target.value_and_grad``, and builds the subdominant ultrametric (Bruhat-Tits /
p-adic ball tree) over the discovered modes. All tree geometry and local maps
are then frozen before sampling.

Sampling runs an exact ``target``-evaluated Markov chain in ``x``-space by
alternating two ``p``-invariant kernels:

* Preconditioned HMC using ``target.value_and_grad`` with a frozen mass matrix
  and exact Metropolis-Hastings acceptance.
* Ultrametric tree-jump MH moves between Voronoi cells ``V_i <-> V_j`` via the
  affine map ``x_prop = mu_j + L_j @ L_i^{-1} @ (x - mu_i)``, rejecting any
  proposal that lands outside ``V_j`` (preserving invertibility) and accepting
  otherwise with the exact target density ratio, Jacobian ``|det L_j|/|det L_i|``,
  and tree-walk Hastings ratio ``q(i | j) / q(j | i)``.
"""

from __future__ import annotations

import numpy as np


def _subdominant_ultrametric(mu: np.ndarray) -> np.ndarray:
    """Largest ultrametric <= Euclidean distance on discovered mode centers.

    ``U[i, j]`` is the minimax edge length along the minimum-spanning-tree path
    between leaves ``i`` and ``j`` (the height of their lowest common ancestor
    in the p-adic ball tree).
    """
    u = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=-1)
    np.fill_diagonal(u, 0.0)
    k = len(mu)
    for mid in range(k):
        u = np.minimum(u, np.maximum(u[:, mid : mid + 1], u[mid : mid + 1, :]))
    return u


def _discover_modes(
    target,
    rng: np.random.Generator,
    n_starts: int = 64,
    n_iter: int = 60,
    merge_tol: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Find local modes by multi-start normalized gradient ascent and polish."""
    dim = int(target.dim)
    x = rng.normal(0.0, 2.5, size=(n_starts, dim))
    active = np.ones(n_starts, dtype=bool)

    for it in range(n_iter):
        lr = 0.65 * (0.94**it) + 0.015
        for s in range(n_starts):
            if not active[s]:
                continue
            _, grad = target.value_and_grad(x[s])
            gnorm = float(np.linalg.norm(grad))
            if not np.isfinite(gnorm) or gnorm < 1e-4:
                active[s] = False
                continue
            x[s] += lr * grad / gnorm

    clusters: list[list[np.ndarray]] = []
    for s in range(n_starts):
        p = x[s]
        if not np.all(np.isfinite(p)):
            continue
        for members in clusters:
            mean = np.mean(members, axis=0)
            if float(np.linalg.norm(p - mean)) < merge_tol:
                members.append(p)
                break
        else:
            clusters.append([p])

    if not clusters:
        mu = np.zeros((1, dim), dtype=np.float64)
    else:
        mu = np.asarray([np.mean(c, axis=0) for c in clusters], dtype=np.float64)

    # Short backtracking gradient polish at each cluster center.
    grads = np.empty_like(mu)
    for i in range(len(mu)):
        cur = mu[i].copy()
        lp, g = target.value_and_grad(cur)
        step = 0.1
        for _ in range(8):
            gnorm = float(np.linalg.norm(g))
            if gnorm < 1e-6 or not np.isfinite(gnorm):
                break
            cand = cur + step * g / max(gnorm, 1.0)
            lp_c, g_c = target.value_and_grad(cand)
            if np.isfinite(lp_c) and lp_c > lp:
                cur, lp, g = cand, lp_c, g_c
                step = min(step * 1.2, 0.25)
            else:
                step *= 0.5
        mu[i] = cur
        grads[i] = g

    return mu, grads


def _estimate_local_cholesky(
    target,
    mu: np.ndarray,
    grads_at_mu: np.ndarray,
    fd_eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate local Cholesky factor L_i (Sigma_i = L_i L_i^T) via FD Hessian."""
    k, dim = mu.shape
    chols = np.empty((k, dim, dim), dtype=np.float64)
    inv_chols = np.empty((k, dim, dim), dtype=np.float64)
    log_dets = np.empty(k, dtype=np.float64)

    for i in range(k):
        h_mat = np.empty((dim, dim), dtype=np.float64)
        g0 = grads_at_mu[i]
        for d in range(dim):
            x_pert = mu[i].copy()
            x_pert[d] += fd_eps
            _, g_pert = target.value_and_grad(x_pert)
            h_mat[:, d] = (g_pert - g0) / fd_eps

        neg_h = -0.5 * (h_mat + h_mat.T)
        eigvals, eigvecs = np.linalg.eigh(neg_h)
        eigvals = np.clip(eigvals, 1e-2, 1e4)
        sigma_i = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
        sigma_i = 0.5 * (sigma_i + sigma_i.T)
        chol = np.linalg.cholesky(sigma_i)
        chols[i] = chol
        inv_chols[i] = np.linalg.inv(chol)
        log_dets[i] = float(np.sum(np.log(np.diag(chol))))

    return chols, inv_chols, log_dets


def _nearest_mode(x: np.ndarray, mu: np.ndarray) -> int:
    """Voronoi cell index of x under Euclidean distance to frozen centers."""
    diff = mu - x[None, :]
    return int(np.argmin(np.einsum("ij,ij->i", diff, diff)))


def sample_padic_ultrametric(
    target,
    seed: int = 0,
    n_chains: int = 8,
    n_steps: int = 500,
    n_burn: int = 40,
    n_leapfrog: int = 3,
    eps: float = 0.45,
    beta: float = 0.3,
    p_jump: float = 1.0,
) -> np.ndarray:
    """Exact target-evaluated ultrametric tree-jump MCMC -> shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)

    # ---- Burn-in: discover modes, local geometry, and ultrametric tree -----
    mu, grads_at_mu = _discover_modes(target, rng)
    k = len(mu)
    chols, inv_chols, log_dets = _estimate_local_cholesky(target, mu, grads_at_mu)

    # Frozen global preconditioner for local HMC (average local covariance).
    cov_mean = np.mean(np.einsum("kij,klj->kil", chols, chols), axis=0)
    cov_mean = 0.5 * (cov_mean + cov_mean.T)
    hmc_chol = np.linalg.cholesky(cov_mean)

    # Subdominant ultrametric tree-walk proposal q(j | i) for j != i.
    if k > 1:
        u = _subdominant_ultrametric(mu)
        logits = -beta * u
        np.fill_diagonal(logits, -np.inf)
        mx = np.max(logits, axis=1, keepdims=True)
        log_z = np.squeeze(mx + np.log(np.sum(np.exp(logits - mx), axis=1, keepdims=True)), axis=-1)
        log_q = logits - log_z[:, None]
        jump_probs = np.exp(log_q)
    else:
        log_q = np.zeros((1, 1), dtype=np.float64)
        jump_probs = np.ones((1, 1), dtype=np.float64)

    chains = np.empty((n_chains, n_steps, dim), dtype=np.float64)
    total_steps = n_burn + n_steps

    for c in range(n_chains):
        init_mode = c % k
        x = mu[init_mode] + chols[init_mode] @ rng.standard_normal(dim)
        lp, grad = target.value_and_grad(x)

        for step_idx in range(total_steps):
            # --- 1. Exact preconditioned HMC step on target -----------------
            p = rng.standard_normal(dim)
            x_prop = x.copy()
            p_prop = p.copy()
            g_u = hmc_chol.T @ grad

            p_prop += 0.5 * eps * g_u
            valid = True
            lp_prop = lp
            grad_prop = grad
            for lf in range(n_leapfrog):
                x_prop = x_prop + eps * (hmc_chol @ p_prop)
                lp_prop, grad_prop = target.value_and_grad(x_prop)
                if not (np.isfinite(lp_prop) and np.all(np.isfinite(grad_prop))):
                    valid = False
                    break
                g_u = hmc_chol.T @ grad_prop
                if lf < n_leapfrog - 1:
                    p_prop = p_prop + eps * g_u
            if valid:
                p_prop += 0.5 * eps * g_u
                h_old = -lp + 0.5 * float(p @ p)
                h_new = -lp_prop + 0.5 * float(p_prop @ p_prop)
                if np.log(rng.uniform()) < h_old - h_new:
                    x, lp, grad = x_prop, lp_prop, grad_prop

            # --- 2. Exact Voronoi-reversible ultrametric mode-jump MH -------
            if k > 1 and rng.uniform() < p_jump:
                i = _nearest_mode(x, mu)
                j = int(rng.choice(k, p=jump_probs[i]))
                z_local = inv_chols[i] @ (x - mu[i])
                x_jump = mu[j] + chols[j] @ z_local

                # Reject immediately if proposal leaves target Voronoi cell j.
                if _nearest_mode(x_jump, mu) == j:
                    lp_jump, grad_jump = target.value_and_grad(x_jump)
                    if np.isfinite(lp_jump) and np.all(np.isfinite(grad_jump)):
                        log_alpha = (
                            (lp_jump - lp)
                            + (log_dets[j] - log_dets[i])
                            + (log_q[j, i] - log_q[i, j])
                        )
                        if np.log(rng.uniform()) < log_alpha:
                            x, lp, grad = x_jump, lp_jump, grad_jump

            if step_idx >= n_burn:
                chains[c, step_idx - n_burn] = x

    return chains
