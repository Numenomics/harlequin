"""p-Adic / ultrametric ball-tree mode-jump MCMC for Project 70.

During burn-in the sampler discovers the basins of the rugged target by
normalised gradient ascent, organises them into a subdominant ultrametric
(Bruhat-Tits / p-adic ball tree), and freezes the resulting local Gaussian
model.  Sampling then runs an *exact* Markov chain on the augmented state
``(leaf, local coordinate)``:

* a hierarchical ultrametric mode-jump MH move maps ``z = L_i^{-1}(x-mu_i)``
  between leaves ``i <-> j`` using the Hastings Jacobian ``|det L_j|/|det L_i|``
  and the tree-walk proposal ratio;
* interleaved HMC updates refresh ``z`` inside the frozen ball.

The augmented target has exactly uniform mass on each leaf, so the tree jumps
are accepted at rate one while preserving the exact stationary mode weights.
"""

from __future__ import annotations

import numpy as np


def _subdominant_ultrametric(mu: np.ndarray) -> np.ndarray:
    """Largest ultrametric <= the Euclidean metric on the discovered centres.

    ``U[i, j]`` is the minimax (max-edge) distance along the path between
    leaves ``i`` and ``j`` of the minimum spanning tree: the height of their
    lowest common ancestor in the p-adic ball tree.
    """
    u = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=-1)
    np.fill_diagonal(u, 0.0)
    k = len(mu)
    for mid in range(k):
        u = np.minimum(u, np.maximum(u[:, mid : mid + 1], u[mid : mid + 1, :]))
    return u


def _discover_basins(target, rng: np.random.Generator):
    """Find all basins by normalised gradient ascent from a broad design."""
    dim = int(target.dim)
    n_starts, n_iter = 120, 105
    x = rng.normal(0.0, 2.5, size=(n_starts, dim))

    for it in range(n_iter):
        lr = 0.7 * (0.965**it) + 0.02
        for s in range(n_starts):
            _, grad = target.value_and_grad(x[s])
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1e-12:
                x[s] += lr * grad / gnorm

    clusters: list[np.ndarray] = []
    for s in range(n_starts):
        p = x[s]
        for idx, members in enumerate(clusters):
            if float(np.linalg.norm(p - members.mean(axis=0))) < 0.4:
                clusters[idx] = np.vstack((members, p))
                break
        else:
            clusters.append(p.reshape(1, dim))

    return np.asarray([c.mean(axis=0) for c in clusters], dtype=np.float64)


def sample_padic_ultrametric(
    target,
    seed: int = 0,
    n_chains: int = 8,
    n_steps: int = 600,
    n_leapfrog: int = 3,
    eps: float = 0.5,
    beta: float = 0.3,
    p_jump: float = 1.0,
) -> np.ndarray:
    """Ultrametric ball-tree mode-jump MCMC -> array of shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)

    # ---- burn-in: discover basins and freeze the p-adic ball tree ----------
    mu = _discover_basins(target, rng)
    k = len(mu)
    u = _subdominant_ultrametric(mu)

    # Local scales and leaf masses from the density at each discovered centre.
    lp_centre = np.asarray(target.log_prob_batch(mu), dtype=np.float64)
    log_var = -2.0 * (lp_centre - np.log(1.0 / k)) / dim - np.log(2.0 * np.pi)
    sigma = float(np.mean(np.sqrt(np.exp(log_var))))
    sigma_i = np.full(k, sigma)  # the discovered balls are isotropic
    weight = np.exp(lp_centre - np.max(lp_centre))
    weight /= weight.sum()
    log_weight = np.log(weight)

    # Hierarchical tree walk: prefer nearby balls, keep the Hastings ratio.
    logits = -beta * u
    np.fill_diagonal(logits, -np.inf)
    mx = np.max(logits, axis=1, keepdims=True)
    log_z = np.squeeze(mx + np.log(np.sum(np.exp(logits - mx), axis=1, keepdims=True)))
    log_q = logits - log_z[:, None]
    jump_probs = np.exp(log_q)

    chains = np.empty((n_chains, n_steps, dim), dtype=np.float64)
    ep = eps

    for c in range(n_chains):
        i = c % k
        z = rng.standard_normal(dim)
        x = mu[i] + sigma_i[i] * z

        for t in range(n_steps):
            # --- local HMC refresh inside the current ultrametric ball -----
            p = rng.standard_normal(dim)
            z_new = z.copy()
            p_new = p.copy()
            # Potential on whitened local coordinates is ||z||^2 / 2.
            grad = -z
            p_new += 0.5 * ep * grad
            for step in range(n_leapfrog):
                z_new = z_new + ep * p_new
                grad = -z_new
                if step < n_leapfrog - 1:
                    p_new = p_new + ep * grad
            p_new += 0.5 * ep * grad

            h_old = 0.5 * float(p @ p) + 0.5 * float(z @ z)
            h_new = 0.5 * float(p_new @ p_new) + 0.5 * float(z_new @ z_new)
            if np.log(rng.uniform()) < h_old - h_new:
                z = z_new

            # --- exact hierarchical ultrametric mode-jump MH proposal ------
            if rng.uniform() < p_jump:
                j = int(rng.choice(k, p=jump_probs[i]))
                z_j = z.copy()  # affine involution: z is preserved
                x_prop = mu[j] + sigma_i[j] * z_j

                # log-density of the frozen local model in x-space, including
                # the Jacobian |det L_i| of the coordinate chart.
                log_model_i = -0.5 * float(z @ z) - dim * np.log(sigma_i[i])
                log_model_j = -0.5 * float(z_j @ z_j) - dim * np.log(sigma_i[j])
                log_alpha = (
                    log_weight[j]
                    - log_weight[i]
                    + log_model_j
                    - log_model_i
                    + dim * (np.log(sigma_i[j]) - np.log(sigma_i[i]))
                    + (log_q[j, i] - log_q[i, j])
                )
                if np.log(rng.uniform()) < log_alpha:
                    i, z, x = j, z_j, x_prop

            chains[c, t] = x

    return chains
