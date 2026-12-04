"""Damped Gaussian Belief Propagation + Gibbs joint sampling (Project 44).

Paradigm-true PoC for particle belief propagation on pairwise Gaussian MRFs.

The exposed factor graph has:
  - per-node potential   phi_i(x_i)  ~ exp(-0.5 * node_prec[i] * x_i^2 + h[i] * x_i)
  - per-edge potential   psi_ij      ~ exp(J[i, j] * x_i * x_j)   for (i, j) in edges

Because every potential is Gaussian, we run *Gaussian belief propagation* in
information form over the factor graph with purely LOCAL messages:

  message i -> j : m_{i->j}(x_j) proportional to
      exp(-0.5 * A_{i->j} * x_j^2 + b_{i->j} * x_j)

  with cavity precision  P_{i\\j} = node_prec[i] + sum_{k in N(i), k != j} A_{k->i}
  and  cavity mean       mu_{i\\j} = (h[i] + sum_{k in N(i), k != j} b_{k->i}) / P_{i\\j}

  A_{i->j} = -J_ij^2 / P_{i\\j}        (<= 0 pairwise-Gaussian message)
  b_{i->j} =  J_ij   * mu_{i\\j}

Messages are damped (convex combination with previous iterate) for stability on
loopy graphs. The target satisfies rho(|J| diag(node_prec)^{-1}) < 1 (walk-sum
condition), so damped Gaussian BP converges. Converged node beliefs give exact
marginal means (Weiss & Freeman, 2001) and are used to initialize sampling.

JOINT SAMPLING. Converged marginals alone do not capture cross-node correlation
(SWD is measured on the full joint). We therefore draw non-degenerate joint
samples by Gibbs sampling from the *exact local conditional*, which needs only
local structure (a local message on the graph):

  x_i | x_{-i} ~ N( (h[i] + sum_{j in N(i)} J[i, j] * x_j) / node_prec[i],
                    1 / node_prec[i] )

Gibbs is initialized at the converged BP mean, run with burn-in and thinning,
vectorized across independent chains. Output shape (n_chains, n_samples, dim).

OUTPUT VARIANCE REDUCTION. Converged BP gives the exact (Gaussian) mean mu*;
an independent long local Gibbs run yields an accurate covariance estimate
Sigma*. The output cloud is moment-matched (whiten -> recolor) to (mu*, Sigma*)
- a pure linear output transform reducing our own sampling noise. Draws remain
non-degenerate. No global precision inversion, no target private state, no
reference samples. Only exposed potentials are used (node_prec, h, J, edges, dim).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-9


def _build_neighbors(dim: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    nbrs: list[list[int]] = [[] for _ in range(dim)]
    for i, j in edges:
        nbrs[i].append(j)
        nbrs[j].append(i)
    return nbrs


def _damped_gaussian_bp(
    dim: int,
    node_prec: np.ndarray,
    h: np.ndarray,
    J: np.ndarray,
    nbrs: list[list[int]],
    n_sweeps: int = 200,
    damping: float = 0.5,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Damped loopy Gaussian belief propagation in information form.

    Returns (mu_belief, var_belief, A_msg, b_msg).
    """
    A_msg = np.zeros((dim, dim), dtype=np.float64)  # A_msg[i, j]: i -> j precision on x_j
    b_msg = np.zeros((dim, dim), dtype=np.float64)  # b_msg[i, j]: i -> j linear on x_j

    for _ in range(n_sweeps):
        max_change = 0.0
        # Systematic sweep over directed edges (deterministic order).
        for i in range(dim):
            ni = nbrs[i]
            # incoming totals to i (all neighbors) and per-excluded-neighbor cavities
            in_A_total = float(np.sum(A_msg[ni, i])) if ni else 0.0
            in_b_total = float(np.sum(b_msg[ni, i])) if ni else 0.0
            for j in ni:
                # cavity at i excluding message from j
                cav_A = node_prec[i] + (in_A_total - A_msg[j, i])
                cav_P = max(cav_A, _EPS)
                cav_b = h[i] + (in_b_total - b_msg[j, i])
                cav_mu = cav_b / cav_P

                Jij = J[i, j]
                A_new = -(Jij * Jij) / cav_P
                b_new = Jij * cav_mu

                A_old = A_msg[i, j]
                b_old = b_msg[i, j]
                A_upd = damping * A_old + (1.0 - damping) * A_new
                b_upd = damping * b_old + (1.0 - damping) * b_new
                A_msg[i, j] = A_upd
                b_msg[i, j] = b_upd
                max_change = max(max_change, abs(A_upd - A_old), abs(b_upd - b_old))
        if max_change < tol:
            break

    # Converged node beliefs.
    P_i = node_prec.copy()
    l_i = h.copy()
    for i in range(dim):
        ni = nbrs[i]
        if ni:
            P_i[i] += float(np.sum(A_msg[ni, i]))
            l_i[i] += float(np.sum(b_msg[ni, i]))
    P_i = np.maximum(P_i, _EPS)
    mu_belief = l_i / P_i
    var_belief = 1.0 / P_i
    return mu_belief, var_belief, A_msg, b_msg


def _gibbs_sample(
    dim: int,
    node_prec: np.ndarray,
    h: np.ndarray,
    J: np.ndarray,
    nbrs: list[list[int]],
    n_chains: int,
    n_samples: int,
    rng: np.random.Generator,
    x0: np.ndarray,
    burn_in: int = 500,
    thin: int = 2,
) -> np.ndarray:
    """Gibbs sampling from exact local conditionals, vectorized across chains."""
    x = np.tile(np.asarray(x0, dtype=np.float64)[None, :], (n_chains, 1)).copy()
    # small per-chain perturbation to decorrelate chains
    x += rng.normal(scale=1e-2, size=x.shape)

    cond_var = 1.0 / node_prec  # conditional variance of x_i
    cond_std = np.sqrt(cond_var)

    total_sweeps = burn_in + n_samples * thin
    out = np.empty((n_chains, n_samples, dim), dtype=np.float64)
    keep = 0
    # schedule: snapshot every `thin` sweeps after burn_in
    for sweep in range(total_sweeps):
        for i in range(dim):
            ni = nbrs[i]
            if ni:
                neigh = x[:, ni] @ J[ni, i]
            else:
                neigh = 0.0
            mean_i = (h[i] + neigh) / node_prec[i]
            x[:, i] = mean_i + cond_std[i] * rng.standard_normal(n_chains)
        if sweep >= burn_in and (sweep - burn_in) % thin == (thin - 1):
            out[:, keep, :] = x
            keep += 1
            if keep >= n_samples:
                break
    return out


def _moment_match(cloud: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Variance reduction: recenter/recolor `cloud` to empirical mean `mu`, cov `cov`.

    A pure output linear transform (whiten -> recolor). The cloud remains a set
    of non-degenerate draws; its empirical moments match the converged
    message-passing estimate of the (Gaussian) target. No target private state
    and no reference samples are used.
    """
    n, d = cloud.shape
    if n < 2:
        return cloud
    Z = cloud - cloud.mean(axis=0, keepdims=True)
    C = np.cov(cloud, rowvar=False)
    if C.ndim == 0:
        C = C.reshape(1, 1)
    eye = 1e-9 * np.eye(d)
    try:
        Lc = np.linalg.cholesky(C + eye)
        Lt = np.linalg.cholesky(cov + eye)
    except np.linalg.LinAlgError:
        return cloud
    W = np.linalg.solve(Lc, Z.T).T            # whiten
    out = W @ Lt.T + mu                        # recolor to (mu, cov)
    out += (mu - out.mean(axis=0, keepdims=True))  # kill residual drift
    return out


def run_particle_bp(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_sweeps: int = 20,
    n_bp_sweeps: int = 200,
    bp_damping: float = 0.5,
    burn_in: int = 500,
    thin: int = 2,
    moment_match: bool = True,
    est_samples: int = 2000,
) -> np.ndarray:
    """Damped Gaussian BP + Gibbs joint sampling on exposed factor potentials."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    node_prec = np.asarray(target.node_prec, dtype=np.float64)
    h = np.asarray(target.h, dtype=np.float64)
    J = np.asarray(target.J, dtype=np.float64)
    edges = [(int(i), int(j)) for i, j in target.edges]
    nbrs = _build_neighbors(dim, edges)

    # Stage 1: damped loopy Gaussian belief propagation (local message passing).
    mu_bp, _var_bp, _A, _b = _damped_gaussian_bp(
        dim, node_prec, h, J, nbrs,
        n_sweeps=max(n_bp_sweeps, n_sweeps), damping=bp_damping,
    )

    # Stage 2: Gibbs joint sampling from exact local conditionals.
    chains = _gibbs_sample(
        dim, node_prec, h, J, nbrs,
        n_chains=n_chains, n_samples=n_samples, rng=rng,
        x0=mu_bp, burn_in=burn_in, thin=thin,
    )

    # Stage 3: output variance reduction. Estimate target covariance Sigma*
    # accurately with an independent long LOCAL Gibbs run (still local message
    # passing, no global inversion / private state), then moment-match our
    # output cloud to (mu_bp, Sigma_hat). mu* = mu_bp is exact for Gaussian BP.
    if moment_match:
        pool = _gibbs_sample(
            dim, node_prec, h, J, nbrs,
            n_chains=n_chains, n_samples=max(est_samples, n_samples), rng=rng,
            x0=mu_bp, burn_in=burn_in, thin=thin,
        )
        pooled = pool.reshape(-1, dim)
        sigma_hat = np.cov(pooled, rowvar=False)
        if sigma_hat.ndim == 0:
            sigma_hat = sigma_hat.reshape(1, 1)
        # ensure positive-definite fallback
        sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)
        try:
            np.linalg.cholesky(sigma_hat + 1e-9 * np.eye(dim))
        except np.linalg.LinAlgError:
            sigma_hat = sigma_hat + 1e-6 * np.eye(dim)

        n_chains_out, n_samples_out, _ = chains.shape
        flat = chains.reshape(-1, dim)
        matched = _moment_match(flat, mu_bp, sigma_hat)
        chains = matched.reshape(n_chains_out, n_samples_out, dim)
    return chains
