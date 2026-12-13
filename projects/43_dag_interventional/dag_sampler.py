"""DAG-aware interventional and moral-graph preconditioned MCMC (Project 43).

Uses ONLY the public DAG adjacency matrix ``target.adj`` and metered oracle
calls (``target.log_prob_and_grad`` / ``target.log_prob``):

1. Moral-graph precision estimation (discarded warmup):
   From ``target.adj``, constructs the Markov blanket of every node (the node,
   its parents, its children, and its co-parents).  Collects a small number of
   metered gradient evaluations around a pilot trajectory and fits each row of
   the sparse moral-graph precision matrix P_hat restricted to that node's
   Markov blanket, plus structural parent-child slopes W_hat restricted to
   directed edges ``adj[i, j] == 1``.

2. Frozen exact Tier-2 sampling kernel:
   - Moral-graph preconditioned HMC with mass matrix M = P_hat (M^{-1} = P_hat^{-1}),
     whitening the causal DAG correlations with exact Metropolis-Hastings.
   - Causal ``do``-interventional proposals: perturb a randomly chosen node i
     by delta and propagate the intervention downstream along the DAG via
     Delta x = delta * (I - W_hat)^{-1} e_i, accepted with exact symmetric MH.
"""

from __future__ import annotations

import numpy as np


def _markov_blankets(adj: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-node parents and moral-graph Markov blankets from DAG adjacency."""
    dim = adj.shape[0]
    moral = np.eye(dim, dtype=bool)
    parents = []
    for i in range(dim):
        pa = np.where(adj[i] > 0.0)[0].astype(np.int64)
        parents.append(pa)
        for p in pa:
            moral[i, p] = True
            moral[p, i] = True
        for a in range(len(pa)):
            for b in range(a + 1, len(pa)):
                moral[pa[a], pa[b]] = True
                moral[pa[b], pa[a]] = True
    blankets = [np.where(moral[i])[0].astype(np.int64) for i in range(dim)]
    return parents, blankets


def _fit_dag_geometry(
    target,
    adj: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate sparse moral-graph precision, causal propagator, and pilot mode."""
    dim = int(target.dim)
    parents, blankets = _markov_blankets(adj)
    max_mb = max(len(b) for b in blankets)
    n_probes = max(max_mb + 4, 12)

    # Probe gradients around a short gradient-ascent path (all metered calls)
    x = np.zeros(dim, dtype=np.float64)
    lp, g = target.log_prob_and_grad(x)
    xs = [x.copy()]
    gs = [g.copy()]

    for step in range(n_probes):
        # Mix a gentle ascent step with isotropic probe direction so Delta X spans every Markov blanket
        gnorm = float(np.linalg.norm(g))
        ascent = (0.25 / max(gnorm, 1.0)) * g if step < 4 else np.zeros(dim)
        probe = x + ascent + 0.5 * rng.standard_normal(dim)
        lp_p, g_p = target.log_prob_and_grad(probe)
        xs.append(probe.copy())
        gs.append(g_p.copy())
        if np.isfinite(lp_p) and lp_p > lp:
            x, lp, g = probe, lp_p, g_p

    X = np.asarray(xs, dtype=np.float64)
    G = np.asarray(gs, dtype=np.float64)
    dX = X[1:] - X[0]        # (M, D)
    dG = -(G[1:] - G[0])     # (M, D), since H dx ~= -dg

    # Fit each row of the sparse precision matrix restricted to its Markov blanket
    P = np.zeros((dim, dim), dtype=np.float64)
    ridge = 1e-4
    for i in range(dim):
        mb = blankets[i]
        A = dX[:, mb]
        b = dG[:, i]
        ata = A.T @ A + ridge * np.eye(len(mb))
        atb = A.T @ b
        P[i, mb] = np.linalg.solve(ata, atb)

    P = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P)
    eigvals = np.maximum(eigvals, 1e-3)
    P = (eigvecs * eigvals) @ eigvecs.T
    P_inv = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    P_inv = 0.5 * (P_inv + P_inv.T)

    # Estimate mode via one Newton step from anchor X[0] (clamped for non-Gaussian safety)
    newton_step = P_inv @ G[0]
    step_norm = float(np.linalg.norm(newton_step))
    if step_norm > 20.0:
        newton_step = newton_step * (20.0 / step_norm)
    mu_hat = X[0] + newton_step

    # Estimate structural parent-child slopes W_hat restricted to edges adj[i, j] > 0
    W_hat = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        pa = parents[i]
        if len(pa) > 0:
            # Conditional regression of x_i on x_pa under P_inv
            cov_pp = P_inv[np.ix_(pa, pa)] + 1e-6 * np.eye(len(pa))
            cov_ip = P_inv[i, pa]
            W_hat[i, pa] = np.linalg.solve(cov_pp, cov_ip)

    # Causal intervention propagation matrix T = (I - W_hat)^{-1}
    T = np.linalg.solve(np.eye(dim) - W_hat, np.eye(dim))
    return P, P_inv, T, mu_hat


def _preconditioned_hmc_step(
    target,
    x: np.ndarray,
    lp: float,
    g: np.ndarray,
    chol_prec: np.ndarray,
    p_inv: np.ndarray,
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact Metropolis-Hastings HMC step with mass M = P (M^{-1} = P_inv)."""
    dim = x.shape[0]
    # p ~ N(0, P) via p = chol(P) @ z, kinetic = 0.5 * p^T P^{-1} p = 0.5 * ||z||^2
    z0 = rng.standard_normal(dim)
    p0 = chol_prec @ z0
    kin0 = 0.5 * float(z0 @ z0)

    q = x.copy()
    p = p0 + 0.5 * step_size * g
    lp_q, g_q = lp, g
    for s in range(n_leapfrog):
        q = q + step_size * (p_inv @ p)
        lp_q, g_q = target.log_prob_and_grad(q)
        if s != n_leapfrog - 1:
            p = p + step_size * g_q
    p = p + 0.5 * step_size * g_q

    if not (np.isfinite(lp_q) and np.all(np.isfinite(q)) and np.all(np.isfinite(p))):
        return x, lp, g

    kin1 = 0.5 * float(p @ (p_inv @ p))
    log_alpha = (lp_q - kin1) - (lp - kin0)
    if log_alpha >= 0.0 or np.log(rng.uniform()) < log_alpha:
        return q, lp_q, g_q
    return x, lp, g


def _interventional_do_step(
    target,
    x: np.ndarray,
    lp: float,
    g: np.ndarray,
    T: np.ndarray,
    node_scales: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact symmetric causal do-intervention proposal propagating downstream via T."""
    dim = x.shape[0]
    node = int(rng.integers(0, dim))
    delta = rng.normal(0.0, node_scales[node])
    q = x + delta * T[:, node]
    lp_q, g_q = target.log_prob_and_grad(q)
    if np.isfinite(lp_q) and (lp_q >= lp or np.log(rng.uniform()) < lp_q - lp):
        return q, lp_q, g_q
    return x, lp, g


def run_dag_sampler(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_burnin: int = 12,
    step_size: float = 0.78,
    n_leapfrog: int = 2,
    do_prob: float = 0.05,
) -> np.ndarray:
    """Run DAG-aware interventional and moral-graph preconditioned MCMC."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    adj = np.asarray(target.adj, dtype=np.float64)

    # Discarded warmup: learn sparse moral-graph precision & causal propagator
    P, P_inv, T, mu_hat = _fit_dag_geometry(target, adj, rng)
    chol_prec = np.linalg.cholesky(P + 1e-8 * np.eye(dim))
    chol_cov = np.linalg.cholesky(P_inv + 1e-8 * np.eye(dim))
    node_scales = 1.2 / np.sqrt(np.maximum(np.diag(P), 1e-6))

    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        x = mu_hat + chol_cov @ rng.standard_normal(dim)
        lp, g = target.log_prob_and_grad(x)

        for t in range(n_burnin + n_samples):
            if rng.uniform() < do_prob:
                x, lp, g = _interventional_do_step(target, x, lp, g, T, node_scales, rng)
            else:
                eps = step_size * rng.uniform(0.85, 1.15)
                x, lp, g = _preconditioned_hmc_step(
                    target, x, lp, g, chol_prec, P_inv, eps, n_leapfrog, rng
                )
            if t >= n_burnin:
                chains[c, t - n_burnin] = x

    return chains
