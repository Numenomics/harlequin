"""Path-Integral Ring-Polymer MCMC with exact marginal invariance (Project 40).

Maintains P beads Q = (q_0, ..., q_{P-1}) in R^{P x D} targeting the exact
tempered product distribution

    Pi(Q) proportional to prod_{k=0}^{P-1} pi(q_k)^{beta_k},   beta_0 = 1 > beta_1 > ... > beta_{P-1} > 0,

whose physical-bead marginal (k = 0) is identically the classical target pi.

Each iteration composes two exact, detailed-balance-preserving moves using only
the metered target oracle (log_prob_and_grad):

1. Normal-mode Ring-Polymer HMC proposal:
   Evolves (Q, P_mom) under the coupled ring-polymer Hamiltonian
       H_RP(Q, P) = -sum_k beta_k log pi(q_k) + (kappa/2) sum_k ||q_{(k+1)%P} - q_k||^2 + 0.5 ||P||^2
   using a symmetric splitting of half potential kicks and exact harmonic
   spring rotations in the orthogonal normal-mode basis of the ring Laplacian.
   Because the integrator is symplectic, volume-preserving, and time-reversible,
   accepting the endpoint against the exact uncoupled Hamiltonian
       H_target(Q, P) = -sum_k beta_k log pi(q_k) + 0.5 ||P||^2
   satisfies exact detailed balance for Pi(Q) for any spring stiffness kappa >= 0.

2. Ring bead-exchange sweeps:
   Proposes adjacent-bead swaps (k, k+1) with exact Metropolis-Hastings ratio
   exp((beta_k - beta_{k+1}) * (log pi(q_{k+1}) - log pi(q_k))). Cached log
   densities and gradients are swapped in place with zero extra oracle calls.
"""

from __future__ import annotations

import numpy as np


def _ring_normal_modes(n_beads: int, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (omegas, C) for the P-bead periodic ring Laplacian with stiffness kappa."""
    lap = np.zeros((n_beads, n_beads), dtype=np.float64)
    if n_beads > 1 and kappa > 0.0:
        for k in range(n_beads):
            lap[k, k] = 2.0 * kappa
            lap[k, (k + 1) % n_beads] -= kappa
            lap[k, (k - 1) % n_beads] -= kappa
    eigvals, eigvecs = np.linalg.eigh(lap)
    eigvals = np.maximum(eigvals, 0.0)
    omegas = np.sqrt(eigvals)
    return omegas, eigvecs


def _normal_mode_spring_step(
    q: np.ndarray,
    p: np.ndarray,
    omegas: np.ndarray,
    c_mat: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact symplectic evolution of the free ring-polymer harmonic springs."""
    qm = c_mat.T @ q
    pm = c_mat.T @ p

    qm_new = np.empty_like(qm)
    pm_new = np.empty_like(pm)
    for m, w in enumerate(omegas):
        if w < 1e-12:
            qm_new[m] = qm[m] + dt * pm[m]
            pm_new[m] = pm[m]
        else:
            cw = np.cos(w * dt)
            sw = np.sin(w * dt)
            qm_new[m] = cw * qm[m] + (sw / w) * pm[m]
            pm_new[m] = cw * pm[m] - (w * sw) * qm[m]

    return c_mat @ qm_new, c_mat @ pm_new


def _rp_hmc_step(
    target,
    q: np.ndarray,
    lps: np.ndarray,
    grads: np.ndarray,
    betas: np.ndarray,
    omegas: np.ndarray,
    c_mat: np.ndarray,
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Reversible normal-mode Ring-Polymer HMC step with exact MH against Pi(Q)."""
    n_beads = q.shape[0]
    p0 = rng.normal(size=q.shape)
    h0 = -float(np.dot(betas, lps)) + 0.5 * float(np.sum(p0 * p0))

    q_cur = q.copy()
    p_cur = p0 + 0.5 * step_size * (betas[:, None] * grads)
    lps_cur = lps.copy()
    grads_cur = grads.copy()

    for step in range(n_leapfrog):
        q_cur, p_cur = _normal_mode_spring_step(q_cur, p_cur, omegas, c_mat, step_size)
        for k in range(n_beads):
            lp_k, g_k = target.log_prob_and_grad(q_cur[k])
            lps_cur[k] = lp_k
            grads_cur[k] = g_k
        if step != n_leapfrog - 1:
            p_cur = p_cur + step_size * (betas[:, None] * grads_cur)

    p_cur = p_cur + 0.5 * step_size * (betas[:, None] * grads_cur)

    if not (np.all(np.isfinite(q_cur)) and np.all(np.isfinite(lps_cur)) and np.all(np.isfinite(p_cur))):
        return q, lps, grads, False

    h1 = -float(np.dot(betas, lps_cur)) + 0.5 * float(np.sum(p_cur * p_cur))
    if np.log(rng.uniform()) < h0 - h1:
        return q_cur, lps_cur, grads_cur, True
    return q, lps, grads, False


def _bead_exchange_sweeps(
    q: np.ndarray,
    lps: np.ndarray,
    grads: np.ndarray,
    betas: np.ndarray,
    n_sweeps: int,
    rng: np.random.Generator,
) -> None:
    """Exact adjacent-bead swap sweeps along the ring (zero target evaluations)."""
    n_beads = q.shape[0]
    for _ in range(n_sweeps):
        for parity in (0, 1):
            for k in range(parity, n_beads - 1, 2):
                log_alpha = (betas[k] - betas[k + 1]) * (lps[k + 1] - lps[k])
                if log_alpha >= 0.0 or np.log(rng.uniform()) < log_alpha:
                    q[[k, k + 1]] = q[[k + 1, k]]
                    lps[[k, k + 1]] = lps[[k + 1, k]]
                    grads[[k, k + 1]] = grads[[k + 1, k]]


def run_ring_polymer_mcmc(
    target,
    n_chains: int = 8,
    n_samples: int = 200,
    seed: int = 0,
    n_burnin: int = 20,
    n_beads: int = 4,
    beta_min: float = 0.10,
    kappa: float = 0.01,
    step_size: float = 0.60,
    n_leapfrog: int = 2,
    n_swap_sweeps: int = 4,
) -> np.ndarray:
    """Run exact-marginal P-bead Ring-Polymer MCMC, returning shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    betas = np.geomspace(1.0, beta_min, n_beads)
    omegas, c_mat = _ring_normal_modes(n_beads, kappa)

    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 1.0, size=(n_beads, dim))
        lps = np.empty(n_beads, dtype=np.float64)
        grads = np.empty((n_beads, dim), dtype=np.float64)
        for k in range(n_beads):
            lps[k], grads[k] = target.log_prob_and_grad(q[k])

        for t in range(n_burnin + n_samples):
            # Vary step size slightly for ergodicity (deterministic draw from rng, symmetric)
            eps = step_size * rng.uniform(0.85, 1.15)
            q, lps, grads, _ = _rp_hmc_step(
                target, q, lps, grads, betas, omegas, c_mat, eps, n_leapfrog, rng
            )
            _bead_exchange_sweeps(q, lps, grads, betas, n_swap_sweeps, rng)

            if t >= n_burnin:
                chains[c, t - n_burnin] = q[0]

    return chains
