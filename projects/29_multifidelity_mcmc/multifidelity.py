"""3-Level Multilevel Delayed-Acceptance (MLDA) MCMC sampler (Project 29).

Implements exact 3-level Delayed-Acceptance MCMC (Christen & Fox 2005;
Dodwell et al. 2019) over coarse (level 0, cost 1), medium (level 1, cost 10),
and fine (level 2, cost 100) posterior approximations:

1. Coarse warmup (level 0 only): runs an adaptive MALA chain to locate the
   typical set and estimate a preconditioner L_0 and whitened step size eps_0,
   which are then frozen before sampling.
2. Exact 3-level MLDA sampling:
   - Level 0 sub-chain runs m_0 preconditioned MALA steps (pi_0-reversible).
   - Level 1 screens the proposal with exact delayed-acceptance probability
     min(1, exp((lp1' - lp0') - (lp1 - lp0))), forming a pi_1-reversible kernel.
   - Level 2 evaluates only level-1 survivors and accepts with exact
     delayed-acceptance probability min(1, exp((lp2' - lp1') - (lp2 - lp1))),
     yielding exact detailed balance for the fine-grid posterior pi_2 on any
     Gaussian or non-Gaussian target.
"""

from __future__ import annotations

import numpy as np


def _remaining(target) -> int:
    """Coarse-equivalent budget still available on target."""
    return int(getattr(target, "max_cost", 10_000) - getattr(target, "total_cost", 0))


def _precond_mala_step(
    target,
    q: np.ndarray,
    lp: float,
    g: np.ndarray,
    L: np.ndarray,
    L_inv: np.ndarray,
    eps: float,
    level: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """One pi_level-reversible preconditioned MALA step in whitened coordinates."""
    dim = q.shape[0]
    eps2 = eps * eps
    # Whitened gradient: g_u = L^T g
    g_u = L.T @ g
    z = rng.normal(size=dim)
    du = 0.5 * eps2 * g_u + eps * z
    q_prop = q + L @ du

    lp_p, g_p = target.log_prob_and_grad(q_prop, level=level)
    g_u_p = L.T @ g_p

    # Forward density in u-space: u_p - u = du, mean_fwd = 0.5 * eps2 * g_u
    fwd = -0.5 / eps2 * float(np.sum((du - 0.5 * eps2 * g_u) ** 2))
    # Backward density in u-space: u - u_p = -du, mean_bwd = 0.5 * eps2 * g_u_p
    bwd = -0.5 / eps2 * float(np.sum((-du - 0.5 * eps2 * g_u_p) ** 2))

    log_alpha = (lp_p + bwd) - (lp + fwd)
    if np.log(rng.uniform()) < log_alpha:
        return q_prop, lp_p, g_p, True
    return q, lp, g, False


def _coarse_warmup(
    target,
    dim: int,
    rng: np.random.Generator,
    n_adapt: int = 240,
    n_tune: int = 80,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run level-0 warmup to estimate and freeze preconditioner L and whitened step eps."""
    q = rng.normal(0.0, 0.5, size=dim)
    lp, g = target.log_prob_and_grad(q, level=0)
    eye = np.eye(dim, dtype=np.float64)
    eps = 0.45
    acc = 0
    prop = 0
    samples = []

    for t in range(n_adapt):
        q, lp, g, accepted = _precond_mala_step(target, q, lp, g, eye, eye, eps, 0, rng)
        acc += int(accepted)
        prop += 1
        if t >= n_adapt // 3:
            samples.append(q.copy())
        if (t + 1) % 20 == 0:
            rate = acc / max(prop, 1)
            eps = float(np.clip(eps * np.exp(0.5 * (rate - 0.57)), 1e-3, 3.0))
            acc = 0
            prop = 0

    arr = np.asarray(samples, dtype=np.float64)
    cov = np.cov(arr, rowvar=False)
    if np.ndim(cov) == 0:
        cov = np.eye(dim, dtype=np.float64) * float(cov)
    cov = 0.5 * (cov + cov.T) + 1e-5 * np.eye(dim, dtype=np.float64)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-5)
        L = eigvecs @ np.diag(np.sqrt(eigvals))
    L_inv = np.linalg.inv(L)

    # Tune whitened step size on level 0, then freeze
    eps_w = 1.0 / (dim ** (1.0 / 6.0))
    acc = 0
    prop = 0
    for t in range(n_tune):
        q, lp, g, accepted = _precond_mala_step(target, q, lp, g, L, L_inv, eps_w, 0, rng)
        acc += int(accepted)
        prop += 1
        if (t + 1) % 20 == 0:
            rate = acc / max(prop, 1)
            eps_w = float(np.clip(eps_w * np.exp(0.5 * (rate - 0.60)), 0.05, 2.5))
            acc = 0
            prop = 0

    return q, lp, g, L, L_inv, eps_w


def run_multifidelity_mcmc(
    target,
    dim: int,
    seed: int = 0,
    m0: int = 6,
    m1: int = 1,
    n_burn: int = 4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run 3-level Multilevel Delayed-Acceptance (MLDA) MCMC targeting level 2.

    Returns (particles, log_weights, fine_accept_rate).
    """
    dim = int(dim)
    rng = np.random.default_rng(seed)

    # Stage 1: coarse warmup to fit and freeze preconditioner L and step size eps_w
    q, lp0, g0, L, L_inv, eps_w = _coarse_warmup(target, dim, rng, n_adapt=240, n_tune=80)

    # Initialize medium and fine log-densities at the coarse stationary draw
    lp1 = float(target.log_prob(q, level=1))
    lp2 = float(target.log_prob(q, level=2))

    # Stage 2: exact 3-level MLDA MCMC with frozen (L, eps_w)
    # Worst-case cost of one outer MLDA step: m1 * (m0 * 1 + 10) + 100
    step_reserve = m1 * (m0 * 1 + 10) + 100
    samples: list[np.ndarray] = []
    fine_prop = 0
    fine_acc = 0
    step_idx = 0

    while _remaining(target) >= step_reserve:
        # Level-1 sub-chain (m1 steps of level-0->level-1 delayed acceptance)
        q_sub, lp0_sub, g0_sub, lp1_sub = q.copy(), lp0, g0.copy(), lp1
        moved_l1 = False

        for _ in range(m1):
            q_c, lp0_c, g0_c = q_sub.copy(), lp0_sub, g0_sub.copy()
            moved_l0 = False
            for _ in range(m0):
                q_c, lp0_c, g0_c, acc0 = _precond_mala_step(
                    target, q_c, lp0_c, g0_c, L, L_inv, eps_w, 0, rng
                )
                if acc0:
                    moved_l0 = True

            if moved_l0:
                lp1_c = float(target.log_prob(q_c, level=1))
                log_a1 = (lp1_c - lp0_c) - (lp1_sub - lp0_sub)
                if np.log(rng.uniform()) < log_a1:
                    q_sub, lp0_sub, g0_sub, lp1_sub = q_c, lp0_c, g0_c, lp1_c
                    moved_l1 = True

        # Level-2 (fine) exact delayed acceptance
        if moved_l1:
            lp2_sub = float(target.log_prob(q_sub, level=2))
            fine_prop += 1
            log_a2 = (lp2_sub - lp1_sub) - (lp2 - lp1)
            if np.log(rng.uniform()) < log_a2:
                q, lp0, g0, lp1, lp2 = q_sub, lp0_sub, g0_sub, lp1_sub, lp2_sub
                fine_acc += 1

        step_idx += 1
        if step_idx > n_burn:
            samples.append(q.copy())

    if not samples:
        samples.append(q.copy())

    particles = np.asarray(samples, dtype=np.float64)
    log_weights = np.full(particles.shape[0], -np.log(particles.shape[0]), dtype=np.float64)
    acc_rate = float(fine_acc / max(fine_prop, 1))
    return particles, log_weights, acc_rate
