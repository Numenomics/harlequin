"""Baseline Manifold & Billiards Sampler: RATTLE-HMC with boundary rejection/reflection.

Implements constrained Hamiltonian Monte Carlo (RATTLE) on implicit manifolds
c(theta) = 0 with hard inequality boundaries g(theta) >= 0.
"""

from __future__ import annotations

import numpy as np


def _project_cotangent(p: np.ndarray, grad_c: np.ndarray) -> np.ndarray:
    denom = float(np.dot(grad_c, grad_c))
    if denom < 1e-16:
        return p
    return p - (float(np.dot(p, grad_c)) / denom) * grad_c


def _rattle_step(
    theta: np.ndarray,
    p: np.ndarray,
    grad_lp_fn,
    c_fn,
    grad_c_fn,
    eps: float,
    n_newton: int = 8,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Single reversible RATTLE leapfrog step on c(theta) = 0."""
    g_lp = grad_lp_fn(theta)
    Jc0 = grad_c_fn(theta)
    p_half = p + 0.5 * eps * g_lp
    # Project half-step momentum
    p_half = _project_cotangent(p_half, Jc0)

    # Solve theta_next = theta + eps * p_half - lambda * Jc0 s.t. c(theta_next) = 0
    theta_next = theta + eps * p_half
    for _ in range(n_newton):
        c_val = float(c_fn(theta_next))
        if abs(c_val) < 1e-11:
            break
        Jc_cur = grad_c_fn(theta_next)
        denom = float(np.dot(Jc_cur, Jc0))
        if abs(denom) < 1e-14:
            return theta, p, False
        theta_next = theta_next - (c_val / denom) * Jc0

    if abs(float(c_fn(theta_next))) > 1e-7:
        return theta, p, False

    # Effective velocity
    p_mid = (theta_next - theta) / eps
    g_lp_next = grad_lp_fn(theta_next)
    Jc1 = grad_c_fn(theta_next)
    p_next = p_mid + 0.5 * eps * g_lp_next
    p_next = _project_cotangent(p_next, Jc1)
    return theta_next, p_next, True


def run_manifold_hmc(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 600,
    burn_in: int = 100,
    step_size: float = 0.12,
    n_leapfrog: int = 5,
) -> np.ndarray:
    """Run RATTLE-HMC on a constrained manifold target."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    n_kept = n_steps - burn_in
    chains = np.zeros((n_chains, n_kept, dim), dtype=np.float64)

    for c in range(n_chains):
        theta = target.init_point(seed + 100 * c)
        lp = float(target.log_prob(theta))

        for t in range(n_steps):
            Jc = target.grad_c(theta)
            p0 = _project_cotangent(rng.normal(size=(dim,)), Jc)
            H0 = -lp + 0.5 * float(np.dot(p0, p0))

            th_cur = theta.copy()
            p_cur = p0.copy()
            valid = True

            for _ in range(n_leapfrog):
                th_next, p_next, ok = _rattle_step(
                    th_cur,
                    p_cur,
                    target.grad_log_prob,
                    target.c_val,
                    target.grad_c,
                    step_size,
                )
                if not ok:
                    valid = False
                    break
                if target.g_val(th_next) < 0.0:
                    # Elastic billiard reflection on inequality boundary, then check
                    ng = target.grad_g(th_next)
                    ng_proj = _project_cotangent(ng, target.grad_c(th_next))
                    n2 = float(np.dot(ng_proj, ng_proj))
                    if n2 > 1e-12:
                        p_cur = _project_cotangent(
                            p_cur - 2.0 * (float(np.dot(p_cur, ng_proj)) / n2) * ng_proj,
                            target.grad_c(th_cur),
                        )
                    valid = False
                    break
                th_cur, p_cur = th_next, p_next

            if valid and target.g_val(th_cur) >= 0.0:
                lp_prop = float(target.log_prob(th_cur))
                H1 = -lp_prop + 0.5 * float(np.dot(p_cur, p_cur))
                if np.log(rng.uniform()) < (H0 - H1):
                    theta = th_cur
                    lp = lp_prop

            if t >= burn_in:
                chains[c, t - burn_in] = theta

    return chains
