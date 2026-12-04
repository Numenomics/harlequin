"""Baseline Meta-Kernel MCMC solver (Project 47).

Literature baseline: Single dimension-agnostic fixed-step HMC kernel applied
across dimensions d = 4, 10, 20.
"""

from __future__ import annotations

import numpy as np


class MetaKernel:
    """Dimension-agnostic MCMC kernel interface."""

    def __init__(self, step_size: float = 0.22, n_leapfrog: int = 5) -> None:
        self.step_size = step_size
        self.n_leapfrog = n_leapfrog

    def _hmc_step(
        self,
        target,
        q: np.ndarray,
        lp: float,
        grad: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        p0 = rng.normal(size=q.shape)
        q_new = q.copy()
        p_new = p0 + 0.5 * self.step_size * grad
        for i in range(self.n_leapfrog):
            q_new = q_new + self.step_size * p_new
            lp_new, grad_new = target.log_prob_and_grad(q_new)
            if i != self.n_leapfrog - 1:
                p_new = p_new + self.step_size * grad_new
        p_new = p_new + 0.5 * self.step_size * grad_new

        cur_h = -lp + 0.5 * float(np.sum(p0 ** 2))
        prop_h = -lp_new + 0.5 * float(np.sum(p_new ** 2))
        if np.log(rng.uniform()) < (cur_h - prop_h):
            return q_new, lp_new, grad_new
        return q, lp, grad

    def sample(
        self,
        target,
        dim: int,
        n_chains: int = 4,
        n_samples: int = 500,
        seed: int = 0,
        n_burnin: int = 100,
    ) -> np.ndarray:
        """Run fixed-step HMC returning chains of shape (C, N, D)."""
        rng = np.random.default_rng(seed)
        chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
        for c in range(n_chains):
            q = rng.normal(0.0, 1.0, size=dim)
            lp, grad = target.log_prob_and_grad(q)
            for t in range(n_burnin + n_samples):
                q, lp, grad = self._hmc_step(target, q, lp, grad, rng)
                if t >= n_burnin:
                    chains[c, t - n_burnin] = q
        return chains
