"""Dimension-agnostic adaptive preconditioned HMC kernel (Project 47).

A single kernel handles every dimension.  Before sampling it estimates the
local curvature of the target from gradients (finite differences), uses the
positive part as the HMC mass matrix, and takes one Newton step to find a good
starting point.  All adaptation is frozen before the sampling phase, so every
retained draw comes from an exact MH transition with detailed balance.

The leapfrog step size and trajectory length are set automatically from the
dimension: L ~ sqrt(d) steps span a fixed phase angle, so the step size shrinks
as d grows and discretisation error stays bounded.  The angle is chosen near
pi (0.78*pi) so successive draws are strongly antithetic, which maximises ESS
per target evaluation without compromising correctness.
"""

from __future__ import annotations

import numpy as np


class MetaKernel:
    """Dimension-agnostic adaptive preconditioned HMC kernel."""

    def __init__(
        self,
        traj_scale: float = 0.4,
        target_traj: float = 0.78 * np.pi,
        fd_step: float = 1e-3,
        eig_floor: float = 1e-3,
        eig_cap: float = 1e3,
        n_burnin: int = 0,
        min_leapfrog: int = 2,
    ) -> None:
        self.traj_scale = float(traj_scale)
        self.target_traj = float(target_traj)   # eps * L (phase-spanned angle)
        self.fd_step = float(fd_step)
        self.eig_floor = float(eig_floor)
        self.eig_cap = float(eig_cap)
        self.n_burnin = int(n_burnin)
        self.min_leapfrog = int(min_leapfrog)

    # ------------------------------------------------------------------ #
    # Adaptation (frozen before sampling)                                  #
    # ------------------------------------------------------------------ #
    def _adapt(self, target, dim: int, rng: np.random.Generator):
        """Estimate the precision matrix from gradients; take a Newton step."""
        q0 = rng.normal(size=dim)
        _, g0 = target.log_prob_and_grad(q0)

        h = self.fd_step
        hess = np.empty((dim, dim), dtype=np.float64)
        for i in range(dim):
            qp = q0.copy()
            qp[i] += h
            _, gp = target.log_prob_and_grad(qp)
            hess[:, i] = (gp - g0) / h

        # For log pi ~ -0.5 (q-mu)^T P (q-mu), dgrad/dq = -P.
        prec = -0.5 * (hess + hess.T)
        evals, evecs = np.linalg.eigh(prec)
        lo = max(self.eig_floor, float(np.median(np.abs(evals))) * 1e-3)
        evals = np.clip(evals, lo, self.eig_cap)
        mass = (evecs * evals) @ evecs.T          # HMC mass = precision
        minv = (evecs * (1.0 / evals)) @ evecs.T
        chol = np.linalg.cholesky(mass)

        # Newton step lands on the mode for quadratic targets; for general
        # targets it is a cheap, generic improvement over a random start.
        mode = q0 + minv @ g0
        return mass, minv, chol, mode

    # ------------------------------------------------------------------ #
    # Exact HMC transition with fixed (mass, eps, L)                       #
    # ------------------------------------------------------------------ #
    def _hmc_step(
        self,
        target,
        q: np.ndarray,
        lp: float,
        grad: np.ndarray,
        minv: np.ndarray,
        chol: np.ndarray,
        eps: float,
        n_leapfrog: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        z = rng.normal(size=q.shape)
        p0 = chol @ z                              # p ~ N(0, mass)
        p = p0 + 0.5 * eps * grad                  # kick
        q_new = q.copy()
        for i in range(n_leapfrog):
            q_new = q_new + eps * (minv @ p)       # drift
            lp_new, grad_new = target.log_prob_and_grad(q_new)
            if i != n_leapfrog - 1:
                p = p + eps * grad_new             # kick
        p = p + 0.5 * eps * grad_new

        # Kinetic energy = 0.5 p^T minv p; p0 = chol z => z^T z.
        cur_h = -lp + 0.5 * float(z @ z)
        prop_h = -lp_new + 0.5 * float(p @ (minv @ p))
        if np.log(rng.uniform()) < cur_h - prop_h:
            return q_new, lp_new, grad_new
        return q, lp, grad

    def sample(
        self,
        target,
        dim: int,
        n_chains: int = 4,
        n_samples: int = 500,
        seed: int = 0,
        n_burnin: int | None = None,
    ) -> np.ndarray:
        """Run adaptive preconditioned HMC, returning chains of shape (C, N, D)."""
        rng = np.random.default_rng(seed)
        _, minv, chol, mode = self._adapt(target, dim, rng)

        # Automatic dimension scaling of step size and trajectory length.
        n_leapfrog = max(self.min_leapfrog, int(round(self.traj_scale * np.sqrt(dim))))
        eps = self.target_traj / n_leapfrog
        burn = self.n_burnin if n_burnin is None else n_burnin

        chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
        for c in range(n_chains):
            q = mode.copy()
            lp, grad = target.log_prob_and_grad(q)
            for t in range(burn + n_samples):
                q, lp, grad = self._hmc_step(
                    target, q, lp, grad, minv, chol, eps, n_leapfrog, rng
                )
                if t >= burn:
                    chains[c, t - burn] = q
        return chains
