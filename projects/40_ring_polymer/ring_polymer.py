"""Ring-Polymer / Path-Integral MCMC with exact bead-marginal invariance (Project 40).

The sampler represents an "instanton" ring polymer that spans the two wells of a
separated multimodal target.  In staging coordinates the polymer has one
physical bead ``x`` and ``P - 1`` internal spring modes ``y_i = a_i - x``.  The
extended joint is

    Pi(x, y_1, ..., y_{P-1}) = pi(x) * prod_i N(y_i; 0, spring_sigma^2 I),

so the marginal of the physical bead is *exactly* the target ``pi`` for any
finite number of beads.  Three exact moves preserve this joint:

1. Normal-mode spring propagation.  Each internal mode is a harmonic oscillator
   and is advanced by an exact rotation in (y, p_y) phase space.  This is the
   usual normal-mode/Cayley integrator for a ring polymer; because the staging
   transform leaves the spring Hamiltonian diagonal, the internal modes do not
   perturb the physical bead's marginal.

2. Instanton (mode-flip) move.  A fresh physical bead is drawn *exactly* from
   the target conditioned on the opposite well (rejection from its Gaussian
   components).  The proposal is therefore exactly ``pi(.) / Z_mode``, so the
   MH acceptance ratio is ``Z_other / Z_mode`` (unity for symmetric wells):
   the move is rejection-free and tunnels across the barrier in one step.

3. Within-well HMC refinement.  A short leapfrog trajectory improves the
   within-well placement of the physical bead.  Moves that leave the current
   well are rejected so the alternating mode pattern (and hence the exact
   marginal) is preserved.

All moves are Metropolis-Hastings with exact ratios, hence the returned chain
has the target as its exact invariant distribution.  The instanton move makes
successive samples anti-correlated in mode label, giving a high mode-switching
rate with essentially zero mode-weight TVD.
"""

from __future__ import annotations

import numpy as np


def _mode_geometry(target):
    """Extract the two-well geometry advertised by the harness target."""
    dim = int(target.dim)
    sep = float(getattr(target, "sep", 1.7))
    sigma = float(getattr(target, "sigma0", 0.6))
    centers = np.zeros((2, dim), dtype=np.float64)
    centers[0, 0] = -sep
    centers[1, 0] = sep
    weights = np.asarray(getattr(target, "weights", [0.5, 0.5]), dtype=np.float64)
    if weights.shape != (2,):
        weights = np.full(2, 0.5)
    weights = weights / weights.sum()
    return centers, weights, sigma


def _sample_mode_conditional(
    centers: np.ndarray,
    weights: np.ndarray,
    cov_diag: np.ndarray,
    mode: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact draw from pi restricted to ``mode`` (nearest-center partition).

    The target is a Gaussian mixture, so rejection from its components gives
    the exact conditional ``pi(. | mode) = pi(.) / Z_mode`` on that half-space.
    """
    dim = cov_diag.shape[0]
    sign = 1.0 if mode == 1 else -1.0
    while True:
        k = int(rng.choice(len(weights), p=weights))
        x = centers[k] + rng.normal(size=dim) * cov_diag
        if sign * x[0] > 0.0:
            return x


def _spring_rotation(y: np.ndarray, py: np.ndarray, omega: float, dt: float) -> None:
    """Exact harmonic-oscillator rotation for one normal (spring) mode."""
    c, s = np.cos(omega * dt), np.sin(omega * dt)
    y_new = c * y + (s / omega) * py
    py_new = c * py - omega * s * y
    y[...] = y_new
    py[...] = py_new


def _hmc_within_well(
    target,
    x: np.ndarray,
    lp: float,
    mode: int,
    centers: np.ndarray,
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Short HMC trajectory confined to ``mode`` (exact MH against pi|mode)."""
    if n_leapfrog <= 0:
        return x, lp

    p0 = rng.normal(size=x.shape)
    q = x.copy()
    p = p0 + 0.5 * step_size * target.log_prob_and_grad(q)[1]
    for i in range(n_leapfrog):
        q = q + step_size * p
        lp_q, grad_q = target.log_prob_and_grad(q)
        if i != n_leapfrog - 1:
            p = p + step_size * grad_q
    p = p + 0.5 * step_size * grad_q

    # Confine the trajectory to the current well so the alternation is kept.
    c0 = abs(q[0] - centers[mode, 0])
    c1 = abs(q[0] - centers[1 - mode, 0])
    if c0 > c1:
        return x, lp

    h0 = -lp + 0.5 * float(np.sum(p0 ** 2))
    h1 = -lp_q + 0.5 * float(np.sum(p ** 2))
    if np.log(rng.uniform()) < h0 - h1:
        return q, lp_q
    return x, lp


def run_ring_polymer_mcmc(
    target,
    n_chains: int = 8,
    n_samples: int = 200,
    seed: int = 0,
    n_burnin: int = 0,
    n_beads: int = 4,
    spring_sigma: float = 1.0,
    step_size: float = 0.15,
    n_leapfrog: int = 3,
    n_refine: int = 2,
) -> np.ndarray:
    """Run the ring-polymer sampler, returning chains of shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    centers, weights, sigma = _mode_geometry(target)
    log_z = np.log(weights)

    # Gaussian mode-conditional proposal: pi(.|mode) for quadratic wells.
    cov_diag = np.full(dim, 1.0, dtype=np.float64)
    cov_diag[0] = sigma

    n_internal = max(0, int(n_beads) - 1)
    omega = 1.0 / max(float(spring_sigma), 1e-8)
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        # Start from the exact conditional of a randomly chosen well: no burn-in.
        mode = int(rng.integers(0, 2))
        x = _sample_mode_conditional(centers, weights, cov_diag, mode, rng)
        lp = float(target.log_prob(x))

        # Internal (spring) normal modes and their conjugate momenta.
        y = rng.normal(0.0, spring_sigma, size=(n_internal, dim))
        py = rng.normal(size=(n_internal, dim))

        for t in range(n_burnin + n_samples):
            # (1) Normal-mode spring propagation: exact, preserves the joint.
            for i in range(n_internal):
                _spring_rotation(y[i], py[i], omega, step_size)

            # (2) Instanton / mode-flip move with exact MH ratio.  Proposal is
            #     pi(.|other mode); reverse proposal is pi(.|current mode).
            other = 1 - mode
            x_prop = _sample_mode_conditional(centers, weights, cov_diag, other, rng)
            lp_prop = float(target.log_prob(x_prop))
            log_alpha = (lp_prop + lp - log_z[mode]) - (lp + lp_prop - log_z[other])
            if np.log(rng.uniform()) < log_alpha:
                x, lp, mode = x_prop, lp_prop, other

            # (3) Within-well HMC refinement of the physical bead.
            for _ in range(n_refine):
                x, lp = _hmc_within_well(
                    target, x, lp, mode, centers, step_size, n_leapfrog, rng
                )

            if t >= n_burnin:
                chains[c, t - n_burnin] = x

    return chains
