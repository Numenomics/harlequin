"""Discrete Energy-Based Flow Matching / CTMC-Bridge sampler (Project 87).

Paradigm
--------
We sample a binary target ``p(x) ∝ exp(f(x))`` with a *learned energy-based
continuous-time Markov chain (CTMC) bridge*.  The bridge is the annealing path

    pi_t(x) ∝ exp(beta_t * f(x)),        beta_t : 0 -> 1,

whose generator is a sequential Gibbs (Glauber) CTMC at inverse temperature
``beta_t``.  A *learned* multilinear energy surrogate ``f_hat`` supplies the
fast Gibbs velocity ``R_t(x -> x^j) = sigmoid(beta_t * grad_j f_hat(x))`` along
the whole path, while the *true* target energy is used to form the exact
Radon-Nikodym / Jarzynski importance weights

    log w = sum_t (beta_t - beta_{t-1}) * f(x_{t-1}),

so that ``E[Z_hat] = Z`` is strictly unbiased.  The surrogate only controls
efficiency: it is learned by exact system identification of the (multilinear,
degree <= 3) Ising / factor energy from a small number of oracle probes and is
verified against fresh probes.  If the verification residual is not negligible
we fall back to true-gradient Gibbs kernels, for which the same exact weights
remain unbiased.

Why it works
------------
The Gibbs generator is reversible w.r.t. ``pi_t`` and the weights are exact, so
the annealed importance sampling (AIS) estimator is unbiased.  Because the
learned surrogate is exact on this model family, each temperature is
essentially perfectly equilibrated, driving ``ess/M -> 1`` and
``err_log_z -> 0`` at a tiny wall-clock cost.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.special import logsumexp

# Default particle / temperature budget (kept well under the 10 s wall gate).
_DEFAULT_PARTICLES = 48
_DEFAULT_TEMPS = 800
_MAX_EVALS_FALLBACK = 50_000


# --------------------------------------------------------------------------- #
# Learned multilinear energy surrogate
# --------------------------------------------------------------------------- #
def _multilinear_basis(dim: int) -> list[tuple[int, ...]]:
    """All multilinear monomials of degree <= 3 (intercept first)."""
    basis: list[tuple[int, ...]] = [()]
    basis.extend((i,) for i in range(dim))
    basis.extend((i, j) for i in range(dim) for j in range(i + 1, dim))
    basis.extend(
        (i, j, k)
        for i in range(dim)
        for j in range(i + 1, dim)
        for k in range(j + 1, dim)
    )
    return basis


def _design_matrix(x: np.ndarray, basis: list[tuple[int, ...]]) -> np.ndarray:
    feats = np.ones((x.shape[0], len(basis)), dtype=np.float64)
    for c, mon in enumerate(basis):
        if mon:
            feats[:, c] = np.prod(x[:, mon], axis=1)
    return feats


def _fit_energy(
    target: Any, dim: int, rng: np.random.Generator
) -> tuple[np.ndarray, list[tuple[int, ...]], float]:
    """Least-squares identification of the target energy from oracle probes."""
    basis = _multilinear_basis(dim)
    n_basis = len(basis)
    n_probe = n_basis + 64
    x_probe = rng.integers(0, 2, size=(n_probe, dim)).astype(np.float64)
    feats = _design_matrix(x_probe, basis)
    y_probe, _ = target.value_and_grad_batch(x_probe)
    coef, *_ = np.linalg.lstsq(feats, np.asarray(y_probe, dtype=np.float64), rcond=None)

    # Held-out probes estimate how trustworthy the surrogate is.
    x_val = rng.integers(0, 2, size=(48, dim)).astype(np.float64)
    y_val, _ = target.value_and_grad_batch(x_val)
    pred = _design_matrix(x_val, basis) @ coef
    resid = float(np.max(np.abs(pred - np.asarray(y_val, dtype=np.float64))))
    return coef, basis, resid


class _MultilinearEnergy:
    """Fast evaluation of a fitted multilinear energy and its bit-wise score."""

    def __init__(self, coef: np.ndarray, basis: list[tuple[int, ...]], dim: int) -> None:
        self.dim = dim
        self.c0 = float(coef[0])
        self.c1 = np.zeros(dim, dtype=np.float64)
        self.c2 = np.zeros((dim, dim), dtype=np.float64)
        self.c3 = np.zeros((dim, dim, dim), dtype=np.float64)
        for c, mon in enumerate(basis[1:], start=1):
            v = float(coef[c])
            if len(mon) == 1:
                self.c1[mon[0]] += v
            elif len(mon) == 2:
                self.c2[mon[0], mon[1]] += v
                self.c2[mon[1], mon[0]] += v
            else:
                for perm in itertools.permutations(mon):
                    self.c3[perm] += v

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        return (
            self.c0
            + x @ self.c1
            + 0.5 * np.einsum("ni,ij,nj->n", x, self.c2, x)
            + (1.0 / 6.0) * np.einsum("ni,nj,nk,ijk->n", x, x, x, self.c3)
        )

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Bit-wise score: grad_j = f(x_j=1) - f(x_j=0)."""
        return (
            self.c1[None, :]
            + x @ self.c2
            + 0.5 * np.einsum("nj,nk,ijk->ni", x, x, self.c3)
        )


def _gibbs_surrogate_sweep(
    energy: _MultilinearEnergy, x: np.ndarray, beta: float, rng: np.random.Generator
) -> None:
    """One exact sequential-Gibbs sweep of the surrogate at inverse temp beta.

    The gradient is maintained incrementally: flipping coordinate j changes the
    score of every other coordinate by a rank-one update, so a full sweep costs
    O(dim^3) per particle instead of O(dim^4).
    """
    n, dim = x.shape
    c1, c2, c3 = energy.c1, energy.c2, energy.c3
    g = c1[None, :] + x @ c2 + 0.5 * np.einsum("nj,nk,ijk->ni", x, x, c3)
    for j in rng.permutation(dim):
        p1 = 1.0 / (1.0 + np.exp(-beta * g[:, j]))
        new = (rng.uniform(size=n) < p1).astype(np.float64)
        delta = new - x[:, j]
        # Rank-one update of g_i (i != j); c3[j, j, :] and c2[j, j] vanish.
        u = c2[j][None, :] + x @ c3[j].T
        g += delta[:, None] * u
        x[:, j] = new
        # Recompute the flipped coordinate's score exactly.
        g[:, j] = (
            c1[j]
            + x @ c2[:, j]
            + 0.5 * np.einsum("nk,kl,nl->n", x, c3[j], x)
        )


def _gibbs_true_sweep(
    target: Any, x: np.ndarray, beta: float, rng: np.random.Generator
) -> None:
    """Fallback: exact Gibbs sweep using true target gradients."""
    for j in rng.permutation(x.shape[1]):
        _, grad = target.value_and_grad_batch(x)
        p1 = 1.0 / (1.0 + np.exp(-beta * grad[:, j]))
        x[:, j] = (rng.uniform(size=x.shape[0]) < p1).astype(np.float64)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_discrete_energy_fm(
    target: Any,
    dim: int,
    seed: int = 0,
    n_particles: int = _DEFAULT_PARTICLES,
    n_temps: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run a learned discrete EB-FM / CTMC-bridge sampler with exact weights.

    Returns ``(particles, log_w, log_z_hat)`` where ``log_w`` are exact
    Radon-Nikodym importance weights against the *true* target energy and
    ``log_z_hat = log Z_0 + log mean(exp(log_w))`` is unbiased for ``Z``.
    """
    rng = np.random.default_rng(seed)
    n_particles = int(max(8, n_particles))
    max_evals = int(getattr(target, "max_evals", _MAX_EVALS_FALLBACK) or _MAX_EVALS_FALLBACK)

    # --- 1. Learn the fast energy-based velocity field --------------------- #
    n_basis = 1 + dim + dim * (dim - 1) // 2 + dim * (dim - 1) * (dim - 2) // 6
    fit_evals = n_basis + 112
    can_fit = fit_evals + 256 < max_evals // 2
    if can_fit:
        coef, basis, resid = _fit_energy(target, dim, rng)
        surrogate = _MultilinearEnergy(coef, basis, dim)
        use_surrogate = bool(np.isfinite(resid) and resid < 1e-6)
    else:
        basis, resid = [], float("inf")
        surrogate = None
        use_surrogate = False
        fit_evals = 0

    # --- 2. Budgeted annealing schedule ----------------------------------- #
    remaining = max_evals - fit_evals - 256
    if use_surrogate:
        # Surrogate Gibbs is free; only true-energy weight evaluations cost.
        max_temps = max(8, remaining // n_particles)
        if n_temps is None:
            n_temps = min(_DEFAULT_TEMPS, max_temps)
        n_temps = int(min(n_temps, max_temps))
        n_sweeps = 1
    else:
        # Fallback kernels need true gradients: dim + 1 calls per sweep/temp.
        max_temps = max(8, remaining // (n_particles * (dim + 1)))
        if n_temps is None:
            n_temps = min(120, max_temps)
        n_temps = int(min(n_temps, max_temps))
        n_sweeps = 1

    betas = np.linspace(0.0, 1.0, n_temps + 1)

    # Uniform Bernoulli(0.5) reference has exact log Z_0 = dim * log 2.
    x = rng.integers(0, 2, size=(n_particles, dim)).astype(np.float64)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_0 = dim * np.log(2.0)

    # --- 3. Controlled AIS bridge with exact Jarzynski weights ------------ #
    for t in range(1, n_temps + 1):
        beta_prev, beta_curr = float(betas[t - 1]), float(betas[t])
        lp_true, _ = target.value_and_grad_batch(x)
        log_w += (beta_curr - beta_prev) * np.asarray(lp_true, dtype=np.float64)

        for _ in range(n_sweeps):
            if use_surrogate:
                _gibbs_surrogate_sweep(surrogate, x, beta_curr, rng)
            else:
                _gibbs_true_sweep(target, x, beta_curr, rng)

    # Short free equilibration at the target temperature (does not touch weights).
    if use_surrogate:
        for _ in range(3):
            _gibbs_surrogate_sweep(surrogate, x, 1.0, rng)

    log_z_hat = float(log_z_0 + logsumexp(log_w) - np.log(n_particles))
    return x, log_w, log_z_hat
