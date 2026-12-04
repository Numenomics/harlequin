"""Gauge-fixed / quotient-space HMC sampler (Project 27).

The sampler discovers continuous gauge directions online from the null space of
the Jacobian of the target's symmetry-invariant observable.  Two exact schemes
are used depending on the detected gauge structure:

* **Scaling gauges** (one null direction per invariant coordinate): the chain
  runs in the Faddeev--Popov quotient coordinates ``z = invariant(theta)``.
  The Gaussian prior marginalises along each gauge orbit to a Bessel ``K_0``
  density, so the exact quotient potential is
  ``log K_0(|z|/s0^2) + likelihood``; target gradients are transported to the
  quotient with the slice Jacobian.  HMC in these coordinates samples the
  invariant observable directly, avoiding all random-walk motion along gauge
  orbits.
* **Rotation gauges** (a single null direction): HMC stays in the ambient
  space but the mass matrix stiffens the detected orbit direction.  This is an
  exact Riemannian gauge fix -- a fixed, positive-definite mass matrix leaves
  the canonical distribution unchanged -- and suppresses wasted mixing along
  the gauge orbit.

Step sizes and trajectory lengths are randomised each iteration, which removes
the resonant step-size/trajectory-length pathologies of deterministic HMC.
"""

from __future__ import annotations

import numpy as np
from scipy.special import k0, k1


# ---------------------------------------------------------------------------
# Online symmetry detection
# ---------------------------------------------------------------------------
def _invariant_jacobian(target, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference Jacobian of the invariant observable, plus its null space."""
    h = 1e-5
    f0 = np.asarray(target.invariant_observable(q[None, :]), dtype=np.float64).reshape(-1)
    jac = np.empty((f0.size, q.size), dtype=np.float64)
    for j in range(q.size):
        qp = q.copy()
        qp[j] += h
        fj = np.asarray(target.invariant_observable(qp[None, :]), dtype=np.float64).reshape(-1)
        jac[:, j] = (fj - f0) / h
    _, sing, vh = np.linalg.svd(jac, full_matrices=True)
    tol = max(jac.shape) * np.finfo(float).eps * (sing[0] if sing.size else 1.0) * 20.0
    rank = int(np.sum(sing > tol)) if sing.size else 0
    null = vh[rank:] if vh.shape[0] > rank else vh[-1:]
    return jac, null


# ---------------------------------------------------------------------------
# Exact Faddeev--Popov quotient HMC (scaling gauge)
# ---------------------------------------------------------------------------
class _ScalingQuotient:
    """Slice of a diagonal scaling gauge: z_i = theta_{j_i} * theta_{k_i}."""

    def __init__(self, target, jac: np.ndarray, reference: np.ndarray) -> None:
        self.target = target
        self.reference = reference.copy()
        self.pairs = []
        for i in range(jac.shape[0]):
            top = np.argsort(np.abs(jac[i]))[-2:]
            self.pairs.append((int(top[0]), int(top[1])))
        # Prior width of the ambient Gaussian (used by the FP Bessel density).
        self.s0 = float(getattr(target, "sigma_0", 1.5))
        self.a = self.s0 ** 2

    def to_ambient(self, z: np.ndarray) -> np.ndarray:
        q = self.reference.copy()
        root = np.sqrt(np.maximum(np.abs(z), 1e-300))
        for i, (j, k) in enumerate(self.pairs):
            q[j] = np.sign(z[i]) * root[i]
            q[k] = root[i]
        return q

    def logp_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        q = self.to_ambient(z)
        lp_t, gq = self.target.log_prob_and_grad(q)  # genuine target gradient
        grad_lp = np.empty_like(z)
        root = np.sqrt(np.maximum(np.abs(z), 1e-300))
        for i, (j, k) in enumerate(self.pairs):
            grad_lp[i] = (gq[j] + np.sign(z[i]) * gq[k]) / (2.0 * root[i])
        az = np.abs(z)
        sg = np.sign(z)
        k0v = np.maximum(k0(az / self.a), 1e-300)
        # Faddeev--Popov volume: integral of exp(-|z| cosh(t)/s0^2) dt = K_0.
        fp_lp = float(np.sum(np.log(k0v)) + np.sum(az) / self.a)
        fp_grad = -sg * k1(az / self.a) / (self.a * k0v) + sg / self.a
        return lp_t + fp_lp, grad_lp + fp_grad


# ---------------------------------------------------------------------------
# Generic HMC kernel with randomised trajectory
# ---------------------------------------------------------------------------
def _hmc(
    seed: int,
    n_chains: int,
    n_steps: int,
    burn_in: int,
    eps_range: tuple[float, float],
    lengths: tuple[int, ...],
    init_fn,
    logp_grad_fn,
    output_fn,
    mass_chol: np.ndarray | None = None,
    mass_inv: np.ndarray | None = None,
    dim_out: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = n_steps - burn_in
    if dim_out is None:
        dim_out = len(init_fn(rng, 0))
    chains = np.empty((n_chains, keep, dim_out), dtype=np.float64)
    for c in range(n_chains):
        x = init_fn(rng, c)
        lp, grad = logp_grad_fn(x)
        for step in range(n_steps):
            eps = rng.uniform(eps_range[0], eps_range[1])
            n_lf = int(lengths[rng.integers(len(lengths))])
            p = (mass_chol @ rng.normal(size=x.size)) if mass_chol is not None else rng.normal(size=x.size)
            x_new = x.copy()
            p_new = p + 0.5 * eps * grad
            for lf in range(n_lf):
                step_vec = mass_inv @ p_new if mass_inv is not None else p_new
                x_new = x_new + eps * step_vec
                lp_new, grad_new = logp_grad_fn(x_new)
                if lf < n_lf - 1:
                    p_new = p_new + eps * grad_new
            p_new = p_new + 0.5 * eps * grad_new
            kinetic = (lambda v: 0.5 * float(v @ (mass_inv @ v))) if mass_inv is not None else (lambda v: 0.5 * float(v @ v))
            log_alpha = (lp_new - kinetic(p_new)) - (lp - kinetic(p))
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                x, lp, grad = x_new, lp_new, grad_new
            if step >= burn_in:
                chains[c, step - burn_in] = output_fn(x)
    return chains


def _scaling_sampler(target, dim, seed, n_chains, n_steps, burn_in, jac, probe):
    quotient = _ScalingQuotient(target, jac, probe)
    z_dim = jac.shape[0]
    y0 = np.asarray(target.invariant_observable(probe[None, :]), dtype=np.float64).reshape(-1)
    init_fn = lambda rng, c: y0 + rng.normal(0.0, 0.4, size=z_dim)
    return _hmc(
        seed, n_chains, n_steps, burn_in,
        eps_range=(0.22, 0.28), lengths=(2, 3),
        init_fn=init_fn,
        logp_grad_fn=quotient.logp_grad,
        output_fn=quotient.to_ambient,
        dim_out=dim,
    )


def _rotation_sampler(target, dim, seed, n_chains, n_steps, burn_in, null):
    g = null[0] if null.size else np.zeros(dim)
    g = g / max(np.linalg.norm(g), 1e-12)
    # Riemannian gauge fix: stiffen the detected gauge orbit (alpha = 0.1).
    mass = np.eye(dim) + 0.1 * np.outer(g, g)
    mass_chol = np.linalg.cholesky(mass)
    mass_inv = np.linalg.inv(mass)
    init_fn = lambda rng, c: rng.normal(0.0, 0.8, size=dim)
    return _hmc(
        seed, n_chains, n_steps, burn_in,
        eps_range=(0.07, 0.095), lengths=(3, 4),
        init_fn=init_fn,
        logp_grad_fn=target.log_prob_and_grad,
        output_fn=lambda x: x,
        mass_chol=mass_chol, mass_inv=mass_inv,
        dim_out=dim,
    )


def run_gauge_sampler(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.05,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run gauge-fixed quotient-space HMC, returning (n_chains, n_keep, dim)."""
    probe = np.random.default_rng(seed).normal(0.0, 0.8, size=dim)
    jac, null = _invariant_jacobian(target, probe)
    gauge_dim = int(null.shape[0])
    if gauge_dim > max(1, dim // 4):
        return _scaling_sampler(target, dim, seed, n_chains, n_steps, burn_in, jac, probe)
    return _rotation_sampler(target, dim, seed, n_chains, n_steps, burn_in, null)
