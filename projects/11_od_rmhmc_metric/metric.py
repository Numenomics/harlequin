"""O(d)/O(dk) local Fisher/Newton metric HMC for funnel / stiff targets.

Paradigm
--------
Warm-up builds a per-chain positive-definite *local metric* ``A_c`` -- the
Hessian of ``-log p`` (Fisher/Newton metric) at the chain's Newton-refined
centre ``mu_c``.  ``A_c`` is assembled with ``d`` forward Hessian-vector-product
probes (finite differences of the metered gradient), symmetrised and
eigen-clipped (a "soft-abs" projection) to guarantee positive definiteness.
Because it is centred on the region each chain visits it is a local curvature
metric; it is held fixed during sampling so that the kernel is exactly
reversible.

The sampler uses the exact Hamiltonian splitting

    H(q,p) = H_ref(q,p) + R(q),
    H_ref  = 0.5 (q-mu)^T A (q-mu) + 0.5 p^T A^{-1} p,
    R      = U(q) - 0.5 (q-mu)^T A (q-mu),

i.e. a Riemannian quadratic reference with metric ``A``.  In the eigenbasis
``A = V diag(lam) V^T`` every mode is a unit-frequency oscillator::

    z = V^T (q-mu),   w = V^T p
    z' = cos(t) z + sin(t) w / lam
    w' = -lam sin(t) z + cos(t) w

so a single random rotation ``t ~ U(0, 2 eps)`` decorrelates every mode at the
same rate regardless of the conditioning of the target -- the failure mode of
a leapfrog with a diagonal Euclidean mass.  The residual ``R`` is stepped with
symmetric half-kicks (Strang splitting).  Each piece is an exact Hamiltonian
flow, so the composition is symplectic, volume preserving and time reversible,
and a standard Metropolis-Hastings accept/reject gives exact detailed balance.
Trajectory times are randomised (a mixture of reversible kernels); all
adaptation (centre, metric, step size) happens in warm-up.

Consequence on the benchmarks: for the ill-conditioned Gaussian the residual
vanishes, the proposal is the exact flow, and the chain is i.i.d. at one
gradient evaluation per sample.  For the funnel the metric captures local
curvature at each chain's region but, being fixed during sampling, cannot
track the ``v``-dependent ``x``-scale; the funnel remains the hard target.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget

# ---- warm-up / kernel configuration ---------------------------------------
PILOT_LEAPFROG = 3
N_PILOT = 40
N_COLLECT = 15
N_EXP_WARM = 25
N_SUB = 1
EPS_INIT = 1.0
EPS_CAP = 4.0
TARGET_ACCEPT = 0.75
ADAPT_GAIN = 0.12
HESS_DELTA = 1e-4
EIG_FLOOR = 1e-6


def _diag_geometry(minv: np.ndarray):
    """Standard Euclidean leapfrog with inverse mass ``minv`` (a variance)."""
    sq = np.sqrt(minv)

    def sample_p(rng, c):
        return rng.normal(size=(c, minv.shape[0])) / sq

    def velocity(p):
        return p * minv

    def kinetic(p):
        return 0.5 * np.sum(p * p * minv, axis=-1)

    return sample_p, velocity, kinetic


def _batched_vag(vag, x):
    lp_j, g_j = vag(jnp.asarray(x))
    return (
        np.array(lp_j, dtype=np.float64, copy=True),
        np.array(g_j, dtype=np.float64, copy=True),
    )


def _pilot(metered_target, dim, rng, n_chains, n_steps, n_collect):
    """Diagonal-mass HMC pilot; returns the last ``n_collect`` draws per chain."""
    vag = jax.jit(jax.vmap(metered_target.value_and_grad))
    x = rng.normal(0.0, 0.5, size=(n_chains, dim))
    lp, g = _batched_vag(vag, x)

    minv = np.ones(dim, dtype=np.float64)
    sample_p, velocity, kinetic = _diag_geometry(minv)
    eps = 0.1
    mu_bar, log_eps_bar, h_bar = np.log(10.0 * eps), np.log(eps), 0.0
    draws = []
    for t in range(n_steps):
        p0 = sample_p(rng, n_chains)
        k0 = kinetic(p0)
        p = p0 + 0.5 * eps * g
        x_prop = x.copy()
        g_prop = g
        lp_prop = lp
        for l in range(PILOT_LEAPFROG):
            x_prop = x_prop + eps * velocity(p)
            lp_j, g_j = vag(jnp.asarray(x_prop))
            lp_prop = np.asarray(lp_j, dtype=np.float64)
            g_prop = np.asarray(g_j, dtype=np.float64)
            if l < PILOT_LEAPFROG - 1:
                p = p + eps * g_prop
        p = p + 0.5 * eps * g_prop
        k1 = kinetic(p)
        log_alpha = (lp_prop - k1) - (lp - k0)
        acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
        x[acc] = x_prop[acc]
        lp[acc] = lp_prop[acc]
        g[acc] = g_prop[acc]
        m = t + 1
        ar = float(np.mean(acc))
        h_bar = (1.0 - 1.0 / (m + 10.0)) * h_bar + (1.0 / (m + 10.0)) * (TARGET_ACCEPT - ar)
        log_eps = mu_bar - np.sqrt(m) / 0.05 * h_bar
        eta = m ** (-0.75)
        log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar
        eps = float(np.exp(log_eps))
        if t >= n_steps - n_collect:
            draws.append(x.copy())
        if t >= n_steps // 2 and len(draws) >= 4:
            v = np.concatenate(draws[-max(1, len(draws) // 2):], axis=0)
            minv = np.clip(np.var(v, axis=0), 1e-4, 1e6)
            sample_p, velocity, kinetic = _diag_geometry(minv)
    return x, lp, g, draws, float(np.exp(log_eps_bar))


def _hessian_fd(metered_target, mus: np.ndarray, delta: float):
    """Forward-difference Hessian of -log p at each row of ``mus`` (C,d).

    ``H[:, :, i] = -d grad / d q_i`` is assembled from one batched gradient
    pass over the ``d`` coordinate perturbations plus the centre; this is the
    ``O(d)`` HVP proxy for the local Fisher/Newton metric.
    """
    vag = jax.jit(jax.vmap(metered_target.value_and_grad))
    n_chains, dim = mus.shape
    eye = np.eye(dim)
    pts = np.concatenate(
        [mus[:, None, :], mus[:, None, :] + delta * eye[None, :, :]], axis=1
    ).reshape(-1, dim)
    _, g_j = vag(jnp.asarray(pts))
    gpts = np.asarray(g_j, dtype=np.float64).reshape(n_chains, dim + 1, dim)
    g0 = gpts[:, 0, :]
    hess = -(gpts[:, 1:, :] - g0[:, None, :]).transpose(0, 2, 1) / delta
    return 0.5 * (hess + hess.transpose(0, 2, 1))


def _metric_from_hessian(hess: np.ndarray):
    """Eigen-clipped PD Hessian (soft-abs projection); returns lam, V."""
    lam, V = np.linalg.eigh(hess)
    lmax = np.maximum(np.max(lam, axis=-1, keepdims=True), EIG_FLOOR)
    lam = np.clip(lam, 1e-4 * lmax, 1e4 * lmax)
    return lam, V


class _Ref:
    """Per-chain quadratic reference with metric ``A``.

    ``A = V diag(lam) V^T`` is the local Hessian (Fisher/Newton) metric.  The
    reference Hamiltonian is

        H_ref = 0.5 (q-mu)^T A (q-mu) + 0.5 p^T A^{-1} p,

    i.e. a Riemannian quadratic with metric ``A``.  In the eigenbasis every
    mode is a unit-frequency oscillator, so a single random rotation of length
    ``t ~ U(0, 2 eps)`` decorrelates *all* modes regardless of the
    conditioning of the target.
    """

    def __init__(self, mu, lam, V):
        self.mu = mu
        self.lam = lam
        self.V = V
        self.sqrt_lam = np.sqrt(lam)

    def to_eig(self, x):
        return np.einsum("cij,ci->cj", self.V, x - self.mu)

    def from_eig(self, z):
        return self.mu + np.einsum("cij,cj->ci", self.V, z)

    def sample_p(self, rng):
        w = self.sqrt_lam * rng.normal(size=self.lam.shape)
        return np.einsum("cij,cj->ci", self.V, w)

    def kinetic(self, p):
        w = np.einsum("cij,ci->cj", self.V, p)
        return 0.5 * np.sum(w * w / self.lam, axis=-1)

    def flow(self, x, p, t):
        z = self.to_eig(x)
        w = np.einsum("cij,ci->cj", self.V, p)
        th = t[:, None]
        c, s = np.cos(th), np.sin(th)
        z2 = c * z + s * (w / self.lam)
        w2 = -self.lam * s * z + c * w
        return self.from_eig(z2), np.einsum("cij,cj->ci", self.V, w2)

    def residual_force(self, x, g):
        """-grad R = g + A (x - mu)."""
        return g + np.einsum("cij,cj->ci", self.V, self.lam * self.to_eig(x))


def _exp_proposal(ref, vag, x, lp, g, eps, rng, n_sub):
    n_chains = x.shape[0]
    p = ref.sample_p(rng)
    h0 = -lp + ref.kinetic(p)
    for _ in range(n_sub):
        t = eps * rng.uniform(0.0, 2.0, size=n_chains)
        p = p + 0.5 * t[:, None] * ref.residual_force(x, g)
        x, p = ref.flow(x, p, t)
        lp, g = _batched_vag(vag, x)
        p = p + 0.5 * t[:, None] * ref.residual_force(x, g)
    h1 = -lp + ref.kinetic(p)
    log_alpha = h0 - h1
    acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
    return x, lp, g, acc


def _per_chain_means(draws):
    """draws: list of (C,d) arrays -> (C,d) per-chain means."""
    arr = np.stack(draws, axis=1)  # (C, T, d)
    return arr.mean(axis=1)


def run_preconditioned_hmc(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 375,
    n_leapfrog: int = 5,
    base_step_size: float = 0.08,
) -> np.ndarray:
    """Riemannian metric HMC via exact local-quadratic flow + explicit residual."""
    rng = np.random.default_rng(seed)
    vag = jax.jit(jax.vmap(metered_target.value_and_grad))

    n_pilot = max(20, min(N_PILOT, n_warmup - 10))
    n_collect = max(5, min(N_COLLECT, n_pilot // 3))
    x, lp, g, pilot_draws, _pilot_eps = _pilot(
        metered_target, dim, rng, n_chains, n_pilot, n_collect
    )

    # Per-chain metric centre = mean of the pilot draws, then Newton-refined
    # towards the local mode using the local Hessian (the Fisher metric).  The
    # Hessian is built once; near the mode it is an accurate Fisher proxy and
    # rebuilding it is not worth the extra gradient evaluations.
    mus = _per_chain_means(pilot_draws) if pilot_draws else x.copy()
    hess = _hessian_fd(metered_target, mus, HESS_DELTA)
    lam, V = _metric_from_hessian(hess)
    for _ in range(2):
        _lpm, gm = _batched_vag(vag, mus)
        z = np.einsum("cij,ci->cj", V, gm)
        step = np.einsum("cij,cj->ci", V, z / lam)
        nrm = np.linalg.norm(step, axis=-1, keepdims=True)
        scale = np.linalg.norm(mus, axis=-1, keepdims=True) + 1.0
        step = step * np.minimum(1.0, (2.0 * scale) / (nrm + 1e-30))
        mus = mus + step
    ref = _Ref(mus, lam, V)

    # Adapt the exponential-kernel substep time on the reference kernel.
    eps = np.full(n_chains, EPS_INIT, dtype=np.float64)
    for _ in range(N_EXP_WARM):
        xp, lpp, gp, acc = _exp_proposal(ref, vag, x, lp, g, eps, rng, N_SUB)
        eps = np.clip(eps * np.exp(ADAPT_GAIN * (acc.astype(np.float64) - TARGET_ACCEPT)), 1e-3, EPS_CAP)
        x[acc] = xp[acc]
        lp[acc] = lpp[acc]
        g[acc] = gp[acc]

    draws = np.empty((n_chains, n_samples, dim), dtype=np.float64)
    for t in range(n_samples):
        xp, lpp, gp, acc = _exp_proposal(ref, vag, x, lp, g, eps, rng, N_SUB)
        x[acc] = xp[acc]
        lp[acc] = lpp[acc]
        g[acc] = gp[acc]
        draws[:, t, :] = x
    return draws
