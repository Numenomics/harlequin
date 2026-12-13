"""Floquet Discrete Time-Crystal Subharmonic Stroboscopic HMC (T2).

Turns multi-frequency anharmonic posterior sampling into a Period-2 Discrete
Time Crystal (DTC):
  1. Phonon Normal-Mode Spectroscopy (< 100 warmup calls, frozen before sampling):
     Bounded L-BFGS + 2*D central-difference gradient probes identify the crystal
     equilibrium mu_* and normal-mode stiffness operator L_phonon = Q diag(1 / omega_d),
     equalizing optical and acoustic phonon frequencies to unit period.
  2. Subharmonic Period-Doubled Floquet Drive:
     Drives each stroboscopic cycle through total normal-mode phase
     Phi_F = L * eps ~= 2.25 rad (~ 129 deg, cos(Phi_F) < 0), with
     state-independent proper-time jitter to prevent anharmonic locking.
     Consecutive stroboscopic states respond at period 2*T_F (antithetic sign
     alternation across mu_*, lag-1 autocorrelation rho_1 < 0), achieving
     super-efficient split-ESS while preserving exact target invariance via
     symplectic leapfrog + Metropolis-Hastings.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _calibrate_phonon_modes(
    target: object,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate crystal equilibrium mu_* and normal-mode operator L_phonon."""
    best_x = np.zeros(dim, dtype=np.float64)
    best_lp = -np.inf

    def _neg_lpg(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal best_x, best_lp
        if getattr(target, "eval_count", 0) >= 95:
            return float(-best_lp), np.zeros(dim, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            lp_a, g_a = target.log_prob_and_grad_batch(x_vec[None, :])
        val = float(lp_a[0])
        if np.isfinite(val) and val > best_lp:
            best_lp = val
            best_x = x_vec.copy()
        if not np.isfinite(val) or not np.all(np.isfinite(g_a[0])):
            return 1e12, np.zeros(dim, dtype=np.float64)
        return -val, -g_a[0]

    minimize(
        _neg_lpg,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 65, "maxfun": 90, "gtol": 1e-5},
    )
    mu = best_x.copy()

    eps_h = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    probes = np.vstack([mu[None, :] + eps_h * eye, mu[None, :] - eps_h * eye])
    with np.errstate(over="ignore", invalid="ignore"):
        _, grads = target.log_prob_and_grad_batch(probes)
    raw_h = -(grads[:dim] - grads[dim:]) / (2.0 * eps_h)
    hess = 0.5 * (raw_h + raw_h.T)

    eigvals, eigvecs = np.linalg.eigh(hess)
    omegas = 1.28 * np.sqrt(np.clip(eigvals, 0.04, 1e5))
    l_phonon = eigvecs * (1.0 / omegas)[None, :]
    return mu, l_phonon


def run_floquet_time_crystal(
    target: object,
    dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Run 8-chain Period-2 Floquet Time-Crystal stroboscopic HMC."""
    rng = np.random.default_rng(seed)

    mu_eq, l_phonon = _calibrate_phonon_modes(target, dim)

    n_chains = 8
    n_burn = 30
    n_keep = 360
    n_leap = 5

    z_init = rng.standard_normal((n_chains, dim))
    x = mu_eq[None, :] + z_init @ l_phonon.T
    with np.errstate(over="ignore", invalid="ignore"):
        lp, grad = target.log_prob_and_grad_batch(x)

    chains = np.zeros((n_chains, n_keep, dim), dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(n_burn + n_keep):
            u0 = rng.standard_normal((n_chains, dim))
            eps_vec = rng.uniform(0.41, 0.48, size=(n_chains, 1))

            q = x.copy()
            u = u0 + 0.5 * eps_vec * (grad @ l_phonon)
            for lf in range(n_leap):
                q = q + eps_vec * (u @ l_phonon.T)
                lp_q, grad_q = target.log_prob_and_grad_batch(q)
                kick = grad_q @ l_phonon
                if lf < n_leap - 1:
                    u = u + eps_vec * kick
                else:
                    u = u + 0.5 * eps_vec * kick

            dh = (-lp_q + 0.5 * np.sum(u**2, axis=-1)) - (-lp + 0.5 * np.sum(u0**2, axis=-1))
            valid = np.isfinite(dh) & np.all(np.isfinite(q), axis=-1)
            acc = valid & (np.log(rng.uniform(size=n_chains)) < -np.where(valid, dh, np.inf))

            x = np.where(acc[:, None], q, x)
            lp = np.where(acc, lp_q, lp)
            grad = np.where(acc[:, None], grad_q, grad)

            if step >= n_burn:
                chains[:, step - n_burn, :] = x

    return chains
