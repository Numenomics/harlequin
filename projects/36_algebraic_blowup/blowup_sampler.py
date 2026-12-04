"""[MUTABLE] Online singularity detection + algebraic blow-up HMC sampler.

Paradigm implemented here:

* A smooth log-ratio ("blow-up") chart ``theta_i = s_i * sinh(z_i)`` sends the
  coordinate hyperplanes -- where bilinear / cusp-type degeneracies live --
  to infinity in the resolved chart.  Multiplicative ridges ``u*v = const``
  and algebraic cusps ``x**2 - y**3 = const`` become approximately linear in
  ``z`` (the tropical / logarithmic blow-up), so they can be preconditioned.
* Degenerate directions are detected online from the eigen-spectrum of the
  warmup covariance in the resolved chart.  Variance below a fixed fraction
  of the top eigenvalue is treated as a near-null direction and is expanded
  by the whitening map (a local birational rescaling of the chart).
* HMC runs in the whitened chart with the **exact** log-Jacobian
  ``sum_i log(s_i * cosh(z_i)) + logdet(L)`` folded into the target density,
  so the Metropolis-Hastings accept/reject step satisfies detailed balance
  with respect to the *original* posterior.  The chain is mapped back with
  ``theta = s * sinh(m + L w)``.  Adaptation is frozen during sampling.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


# Generic algorithmic constants (not target-specific).
_N_EXPLORE = 32
_N_REFINE = 32
_N_FINAL_ADAPT = 16
_N_LEAPFROG = 4
_TARGET_ACCEPT = 0.80
_MIN_REL_EIG = 1e-3
_EPS_MIN = 1e-4
# In the whitened chart the target has unit-scale curvature; a leapfrog step
# near pi / (2 * _N_LEAPFROG) traverses a quarter period.  Larger steps risk a
# near-full-period resonance (trajectory returning to its start), which
# destroys mixing, so the step size is capped just above that value.
_EPS_MAX = 0.4
_Z_CLIP = 30.0
# An ensemble of exact HMC kernels at slightly different step sizes improves
# robustness: a chain whose trajectory is near a resonance still has partners
# that mix well.  Every step size defines a reversible Metropolis kernel for
# the same target, so pooling the chains remains exact.
_EPS_MULT = (1.0, 1.2, 1.4, 1.6)


def _regularized_chol(samples: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Cholesky factor of covariance with near-null eigenvalues regularized.

    Directions whose variance is below ``_MIN_REL_EIG`` of the largest
    eigenvalue are *detected as degenerate* and their variance is frozen
    there.  This identifies and resolves near-singular directions online.
    """
    if samples.shape[0] < dim + 2:
        return np.eye(dim), np.zeros(dim)
    cov = np.atleast_2d(np.cov(samples, rowvar=False))
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, _MIN_REL_EIG * max(float(vals[-1]), 1e-12))
    cov_reg = (vecs * vals) @ vecs.T
    cov_reg += 1e-10 * max(float(vals[-1]), 1e-12) * np.eye(dim)
    try:
        chol = np.linalg.cholesky(cov_reg)
    except np.linalg.LinAlgError:
        chol = np.linalg.cholesky(cov_reg + 1e-8 * np.eye(dim))
    return chol, np.mean(samples, axis=0)


def sample_singular_posterior(
    target: CountedTarget,
    dim: int,
    n_chains: int,
    n_samples: int,
    seed: int,
    init_scale: float = 1.0,
) -> np.ndarray:
    """Sample a singular/degenerate posterior via online blow-up HMC."""
    rng = np.random.default_rng(seed)
    chains_out = np.empty((n_chains, n_samples, dim), dtype=np.float64)
    scale_floor = max(1e-3, 0.2 * init_scale)

    for c in range(n_chains):
        theta = rng.normal(0.0, init_scale, size=dim)
        s = np.full(dim, max(init_scale, scale_floor))
        m = np.zeros(dim)
        L = np.eye(dim)

        def make_chart(s: np.ndarray, m: np.ndarray, L: np.ndarray):
            Linv = np.linalg.inv(L)
            logdet_L = float(np.sum(np.log(np.diag(L))))

            def theta_of_w(w: np.ndarray) -> np.ndarray:
                z = np.clip(m + L @ w, -_Z_CLIP, _Z_CLIP)
                return s * np.sinh(z)

            def w_of_theta(th: np.ndarray) -> np.ndarray:
                z = np.arcsinh(np.clip(th / s, -1e6, 1e6))
                return Linv @ (z - m)

            def lp_grad_w(w: np.ndarray):
                z = np.clip(m + L @ w, -_Z_CLIP, _Z_CLIP)
                th = s * np.sinh(z)
                lp_arr, g_arr = target.value_and_grad(jnp.asarray(th, dtype=jnp.float64))
                lp = float(lp_arr)
                g = np.asarray(g_arr, dtype=np.float64)
                hyp = np.sqrt(s * s + th * th)  # = s * cosh(z)
                v = hyp * g + th / hyp  # tanh(z) = th / (s cosh z)
                grad_w = L.T @ v
                logdet_chart = float(np.sum(np.log(hyp))) + logdet_L
                return lp + logdet_chart, grad_w

            return theta_of_w, w_of_theta, lp_grad_w

        theta_of_w, w_of_theta, lp_grad_w = make_chart(s, m, L)
        w = w_of_theta(theta)
        Lw, gw = lp_grad_w(w)

        def hmc_step(w, Lw, gw, eps):
            p = rng.standard_normal(dim)
            k0 = 0.5 * float(p @ p)
            w_prop = w.copy()
            p_prop = p.copy()
            g = gw.copy()
            p_prop = p_prop + 0.5 * eps * g
            diverged = False
            Lp = Lw
            for lf in range(_N_LEAPFROG):
                w_prop = w_prop + eps * p_prop
                Lp, gp = lp_grad_w(w_prop)
                if not (np.isfinite(Lp) and np.all(np.isfinite(gp))):
                    diverged = True
                    break
                g = gp
                if lf < _N_LEAPFROG - 1:
                    p_prop = p_prop + eps * g
            if not diverged:
                p_prop = p_prop + 0.5 * eps * g
                k1 = 0.5 * float(p_prop @ p_prop)
                log_alpha = (Lp - Lw) + (k0 - k1)
                acc = float(np.exp(min(0.0, log_alpha))) if np.isfinite(log_alpha) else 0.0
            else:
                acc = 0.0
            if rng.random() < acc:
                return w_prop, Lp, g, acc
            return w, Lw, gw, acc

        def adapt_stage(w, Lw, gw, eps0, n_steps, collect):
            """Bracket adaptation of the step size; returns final averaged eps."""
            lo, hi = _EPS_MIN, _EPS_MAX
            eps_local = float(np.clip(eps0, _EPS_MIN, _EPS_MAX))
            eps_hist = []
            for _ in range(n_steps):
                w, Lw, gw, acc = hmc_step(w, Lw, gw, eps_local)
                if collect is not None:
                    collect.append(theta_of_w(w))
                eps_hist.append(eps_local)
                if acc > _TARGET_ACCEPT:
                    lo = max(lo, eps_local)
                else:
                    hi = min(hi, eps_local)
                eps_local = float(np.clip(np.sqrt(lo * hi), _EPS_MIN, _EPS_MAX))
            tail = eps_hist[-max(1, n_steps // 4) :]
            eps_final = float(np.clip(np.exp(np.mean(np.log(tail))), _EPS_MIN, _EPS_MAX))
            return w, Lw, gw, eps_final

        # ---- Stage 1: explore in the raw blow-up chart, detect degeneracy. ----
        explore: list[np.ndarray] = []
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, 0.3, _N_EXPLORE, explore)

        ex = np.asarray(explore)
        rms = float(np.sqrt(np.mean(ex * ex)))
        s = np.maximum(np.std(ex, axis=0), max(scale_floor, 0.15 * rms))
        L, m = _regularized_chol(np.arcsinh(ex / s), dim)
        theta_of_w, w_of_theta, lp_grad_w = make_chart(s, m, L)
        w = w_of_theta(theta_of_w(w))
        Lw, gw = lp_grad_w(w)

        # ---- Stage 2: refine in the whitened (resolved) chart. ----
        refine: list[np.ndarray] = []
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, 0.6, _N_REFINE, refine)

        L, m = _regularized_chol(np.arcsinh(np.asarray(refine) / s), dim)
        theta_of_w, w_of_theta, lp_grad_w = make_chart(s, m, L)
        w = w_of_theta(theta_of_w(w))
        Lw, gw = lp_grad_w(w)

        # ---- Final adaptation in the frozen chart. ----
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, eps, _N_FINAL_ADAPT, None)

        eps = float(np.clip(eps * _EPS_MULT[c % len(_EPS_MULT)], _EPS_MIN, _EPS_MAX))

        # ---- Sampling with exact MH, frozen chart and step size. ----
        for it in range(n_samples):
            w, Lw, gw, acc = hmc_step(w, Lw, gw, eps)
            chains_out[c, it] = theta_of_w(w)

    return chains_out
