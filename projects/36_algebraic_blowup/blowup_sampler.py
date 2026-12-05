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
_EPS_MAX = 0.45
_Z_CLIP = 30.0
# Per-step uniform step-size jitter eliminates periodic leapfrog resonances
# while keeping every HMC transition an exact reversible kernel for the target.
_EPS_JITTER = 0.20
_INVOLUTION_EVERY = 25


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
    rng_inv = np.random.default_rng(seed + 10_007)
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

            def logdet_of_theta(th: np.ndarray) -> float:
                hyp = np.sqrt(s * s + th * th)
                return float(np.sum(np.log(hyp))) + logdet_L

            return theta_of_w, w_of_theta, lp_grad_w, logdet_of_theta

        theta_of_w, w_of_theta, lp_grad_w, logdet_of_theta = make_chart(s, m, L)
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
            """Dual-averaging step-size adaptation (Hoffman & Gelman 2014)."""
            log_min, log_max = np.log(_EPS_MIN), np.log(_EPS_MAX)
            eps_init = float(np.clip(eps0, _EPS_MIN, _EPS_MAX))
            mu_da = np.log(4.0 * eps_init)
            log_eps = float(np.log(eps_init))
            log_eps_bar = log_eps
            h_bar = 0.0
            gamma_da, t0_da, kappa_da = 0.15, 5.0, 0.75
            for m_i in range(1, n_steps + 1):
                eps_local = float(np.exp(np.clip(log_eps, log_min, log_max)))
                w, Lw, gw, acc = hmc_step(w, Lw, gw, eps_local)
                if collect is not None:
                    collect.append(theta_of_w(w))
                w_m = 1.0 / (m_i + t0_da)
                h_bar = (1.0 - w_m) * h_bar + w_m * (_TARGET_ACCEPT - acc)
                log_eps = float(np.clip(mu_da - (np.sqrt(m_i) / gamma_da) * h_bar, log_min, log_max))
                m_k = m_i ** (-kappa_da)
                log_eps_bar = m_k * log_eps + (1.0 - m_k) * log_eps_bar
            eps_final = float(np.exp(np.clip(log_eps_bar, log_min, log_max)))
            return w, Lw, gw, eps_final

        def involution_step(w, Lw, gw):
            """Exact volume-preserving global sign-flip involution theta -> -theta.

            Preserves the whitened covariance Cov(-z) = Cov(z) = L L^T while
            allowing exact mode-jumping across bilinear/degenerate sign branches.
            """
            th_curr = theta_of_w(w)
            th_prop = -th_curr

            # Ensure proposed point stays strictly inside the unclipped chart domain
            z_prop = np.arcsinh(np.clip(th_prop / s, -1e6, 1e6))
            if np.any(np.abs(z_prop) >= _Z_CLIP - 1.0):
                return w, Lw, gw
            w_prop = w_of_theta(th_prop)
            Lp_w, gp = lp_grad_w(w_prop)
            if not (np.isfinite(Lp_w) and np.all(np.isfinite(gp))):
                return w, Lw, gw
            # Chart Jacobians cancel for volume-preserving theta-space involutions:
            # log alpha = log p(-theta) - log p(theta)
            lp_curr = Lw - logdet_of_theta(th_curr)
            lp_prop = Lp_w - logdet_of_theta(th_prop)
            log_alpha = lp_prop - lp_curr
            if np.isfinite(log_alpha) and np.log(rng_inv.random()) < min(0.0, log_alpha):
                return w_prop, Lp_w, gp
            return w, Lw, gw

        # ---- Stage 1: explore in the raw blow-up chart, detect degeneracy. ----
        explore: list[np.ndarray] = []
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, 0.3, _N_EXPLORE, explore)

        ex = np.asarray(explore)
        rms = float(np.sqrt(np.mean(ex * ex)))
        s = np.maximum(np.std(ex, axis=0), max(scale_floor, 0.15 * rms))
        L, m = _regularized_chol(np.arcsinh(ex / s), dim)
        theta_curr = theta_of_w(w)
        theta_of_w, w_of_theta, lp_grad_w, logdet_of_theta = make_chart(s, m, L)
        w = w_of_theta(theta_curr)
        Lw, gw = lp_grad_w(w)

        # ---- Stage 2: refine in the whitened (resolved) chart. ----
        refine: list[np.ndarray] = []
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, 0.6, _N_REFINE, refine)

        L, m = _regularized_chol(np.arcsinh(np.asarray(refine) / s), dim)
        theta_curr = theta_of_w(w)
        theta_of_w, w_of_theta, lp_grad_w, logdet_of_theta = make_chart(s, m, L)
        w = w_of_theta(theta_curr)
        Lw, gw = lp_grad_w(w)

        # ---- Final adaptation in the frozen chart. ----
        w, Lw, gw, eps = adapt_stage(w, Lw, gw, eps, _N_FINAL_ADAPT, None)

        # ---- Sampling with exact MH, frozen chart and jittered step size. ----
        for it in range(n_samples):
            eps_it = float(eps * rng.uniform(1.0 - _EPS_JITTER, 1.0 + _EPS_JITTER))
            w, Lw, gw, acc = hmc_step(w, Lw, gw, eps_it)
            if (it + 1) % _INVOLUTION_EVERY == 0:
                w, Lw, gw = involution_step(w, Lw, gw)
            chains_out[c, it] = theta_of_w(w)

    return chains_out
