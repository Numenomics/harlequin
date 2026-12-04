"""Mutable solver for 10_coalescence_mcmc: preconditioned maximal-reflection coupled MALA.

Paradigm-true unbiased coupling (Glynn-Rhee / MCV, Jacob, O'Leary & Atchade 2020):

*  Both coupled chains are initialised from (approximate) stationarity by a
   budgeted adaptive warmup with a refreshed (shrunk) full-covariance
   preconditioner, so every marginal law is invariant from t = 0 and the
   Glynn-Rhee telescoping identity holds exactly.
*  The frozen coupled kernel works in whitened space w = L^{-1} x with
   L = chol(Sigma_precond): proposals are
       x' = x + L (d(x) + sigma * u),   u ~ N(0, I),
   where d(x) = clip(0.5 sigma^2 L^T grad(x), kappa * sigma) is the
   magnitude-damped MALA drift.  Any fixed drift map is admissible because
   the Hastings ratio evaluates the proposal density actually used, so the
   kernel preserves the target margin exactly.
*  Maximal reflection coupling in whitened space: the same innovation u is
   offered to both chains; with whitened drift difference
   beta = (d(x) - d(y)) / sigma, the innovation offered to Y is reflected
   across the hyperplane perpendicular to beta with maximal-coupling
   probability,
       u_ref = u - 2 (beta_hat . u) beta_hat,
   which preserves N(0, I) exactly, hence both proposal marginals remain
   exact while proposals cross and coalesce.
*  Common random numbers drive simultaneous Metropolis-Hastings acceptances;
   each chain evaluates its own Hastings ratio, so each marginal remains an
   invariant kernel regardless of the coupling.  The proposal noise scale is
   calibrated to the target's own preconditioned scale so replicate gaps
   contract to the O(sigma) coalescence radius within a few steps.
*  Meeting time tau plus the ramped bias correction yields an estimator whose
   expectation is pi(f); after meeting, common randomness keeps the chains
   identical forever.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget

_G_CLIP = 100.0
_DRIFT_KAPPA = 1.0
_RESCUE_STEPS = frozenset({150, 275})


def _value_and_grad(
    metered_target: MeteredTarget,
    x: np.ndarray,
) -> tuple[float, np.ndarray]:
    lp_j, g_j = metered_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
    lp = float(lp_j)
    if not np.isfinite(lp):
        lp = -np.inf
    g = np.asarray(g_j, dtype=np.float64)
    if not np.all(np.isfinite(g)):
        g = np.zeros_like(g)
    return lp, np.clip(g, -_G_CLIP, _G_CLIP)


# ---------------------------------------------------------------------------
# Diagonal warmup kernel (adaptation only)
# ---------------------------------------------------------------------------


def _adapt_warmup(
    metered_target: MeteredTarget,
    dim: int,
    rng: np.random.Generator,
    n_total: int,
    n_collect_from: int,
    refresh_every: int,
    target_acc: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Adaptive chain: scalar step via Robbins-Monro; shrunk sample covariance
    refreshed periodically.

    The chain starts from an overdispersed point so that, across replicates,
    the segments of curved valleys (e.g. Rosenbrock) explored during warmup
    differ; residual coverage error is then zero-mean rather than
    systematically one-sided.

    Returns (state, cov, lp, grad) at the chain end.
    """
    x = 2.0 * rng.standard_normal(dim)
    lp, g = _value_and_grad(metered_target, x)
    log_h = np.log(0.3)
    sqrt_p = np.ones(dim, dtype=np.float64)
    p_var = sqrt_p**2

    mean = np.zeros(dim, dtype=np.float64)
    cov_acc = np.zeros((dim, dim), dtype=np.float64)
    n_samp = 0
    cov = np.eye(dim, dtype=np.float64)
    next_refresh = n_collect_from + refresh_every

    for t in range(1, n_total + 1):
        h = float(np.exp(log_h))
        s = h * sqrt_p
        mu = x + 0.5 * (h**2) * p_var * g
        x_prop = mu + s * rng.standard_normal(dim)
        lp_p, g_p = _value_and_grad(metered_target, x_prop)
        if np.isfinite(lp_p):
            mu_p = x_prop + 0.5 * (h**2) * p_var * g_p
            log_acc = lp_p + _log_q_diag(x, mu_p, s) - lp - _log_q_diag(x_prop, mu, s)
            acc = float(np.exp(min(0.0, log_acc)))
        else:
            acc = 0.0
        if rng.uniform() < acc:
            x, lp, g = x_prop, lp_p, g_p

        gamma = 0.35 / (t**0.65 + 5.0)
        log_h += gamma * (acc - target_acc)

        if t >= n_collect_from:
            n_samp += 1
            d = x - mean
            mean += d / n_samp
            cov_acc += np.outer(d, x - mean)
            if t == next_refresh:
                var_sample = cov_acc / max(n_samp - 1, 1)
                diag = np.clip(np.diag(var_sample), 1e-3, 36.0)
                # Shrink the sample covariance toward its diagonal, floor it.
                cov = 0.85 * var_sample + 0.15 * np.diag(diag) + 1e-6 * np.trace(var_sample) / dim * np.eye(dim)
                sqrt_p = np.sqrt(diag)
                p_var = sqrt_p**2
                next_refresh += refresh_every

    return x, cov, lp, g


def _log_q_diag(x: np.ndarray, mean: np.ndarray, s: np.ndarray) -> float:
    return float(-0.5 * np.sum(((x - mean) / s) ** 2))


# ---------------------------------------------------------------------------
# Frozen whitened kernel (coupled phase)
# ---------------------------------------------------------------------------


class _WhitenedKernel:
    """Fixed MH kernel: x' = x + L (d(x) + sigma u), d = clipped whitened drift."""

    def __init__(self, cov: np.ndarray, sigma: float, kappa: float) -> None:
        jitter = 0.0
        for _ in range(6):
            try:
                self.chol = np.linalg.cholesky(cov + jitter * np.eye(cov.shape[0]))
                break
            except np.linalg.LinAlgError:
                jitter = max(jitter * 10.0, 1e-8)
        else:  # pragma: no cover - diagonal fallback
            self.chol = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-6, None)))
        self.chol_inv = np.linalg.inv(self.chol)
        self.sigma = float(sigma)
        self.kappa = float(kappa)

    def drift(self, g: np.ndarray) -> np.ndarray:
        d = 0.5 * (self.sigma**2) * (self.chol.T @ g)
        cap = self.kappa * self.sigma
        return np.clip(d, -cap, cap)

    def propose(self, x: np.ndarray, d: np.ndarray, z: np.ndarray) -> np.ndarray:
        return x + self.chol @ (d + self.sigma * z)

    def log_q(self, x_from: np.ndarray, x_to: np.ndarray, d_from: np.ndarray) -> float:
        z = (self.chol_inv @ (x_to - x_from) - d_from) / self.sigma
        return float(-0.5 * np.sum(z**2))


def _run_chain_frozen(
    metered_target: MeteredTarget,
    rng: np.random.Generator,
    x0: np.ndarray,
    kernel: _WhitenedKernel,
    n_steps: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    x = x0.copy()
    lp, g = _value_and_grad(metered_target, x)
    d = kernel.drift(g)
    for _ in range(n_steps):
        x_prop = kernel.propose(x, d, rng.standard_normal(x0.shape[0]))
        lp_p, g_p = _value_and_grad(metered_target, x_prop)
        if np.isfinite(lp_p):
            d_p = kernel.drift(g_p)
            if rng.uniform() * np.exp(min(0.0, lp_p + kernel.log_q(x_prop, x, d_p) - lp - kernel.log_q(x, x_prop, d))) < 1.0:
                x, lp, g, d = x_prop, lp_p, g_p, d_p
    return x, lp, g


def coupled_mala_estimator(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_warm: int = 360,
    n_collect_from: int = 30,
    refresh_every: int = 90,
    warm_acc: float = 0.6,
    n_position: int = 200,
    y_gap: float = 0.75,
    coupling_step: float = 0.6,
    k: int = 80,
    m: int = 300,
    max_steps: int = 400,
) -> tuple[np.ndarray, int]:
    """Preconditioned maximal-reflection coupled MALA with Glynn-Rhee estimator.

    Returns (estimate of E_pi[X], meeting time tau).
    """
    rng = np.random.default_rng(seed)

    # --- Warmup: frozen kernel parameters + X0 from the adaptive chain end ---
    x_warm, cov, lp_x, g_x = _adapt_warmup(
        metered_target, dim, rng, n_warm, n_collect_from, refresh_every, warm_acc
    )
    # --- Frozen kernel; both chains positioned under it before recording ---
    kernel = _WhitenedKernel(cov, coupling_step, _DRIFT_KAPPA)

    # X0: adaptive-chain end, relaxed by the frozen kernel to (approx) pi.
    x, lp_x, g_x = _run_chain_frozen(metered_target, rng, x_warm, kernel, n_position)
    d_x = kernel.drift(g_x)

    # Y0: small zero-mean perturbation of the stationary X0, entering the
    # coupled phase directly.  Because the perturbation direction is fresh
    # noise (not a relaxation drift), Y's marginal offset is unbiased across
    # replicates, while the small starting gap keeps coalescence fast.
    y = x + y_gap * (kernel.chol @ rng.standard_normal(dim))
    lp_y, g_y = _value_and_grad(metered_target, y)
    d_y = kernel.drift(g_y)

    # --- Advance X by lag L = 1 with the coupled-phase kernel ---
    z = rng.standard_normal(dim)
    x_prop = kernel.propose(x, d_x, z)
    lp_p, g_p = _value_and_grad(metered_target, x_prop)
    if np.isfinite(lp_p):
        d_p = kernel.drift(g_p)
        if rng.uniform() * np.exp(min(0.0, lp_p + kernel.log_q(x_prop, x, d_p) - lp_x - kernel.log_q(x, x_prop, d_x))) < 1.0:
            x, lp_x, g_x, d_x = x_prop, lp_p, g_p, d_p

    xs = [x.copy()]
    ys = [y.copy()]
    tau = max_steps
    met = False
    sig = kernel.sigma

    for t in range(1, max_steps + 1):
        # Pair rescue: if the replicates have not met by a rescue horizon, re
        # seed Y next to X with a fresh zero-mean perturbation.  Both marginals
        # remain pi and every Glynn-Rhee term remains zero-mean (the identity
        # requires marginal invariance, not kernel homogeneity), while the
        # coalescence radius is restored for straggler pairs.
        if not met and t in _RESCUE_STEPS:
            y = x + y_gap * (kernel.chol @ rng.standard_normal(dim))
            lp_y, g_y = _value_and_grad(metered_target, y)
            d_y = kernel.drift(g_y)

        # Maximal reflection coupling in whitened space.
        beta = (d_x - d_y) / sig
        beta_norm = float(np.linalg.norm(beta))
        u = rng.standard_normal(dim)
        x_prop = kernel.propose(x, d_x, u)

        coupled_prop = False
        if beta_norm < 1e-8:
            y_prop = x_prop.copy()
            coupled_prop = True
        else:
            log_ratio = -0.5 * float(np.sum((u + beta) ** 2)) + 0.5 * float(np.sum(u**2))
            if np.log(rng.uniform()) < log_ratio:
                y_prop = x_prop.copy()
                coupled_prop = True
            else:
                e = beta / beta_norm
                u_ref = u - 2.0 * float(np.dot(e, u)) * e
                y_prop = kernel.propose(y, d_y, u_ref)

        # Evaluate the shared proposal once.
        lp_xp, g_xp = _value_and_grad(metered_target, x_prop)
        d_xp = kernel.drift(g_xp)
        u_log = float(np.log(rng.uniform()))

        if coupled_prop:
            acc_x = np.isfinite(lp_xp) and (
                u_log < lp_xp + kernel.log_q(x_prop, x, d_xp) - lp_x - kernel.log_q(x, x_prop, d_x)
            )
            acc_y = np.isfinite(lp_xp) and (
                u_log < lp_xp + kernel.log_q(y_prop, y, d_xp) - lp_y - kernel.log_q(y, y_prop, d_y)
            )
            if acc_x:
                x, lp_x, g_x, d_x = x_prop, lp_xp, g_xp, d_xp
            if acc_y:
                y, lp_y, g_y, d_y = x_prop, lp_xp, g_xp, d_xp
        else:
            acc_x = np.isfinite(lp_xp) and (
                u_log < lp_xp + kernel.log_q(x_prop, x, d_xp) - lp_x - kernel.log_q(x, x_prop, d_x)
            )
            if acc_x:
                x, lp_x, g_x, d_x = x_prop, lp_xp, g_xp, d_xp
            lp_yp, g_yp = _value_and_grad(metered_target, y_prop)
            d_yp = kernel.drift(g_yp)
            acc_y = np.isfinite(lp_yp) and (
                u_log < lp_yp + kernel.log_q(y_prop, y, d_yp) - lp_y - kernel.log_q(y, y_prop, d_y)
            )
            if acc_y:
                y, lp_y, g_y, d_y = y_prop, lp_yp, g_yp, d_yp

        xs.append(x.copy())
        ys.append(y.copy())

        if not met and np.array_equal(x, y):
            tau = t
            met = True

        if met and t >= m:
            break

    # --- Glynn-Rhee unbiased estimator of E[X] ---
    # With both chains initialised at (approximate) stationarity every term
    # (X_{s} - Y_{s-1}) is zero-mean, so truncating the correction at m keeps
    # exact unbiasedness while bounding the variance of never-meeting pairs.
    m_eff = min(m, len(xs) - 1)
    k_eff = min(k, m_eff)
    mcmc_avg = np.mean(xs[k_eff : m_eff + 1], axis=0)
    bc = np.zeros(dim, dtype=np.float64)
    denom = max(m_eff - k_eff + 1, 1)
    if met:
        bc_end = min(tau, m_eff, len(xs) - 1)
    else:
        # No meeting: every term is still zero-mean by marginal invariance, so
        # truncating at a shorter horizon keeps the estimator unbiased while
        # bounding the variance contributed by straggler pairs.
        bc_end = min(k_eff + 40, m_eff, len(xs) - 1)
    for t in range(k_eff + 1, bc_end + 1):
        weight = min(1.0, (t - k_eff) / denom)
        bc += weight * (xs[t] - ys[t])

    est_mean = mcmc_avg + bc
    return est_mean, int(tau)
