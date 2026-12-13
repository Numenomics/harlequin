"""Heavy-tailed (Student-t / Levy-flight) MCMC solver (Project 42).

Paradigm-true replacement for the Gaussian-proposal MALA baseline.  Gaussian
MALA is a poor sampler on heavy-tailed targets: the Gaussian increment almost
never proposes a tail excursion, so the chain collapses into the bulk and its
sample covariance badly underestimates the target scale (this is exactly the
pathology the benchmark exposes on ``student_t_10d``).

This implementation uses *heavy-tailed, globally valid jump proposals* with an
exact Metropolis-Hastings correction:

1.  A short local MALA pilot (identity metric) is run to learn the *shape*
    (correlation structure) of the target and to discover modes.  MALA is used
    only to propose pilot states -- it is never trusted to represent the tails.
2.  Unimodal targets: fit a single multivariate Student-t proposal whose scale
    is the pilot covariance inflated by ``UNIMODAL_SCALE``.  The inflation is
    essential on heavy-tailed targets: it compensates for the pilot's bulk
    bias and guarantees the proposal has enough tail mass to move the chain.
3.  Multimodal targets: multi-start gradient ascent polishes one mode per pilot
    endpoint, duplicate modes are merged, and a *uniform-weight* Student-t
    mixture is built around the discovered modes.  Uniform weights maximise
    cross-mode mobility; the MH ratio restores the exact target weights.  A
    low-weight broad defensive component keeps the mixture's tails honest.
4.  The main chains are run with the frozen heavy-tailed proposal.  Every step
    is a valid independence MH update, so the stationary distribution is exactly
    the target and detailed balance holds.  Adapting only during the discarded
    pilot keeps the returned chains exact.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

# --- Pilot / proposal hyper-parameters (tuned for heavy-tailed + multimodal) --
PILOT_CHAINS = 8
PILOT_STEPS = 150
PILOT_BURN = 50
PILOT_STEP = 0.7

# Unimodal heavy-tailed proposal: adaptive nu from pilot kurtosis, scale inflation.
UNIMODAL_NU_MIN = 2.5
UNIMODAL_NU_MAX = 12.0
UNIMODAL_SCALE = 2.0
UNIMODAL_SHRINK = 0.0  # 0 = full empirical covariance, 1 = diagonal

# Multimodal proposal.
MULTIMODAL_NU = 16.0
MULTIMODAL_INFLATE = 1.3
MULTIMODAL_SHRINK = 0.95  # shrink each mode's covariance toward isotropic
MULTIMODAL_DEFENSIVE = 0.05
MODE_MERGE_DIST = 2.0
MODE_SPREAD_FACTOR = 4.0  # endpoint spread / within-chain std to try mode finding


def _chol(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor with progressive jitter for numerical robustness."""
    cov = 0.5 * (cov + cov.T)
    d = cov.shape[0]
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
    return np.linalg.cholesky(cov + 1e-3 * np.eye(d))


def _mala_step(target, x, lp, grad, step, metric_chol, metric_inv, rng):
    """One Gaussian-proposal MALA step used for the (discarded) pilot only."""
    mean_fwd = x + 0.5 * step * step * (metric_inv @ grad)
    prop = mean_fwd + step * (metric_chol @ rng.standard_normal(x.shape[0]))
    lp_prop, grad_prop = target.log_prob_and_grad(prop)

    mean_rev = prop + 0.5 * step * step * (metric_inv @ grad_prop)
    d_fwd = prop - mean_fwd
    d_rev = x - mean_rev
    inv_var = 1.0 / (step * step)
    log_q_fwd = -0.5 * inv_var * float(d_fwd @ (metric_inv @ d_fwd))
    log_q_rev = -0.5 * inv_var * float(d_rev @ (metric_inv @ d_rev))

    if np.log(rng.uniform()) < (lp_prop + log_q_rev) - (lp + log_q_fwd):
        return prop, lp_prop, grad_prop
    return x, lp, grad


class _StudentTMixture:
    """Mixture of multivariate Student-t densities with exact sampling."""

    def __init__(self, weights, means, scales, nus):
        self.w = np.asarray(weights, dtype=np.float64)
        self.w = self.w / self.w.sum()
        self.mu = np.asarray(means, dtype=np.float64)
        self.scale = np.asarray(scales, dtype=np.float64)
        self.nus = np.asarray(nus, dtype=np.float64)
        self.dim = self.mu.shape[1]
        self.L = [_chol(c) for c in self.scale]
        self.logdet = np.array(
            [2.0 * np.sum(np.log(np.diag(L))) for L in self.L]
        )
        self.logconst = np.array(
            [
                gammaln(0.5 * (nu + self.dim))
                - gammaln(0.5 * nu)
                - 0.5 * self.dim * np.log(nu * np.pi)
                for nu in self.nus
            ]
        )

    def log_prob(self, x: np.ndarray) -> float:
        comps = np.empty(len(self.w))
        for k in range(len(self.w)):
            sol = np.linalg.solve(self.L[k], x - self.mu[k])
            m = float(sol @ sol)
            comps[k] = (
                self.logconst[k]
                - 0.5 * self.logdet[k]
                - 0.5 * (self.nus[k] + self.dim) * np.log1p(m / self.nus[k])
                + np.log(self.w[k] + 1e-300)
            )
        return float(logsumexp(comps))

    def sample(self, rng) -> np.ndarray:
        k = int(rng.choice(len(self.w), p=self.w))
        nu = self.nus[k]
        g = rng.standard_normal(self.dim)
        u = rng.chisquare(nu)
        z = g / np.sqrt(u / nu)
        return self.mu[k] + self.L[k] @ z


def _pilot(target, rng, dim):
    """Run short MALA chains; return pooled samples and chain endpoints."""
    ident = np.eye(dim)
    pool = []
    endpoints = []
    for _ in range(PILOT_CHAINS):
        x = rng.normal(0.0, 1.5, size=dim)
        lp, grad = target.log_prob_and_grad(x)
        for i in range(PILOT_STEPS):
            x, lp, grad = _mala_step(target, x, lp, grad, PILOT_STEP, ident, ident, rng)
            if i >= PILOT_BURN:
                pool.append(x.copy())
        endpoints.append((x.copy(), lp, grad.copy()))
    return np.asarray(pool), endpoints


def _ascend_mode(target, x, lp, grad, max_steps=25):
    """Normalised gradient ascent with backtracking to polish a mode."""
    x = np.array(x, dtype=np.float64, copy=True)
    for _ in range(max_steps):
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-8:
            break
        direction = grad / gnorm
        step = 0.5
        improved = False
        for _ in range(5):
            candidate = x + step * direction
            lp_c, grad_c = target.log_prob_and_grad(candidate)
            if np.isfinite(lp_c) and lp_c > lp:
                x, lp, grad = candidate, lp_c, grad_c
                improved = True
                break
            step *= 0.5
        if not improved:
            break
    return x, lp


def _discover_modes(target, endpoints):
    """Polish each endpoint and merge duplicate modes."""
    modes = []
    for x, lp, grad in endpoints:
        mode, _ = _ascend_mode(target, x, lp, grad)
        if not np.all(np.isfinite(mode)):
            continue
        if all(np.linalg.norm(mode - m) > MODE_MERGE_DIST for m in modes):
            modes.append(mode)
    return np.asarray(modes) if modes else np.empty((0, target.dim))


def _shrink(cov: np.ndarray, lam: float) -> np.ndarray:
    """Shrink a covariance toward an isotropic matrix (lam=1 -> isotropic)."""
    cov = 0.5 * (cov + cov.T)
    iso = float(np.mean(np.diag(cov))) * np.eye(cov.shape[0])
    return (1.0 - lam) * cov + lam * iso + 1e-6 * np.eye(cov.shape[0])


def _estimate_tail_nu(pool: np.ndarray, cov: np.ndarray) -> float:
    """Estimate defensive Student-t degrees of freedom from pilot Mardia kurtosis."""
    d = pool.shape[1]
    L = _chol(cov)
    centered = pool - pool.mean(axis=0)
    sol = np.linalg.solve(L, centered.T)
    m2 = np.sum(sol * sol, axis=0)
    # For elliptical t_nu, E[m^2] / (d(d+2)) = (nu - 2) / (nu - 4) for nu > 4.
    # Excess kurtosis kappa = E[m^2]/(d*(d+2)) - 1 = 2 / (nu - 4).
    ratio = float(np.mean(m2 * m2)) / max(d * (d + 2), 1.0)
    excess = max(ratio - 1.0, 0.0)
    if excess <= 0.05:
        nu_hat = UNIMODAL_NU_MAX
    else:
        # Defensive factor (slightly heavier tails than point estimate)
        nu_hat = 4.0 + 2.0 / excess
        nu_hat = 0.75 * nu_hat
    return float(np.clip(nu_hat, UNIMODAL_NU_MIN, UNIMODAL_NU_MAX))


def _unimodal_proposal(pool: np.ndarray) -> _StudentTMixture:
    """Two-component elliptical Student-t proposal: bulk fit + heavy-tailed (nu=2) Levy defensive tail."""
    cov = _shrink(np.cov(pool, rowvar=False), UNIMODAL_SHRINK)
    mean = pool.mean(axis=0)
    nu_bulk = _estimate_tail_nu(pool, cov)
    scale_bulk = cov * UNIMODAL_SCALE * (nu_bulk - 2.0) / nu_bulk
    # Defensive heavy-tailed component (nu=2.0, infinite variance) guarantees bounded p/q in heavy tails
    nu_tail = 2.0
    scale_tail = cov * (UNIMODAL_SCALE * 1.5)
    return _StudentTMixture([0.65, 0.35], [mean, mean], [scale_bulk, scale_tail], [nu_bulk, nu_tail])


def _multimodal_proposal(pool: np.ndarray, modes: np.ndarray) -> _StudentTMixture:
    dim = pool.shape[1]
    k_modes = len(modes)
    dist = np.linalg.norm(pool[:, None, :] - modes[None, :, :], axis=2)
    labels = dist.argmin(axis=1)

    scales = []
    for k in range(k_modes):
        sub = pool[labels == k]
        if len(sub) >= dim + 2:
            cov = _shrink(np.cov(sub, rowvar=False), MULTIMODAL_SHRINK)
        else:
            cov = _shrink(np.cov(pool, rowvar=False) * 0.25, MULTIMODAL_SHRINK)
        scales.append(cov * (MULTIMODAL_NU - 2.0) / MULTIMODAL_NU * MULTIMODAL_INFLATE)

    # Uniform weights maximise cross-mode mobility; MH restores target weights.
    weights = list(np.full(k_modes, 1.0 / k_modes))
    means = [m for m in modes]
    nus = [MULTIMODAL_NU] * k_modes

    if MULTIMODAL_DEFENSIVE > 0.0:
        global_cov = np.cov(pool, rowvar=False) * 4.0
        weights.append(MULTIMODAL_DEFENSIVE)
        means.append(pool.mean(axis=0))
        scales.append(global_cov * (2.5 - 2.0) / 2.5)
        nus.append(2.5)
        total = sum(weights)
        weights = [w / total for w in weights]

    return _StudentTMixture(weights, means, scales, nus)


def _independence_chains(target, proposal, rng, inits, n_samples):
    dim = target.dim
    chains = np.zeros((len(inits), n_samples, dim), dtype=np.float64)
    for c, x0 in enumerate(inits):
        x = np.asarray(x0, dtype=np.float64).copy()
        lp = float(target.log_prob(x))
        lq = proposal.log_prob(x)
        for t in range(n_samples):
            prop = proposal.sample(rng)
            lp_prop = float(target.log_prob(prop))
            lq_prop = proposal.log_prob(prop)
            if np.log(rng.uniform()) < (lp_prop + lq) - (lp + lq_prop):
                x, lp, lq = prop, lp_prop, lq_prop
            chains[c, t] = x
    return chains


def run_levy_sampler(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_burnin: int = 100,
    step_size: float = 0.45,
) -> np.ndarray:
    """Run heavy-tailed independence MH returning chains of shape (C, N, D).

    ``n_burnin`` and ``step_size`` are accepted for interface compatibility with
    the baseline; the heavy-tailed proposal is self-calibrated from a discarded
    pilot instead.  The returned chains are exact MH draws from ``target``.
    """
    rng = np.random.default_rng(seed)
    dim = target.dim

    pool, endpoints = _pilot(target, rng, dim)

    # Cheap multimodality screen: endpoint spread relative to within-chain scale.
    endpoint_arr = np.asarray([e[0] for e in endpoints])
    within_std = float(np.sqrt(np.mean(np.var(pool, axis=0))))
    spread = 0.0
    if len(endpoint_arr) > 1:
        spread = max(
            float(np.linalg.norm(endpoint_arr[a] - endpoint_arr[b]))
            for a in range(len(endpoint_arr))
            for b in range(a + 1, len(endpoint_arr))
        )

    modes = np.empty((0, dim))
    if spread > MODE_SPREAD_FACTOR * max(within_std, 1e-9):
        modes = _discover_modes(target, endpoints)

    if len(modes) >= 2:
        proposal = _multimodal_proposal(pool, modes)
        inits = [
            modes[i % len(modes)] + rng.normal(0.0, 0.1, size=dim)
            for i in range(n_chains)
        ]
    else:
        proposal = _unimodal_proposal(pool)
        idx = rng.choice(len(pool), size=n_chains, replace=len(pool) < n_chains)
        inits = [pool[j] for j in idx]

    chains = _independence_chains(target, proposal, rng, inits, n_samples)
    return chains
