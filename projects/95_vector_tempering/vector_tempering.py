"""[MUTABLE] Vector-temperature Sequential Monte Carlo for 95_vector_tempering.

Replaces scalar geometric tempering with per-datum vector temperatures
beta in [0, 1]^N. At each step, advances low-variance (inlier) data points
faster than high-variance (outlier/conflicting) ones, choosing the step size
by bisection so conditional ESS hits a target. Uses systematic resampling and
preconditioned MALA rejuvenation targeting
    log_prior(x) + sum_n beta_n * log L_n(x).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _normalize_log_weights(log_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized_weights, log_normalizer)."""
    lz = logsumexp(log_w)
    lw = log_w - lz
    w = np.exp(lw)
    w = w / np.sum(w)
    return w, lz


def _ess_from_log_weights(log_w: np.ndarray) -> float:
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    return float(1.0 / np.sum(w * w))


def _cess(log_w: np.ndarray, log_g: np.ndarray) -> float:
    """Conditional ESS (Zhou et al. 2016) for incremental weights G_i = exp(log_g_i).

    Uses normalized weights w_i = softmax(log_w). Returns
    N * (sum w_i G_i)^2 / (sum w_i G_i^2) in [1, N].
    """
    lw = log_w - logsumexp(log_w)
    a = logsumexp(lw + log_g)
    b = logsumexp(lw + 2.0 * log_g)
    return float(len(log_w) * np.exp(2.0 * a - b))


def _select_delta(
    ll_n: np.ndarray,
    beta: np.ndarray,
    log_w: np.ndarray,
    target_cess: float,
) -> np.ndarray:
    """Choose per-datum delta in [0, 1-beta] with variance-proportional direction.

    Direction: d_n = 1/sqrt(Var_i(ll_n[:, n]) + eps), so low-variance (clean)
    data points advance faster. Scale alpha is found by bisection so that
    CESS(alpha) ~= target_cess. If the full step to ones is feasible, return it.
    """
    remaining = 1.0 - beta
    if np.max(remaining) <= 1e-12:
        return np.zeros_like(beta)

    # Per-datum weighted variance across particles under current weights.
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    mean_ll = w @ ll_n
    v = w @ ((ll_n - mean_ll[None, :]) ** 2)
    eps = 1e-6
    direction = 1.0 / np.sqrt(v + eps)
    # Soften extreme ratios so a single outlier coord cannot stall the schedule,
    # while preserving the inlier-vs-outlier ordering.
    d_med = float(np.median(direction))
    if d_med > 0:
        direction = np.clip(direction, 0.15 * d_med, 6.0 * d_med)

    # Initial scalar-like phase: at very small beta, prior particles give high
    # variance for all data points, so vector distinctions are not yet meaningful.
    # A uniform direction gets off the prior efficiently; vector tempering takes
    # over once the posterior starts to form.
    if float(np.mean(beta)) < 0.02:
        direction = np.ones_like(beta)

    # Never propose more than remaining; direction only sets relative speed.
    # We parameterize delta(alpha) = min(remaining, alpha * direction).
    def delta_of(alpha: float) -> np.ndarray:
        return np.minimum(remaining, alpha * direction)

    # If we can take the full remaining step with enough CESS, do it.
    full = remaining.copy()
    if _cess(log_w, ll_n @ full) >= target_cess:
        return full

    # Bisection on alpha.
    lo = 0.0
    # upper bound: alpha that would saturate every remaining dimension
    positive = direction > 0
    hi = float(np.max(remaining[positive] / direction[positive])) if np.any(positive) else 1.0
    hi = max(hi, 1e-12)

    # Ensure hi gives CESS below target (or at least not above by much).
    # If not, expand.
    for _ in range(40):
        if _cess(log_w, ll_n @ delta_of(hi)) <= target_cess:
            break
        hi *= 2.0

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        d = delta_of(mid)
        c = _cess(log_w, ll_n @ d)
        if c > target_cess:
            lo = mid
        else:
            hi = mid
    delta = delta_of(lo)

    # Safety: ensure we actually move (avoid stalling on numeric issues).
    if np.max(delta) <= 1e-15 and np.max(remaining) > 1e-12:
        idx = np.argmax(direction * (remaining > 1e-12))
        delta = np.zeros_like(beta)
        delta[idx] = min(remaining[idx], 1e-3)

    # Minimum-progress floor to avoid budget exhaustion. Keep the vector shape
    # (relative ratios) but ensure we make steady progress.
    mean_rem = float(np.mean(remaining))
    if mean_rem > 1e-9:
        floor = min(0.032, mean_rem)  # ~32 steps max to cover full range
        if float(np.mean(delta)) < floor:
            scale = floor / max(float(np.mean(delta)), 1e-12)
            delta = np.minimum(remaining, delta * scale)

    return np.clip(delta, 0.0, remaining)


def _preconditioned_mala(
    particles: np.ndarray,
    beta: np.ndarray,
    target,
    rng: np.random.Generator,
    n_steps: int,
    step_size: float,
) -> tuple[np.ndarray, float]:
    """Preconditioned MALA rejuvenation. Returns (particles, mean_acceptance)."""
    n, dim = particles.shape
    # Empirical covariance for preconditioning.
    mu = np.mean(particles, axis=0)
    xc = particles - mu
    cov = (xc.T @ xc) / max(n - 1, 1)
    # Regularize.
    avg_var = float(np.trace(cov) / max(dim, 1))
    if not np.isfinite(avg_var) or avg_var <= 1e-12:
        avg_var = 1.0
    cov = cov + 1e-4 * avg_var * np.eye(dim)
    # Symmetrize defensively.
    cov = 0.5 * (cov + cov.T)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = avg_var * np.eye(dim)
        L = np.sqrt(avg_var) * np.eye(dim)

    h = step_size
    h2 = h * h

    lp, grad = target.tempered_log_prob_and_grad(particles, beta)
    total_acc = 0.0
    total_count = 0

    for _ in range(n_steps):
        noise = rng.normal(0.0, 1.0, size=(n, dim))
        scaled_noise = noise @ L.T  # (n, dim)
        # drift = 0.5 * h^2 * C @ grad
        drift = 0.5 * h2 * (grad @ cov)  # (n, dim) since cov symmetric
        prop = particles + drift + h * scaled_noise

        lp_p, grad_p = target.tempered_log_prob_and_grad(prop, beta)

        # log q(x'|x) = -0.5/h^2 * ||L^{-1} (x' - x - 0.5*h^2*C*grad(x))||^2 + const
        diff_f = prop - particles - 0.5 * h2 * (grad @ cov)
        diff_b = particles - prop - 0.5 * h2 * (grad_p @ cov)
        # Solve L * y = diff^T => y = L^{-1} diff^T
        sol_f = np.linalg.solve(L, diff_f.T)  # (dim, n)
        sol_b = np.linalg.solve(L, diff_b.T)
        lq_f = -0.5 * np.sum(sol_f * sol_f, axis=0) / h2
        lq_b = -0.5 * np.sum(sol_b * sol_b, axis=0) / h2

        log_alpha = (lp_p + lq_b) - (lp + lq_f)
        # guard NaNs
        log_alpha = np.where(np.isfinite(log_alpha), log_alpha, -np.inf)
        accept = np.log(rng.uniform(size=n)) < log_alpha

        particles = np.where(accept[:, None], prop, particles)
        lp = np.where(accept, lp_p, lp)
        grad = np.where(accept[:, None], grad_p, grad)
        total_acc += float(np.mean(accept))
        total_count += 1

    mean_acc = total_acc / max(total_count, 1)
    return particles, mean_acc


def run_vector_tempering(
    target,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Run vector-temperature SMC from beta=0 to beta=ones(N).

    Per-datum temperatures advance adaptively: low-variance data points get
    larger increments than high-variance/outlier points. Each step size is
    chosen by bisection to hit a conditional-ESS target.
    """
    rng = np.random.default_rng(seed)

    particles = target.sample_prior(n_particles, rng)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z = 0.0

    # Infer number of data points.
    ll0 = target.log_lik_per_datum_batch(particles)
    n_data = ll0.shape[1]
    beta = np.zeros(n_data, dtype=np.float64)

    # SMC step loop.
    target_cess = 0.60 * n_particles
    resample_ess = 0.55 * n_particles
    mala_steps = 4
    # Step size for preconditioned MALA; tuned modestly for stability.
    step_size = 0.55
    max_steps = 200

    # We already computed ll0 at beta=0 (for n_data). Reuse it for first step.
    ll_n = ll0

    for _step in range(max_steps):
        if np.all(beta >= 1.0 - 1e-12):
            beta = np.ones(n_data, dtype=np.float64)
            break

        delta = _select_delta(ll_n, beta, log_w, target_cess)
        if np.max(delta) <= 1e-15:
            # Numerical stall guard: force a tiny uniform push on remaining dims.
            remaining = 1.0 - beta
            delta = np.minimum(remaining, 1e-3)

        inc = ll_n @ delta  # (n_particles,)
        log_w_new = log_w + inc
        # log_Z increment (importance sampling identity)
        log_z += float(logsumexp(log_w_new) - logsumexp(log_w))
        log_w = log_w_new
        beta = np.clip(beta + delta, 0.0, 1.0)

        # Normalize weights for resampling decision.
        ess = _ess_from_log_weights(log_w)
        if ess < resample_ess:
            w = np.exp(log_w - logsumexp(log_w))
            w = w / np.sum(w)
            idx = _systematic_resample(w, rng)
            particles = particles[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)
            # After resampling, ll at current beta is needed for next step;
            # rejuvenation will recompute gradients but not ll_n per datum.
        else:
            # Keep normalized log weights.
            log_w = log_w - logsumexp(log_w)

        # Rejuvenation at current beta.
        particles, mean_acc = _preconditioned_mala(
            particles, beta, target, rng, n_steps=mala_steps, step_size=step_size
        )
        # Simple adaptive step-size tuning (kept within safe bounds).
        if mean_acc > 0.75:
            step_size = min(step_size * 1.10, 1.5)
        elif mean_acc < 0.20:
            step_size = max(step_size * 0.85, 0.05)

        # Compute per-datum log-likelihoods for next CESS computation.
        # (Skip on last iteration when we've reached 1; small waste otherwise.)
        if np.all(beta >= 1.0 - 1e-12):
            beta = np.ones(n_data, dtype=np.float64)
            break
        ll_n = target.log_lik_per_datum_batch(particles)

    # Ensure we end exactly at 1.
    if not np.allclose(beta, 1.0, atol=1e-12):
        # Force final step to 1.0
        remaining = 1.0 - beta
        if np.max(remaining) > 1e-15:
            ll_n = target.log_lik_per_datum_batch(particles)
            inc = ll_n @ remaining
            log_w_new = log_w + inc
            log_z += float(logsumexp(log_w_new) - logsumexp(log_w))
            log_w = log_w_new
            beta = np.ones(n_data, dtype=np.float64)
            # final rejuvenation
            ess = _ess_from_log_weights(log_w)
            if ess < resample_ess:
                w = np.exp(log_w - logsumexp(log_w))
                w = w / np.sum(w)
                idx = _systematic_resample(w, rng)
                particles = particles[idx].copy()
                log_w = np.zeros(n_particles, dtype=np.float64)
            else:
                log_w = log_w - logsumexp(log_w)
            particles, _ = _preconditioned_mala(
                particles, beta, target, rng, n_steps=mala_steps, step_size=step_size
            )

    # Final resample + rejuvenation for uniform weights and particle diversity.
    w = np.exp(log_w - logsumexp(log_w))
    w = w / np.sum(w)
    idx = _systematic_resample(w, rng)
    particles = particles[idx].copy()
    log_w = np.zeros(n_particles, dtype=np.float64)
    particles, _ = _preconditioned_mala(
        particles, np.ones(n_data, dtype=np.float64), target, rng,
        n_steps=max(mala_steps, 5), step_size=step_size,
    )

    return {
        "particles": particles,
        "log_weights": log_w,
        "log_Z": float(log_z),
        "final_beta": np.ones(n_data, dtype=np.float64),
    }
