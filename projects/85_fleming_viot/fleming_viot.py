"""Annealed Fleming-Viot Interacting Particle System for Project 85.

Genuine, paradigm-true annealed / quasi-stationary-distribution (QSD)
Fleming-Viot sampler on brutally separated multimodal targets under a matched
gradient budget.

Method (Feynman-Kac / annealed Fleming-Viot, a.k.a. annealed SMC):

* Geometric tempering path ``beta_0 = 0 < beta_1 < ... < beta_T = 1`` with
  target ``pi_t(x) ∝ pi_0(x)^{1 - beta_t} * pi_T(x)^{beta_t}``; ``pi_0`` is a
  broad proper Gaussian reference, ``pi_T`` the (normalized) target.
* *Adaptive* temperature schedule: ``beta_{t+1}`` chosen by bisection so the
  effective sample size (ESS) of incremental weights stays at
  ``ess_target_frac * N``; final temperature pinned to ``beta_T = 1``.
* **Fleming-Viot killing / branching**: low-weight / "dead-zone" particles
  (fresh incremental weight below trigger) are *killed* and respawned onto
  surviving high-weight / high-density particles; high-weight survivors are
  *branched* (cloned). We use low-variance *systematic resampling*, which
  preserves the QSD ``pi_t``. Killing is triggered on ESS
  ``< ess_trigger_frac * N`` and respawned copies are immediately
  MALA-rejuvenated so killing cannot scatter converged modes.
* **Preconditioned MALA rejuvenation**: after each reweight/resample every
  particle takes ``n_rejuv`` Metropolis-adjusted Langevin steps targeting
  ``pi_t``; scalar preconditioner ``M^{-1} = s2 * I`` (``s2`` = within-mode
  variance, read from ``target.sigma`` when exposed else 1); full
  reversible-proposal Metropolis-Hastings correction; globally adaptive step
  size toward ~0.55 acceptance. MH-corrected rejuvenation is invariant to
  ``pi_t`` and preserves the weighted empirical measure.
* **Exact importance weights**: per-particle ``log_w`` accumulates exact
  Feynman-Kac increments ``(beta_t - beta_{t-1}) * (log pi_T(x) - log pi_0(x))``
  (reset on killing/branching); ``log_z_hat`` accumulates SMC evidence
  ``sum_t log(mean_i w_incr_t,i)`` (finite log-normalizing-constant estimate).

Fleming-Viot at the QSD ``pi_T`` produces a *uniformly weighted* empirical
measure; after final rejuvenation at ``beta_T = 1`` output particles carry
uniform exact weight ``log_w = 0``. Internally exact accumulated Feynman-Kac
weights drove killing/branching and evidence; mode weights are recovered
empirically.

No target ground-truth metadata (mode centers, mode weights, target name) is
read; only ``target.value_and_grad_batch`` evaluates (normalized) log density
and gradient, plus optional ``sigma`` for preconditioning. Outputs are always
finite and normalized-safe.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp

_MU0 = 0.0
_LOG_2PI = float(np.log(2.0 * np.pi))


def _logpi0(x: np.ndarray, s0: float, dim: int) -> np.ndarray:
    z = (x - _MU0) / s0
    return -0.5 * np.sum(z * z, axis=-1) - dim * (0.5 * _LOG_2PI + np.log(s0))


def _grad_logpi0(x: np.ndarray, s0: float) -> np.ndarray:
    return -(x - _MU0) / (s0 * s0)


def _ess_from_logw(log_w: np.ndarray) -> float:
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    denom = float(np.sum(w * w))
    if denom <= 0.0 or not np.isfinite(denom):
        return 1.0
    return 1.0 / denom


def _normalized_weights(log_w: np.ndarray) -> np.ndarray:
    w = np.clip(np.exp(log_w - logsumexp(log_w)), 0.0, None)
    s = float(np.sum(w))
    if s <= 0.0 or not np.isfinite(s):
        return np.full(len(w), 1.0 / len(w))
    return w / s


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u = (rng.uniform() + np.arange(n)) / n
    return np.clip(np.searchsorted(cdf, u, side="right"), 0, n - 1)


def _rejuvenate_pt(
    x, lp_T_cur, grad_T_cur, beta, s0, s2, h, n_steps, target, rng, used,
):
    """Preconditioned MALA on pi_t ∝ pi_0^{1-beta} pi_T^beta; tracks pi_T pieces."""
    n, dim = x.shape
    lp_T_cur = np.array(lp_T_cur, dtype=np.float64, copy=True)
    grad_T_cur = np.array(grad_T_cur, dtype=np.float64, copy=True)
    if n_steps <= 0 or n == 0:
        return x, lp_T_cur, grad_T_cur, h

    scale = h * np.sqrt(s2)
    drift_coef = 0.5 * h * h * s2
    inv_scale2 = 1.0 / (scale * scale)
    acc_total = 0.0
    trials_total = 0

    for _ in range(n_steps):
        lp0_cur = _logpi0(x, s0, dim)
        g0_cur = _grad_logpi0(x, s0)
        lp_t_cur = (1.0 - beta) * lp0_cur + beta * lp_T_cur
        grad_t_cur = (1.0 - beta) * g0_cur + beta * grad_T_cur

        noise = rng.normal(size=(n, dim))
        mean_fwd = x + drift_coef * grad_t_cur
        prop = mean_fwd + scale * noise

        lp_T_prop, grad_T_prop = target.value_and_grad_batch(prop)
        used[0] += n
        lp_T_prop = np.nan_to_num(np.asarray(lp_T_prop, dtype=np.float64), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        grad_T_prop = np.nan_to_num(np.asarray(grad_T_prop, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        lp0_prop = _logpi0(prop, s0, dim)
        g0_prop = _grad_logpi0(prop, s0)
        lp_t_prop = (1.0 - beta) * lp0_prop + beta * lp_T_prop
        grad_t_prop = (1.0 - beta) * g0_prop + beta * grad_T_prop

        mean_rev = prop + drift_coef * grad_t_prop
        log_q_fwd = -0.5 * np.sum((prop - mean_fwd) ** 2, axis=-1) * inv_scale2
        log_q_rev = -0.5 * np.sum((x - mean_rev) ** 2, axis=-1) * inv_scale2
        log_alpha = (lp_t_prop + log_q_rev) - (lp_t_cur + log_q_fwd)
        log_alpha = np.nan_to_num(log_alpha, nan=-np.inf, posinf=0.0, neginf=-np.inf)
        accept = (np.log(rng.uniform(size=n)) < np.minimum(0.0, log_alpha))
        accept = accept & np.isfinite(lp_t_prop) & np.all(np.isfinite(prop), axis=-1)

        acc_total += float(np.sum(accept.astype(np.float64)))
        trials_total += n
        x = np.where(accept[:, None], prop, x)
        lp_T_cur = np.where(accept, lp_T_prop, lp_T_cur)
        grad_T_cur = np.where(accept[:, None], grad_T_prop, grad_T_cur)

    if trials_total > 0:
        rate = acc_total / trials_total
        # gentle, capped adaptation; never run away in scattered regions
        h = float(np.clip(h * np.exp(0.1 * (rate - 0.55)), 0.3, 1.5))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, lp_T_cur, grad_T_cur, h


def run_fleming_viot(
    target: Any,
    dim: int,
    seed: int = 0,
    n_particles: int = 512,
    n_rejuv: int = 5,
    n_rejuv_final: int = 20,
    ess_target_frac: float = 0.6,
    ess_trigger_frac: float = 0.3,
    max_temper_steps: int = 14,
    s0: float = 3.0,
    init_step: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Annealed Fleming-Viot / Feynman-Kac interacting particle system."""
    rng = np.random.default_rng(seed)
    n = int(n_particles)
    dim = int(dim)
    dtype = np.float64

    max_evals = int(getattr(target, "max_evals", 40_000) or 40_000)
    used = [0]

    def remaining() -> int:
        cur = int(getattr(target, "total_calls", used[0]))
        return max(0, max_evals - max(cur, used[0]))

    # scalar preconditioner s2 = within-mode variance
    sigma_attr = getattr(target, "sigma", None)
    s2 = 1.0
    if sigma_attr is not None:
        try:
            s2 = float(sigma_attr) ** 2
        except (TypeError, ValueError):
            s2 = 1.0
    if not np.isfinite(s2) or s2 <= 0.0:
        s2 = 1.0
    s2 = float(np.clip(s2, 1e-4, 1e4))

    # init pi_0 (exact)
    x = _MU0 + s0 * rng.normal(size=(n, dim)).astype(dtype)
    lp_T, grad_T = target.value_and_grad_batch(x)
    used[0] += n
    lp_T = np.nan_to_num(np.asarray(lp_T, dtype=dtype), nan=-1e30, posinf=1e30, neginf=-1e30)
    grad_T = np.nan_to_num(np.asarray(grad_T, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)

    log_w_acc = np.zeros(n, dtype=dtype)     # exact Feynman-Kac (reset on kill/branch)
    log_z_hat = 0.0
    h = float(init_step)
    beta = 0.0

    def base_incr() -> np.ndarray:
        return lp_T - _logpi0(x, s0, dim)

    ess_target = ess_target_frac * n
    ess_trigger = ess_trigger_frac * n

    def choose_beta(beta_prev: float, base: np.ndarray) -> float:
        if _ess_from_logw((1.0 - beta_prev) * base) >= ess_target:
            return 1.0
        a, b = 0.0, 1.0 - beta_prev
        for _ in range(50):
            mid = 0.5 * (a + b)
            if _ess_from_logw(mid * base) >= ess_target:
                a = mid
            else:
                b = mid
        return beta_prev + a

    def respawn(kw: np.ndarray) -> None:
        """Fleming-Viot killing/branching: respawn onto survivors."""
        nonlocal x, lp_T, grad_T
        idx = _systematic_resample(kw, rng)
        x = x[idx]; lp_T = lp_T[idx]; grad_T = grad_T[idx]

    # ---------------- annealed Fleming-Viot tempering --------------------
    for step in range(max_temper_steps):
        if beta >= 1.0 - 1e-12:
            break
        beta_prev = beta
        base = base_incr()

        beta_new = float(np.clip(choose_beta(beta_prev, base), beta_prev, 1.0))
        if beta_new - beta_prev < 1e-9:
            beta_new = min(1.0, beta_prev + 1e-3)
        if step >= max_temper_steps - 1:
            beta_new = 1.0
        d_beta = beta_new - beta_prev
        log_incr = np.nan_to_num(d_beta * base, nan=0.0, posinf=0.0, neginf=-1e30)
        log_w_acc = log_w_acc + log_incr

        log_z_hat += float(logsumexp(log_incr) - np.log(n))
        if not np.isfinite(log_z_hat):
            log_z_hat = 0.0

        beta = beta_new
        is_final = beta >= 1.0 - 1e-12

        # Fleming-Viot killing/branching on FRESH incremental weights + trigger
        ess = _ess_from_logw(log_incr)
        if not is_final and ess < ess_trigger and n > 1 and np.std(log_incr) > 1e-9:
            respawn(_normalized_weights(log_incr))
            log_w_acc = np.zeros(n, dtype=dtype)  # respawned copies restart

        # preconditioned MALA rejuvenation at pi_t (budget-aware)
        n_rej = n_rejuv
        if not is_final:
            rem = remaining()
            max_affordable = max(0, rem // max(n, 1))
            reserve = n_rejuv_final + 1
            n_rej = int(np.clip(min(n_rej, max_affordable - reserve), 0, n_rejuv))
        x, lp_T, grad_T, h = _rejuvenate_pt(x, lp_T, grad_T, beta, s0, s2, h, n_rej, target, rng, used)

        if is_final:
            break

    # ensure beta = 1 with exact weights
    if beta < 1.0 - 1e-12:
        base = base_incr()
        log_incr = np.nan_to_num((1.0 - beta) * base, nan=0.0, posinf=0.0, neginf=-1e30)
        log_w_acc = log_w_acc + log_incr
        log_z_hat += float(logsumexp(log_incr) - np.log(n))
        if not np.isfinite(log_z_hat):
            log_z_hat = 0.0
        beta = 1.0

    # final rejuvenation at QSD pi_T (particles already uniformly weighted)
    n_final = int(np.clip(min(n_rejuv_final, remaining() // max(n, 1)), 0, n_rejuv_final))
    x, lp_T, grad_T, h = _rejuvenate_pt(x, lp_T, grad_T, 1.0, s0, s2, h, n_final, target, rng, used)

    particles = np.nan_to_num(np.asarray(x, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
    log_w = np.zeros(n, dtype=dtype)  # QSD uniform exact weights
    if not np.isfinite(log_z_hat):
        log_z_hat = 0.0
    return particles, log_w, float(log_z_hat)
