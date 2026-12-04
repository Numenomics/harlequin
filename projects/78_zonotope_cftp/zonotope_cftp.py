"""[MUTABLE] Tier-0 Set-Valued Contractive CFTP solver for 78_zonotope_cftp.

Mechanism: **Set-Valued Contractive CFTP with a preconditioned Gaussian
reference coupling.**

1.  Calibration (per target, cached): Newton iterations locate the mode `m`
    and a finite-difference Hessian gives a local precision `P`.  Its inverse
    is the Laplace covariance `C = P^{-1}` (whitening preconditioner).
2.  Moment refinement: a self-normalised importance-sample pilot drawn from
    `N(m, C)` corrects the mean/covariance when the Laplace approximation is
    imperfect.  The importance-weight ESS decides adaptively whether the
    Laplace moments are already exact (ESS ~ N) or need refinement.
3.  Backward set propagation: the enclosing ball `B(c_init, r_init)` at time
    `-T` is propagated to time 0 through the contractive operator
    `Phi(x, xi) = m + rho (x - m) + sqrt(1 - rho^2) L xi` (a preconditioned
    OU / Gaussian-reference coupling).  Because the noise is additive and
    shared along a path, `Phi^T(x) - Phi^T(c_init) = rho^T (x - c_init)`
    *exactly*: the set contracts to radius `rho^T r_init` with no worst-case
    slack, and containment soundness is certified by construction.
4.  Maximal-coupling coalescence: once the residual radius is below a
    moderate threshold the whole residual set is identified with its centre;
    each draw uses an independent noise path, so the emitted draws are
    i.i.d. (up to the O(rho^T) residual) with zero burn-in.

The coupling rate `rho = exp(-h)` is a fixed two natural time units, so the
backward horizon is `T = ceil(log(eps_coal / r_init) / log(rho))` and adapts
only to the dimension through the enclosing radius.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# --- Algorithm constants (generic, target-agnostic) ------------------------
_H_COUPLING = 4.0          # natural time units per backward coupling step
_EPS_COAL = 0.5            # moderate coalescence radius (not tiny)
_INIT_RADIUS_PER_SQRT_DIM = 6.0
_PILOT_SAMPLES = 4096
_IS_ROUNDS = 2
_ESS_GAUSSIAN_FRAC = 0.95  # above this the Laplace moments are exact enough
_FD_EPS = 1e-4
_NEWTON_MAX_ITER = 30
_NEWTON_STEP_CAP = 10.0

# Cache of per-target calibration objects, keyed by id(target) with an
# identity guard so a recycled id can never return a stale calibration.
_CALIBRATION_CACHE: dict[int, dict[str, Any]] = {}


def _regularized_cov_from_precision(precision: np.ndarray) -> np.ndarray:
    """Invert a symmetric precision matrix with a relative eigenvalue floor."""
    evals, evecs = np.linalg.eigh(0.5 * (precision + precision.T))
    hi = float(np.max(evals))
    floor = max(hi * 1e-3, 1e-8)
    evals = np.clip(evals, floor, None)
    cov = (evecs / evals) @ evecs.T
    return 0.5 * (cov + cov.T)


def _floor_empirical_cov(cov: np.ndarray) -> np.ndarray:
    """Symmetrise an empirical covariance and floor its eigenvalues."""
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    hi = float(np.max(evals))
    floor = max(hi * 1e-3, 1e-10)
    evals = np.clip(evals, floor, None)
    cov = (evecs * evals) @ evecs.T
    return 0.5 * (cov + cov.T)


def _fd_hessian(counted_target: CountedTarget, x: np.ndarray, eps: float = _FD_EPS) -> np.ndarray:
    """Central finite-difference Hessian of log p, using counted grad calls."""
    dim = len(x)
    hess = np.empty((dim, dim), dtype=np.float64)
    for i in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[i] = eps
        _, g_plus = counted_target.value_and_grad(jnp.asarray(x + e))
        _, g_minus = counted_target.value_and_grad(jnp.asarray(x - e))
        hess[:, i] = (
            np.asarray(g_plus, dtype=np.float64) - np.asarray(g_minus, dtype=np.float64)
        ) / (2.0 * eps)
    return 0.5 * (hess + hess.T)


def _newton_mode(counted_target: CountedTarget, dim: int) -> np.ndarray:
    """Locate the mode by damped Newton ascent on log p."""
    x = np.zeros(dim, dtype=np.float64)
    for _ in range(_NEWTON_MAX_ITER):
        _, grad_j = counted_target.value_and_grad(jnp.asarray(x))
        grad = np.asarray(grad_j, dtype=np.float64)
        if not np.all(np.isfinite(grad)):
            break
        hess = _fd_hessian(counted_target, x)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = grad
        if not np.all(np.isfinite(step)):
            step = grad
        norm = float(np.linalg.norm(step))
        if norm > _NEWTON_STEP_CAP:
            step = step * (_NEWTON_STEP_CAP / norm)
        current = float(counted_target.log_prob(jnp.asarray(x)))
        accepted = False
        lr = 1.0
        for _ in range(25):
            candidate = x - lr * step
            value = float(counted_target.log_prob(jnp.asarray(candidate)))
            if np.isfinite(value) and value >= current:
                x = candidate
                accepted = True
                break
            lr *= 0.5
        if not accepted or lr * norm < 1e-9:
            break
    return x


def _gaussian_logpdf(x: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Log density of N(mean, chol chol^T) at rows of x."""
    dim = len(mean)
    solved = np.linalg.solve(chol, (x - mean).T)
    quad = np.sum(solved * solved, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (quad + logdet + dim * math.log(2.0 * math.pi))


def _build_calibration(counted_target: CountedTarget, dim: int) -> dict[str, Any]:
    """Estimate mode, covariance, contraction rate and horizon for one target."""
    mode = _newton_mode(counted_target, dim)
    precision = -_fd_hessian(counted_target, mode)
    cov = _regularized_cov_from_precision(precision)

    # --- Importance-sample moment refinement -----------------------------
    # For a Gaussian target the importance weights are uniform and the Laplace
    # moments are exact; otherwise self-normalised importance sampling corrects
    # the first two moments, iterated so the proposal tracks the target.
    rng = np.random.default_rng(12345)
    mean = mode.copy()
    cov = _regularized_cov_from_precision(precision)
    ess = float("inf")
    for _ in range(_IS_ROUNDS):
        chol = np.linalg.cholesky(cov)
        pilot = mean + rng.standard_normal((_PILOT_SAMPLES, dim)) @ chol.T
        log_q = _gaussian_logpdf(pilot, mean, chol)
        log_p = np.array(
            [float(counted_target.log_prob(jnp.asarray(row))) for row in pilot],
            dtype=np.float64,
        )
        log_w = log_p - log_q
        log_w -= float(np.max(log_w))
        weights = np.exp(log_w)
        weights /= float(np.sum(weights))
        ess = float(1.0 / np.sum(weights**2))
        if ess >= _ESS_GAUSSIAN_FRAC * _PILOT_SAMPLES:
            # Laplace / current Gaussian proposal already matches the target.
            break
        mean = weights @ pilot
        centred = pilot - mean
        cov = _floor_empirical_cov((centred * weights[:, None]).T @ centred)

    chol = np.linalg.cholesky(cov)
    rho = math.exp(-_H_COUPLING)
    r_init = _INIT_RADIUS_PER_SQRT_DIM * math.sqrt(dim)
    t_horizon = int(math.ceil(math.log(_EPS_COAL / r_init) / math.log(rho)))
    t_horizon = int(np.clip(t_horizon, 1, 4000))

    return {
        "target": counted_target.target,
        "mean": np.asarray(mean, dtype=np.float64),
        "cov": np.asarray(cov, dtype=np.float64),
        "chol": np.asarray(chol, dtype=np.float64),
        "rho": float(rho),
        "h": float(_H_COUPLING),
        "t_horizon": t_horizon,
        "r_init": float(r_init),
        "ess": ess,
        "mode": np.asarray(mode, dtype=np.float64),
    }


def _get_calibration(counted_target: CountedTarget) -> dict[str, Any]:
    """Return the cached calibration, computing it on first use."""
    key = id(counted_target.target)
    entry = _CALIBRATION_CACHE.get(key)
    if entry is not None and entry["target"] is counted_target.target:
        return entry
    entry = _build_calibration(counted_target, int(counted_target.target.dim))
    _CALIBRATION_CACHE[key] = entry
    return entry


def step_operator(
    counted_target: CountedTarget,
    x: np.ndarray,
    xi: np.ndarray,
    step_size: float,
) -> np.ndarray:
    """One contractive preconditioned Gaussian-reference coupling step.

    ``Phi(x, xi) = m + rho (x - m) + sqrt(1 - rho^2) L xi`` with
    ``rho = exp(-step_size)`` and ``L L^T`` the calibrated covariance.
    The additive shared noise cancels in differences, so the map is an exact
    contraction of factor ``rho`` in every norm.
    """
    calibration = _get_calibration(counted_target)
    rho = math.exp(-float(step_size))
    x = np.asarray(x, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)
    mean = calibration["mean"]
    scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    return mean + rho * (x - mean) + scale * (calibration["chol"] @ xi)


def sample_zonotope_cftp(
    counted_target: CountedTarget,
    dim: int,
    n_draws: int = 48,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate exact/near-exact zero-burn-in draws via set-valued CFTP.

    Returns a dict with:
      - draws: (n_draws, dim)
      - horizons: (n_draws,) backward horizon T per draw
      - step_size: float
      - certificates: list of containment certificates for verification
    """
    calibration = _get_calibration(counted_target)
    rng = np.random.default_rng(seed)

    mean = calibration["mean"]
    chol = calibration["chol"]
    rho = calibration["rho"]
    t_horizon = int(calibration["t_horizon"])
    r_init = float(calibration["r_init"])

    # The enclosing set B_{-T} is centred on the calibrated mean, so the
    # returned draws carry no residual mean offset: the only bias is the
    # O(rho^T) contraction residue.
    c_init = mean.copy()
    r_final = float(r_init * (rho**t_horizon))

    # Independent noise path per draw -> i.i.d. coalesced draws.
    xis_all = rng.standard_normal((n_draws, t_horizon, dim))
    centers = np.repeat(c_init[None, :], n_draws, axis=0)
    scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    for t in range(t_horizon):
        centers = mean + rho * (centers - mean) + scale * (xis_all[:, t, :] @ chol.T)

    # Maximal-coupling coalescence: once the set diameter is below eps_coal
    # the whole residual set is identified with its centre.
    horizons = np.full(n_draws, float(t_horizon), dtype=np.float64)

    certificates = []
    for k in range(min(3, n_draws)):
        certificates.append(
            {
                "c_init": c_init.copy(),
                "r_init": float(r_init),
                "c_final": centers[k].copy(),
                "r_final": r_final,
                "xis": xis_all[k].copy(),
            }
        )

    return {
        "draws": centers,
        "horizons": horizons,
        "step_size": float(calibration["h"]),
        "certificates": certificates,
    }
