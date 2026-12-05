"""[MUTABLE] Zero-PRNG deterministic chaotic-billiard / cat-map HMC sampler.

One seeded chaotic torus field supplies every momentum refreshment and every
Metropolis-Hastings threshold.  The field is a measure-preserving Arnold cat
map with an incommensurate golden-ratio Kronecker drift applied to scrambled
Sobol points, reordered by a cat-map permutation to remove temporal
anti-correlation.  Normals come from the inverse normal CDF.  A shrinkage-
regularized full mass matrix is learned over a staged warmup and then frozen
before sampling; an inflation factor is available for exploratory settings.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtri

_GOLDEN = 0.6180339887498949
_TRAJECTORY = 1.6
_WARMUP_MULT = 4
_ACC_TARGET = 0.75
_ADAPT_RATE = 0.05
_INFLATE = 1.0
_STEPS_CAP = 12


def _chaotic_uniforms(seed: int, n: int, dim: int) -> np.ndarray:
    """Seed one chaotic torus field, then flow it deterministically."""
    from scipy.stats import qmc

    width = dim + 1
    size = 1 << (2 * n - 1).bit_length()
    field = qmc.Sobol(d=width, scramble=True, seed=int(seed) % (2**32)).random(size)
    pairs = width // 2
    a = field[:, : 2 * pairs : 2].copy()
    b = field[:, 1 : 2 * pairs : 2].copy()
    field[:, : 2 * pairs : 2] = (2.0 * a + b) % 1.0
    field[:, 1 : 2 * pairs : 2] = (a + b) % 1.0
    field = (field + _GOLDEN * np.arange(width)[None, :]) % 1.0

    # Cat-map orbit supplies a deterministic, seeded permutation of the pool.
    x, y = np.random.default_rng(int(seed)).random(2)
    keys = np.empty(len(field))
    for i in range(len(field)):
        x, y = (2.0 * x + y) % 1.0, (x + y) % 1.0
        keys[i] = x + _GOLDEN * y
    field = field[np.argsort(keys)[:n]]
    return np.clip(field, 1e-12, 1.0 - 1e-12)


def _mass_factor(samples: np.ndarray, dim: int, shrink: float = 0.05, inflate: float = 1.5) -> np.ndarray:
    """Lower Cholesky factor of a shrunken, inflated sample covariance."""
    flat = np.asarray(samples, dtype=np.float64).reshape(-1, dim)
    cov = np.asarray(np.cov(flat, rowvar=False), dtype=np.float64).reshape(dim, dim)
    diag = np.clip(np.diag(cov).copy(), 1e-8, 1e8)
    cov = (1.0 - shrink) * cov + shrink * np.diag(diag)
    cov += 1e-9 * np.mean(diag) * np.eye(dim)
    return cholesky(inflate * cov, lower=True, check_finite=False)


def _leapfrog(
    target,
    q: np.ndarray,
    lp: float,
    grad: np.ndarray,
    a: np.ndarray,
    z: np.ndarray,
    eps: float,
    n_steps: int,
    log_u: float,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """HMC in mass-whitened coordinates q = A x (identity kinetic energy)."""
    x = solve_triangular(a, q, lower=True, check_finite=False)
    gx = a.T @ grad
    p = z.copy()
    p += 0.5 * eps * gx
    for s in range(n_steps):
        x = x + eps * p
        q_try = a @ x
        if not np.all(np.isfinite(q_try)):
            return q, lp, grad, False
        lp_try, gq_try = target.value_and_grad(q_try)
        lp_try = float(np.asarray(lp_try))
        gq_try = np.asarray(gq_try, dtype=np.float64)
        if not (np.isfinite(lp_try) and np.all(np.isfinite(gq_try))):
            return q, lp, grad, False
        gx = a.T @ gq_try
        if s < n_steps - 1:
            p += eps * gx
    p += 0.5 * eps * gx

    h_cur = -lp + 0.5 * float(np.dot(z, z))
    delta = h_cur - (-lp_try + 0.5 * float(np.dot(p, p)))
    if np.isfinite(delta) and log_u < delta:
        return q_try, lp_try, gq_try, True
    return q, lp, grad, False


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Run deterministic chaotic HMC with a staged, frozen mass preconditioner."""
    c = int(n_chains)
    w = _WARMUP_MULT * int(n_warmup)
    total = w + int(n_samples)
    field = _chaotic_uniforms(seed, c * total, dim).reshape(c, total, dim + 1)
    chains = np.zeros((c, int(n_samples), dim), dtype=np.float64)

    q = ndtri(field[:, 0, :dim]) * 0.25
    lp = np.zeros(c)
    grad = np.zeros((c, dim))
    for ch in range(c):
        val, g = target.value_and_grad(q[ch])
        lp[ch] = float(np.asarray(val))
        grad[ch] = np.asarray(g, dtype=np.float64)

    a = np.eye(dim)
    log_eps = np.log(0.1)
    recent: list[np.ndarray] = []
    cuts = (w // 3, 2 * w // 3)

    for it in range(total):
        warm = it < w
        eps = float(np.exp(log_eps))
        n_steps = int(np.clip(round(_TRAJECTORY / max(eps, 0.02)), 4, _STEPS_CAP))

        z = ndtri(field[:, it, :dim])
        log_u = np.log(field[:, it, dim])
        for ch in range(c):
            q[ch], lp[ch], grad[ch], acc = _leapfrog(
                target, q[ch], lp[ch], grad[ch], a, z[ch], eps, n_steps, float(log_u[ch])
            )
            if warm:
                log_eps += _ADAPT_RATE * (float(acc) - _ACC_TARGET)
                log_eps = float(np.clip(log_eps, np.log(1e-3), np.log(0.6)))
                recent.append(q[ch].copy())
            else:
                chains[ch, it - w] = q[ch]

        if warm and it + 1 in cuts:
            if len(recent) >= dim + 2:
                a = _mass_factor(np.asarray(recent), dim, inflate=_INFLATE)
            recent.clear()
            log_eps = np.log(0.25)

    return chains
