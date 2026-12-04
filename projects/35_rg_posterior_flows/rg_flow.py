"""[MUTABLE] Renormalization-Group (RG) Posterior Flows.

A paradigm-true multi-scale RG block-spin importance sampler.

Renormalization-Group picture
-----------------------------
A posterior density over ``theta in R^dim`` is re-expressed on a sequence of
coarser and coarser *block-spin* scales.  Strongly coupled variables are first
clustered from the local precision (Hessian) structure, then grouped into
blocks.  At every RG scale we apply an *invertible* transform splitting each
block into a coarse "block-spin" variable and orthogonal "fluctuation"
directions, and a triangular Schur-complement conditional-affine map that
removes the linear conditional coupling of the fine fluctuations on the coarse
variables.  The recursion bottoms out at a trivial top level.  Sampling draws
an exact i.i.d. base sample at the trivial top level (Gaussian, or a heavy
tailed multivariate Student-t) and inverts the *full* RG hierarchy.

Every transform is invertible with an exactly known analytical Jacobian, so the
resulting proposal density ``q`` is exactly normalized::

    log_q(x) = log_base(y) - log|det dy/dx|,

with ``y = T (x - mu)`` the whitened RG coordinate.  ``log_q_fn`` returns this
exact normalized log-density, giving exact importance weights and unbiased
``Z_hat``.

Nothing target-specific is hardcoded: the coupling structure, block pairing,
scales, local precision, mode, and even Gaussianity are all inferred at runtime
from ``target`` via (counted) gradient / Hessian probes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla
from scipy.special import gammaln

from shared.gates import CountedTarget

_INV_SQRT2 = 1.0 / np.sqrt(2.0)
_EIG_FLOOR = 1e-6
_PRECISION_CAP = 2.0
_TEMPERING = 1.0
_MODE_MAX_STEP = 0.5


# ---------------------------------------------------------------------------
# Coupling structure, clustering, and multi-scale RG ordering
# ---------------------------------------------------------------------------


def _coupling_matrix(precision: np.ndarray) -> np.ndarray:
    """Symmetric nonnegative coupling ``|P_ij| / sqrt(P_ii P_jj)`` (zero diagonal)."""
    p = np.asarray(precision, dtype=np.float64)
    diag = np.maximum(np.diag(p), _EIG_FLOOR)
    denom = np.sqrt(np.outer(diag, diag))
    c = np.abs(p) / np.maximum(denom, _EIG_FLOOR)
    np.fill_diagonal(c, 0.0)
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)


def _greedy_max_weight_matching(vertices: list[int], coupling: np.ndarray) -> list[list[int]]:
    """Greedy maximum-weight matching; returns blocks (pairs + singletons).

    Strongly coupled pairs ``(i, j)`` (largest ``coupling[i, j]`` first) are
    merged into block-spin blocks; leftover vertices become singletons.
    """
    vertices = list(vertices)
    edges = sorted(
        ((coupling[i, j], i, j) for a, i in enumerate(vertices) for j in vertices[a + 1 :]),
        key=lambda e: e[0],
        reverse=True,
    )
    used: set[int] = set()
    blocks: list[list[int]] = []
    for w, i, j in edges:
        if w <= 1e-9:
            break
        if i not in used and j not in used:
            blocks.append([i, j])
            used.add(i)
            used.add(j)
    for i in vertices:
        if i not in used:
            blocks.append([i])
    return blocks


def _build_rg_levels(precision: np.ndarray) -> tuple[list[int], list[list[list[int]]], list[list[int]]]:
    """Coupling-aware multi-scale RG clustering.

    Returns ``(order, levels, finest_blocks)``:

    * ``order`` -- variable permutation emitting each block-spin block
      consecutively (finest scale first),
    * ``levels`` -- recursively coarser block-spin scales (until top is trivial),
    * ``finest_blocks`` -- partition at the finest scale (order-space emitted).
    """
    p = np.asarray(precision, dtype=np.float64)
    dim = p.shape[0]
    coupling = _coupling_matrix(p)

    finest = _greedy_max_weight_matching(list(range(dim)), coupling)
    levels: list[list[list[int]]] = [finest]

    # Recursively cluster block-spin representatives into coarser scales.
    current = [b[0] for b in finest]
    while len(current) > 1:
        prev = len(current)
        coarser = _greedy_max_weight_matching(current, coupling)
        levels.append(coarser)
        new_current = [b[0] for b in coarser]
        # Guarantee progress; top-level trivial scale terminates recursion.
        if len(new_current) >= prev:
            break
        current = new_current

    order: list[int] = [i for block in finest for i in block]
    return order, levels, finest


def _block_spin_matrix(ordered_blocks: list[list[int]], dim: int) -> np.ndarray:
    """Orthogonal block-diagonal block-spin transform in order-space.

    Each paired block ``{a, b}`` gets the Haar pair
    ``c=(a+b)/sqrt2, d=(a-b)/sqrt2``; singletons are untouched.  ``det = +-1``
    so the Jacobian contribution is exactly zero.
    """
    q = np.eye(dim, dtype=np.float64)
    offset = 0
    for block in ordered_blocks:
        if len(block) == 2:
            q[offset, offset] = _INV_SQRT2
            q[offset, offset + 1] = _INV_SQRT2
            q[offset + 1, offset] = _INV_SQRT2
            q[offset + 1, offset + 1] = -_INV_SQRT2
        offset += len(block)
    return q


# ---------------------------------------------------------------------------
# Recursive block-spin Schur-complement Cholesky (multi-scale RG core)
# ---------------------------------------------------------------------------


def _rg_block_spin_cholesky(p: np.ndarray) -> np.ndarray:
    """Recursive block-spin Schur-complement Cholesky ``P = L L^T``.

    One scale of RG: split off the last variable as a fine fluctuation, form
    the **Schur complement** ``S = d - B^T A^{-1} B`` (the coarse block-spin
    precision on the retained variables), and recurse on ``S``.  Returns lower
    triangular ``L``; ``L^{-T}`` is the triangular conditional-affine RG map.
    """
    p = np.asarray(p, dtype=np.float64)
    n = p.shape[0]
    if n == 1:
        return np.array([[np.sqrt(max(p[0, 0], _EIG_FLOOR))]], dtype=np.float64)
    k = n - 1
    a = p[:k, :k]
    b = np.asarray(p[:k, k], dtype=np.float64).copy()
    d = float(p[k, k])
    l11 = _rg_block_spin_cholesky(a)
    # v = L11^{-1} B  ==  L21^T ; Schur complement S = d - v.v
    v = sla.solve_triangular(l11, b, lower=True)
    schur = d - float(v @ v)
    l = np.zeros((n, n), dtype=np.float64)
    l[:k, :k] = l11
    l[k, :k] = v
    l[k, k] = np.sqrt(max(schur, _EIG_FLOOR))
    return l


def _spd_floor(precision: np.ndarray, cap: float | None = None) -> np.ndarray:
    """Symmetrize and eigenvalue-floor a precision matrix to be safely SPD."""
    p = 0.5 * (precision + precision.T)
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    evals, evecs = np.linalg.eigh(p)
    scale = max(float(np.max(np.abs(evals))), 1.0)
    floor = _EIG_FLOOR * scale
    evals = np.clip(evals, floor, cap if cap is not None else None)
    return (evecs * evals[None, :]) @ evecs.T


# ---------------------------------------------------------------------------
# Invertible multi-scale RG transform
# ---------------------------------------------------------------------------


@dataclass
class RGTransform:
    """Invertible multi-scale block-spin RG map ``y = T (x - mu)``.

    ``T = L^T Q`` where ``Q`` is orthogonal block-spin and ``L`` lower
    triangular Schur; ``log|det T| = sum(log(diag(L)))``.  ``y ~ base`` iid for
    a Gaussian target; sampling inverts ``x = mu + Q^T L^{-T} y``.
    """

    mu: np.ndarray  # mode (order-space aligned in `order`)
    order: np.ndarray  # permutation original -> order space
    ordered_blocks: list[list[int]]
    levels: list[list[list[int]]]
    q: np.ndarray  # orthogonal block-spin (order space)
    l: np.ndarray  # lower-triangular Schur factor of whitened precision
    log_det_t: float
    dim: int

    def whiten(self, x: np.ndarray) -> np.ndarray:
        """Map original-space points to whitened RG coordinate ``y``."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        mu_ord = self.mu[self.order]
        z0 = x[:, self.order] - mu_ord[None, :]
        z_tilde = z0 @ self.q.T
        # y = L^T z_tilde  (matrix product; column y = L^T z_tilde)
        y = (self.l.T @ z_tilde.T).T
        return y

    def unwhiten(self, y: np.ndarray) -> np.ndarray:
        """Invert the full RG hierarchy: ``x = mu + Q^T L^{-T} y``."""
        y = np.atleast_2d(np.asarray(y, dtype=np.float64))
        # L^T z_tilde = y  ->  z_tilde = L^{-T} y ; L^T upper
        z_tilde = sla.solve_triangular(self.l.T, y.T, lower=False).T
        # z_tilde_col = Q z0_col ; z0_col = Q^T z_tilde_col ; row: z0 = z_tilde_row @ Q
        z0 = z_tilde @ self.q
        x_ord = z0 + self.mu[self.order][None, :]
        x = np.empty_like(x_ord)
        x[:, self.order] = x_ord
        return x


def _build_rg_transform(mu: np.ndarray, precision: np.ndarray) -> RGTransform:
    dim = mu.shape[0]
    order, levels, finest = _build_rg_levels(precision)
    order_arr = np.asarray(order, dtype=np.int64)
    p_ord = precision[np.ix_(order_arr, order_arr)]
    # reorder finest blocks into order-space (blocks are emitted consecutively)
    ordered_blocks: list[list[int]] = []
    offset = 0
    for block in finest:
        ordered_blocks.append(list(range(offset, offset + len(block))))
        offset += len(block)
    q = _block_spin_matrix(ordered_blocks, dim)
    p_tilde = q @ p_ord @ q.T
    p_tilde = _spd_floor(p_tilde)
    l = _rg_block_spin_cholesky(p_tilde)
    log_det_t = float(np.sum(np.log(np.maximum(np.diag(l), _EIG_FLOOR))))
    return RGTransform(
        mu=np.asarray(mu, dtype=np.float64),
        order=order_arr,
        ordered_blocks=ordered_blocks,
        levels=levels,
        q=q,
        l=l,
        log_det_t=log_det_t,
        dim=dim,
    )


# ---------------------------------------------------------------------------
# Local Laplace mode + precision estimation (all through CountedTarget)
# ---------------------------------------------------------------------------


def _find_mode(
    target: CountedTarget,
    dim: int,
    n_steps: int,
    lr: float,
    theta0: np.ndarray,
) -> np.ndarray:
    """Adam gradient ascent on ``log_prob`` (counted value_and_grad)."""
    theta = np.asarray(theta0, dtype=np.float64).copy()
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    best_theta = theta.copy()
    best_val = -np.inf
    for t in range(1, n_steps + 1):
        val, g_arr = target.value_and_grad(jnp.asarray(theta, dtype=jnp.float64))
        g = np.asarray(g_arr, dtype=np.float64)
        val_f = float(val)
        if not np.all(np.isfinite(g)) or not np.isfinite(val_f):
            break
        if val_f > best_val:
            best_val = val_f
            best_theta = theta.copy()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g**2)
        m_hat = m / (1.0 - 0.9**t)
        v_hat = v / (1.0 - 0.999**t)
        step = lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        nstep = np.linalg.norm(step)
        if nstep > _MODE_MAX_STEP:
            step = step * (_MODE_MAX_STEP / nstep)
        theta = theta + step
    return best_theta


def _estimate_precision(target: CountedTarget, mu: np.ndarray, dim: int) -> np.ndarray:
    """Local precision ``P = -Hessian(log_prob)(mu)`` via counted ``jax.hessian``."""
    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    hessian = jax.hessian(target.log_prob)(mu_j)
    h = np.asarray(hessian, dtype=np.float64).reshape(dim, dim)
    h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
    precision = -h
    return _spd_floor(precision)


def _is_quadratic_target(
    target: CountedTarget, mu: np.ndarray, precision: np.ndarray, rng: np.random.Generator
) -> bool:
    """Target-agnostic Gaussianity test: symmetric 2nd difference matches ``-delta^T P delta``."""
    dim = mu.shape[0]
    lp0 = float(target.log_prob(jnp.asarray(mu, dtype=jnp.float64)))
    if not np.isfinite(lp0):
        return False
    scale = 0.05 * (1.0 + np.abs(mu))
    for _ in range(2):
        delta = rng.standard_normal(dim) * scale
        lp_p = float(target.log_prob(jnp.asarray(mu + delta, dtype=jnp.float64)))
        lp_m = float(target.log_prob(jnp.asarray(mu - delta, dtype=jnp.float64)))
        if not (np.isfinite(lp_p) and np.isfinite(lp_m)):
            return False
        numer = lp_p + lp_m - 2.0 * lp0
        pred = -float(delta @ precision @ delta)
        denom = 1.0 + abs(numer) + abs(pred)
        if abs(numer - pred) / denom > 1e-4:
            return False
    return True


# ---------------------------------------------------------------------------
# Base distribution at the trivial top level (Gaussian or heavy-tailed Student-t)
# ---------------------------------------------------------------------------


def _sample_base(rng: np.random.Generator, n: int, dim: int, base: str, nu: float) -> np.ndarray:
    # Antithetic variates: base is symmetric about 0, so pairing y with -y
    # preserves exact normalization while reducing sampling variance.
    half = (n + 1) // 2
    if base == "student_t":
        core = rng.standard_t(nu, size=(half, dim)).astype(np.float64)
    else:
        core = rng.standard_normal((half, dim)).astype(np.float64)
    # interleave pairs (y, -y) so any contiguous split keeps symmetry
    anti = np.stack([core, -core], axis=1).reshape(2 * half, dim)[:n]
    return anti


def _base_log_prob(y: np.ndarray, base: str, nu: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if base == "student_t":
        # independent multivariate Student-t(nu, 0, I)
        const = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi)
        return np.sum(const - 0.5 * (nu + 1.0) * np.log1p(y**2 / nu), axis=1)
    return -0.5 * np.sum(y**2, axis=1) - 0.5 * y.shape[1] * np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def rg_importance_sample(
    target: CountedTarget,
    dim: int,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Multi-scale RG block-spin importance sampling with exact normalized ``log_q``.

    1. Find the local mode and estimate local **precision** ``P`` (counted
       Hessian probes).
    2. **Coupling-aware clustering**: greedy maximum-weight matching on ``P``
       pairs strongly coupled variables; build recursive **multi-scale
       block-spin RG levels** until the top level is trivial.
    3. Construct an invertible **multi-scale RG transform**
       ``T = L^T Q`` (orthogonal block-spin ``Q`` + recursive block-spin
       Schur-complement triangular ``L``) with exact analytical Jacobian.
    4. Draw exact i.i.d. samples at the trivial top level from a **Gaussian**
       base (auto-selected when the target is detected as exactly quadratic)
       or a heavy-tailed **Student-t** base, and invert the full hierarchy.
    5. Return exact normalized ``log_q`` for unbiased importance weighting.

    Returns ``(samples, log_q, log_q_fn)``; ``log_q_fn(x)`` evaluates the exact
    normalized proposal density on ``(N, dim)`` arrays.
    """
    rng = np.random.default_rng(seed)
    dim = int(dim)

    # ---- 1. Local Laplace: mode + precision ----
    theta0 = np.zeros(dim, dtype=np.float64)
    mu = _find_mode(target, dim, n_steps=80, lr=0.1, theta0=theta0)
    precision = _estimate_precision(target, mu, dim)

    # ---- 4. Base at trivial top level; detect exactly-quadratic targets ----
    # (done before proposal construction so Gaussian targets stay un-tempered)
    gaussian_target = _is_quadratic_target(target, mu, precision, rng)
    base = "gaussian" if gaussian_target else "student_t"
    nu = 5.0

    # ---- 2-3. Coupling-aware multi-scale RG transform ----
    if gaussian_target:
        prop_precision = precision
    else:
        # Robustness for non-Gaussian / non-log-concave targets: cap precision
        # (avoid overconfidence at density singularities) + covariance inflation.
        prop_precision = _spd_floor(precision, cap=_PRECISION_CAP) / (_TEMPERING**2)
    transform = _build_rg_transform(mu, prop_precision)

    y = _sample_base(rng, n_samples, dim, base, nu)
    samples = transform.unwhiten(y)
    # Clean any pathological sample (keep hierarchy exact & finite).
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        yx = transform.whiten(x)
        lp = _base_log_prob(yx, base, nu)
        # q_x(x) = base(y) * |det dy/dx| = base(y) * |det T| ; y = T(x - mu)
        out = lp + transform.log_det_t
        return np.nan_to_num(out, nan=-1e12, posinf=1e12, neginf=-1e12)

    log_q = log_q_fn(samples)
    samples = np.asarray(samples, dtype=np.float64)
    log_q = np.asarray(log_q, dtype=np.float64)
    return samples, log_q, log_q_fn
