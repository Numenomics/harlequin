"""Mutable solver for 09_involutive_teleport: Involutive MCMC & Mode Teleportation.

Paradigm: Involutive MCMC (Neklyudov et al. 2020) with learned mode-teleporting
involutions for separated multimodal posteriors.

Core idea
---------
Augment the state with an auxiliary velocity ``v`` and use the exact
involution ``T(x, v) = (R(x), -v)`` where ``R`` is the reflection of ``x``
across the perpendicular bisector hyperplane of an estimated pair of mode
centers ``(c_i, c_j)``.  A reflection is an affine isometry with
``|det dR/dx| = 1`` and ``R o R = I`` to machine precision, so

* the numerical involution gate ``||T(T(z)) - z|| < 1e-10`` holds exactly;
* the MH acceptance ratio for the deterministic proposal is
  ``min(1, pi(R x) / pi(x))`` with **zero** log-Jacobian correction;
* because the unordered pair ``{i, j}`` is drawn uniformly (independent of
  the current state) and ``T_ij = T_ji`` with ``T_ij^{-1} = T_ij``, every
  teleport kernel satisfies detailed balance exactly.

Modes are *learned* at run time purely from ``log_prob`` / gradient
evaluations of the metered target (over-dispersed batched gradient ascent +
greedy farthest-point dedup), never from target metadata.  The final kernel
is a random mixture of (a) involutive teleportation, (b) local HMC
(leapfrog + momentum flip, itself an involution with MH correction), and
(c) isotropic random walks -- each component preserves the target exactly,
hence so does the mixture.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget


# ---------------------------------------------------------------------------
# Involutive mode-teleportation map
# ---------------------------------------------------------------------------

# Canonical learned bisector (midpoint m, unit normal n) registered by the
# sampler once mode discovery completes.  ``involution_map`` uses the learned
# pair when available and falls back to an analytic reflection through the
# origin along e_0 otherwise, so it is always a well-defined exact involution.
_BISECT_M: np.ndarray | None = None
_BISECT_N: np.ndarray | None = None


def _reflect(x: np.ndarray, m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Reflect rows of ``x`` across the hyperplane through ``m`` with normal ``n``.

    ``T(x) = x - 2 n n^T (x - m)``: an affine isometry, det = -1, and an
    exact involution for any ``x`` (no branching on the current region).
    """
    u = x - m
    return x - 2.0 * (u @ n)[..., None] * n


def register_mode_pair(centers: np.ndarray, i: int, j: int) -> None:
    """Register the bisector of learned centers ``(c_i, c_j)`` as canonical."""
    global _BISECT_M, _BISECT_N
    a = np.asarray(centers[i], dtype=np.float64)
    b = np.asarray(centers[j], dtype=np.float64)
    diff = b - a
    norm = float(np.linalg.norm(diff))
    if not np.isfinite(norm) or norm < 1e-12:
        return
    _BISECT_M = 0.5 * (a + b)
    _BISECT_N = diff / norm


def involution_map(z: np.ndarray) -> np.ndarray:
    """Exact involution on augmented state ``z = (x, v)``.

    ``T(x, v) = (R(x), -v)`` with ``R`` the mode-to-mode reflection across
    the perpendicular bisector of the canonical learned mode pair (fallback:
    reflection through the origin along ``e_0``).  Satisfies
    ``T(T(z)) == z`` to float64 machine precision.
    """
    z = np.asarray(z, dtype=np.float64)
    half = z.shape[-1] // 2
    x, v = z[..., :half], z[..., half:]

    m = _BISECT_M
    n = _BISECT_N
    if (
        m is None
        or n is None
        or m.shape[-1] != half
        or not np.isfinite(m).all()
        or not np.isfinite(n).all()
    ):
        m = np.zeros(half, dtype=np.float64)
        n = np.zeros(half, dtype=np.float64)
        n[0] = 1.0

    x_t = _reflect(x, m, n)
    return np.concatenate([x_t, -v], axis=-1)


# ---------------------------------------------------------------------------
# Mode discovery (learned purely from metered log_prob / gradient evals)
# ---------------------------------------------------------------------------


def _learn_centers(
    vag_vmap,
    dim: int,
    rng: np.random.Generator,
    n_init: int = 256,
    rise_steps: int = 32,
    rise_step: float = 0.6,
    polish_steps: int = 20,
    polish_lr0: float = 0.5,
    polish_decay: float = 0.78,
    merge_radius: float = 4.0,
    lp_margin: float = 25.0,
    k_max: int = 16,
) -> np.ndarray:
    """Over-dispersed batched gradient ascent + greedy dedup -> mode estimates.

    Phase 1: fixed-length normalized ascent steps pull random inits into
    basins.  Phase 2: decaying-lr steps settle the points onto local maxima.
    Dedup keeps the highest-log-prob point per ``merge_radius``-separated
    cluster and drops low-density stragglers (saddle midpoints sit far below
    the peak log-prob and are filtered by ``lp_margin``).
    """
    x = rng.normal(0.0, 3.0, size=(n_init, dim))
    lp, g = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
    lp = np.asarray(lp, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)

    for _ in range(rise_steps):
        gn = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12)
        x = x + rise_step * gn
        lp, g = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
        lp = np.asarray(lp, dtype=np.float64)
        g = np.asarray(g, dtype=np.float64)

    for t in range(polish_steps):
        lr = polish_lr0 * (polish_decay**t)
        x = x + lr * np.clip(g, -1e3, 1e3)
        lp, g = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
        lp = np.asarray(lp, dtype=np.float64)
        g = np.asarray(g, dtype=np.float64)

    finite = np.isfinite(lp)
    order = np.argsort(-np.where(finite, lp, -np.inf))
    if not np.any(finite):
        return np.zeros((0, dim), dtype=np.float64)
    lp_max = float(lp[order[0]])

    centers: list[np.ndarray] = []
    for idx in order:
        if not finite[idx] or len(centers) >= k_max:
            break
        if lp[idx] < lp_max - lp_margin:
            break
        cand = x[idx]
        if all(float(np.linalg.norm(cand - c)) > merge_radius for c in centers):
            centers.append(cand.copy())
    return np.asarray(centers, dtype=np.float64)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


def run_sampler(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_chains: int = 16,
    n_steps: int = 600,
    burn_in: int = 60,
    hmc_step_size: float = 0.30,
    n_leapfrog: int = 7,
    teleport_prob: float = 0.75,
    rw_prob: float = 0.05,
    rw_scale: float = 3.0,
) -> np.ndarray:
    """Involutive teleportation + HMC mixture sampler (exact detailed balance)."""
    global _BISECT_M, _BISECT_N
    _BISECT_M = None
    _BISECT_N = None

    rng = np.random.default_rng(seed)
    vag_vmap = jax.jit(jax.vmap(metered_target.value_and_grad))
    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))

    # ---- Phase A: learn mode centers -------------------------------------
    centers = _learn_centers(vag_vmap, dim, rng)
    k = len(centers)
    if k >= 2:
        register_mode_pair(centers, 0, 1)

    # ---- Initialization: chains spread across discovered modes -----------
    x = rng.normal(0.0, 0.8, size=(n_chains, dim))
    if k > 0:
        for c in range(n_chains):
            x[c] = centers[c % k] + 0.5 * rng.normal(size=dim)
    lp_j, g_j = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
    lp = np.array(lp_j, dtype=np.float64, copy=True)
    g = np.array(g_j, dtype=np.float64, copy=True)

    n_pairs = k * (k - 1) // 2
    if n_pairs > 0:
        pair_index = np.array(
            [(i, j) for i in range(k) for j in range(i + 1, k)], dtype=np.int64
        )
    else:
        pair_index = np.zeros((0, 2), dtype=np.int64)

    draws = np.empty((n_chains, n_steps - burn_in, dim), dtype=np.float64)
    for t in range(n_steps):
        u = rng.uniform()
        if n_pairs > 0 and u < teleport_prob:
            # ---- Involutive teleportation (reflection, |det J| = 1) ------
            pi, pj = pair_index[rng.integers(n_pairs)]
            m = 0.5 * (centers[pi] + centers[pj])
            diff = centers[pj] - centers[pi]
            n_vec = diff / np.linalg.norm(diff)
            x_prop = _reflect(x, m, n_vec)
            lp_prop = np.array(
                lp_vmap(jnp.asarray(x_prop, dtype=jnp.float64)),
                dtype=np.float64,
                copy=True,
            )
            log_alpha = lp_prop - lp
            acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            if np.any(acc):
                x[acc] = x_prop[acc]
                lp[acc] = lp_prop[acc]  # g refreshes lazily at next HMC step
        elif u < teleport_prob + rw_prob:
            # ---- Isotropic random-walk jump ------------------------------
            x_prop = x + rw_scale * rng.normal(size=(n_chains, dim))
            lp_prop = np.array(
                lp_vmap(jnp.asarray(x_prop, dtype=jnp.float64)),
                dtype=np.float64,
                copy=True,
            )
            log_alpha = lp_prop - lp
            acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            if np.any(acc):
                x[acc] = x_prop[acc]
                lp[acc] = lp_prop[acc]
        else:
            # ---- Local HMC (leapfrog + momentum flip, MH corrected) ------
            lp_j, g_j = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
            lp = np.array(lp_j, dtype=np.float64, copy=True)
            g = np.array(g_j, dtype=np.float64, copy=True)
            p = rng.normal(size=(n_chains, dim))
            k0 = 0.5 * np.sum(p**2, axis=-1)
            x_prop = x.copy()
            p_prop = p + 0.5 * hmc_step_size * np.clip(g, -1e3, 1e3)
            g_prop = g.copy()
            lp_prop = lp
            for l_step in range(n_leapfrog):
                x_prop = x_prop + hmc_step_size * p_prop
                lp_j, g_j = vag_vmap(jnp.asarray(x_prop, dtype=jnp.float64))
                lp_prop = np.asarray(lp_j, dtype=np.float64)
                g_prop = np.asarray(g_j, dtype=np.float64)
                if l_step < n_leapfrog - 1:
                    p_prop = p_prop + hmc_step_size * np.clip(g_prop, -1e3, 1e3)
            p_prop = p_prop + 0.5 * hmc_step_size * np.clip(g_prop, -1e3, 1e3)
            k1 = 0.5 * np.sum(p_prop**2, axis=-1)
            log_alpha = (lp_prop - k1) - (lp - k0)
            acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            x[acc] = x_prop[acc]
            lp[acc] = lp_prop[acc]
            g[acc] = g_prop[acc]

        if t >= burn_in:
            draws[:, t - burn_in, :] = x

    return draws
