"""Topological Wormhole sampler (Project 37).

Paradigm-true proof of concept for exact reversible "wormhole" MCMC on
separated multimodal targets.

Mechanism
---------
1. **Online mode discovery.** Disconnected basins / modes are discovered
   *online* (no access to target internals) by **multi-start gradient
   ascent** on ``log p`` from random initializations, followed by
   **persistence-style clustering**: converged local-maxima points are
   clustered by proximity, merged, and only clusters with enough
   persistence (multiplicity) are kept as a discovered mode skeleton.
   Mode centers are refined as cluster means.

2. **Exact reversible mode-to-mode wormhole jumps.** From a state ``x``
   assigned to discovered mode ``i`` we propose a teleport to another
   mode ``j`` (uniformly among the other ``K-1`` discovered modes) via a
   *residual-preserving translation*

       y = x + (c_j - c_i) ,

   which maps mode ``i`` to mode ``j`` while keeping the within-mode
   residual ``e = x - c_i`` unchanged (``y = c_j + e``).  The proposal is
   **symmetric**: from ``y`` (assigned to ``j``) the reverse wormhole
   translates back by ``c_i - c_j`` recovering ``x``, with the same
   ``1/(K-1)`` selection probability in both directions.  A runtime
   *reverse-reachability check* (``label(y) == j``) guarantees the
   reverse kernel can actually return, otherwise the move is rejected.

   Every wormhole is wrapped in **exact Metropolis-Hastings** correction

       alpha = min(1, p(y) * q(y->x) / (p(x) * q(x->y)))
             = min(1, p(y) / p(x))          (symmetric q, reverse-ok) ,

   which restores **detailed balance** exactly regardless of how modes
   were discovered or whether translations perfectly preserve the
   target.  Discovered-mode inaccuracies can only lower acceptance,
   never break correctness.

3. **Local HMC.** Each wormhole is composed with a standard
   leapfrog-integrated **Hamiltonian Monte Carlo** move (reversible,
   ``p``-stationary) to mix within each basin and relax the residual
   distribution.  Composition of ``p``-stationary reversible kernels is
   ``p``-stationary, so the chain samples the exact target.

Evaluation budget: total target evaluations (log-prob + grad) are kept
under ``target.max_evals`` by reading ``target.eval_count`` and sizing
work to the remaining budget.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Budget helpers
# --------------------------------------------------------------------------- #
def _evals_used(target) -> int:
    return int(getattr(target, "eval_count", 0) or 0)


def _max_evals(target) -> int:
    m = getattr(target, "max_evals", None)
    return int(m) if m else 50_000


def _budget_left(target) -> int:
    return max(0, _max_evals(target) - _evals_used(target))


# --------------------------------------------------------------------------- #
# Online mode discovery: multi-start ascent + persistence-style clustering
# --------------------------------------------------------------------------- #
def _grad_ascent(
    target,
    x: np.ndarray,
    lr: float,
    max_iter: int,
    tol: float,
    budget_left: int,
) -> tuple[np.ndarray, int]:
    """Ascend log p from ``x``; return converged point and evals spent."""
    used = 0
    if used + 1 > budget_left:
        return x, used
    lp, grad = target.log_prob_and_grad(x)
    used += 1
    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(grad, ord=np.inf))
        if not np.isfinite(gnorm) or gnorm < tol:
            break
        if used + 1 > budget_left:
            break
        x_new = x + lr * grad
        if not np.all(np.isfinite(x_new)):
            break
        lp_new, grad_new = target.log_prob_and_grad(x_new)
        used += 1
        # accept only genuine ascent steps (robustness; discovery need not
        # be reversible, we simply require monotone improvement)
        if np.isfinite(lp_new) and lp_new >= lp - 1e-12:
            x, lp, grad = x_new, lp_new, grad_new
        else:
            # halve-step retry once if a full step overshoots
            if used + 1 > budget_left:
                break
            x_half = x + 0.5 * lr * grad
            lp_half, grad_half = target.log_prob_and_grad(x_half)
            used += 1
            if np.isfinite(lp_half) and lp_half >= lp - 1e-12:
                x, lp, grad = x_half, lp_half, grad_half
            # else: stay; convergence check on next iteration will stop
    return x, used


def _cluster_persistent(
    points: np.ndarray,
    merge_tol: float,
    min_persistence: int,
) -> np.ndarray:
    """Greedy proximity clustering; keep clusters with enough multiplicity.

    Persistence-style: a discovered basin must be reached from several
    independent starts to count as a persistent mode.
    """
    clusters: list[list[np.ndarray]] = []
    for p in points:
        best_i = -1
        best_d = np.inf
        for i, members in enumerate(clusters):
            c = np.mean(members, axis=0)
            d = float(np.linalg.norm(p - c))
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0 and best_d < merge_tol:
            clusters[best_i].append(p)
        else:
            clusters.append([p])
    modes = [np.mean(m, axis=0) for m in clusters if len(m) >= min_persistence]
    if not modes:  # fall back to most-persistent clusters
        order = sorted(clusters, key=len, reverse=True)
        modes = [np.mean(m, axis=0) for m in order[:1]]
    return np.asarray(modes, dtype=np.float64)


def discover_modes(
    target,
    dim: int,
    rng: np.random.Generator,
    n_starts: int = 128,
    start_scale: float = 6.0,
    lr: float = 0.3,
    max_iter: int = 60,
    tol: float = 1e-5,
    merge_tol: float = 1.0,
    min_persistence: int = 2,
    discovery_budget: int = 6000,
) -> np.ndarray:
    """Discover disconnected basins online via multi-start ascent."""
    starts = rng.normal(0.0, start_scale, size=(n_starts, dim))
    converged: list[np.ndarray] = []
    spent = 0
    for s in starts:
        left = min(discovery_budget - spent, _budget_left(target))
        if left <= 0:
            break
        pt, used = _grad_ascent(target, s.astype(np.float64).copy(), lr, max_iter, tol, left)
        spent += used
        if np.all(np.isfinite(pt)):
            converged.append(pt)
    if not converged:
        return np.zeros((0, dim), dtype=np.float64)
    return _cluster_persistent(np.asarray(converged), merge_tol, min_persistence)


# --------------------------------------------------------------------------- #
# Local HMC (reversible, p-stationary)
# --------------------------------------------------------------------------- #
def _hmc_step(
    target,
    q: np.ndarray,
    lp: float,
    grad: np.ndarray,
    rng: np.random.Generator,
    eps: float,
    n_leapfrog: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    p0 = rng.normal(size=q.shape[0])
    q_new = q.copy()
    p_new = p0 + 0.5 * eps * grad
    grad_new = grad
    lp_new = lp
    for lf in range(n_leapfrog):
        q_new = q_new + eps * p_new
        lp_new, grad_new = target.log_prob_and_grad(q_new)
        if not np.all(np.isfinite(q_new)) or not np.isfinite(lp_new) or not np.all(np.isfinite(grad_new)):
            return q, lp, grad  # reject numerical failure, keep reversibility
        if lf < n_leapfrog - 1:
            p_new = p_new + eps * grad_new
    p_new = p_new + 0.5 * eps * grad_new
    log_alpha = (lp_new - 0.5 * float(np.sum(p_new ** 2))) - (lp - 0.5 * float(np.sum(p0 ** 2)))
    if np.log(rng.uniform()) < log_alpha:
        return q_new, lp_new, grad_new
    return q, lp, grad


# --------------------------------------------------------------------------- #
# Reversible wormhole proposal
# --------------------------------------------------------------------------- #
def _mode_label(q: np.ndarray, modes: np.ndarray) -> int:
    d = np.linalg.norm(modes - q, axis=1)
    return int(np.argmin(d))


def _wormhole_step(
    target,
    q: np.ndarray,
    lp: float,
    grad: np.ndarray,
    modes: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact symmetric reversible mode-to-mode wormhole + MH correction."""
    K = modes.shape[0]
    if K < 2:
        return q, lp, grad
    i = _mode_label(q, modes)
    # uniform choice among the other K-1 discovered modes
    j = int(rng.integers(K - 1))
    if j >= i:
        j += 1
    shift = modes[j] - modes[i]
    q_prop = q + shift
    if not np.all(np.isfinite(q_prop)):
        return q, lp, grad
    lp_prop, grad_prop = target.log_prob_and_grad(q_prop)
    if not np.isfinite(lp_prop) or not np.all(np.isfinite(grad_prop)):
        return q, lp, grad
    # symmetric q == 1/(K-1) both ways IFF reverse translation can return.
    # Reverse-ok: proposal lands in target mode j (runtime verified).
    reverse_ok = _mode_label(q_prop, modes) == j
    if not reverse_ok:
        return q, lp, grad
    # exact Metropolis-Hastings: symmetric proposal -> alpha = p(y)/p(x)
    if np.log(rng.uniform()) < (lp_prop - lp):
        return q_prop, lp_prop, grad_prop
    return q, lp, grad


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def run_wormhole_sampler(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 8,
    n_steps: int = 320,
    burn_in: int = 60,
    hmc_eps: float = 0.2,
    n_leapfrog: int = 5,
    sigma_init: float = 0.3,
    wormhole_prob: float = 1.0,
    n_starts: int = 96,
) -> np.ndarray:
    """Run exact reversible wormhole + local-HMC chains.

    Returns array ``(n_chains, n_keep, dim)`` with ``n_keep = n_steps - burn_in``.
    """
    rng = np.random.default_rng(seed)

    # ---- 1. online disconnected-basin discovery ------------------------- #
    modes = discover_modes(target, dim, rng, n_starts=n_starts)
    K = modes.shape[0]

    per_step_evals = n_leapfrog + (1 if K >= 2 else 0)

    # ---- eval-budget sizing -------------------------------------------- #
    left = _budget_left(target)
    safety = 64
    n_chains = max(2, int(n_chains))
    # ensure at least n_chains*(1 + burn_in + 1) + per_step room
    need_min = n_chains * (1 + n_leapfrog + 1)
    if left <= safety + need_min:
        # extremely tight budget: minimal work, still valid shapes
        n_chains = 2
        burn_in = 0
    # largest n_steps that fits remaining budget
    max_steps_total = max(n_chains * (1 + burn_in + 1), left - safety - n_chains)
    fit_steps = burn_in + 1 + max(1, (max_steps_total - n_chains * (1 + burn_in)) // (n_chains * per_step_evals))
    n_steps = int(min(n_steps, max(burn_in + 1, fit_steps)))
    n_keep = n_steps - burn_in
    if n_keep < 1:
        burn_in = 0
        n_keep = n_steps

    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    # ---- 2/3. interleaved local HMC + exact reversible wormholes ------- #
    for c in range(n_chains):
        # initialize inside a discovered basin + small jitter
        if K >= 1:
            k0 = int(rng.integers(K))
            q = modes[k0] + rng.normal(0.0, sigma_init, size=dim)
        else:
            q = rng.normal(0.0, 1.0, size=dim)
        q = np.asarray(q, dtype=np.float64)
        if _budget_left(target) >= 1:
            lp, grad = target.log_prob_and_grad(q)
        else:  # pragma: no cover - budget guard
            lp, grad = -np.inf, np.zeros(dim)

        for step in range(n_steps):
            # local reversible HMC move (uses n_leapfrog evals)
            if _budget_left(target) >= n_leapfrog:
                q, lp, grad = _hmc_step(target, q, lp, grad, rng, hmc_eps, n_leapfrog)
            # exact reversible wormhole move (uses 1 eval)
            if K >= 2 and rng.uniform() < wormhole_prob and _budget_left(target) >= 1:
                q, lp, grad = _wormhole_step(target, q, lp, grad, modes, rng)

            if step >= burn_in:
                chains[c, step - burn_in] = q

    # final safety: never emit NaNs
    if not np.all(np.isfinite(chains)):
        chains = np.nan_to_num(chains, nan=0.0, posinf=0.0, neginf=0.0)

    return chains
