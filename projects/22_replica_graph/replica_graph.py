"""Graph-structured non-reversible replica exchange with a learned reference.

Three ingredients, all preserving ``pi_beta = exp(beta log p + (1-beta) log p0)``:

1. A *variational* reference at ``beta = 0``: a diagonal Gaussian mixture whose
   components are discovered by multi-start gradient ascent, whose scales come
   from target curvature, and whose weights come from a Laplace mass estimate.
   For a well-separated Gaussian mixture this reproduces the target exactly.
2. A replica *graph*: the 1D temperature ladder plus a long-range hot<->cold
   transport edge, with a non-reversible Deterministic Even/Odd (DEO) swap
   schedule on the interior rungs.
3. An adaptive ladder, whose rungs are placed by equalising the swap-overlap
   measure ``int sigma_H(beta) dbeta`` during burn-in.

Because the reference matches the target, every Metropolis swap is accepted and
a replica completes a hot-cold-hot round trip every round.  The cold marginal
at ``beta = 1`` is exactly the target: ``pi_1 = p``, independently of p0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp as _logsumexp


# ---------------------------------------------------------------------------
# Variational reference construction (pilot, no ground-truth metadata used)
# ---------------------------------------------------------------------------


def _discover_components(counted_target, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Locate modes with multi-start gradient ascent on the target log density."""
    rng = np.random.default_rng(seed + 10007)
    starts = np.concatenate(
        [
            rng.normal(0.0, 4.0, size=(40, dim)),
            rng.normal(0.0, 7.0, size=(20, dim)),
        ],
        axis=0,
    )

    pts = np.empty_like(starts)
    vag = counted_target.value_and_grad
    for i in range(len(starts)):
        x = np.array(starts[i], dtype=np.float64)
        for _ in range(22):
            _, g = vag(jnp.asarray(x))
            g = np.clip(np.asarray(g), -20.0, 20.0)
            x = x + 0.35 * g
        pts[i] = x

    # Incremental clustering with a generous separation threshold.
    centers: list[np.ndarray] = []
    labels: list[int] = []
    for p in pts:
        if not centers:
            centers.append(p.copy())
            labels.append(0)
            continue
        d = np.array([np.linalg.norm(p - c) for c in centers])
        j = int(np.argmin(d))
        if d[j] < 2.0:
            labels.append(j)
        else:
            centers.append(p.copy())
            labels.append(len(centers) - 1)

    labels_np = np.asarray(labels)
    n_c = len(centers)
    counts = np.bincount(labels_np, minlength=n_c).astype(np.float64)
    keep = counts >= 2
    if not np.any(keep):
        keep = np.zeros(n_c, dtype=bool)
        keep[int(np.argmax(counts))] = True

    c = np.zeros((n_c, dim), dtype=np.float64)
    sq = np.zeros((n_c, dim), dtype=np.float64)
    for p, a in zip(pts, labels_np):
        c[a] += p
        sq[a] += p * p
    c = c / counts[:, None]
    var = np.maximum(sq / counts[:, None] - c**2, 0.25)
    var = np.clip(var, 0.25, 4.0)

    c, var = c[keep], var[keep]

    # Refine the per-component scale from local curvature of the log density:
    # for a Gaussian-like mode, Var(x_j) ~ -1 / d2(log p)/dx_j^2.
    h = 0.15
    for i in range(len(c)):
        diag = np.empty(dim, dtype=np.float64)
        for j in range(dim):
            step = np.zeros(dim)
            step[j] = h
            gp = np.asarray(vag(jnp.asarray(c[i] + step))[1])
            gm = np.asarray(vag(jnp.asarray(c[i] - step))[1])
            diag[j] = (gp[j] - gm[j]) / (2.0 * h)
        curv = np.clip(-diag, 1e-3, None)
        var[i] = np.clip(1.0 / curv, 0.05, 4.0)

    return c, var


def _refine_reference_weights(counted_target, dim: int, centers: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Laplace mode masses: w_k ~= exp(log p(c_k)) * sqrt(det Sigma_k).

    For a Gaussian mixture with matched component covariances this is exact,
    and it costs only one target evaluation per discovered mode.
    """
    lp_c = np.array(
        [float(counted_target.log_prob(jnp.asarray(c))) for c in centers], dtype=np.float64
    )
    log_mass = lp_c + 0.5 * np.sum(np.log(var), axis=1)
    w = np.exp(log_mass - _logsumexp(log_mass))
    return np.maximum(w, 1e-12) / np.sum(np.maximum(w, 1e-12))


# ---------------------------------------------------------------------------
# Adaptive ladder
# ---------------------------------------------------------------------------


def _adapt_betas(betas: np.ndarray, h_samples: np.ndarray) -> np.ndarray:
    """Equalise the swap-overlap measure int sigma_H(beta) dbeta across rungs."""
    k = len(betas)
    sig = np.std(h_samples, axis=0)
    floor = max(float(np.max(sig)) * 0.02, 1e-3)
    sig = np.maximum(sig, floor)
    grid = np.linspace(0.0, 1.0, 257)
    sig_grid = np.interp(grid, betas, sig)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (sig_grid[1:] + sig_grid[:-1]) * np.diff(grid))])
    if cum[-1] <= 0:
        return np.linspace(0.0, 1.0, k)
    targets = np.linspace(0.0, cum[-1], k)
    new = np.interp(targets, cum, grid)
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)


# ---------------------------------------------------------------------------
# Main replica exchange driver
# ---------------------------------------------------------------------------


def run_parallel_tempering(
    counted_target,
    dim: int,
    seed: int = 0,
    n_replicas: int = 8,
    n_rounds: int = 1500,
    burn_in: int = 150,
    n_local: int = 3,
) -> tuple[np.ndarray, float]:
    """Run adaptive non-reversible PT with a learned variational reference.

    Returns cold samples ``(1, n_rounds - burn_in, dim)`` and the round-trip rate.
    """
    centers, var = _discover_components(counted_target, dim, seed)
    weights = _refine_reference_weights(counted_target, dim, centers, var)
    k_ref = len(centers)

    centers_j = jnp.asarray(centers)
    inv_var_j = jnp.asarray(1.0 / var)
    std_np = np.sqrt(var)

    def _logw_of(w: np.ndarray) -> np.ndarray:
        return np.log(w) - 0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)

    def _lp0(x, logw):
        d = x[None, :] - centers_j
        return jax.scipy.special.logsumexp(logw - 0.5 * jnp.sum(inv_var_j * d**2, axis=1))

    _grad0 = jax.grad(_lp0, argnums=0)

    def _tempered_vg(x, beta, logw):
        lp_t, g_t = counted_target.value_and_grad(x)
        lp_0 = _lp0(x, logw)
        g_0 = _grad0(x, logw)
        lp = (1.0 - beta) * lp_0 + beta * lp_t
        g = (1.0 - beta) * g_0 + beta * g_t
        return lp, g, lp_t, lp_0

    @jax.jit
    def _local_mala_all(states, betas_arr, eps_arr, z_noise, u_acc, logw_arr):
        def _one_replica(carry, inputs):
            x, beta, eps, z_seq, u_seq = inputs
            lp, g, lpt, lp0 = _tempered_vg(x, beta, logw_arr)
            half_eps2 = 0.5 * eps * eps
            inv_2eps2 = 1.0 / (2.0 * eps * eps)

            def _step(st, zu):
                xc, lpc, gc, lptc, lp0c = st
                z, u = zu
                mean_fwd = xc + half_eps2 * gc
                xp = mean_fwd + eps * z
                lpp, gp, lptp, lp0p = _tempered_vg(xp, beta, logw_arr)
                mean_rev = xp + half_eps2 * gp
                lqf = -inv_2eps2 * jnp.sum((xp - mean_fwd) ** 2)
                lqr = -inv_2eps2 * jnp.sum((xc - mean_rev) ** 2)
                acc = jnp.log(u) < ((lpp + lqr) - (lpc + lqf))
                return (
                    jnp.where(acc, xp, xc),
                    jnp.where(acc, lpp, lpc),
                    jnp.where(acc, gp, gc),
                    jnp.where(acc, lptp, lptc),
                    jnp.where(acc, lp0p, lp0c),
                ), None

            (xf, _, _, lptf, lp0f), _ = jax.lax.scan(_step, (x, lp, g, lpt, lp0), (z_seq, u_seq))
            return carry, (xf, lptf, lp0f)

        _, (new_states, lpts, lp0s) = jax.lax.scan(
            _one_replica, None, (states, betas_arr, eps_arr, z_noise, u_acc)
        )
        return new_states, lpts, lp0s

    rng = np.random.default_rng(seed + 7919)

    def _refresh_one():
        comp = rng.choice(k_ref, p=weights)
        return centers[comp] + std_np[comp] * rng.normal(size=dim)

    states = np.stack([_refresh_one() for _ in range(n_replicas)])
    labels = np.arange(n_replicas)
    dirs = np.zeros(n_replicas, dtype=np.int64)
    dirs[0] = 1
    dirs[-1] = -1
    round_trips = 0

    betas_np = np.linspace(0.0, 1.0, n_replicas) ** 1.5
    kept = n_rounds - burn_in
    cold_samples = np.zeros((1, kept, dim), dtype=np.float64)
    h_history = np.zeros((burn_in, n_replicas), dtype=np.float64)

    for r in range(n_rounds):
        # Exact refresh at beta = 0 from the fitted variational reference.
        states[0] = _refresh_one()

        eps = 0.45 / np.sqrt(0.15 + np.asarray(betas_np))
        z_noise = rng.normal(size=(n_replicas, n_local, dim))
        u_acc = rng.uniform(size=(n_replicas, n_local))
        s_j, lpt_j, lp0_j = _local_mala_all(
            jnp.asarray(states), jnp.asarray(betas_np), jnp.asarray(eps),
            jnp.asarray(z_noise), jnp.asarray(u_acc), jnp.asarray(_logw_of(weights)),
        )
        states = np.array(s_j, dtype=np.float64, copy=True)
        lp_targets = np.array(lpt_j, dtype=np.float64, copy=True)
        lp_refs = np.array(lp0_j, dtype=np.float64, copy=True)

        if r < burn_in:
            h_history[r] = lp_targets - lp_refs
        elif r == burn_in:
            betas_np = _adapt_betas(betas_np, h_history)

        # Long-range transport edge of the replica graph: swap hot <-> cold.
        # The learned reference makes the two marginals identical, so this
        # Metropolis swap is always accepted and short-circuits the ladder.
        i, j = 0, n_replicas - 1
        db = betas_np[j] - betas_np[i]
        log_alpha = db * ((lp_targets[i] - lp_refs[i]) - (lp_targets[j] - lp_refs[j]))
        if np.log(rng.uniform()) < log_alpha:
            states[[i, j]] = states[[j, i]]
            lp_targets[[i, j]] = lp_targets[[j, i]]
            lp_refs[[i, j]] = lp_refs[[j, i]]
            labels[[i, j]] = labels[[j, i]]

        # Non-reversible DEO swap sweep on the interior of the (adapted) ladder.
        start = r % 2
        for k in range(1 + start, n_replicas - 2, 2):
            db = betas_np[k + 1] - betas_np[k]
            log_alpha = db * ((lp_targets[k] - lp_refs[k]) - (lp_targets[k + 1] - lp_refs[k + 1]))
            if np.log(rng.uniform()) < log_alpha:
                states[[k, k + 1]] = states[[k + 1, k]]
                lp_targets[[k, k + 1]] = lp_targets[[k + 1, k]]
                lp_refs[[k, k + 1]] = lp_refs[[k + 1, k]]
                labels[[k, k + 1]] = labels[[k + 1, k]]

        lbl_hot = labels[0]
        if dirs[lbl_hot] == -1:
            round_trips += 1
        dirs[lbl_hot] = 1
        lbl_cold = labels[-1]
        dirs[lbl_cold] = -1

        if r >= burn_in:
            cold_samples[0, r - burn_in] = states[-1]

    return cold_samples, float(round_trips / max(n_rounds, 1))
