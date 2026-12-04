"""[MUTABLE] Incremental "Git-Diff" Hot-Reload Inference.

Reuse cached posterior state from p_{t-1} to reach p_t with minimal cost:
  * PSIS importance reweighting when the edit is a small perturbation (khat < 0.7).
  * Short warm-transport (SMC-style resample + HMC bridge) when the edit shifts.
  * Conditional/prior dimension-lifting bridge when new coordinates appear.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat

# Population / transport settings. All chains are vectorised: a vmapped
# value_and_grad is metered as one call per leapfrog step, independent of the
# number of parallel particles (see immutable shared.gates.CountedTarget).
N_CHAINS = 240
N_LEAPFROG = 4
INIT_STEPS = 28
BRIDGE_STEPS = 8
LIFT_STEPS = 12
STEP_SIZE = 0.08
KHAT_MAX = 0.7
ESS_MIN_FRAC = 0.2


def _diag_scale(draws: np.ndarray, floor: float = 0.02, cap: float = 4.0) -> np.ndarray:
    """Per-coordinate step scale from cached posterior variance."""
    var = np.var(draws, axis=0)
    return np.clip(var, floor, cap).astype(np.float64)


def _hmc(
    ct: CountedTarget,
    q0: np.ndarray,
    n_steps: int,
    n_leapfrog: int,
    step: float,
    scale: np.ndarray,
    key: jax.Array,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised HMC over a population of particles; returns final (draws, logp)."""
    dim = q0.shape[1]
    vag = ct.value_and_grad
    s = jnp.asarray(scale, dtype=jnp.float64)

    def one(key_i: jax.Array, q0_i: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        lp, g = vag(q0_i)

        def leapfrog(q, p, lp_q, g_q):
            def body(_, state):
                qs, ps, gs, ls = state
                ph = ps + 0.5 * step * gs
                qn = qs + step * s * ph
                ln, gn = vag(qn)
                pn = ph + 0.5 * step * gn
                return qn, pn, gn, ln

            return jax.lax.fori_loop(0, n_leapfrog, body, (q, p, g_q, lp_q))

        def transition(carry, k):
            q, lp_q, g_q = carry
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64) / jnp.sqrt(s)
            h0 = -lp_q + 0.5 * jnp.sum(p0**2 * s)
            qp, pp, gp, lp_p = leapfrog(q, p0, lp_q, g_q)
            hp = -lp_p + 0.5 * jnp.sum(pp**2 * s)
            log_a = h0 - hp
            accept = jnp.isfinite(log_a) & (jnp.log(jax.random.uniform(ka)) < log_a)
            qn = jnp.where(accept, qp, q)
            ln = jnp.where(accept, lp_p, lp_q)
            gn = jnp.where(accept, gp, g_q)
            return (qn, ln, gn), None

        keys = jax.random.split(key_i, n_steps)
        (qf, lpf, _), _ = jax.lax.scan(transition, (q0_i, lp, g), keys)
        return qf, lpf, g

    keys = jax.random.split(key, q0.shape[0])
    qf, lpf, _ = jax.jit(jax.vmap(one, in_axes=(0, 0), out_axes=0))(keys, jnp.asarray(q0))
    return np.asarray(qf), np.asarray(lpf)


def _resample(draws: np.ndarray, log_w: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling of particles according to their weights."""
    w = np.exp(log_w - logsumexp(log_w))
    positions = (rng.random() + np.arange(n)) / n
    cum = np.cumsum(w)
    cum[-1] = 1.0
    idx = np.searchsorted(cum, positions)
    idx = np.clip(idx, 0, len(draws) - 1)
    return draws[idx]


def run_session(edits: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Incremental inference over a sequence of model edits."""
    results: list[dict[str, Any]] = []
    key = jax.random.PRNGKey(seed)
    draws: np.ndarray | None = None
    logp: np.ndarray | None = None
    cache_scale: np.ndarray | None = None

    for idx, edit in enumerate(edits):
        ct: CountedTarget = edit["counted_target"]
        dim: int = int(edit["dim"])
        key, sub = jax.random.split(key)
        strategy = "cold"

        if draws is None:
            # Fresh start: disperse particles around the origin, then HMC.
            q0 = np.asarray(
                jax.random.normal(sub, (N_CHAINS, dim), dtype=jnp.float64)
            ) * 0.5
            draws, logp = _hmc(
                ct, q0, INIT_STEPS, N_LEAPFROG, STEP_SIZE,
                np.ones(dim), sub,
            )
            log_w_out = None
            cache_scale = np.ones(dim)
        elif dim > draws.shape[1]:
            # Dimension lift: carry over old coordinates, draw new ones from a
            # wide prior-like initialiser, then polish the full target.
            n_new = dim - draws.shape[1]
            key, new_key = jax.random.split(key)
            extra = np.asarray(
                jax.random.normal(new_key, (draws.shape[0], n_new), dtype=jnp.float64)
            ) * 1.5
            q0 = np.hstack([draws, extra])
            scale = np.concatenate([cache_scale, np.full(n_new, 2.0)])
            draws, logp = _hmc(
                ct, q0, LIFT_STEPS, N_LEAPFROG, STEP_SIZE, scale, sub,
            )
            log_w_out = None
            cache_scale = scale
            strategy = "dim_lift"
        else:
            # Same dimension: exact importance delta from cached log-probs.
            lp_new = np.asarray(
                jax.jit(jax.vmap(ct.log_prob))(jnp.asarray(draws))
            ).reshape(-1)
            delta = lp_new - logp
            khat = pareto_khat(delta)
            ess = is_ess(delta)
            if khat < KHAT_MAX and ess >= ESS_MIN_FRAC * len(delta):
                # Exact PSIS reweighting: zero MCMC.
                logp = lp_new
                log_w_out = delta
                strategy = "psis"
            else:
                # Warm SMC bridge: resample then short HMC transport.
                rng = np.random.default_rng(seed + idx)
                q0 = _resample(draws, delta, N_CHAINS, rng)
                draws, logp = _hmc(
                    ct, q0, BRIDGE_STEPS, N_LEAPFROG, STEP_SIZE,
                    cache_scale, sub,
                )
                log_w_out = None
                strategy = "bridge"

        results.append({
            "draws": draws,
            "log_w": log_w_out,
            "strategy": strategy,
        })

    return results
