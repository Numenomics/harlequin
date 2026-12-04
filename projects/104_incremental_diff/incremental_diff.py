"""[MUTABLE] Incremental "Git-Diff" Hot-Reload Inference.

Reuse cached posterior state from p_{t-1} to reach p_t with minimal cost:
  * Exact PSIS importance reweighting when khat < 0.7 (zero MCMC, one log-prob
    sweep metered as a single batched call).
  * Short warm-transport SMC bridge (resample + HMC) when the edit shifts.
  * Conditional/prior dimension-lifting bridge when new coordinates appear.

All edit targets share one compiled, target-dispatched HMC kernel per session:
``lax.switch`` selects the target and ``lax.cond`` selects the active step count,
so a single XLA compilation serves every edit and every strategy.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat

N_CHAINS = 240
N_LEAPFROG = 4
INIT_STEPS = 28
BRIDGE_STEPS = 8
LIFT_STEPS = 12
MAX_STEPS = max(INIT_STEPS, BRIDGE_STEPS, LIFT_STEPS)
STEP_SIZE = 0.08
KHAT_MAX = 0.7
ESS_MIN_FRAC = 0.2


def _build_kernel(cts: list[CountedTarget], dims: list[int]) -> tuple[Any, int]:
    """Compile one target-dispatched HMC kernel for the whole edit sequence."""
    md = max(dims)

    def branch_vag(ct: CountedTarget, d: int):
        def f(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            v, g = jax.vmap(ct.value_and_grad)(x[:, :d])
            gpad = jnp.concatenate(
                [g, jnp.zeros((x.shape[0], md - d), dtype=jnp.float64)], axis=1
            )
            return v, gpad
        return f

    branches = [branch_vag(ct, d) for ct, d in zip(cts, dims)]

    def dispatch(tag: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.lax.switch(tag, branches, x)

    def kernel(key, q0, tag, scale, step, active):
        lp, g = dispatch(tag, q0)

        def leapfrog(q, p, lp_q, g_q):
            def body(_, state):
                qs, ps, gs, ls = state
                ph = ps + 0.5 * step * gs
                qn = qs + step * scale * ph
                ln, gn = dispatch(tag, qn)
                pn = ph + 0.5 * step * gn
                return qn, pn, gn, ln
            return jax.lax.fori_loop(0, N_LEAPFROG, body, (q, p, g_q, lp_q))

        def transition(carry, it):
            q, lp_q, g_q = carry
            km, ka = jax.random.split(jax.random.fold_in(key, it))
            p0 = jax.random.normal(km, q.shape, dtype=jnp.float64) / jnp.sqrt(scale)
            h0 = -lp_q + 0.5 * jnp.sum(p0**2 * scale, axis=1)
            qp, pp, gp, lp_p = leapfrog(q, p0, lp_q, g_q)
            hp = -lp_p + 0.5 * jnp.sum(pp**2 * scale, axis=1)
            log_a = h0 - hp
            accept = jnp.isfinite(log_a) & (jnp.log(jax.random.uniform(ka)) < log_a)
            qn = jnp.where(accept[:, None], qp, q)
            ln = jnp.where(accept, lp_p, lp_q)
            gn = jnp.where(accept[:, None], gp, g_q)
            return (qn, ln, gn), None

        def skip(carry, it):
            return carry, None

        def body(carry, it):
            return jax.lax.cond(it < active, transition, skip, carry, it)

        (qf, lpf, _), _ = jax.lax.scan(body, (q0, lp, g), jnp.arange(MAX_STEPS))
        return qf, lpf

    return jax.jit(kernel), md


def _pad(x: np.ndarray, md: int) -> np.ndarray:
    if x.shape[1] == md:
        return x
    return np.pad(x, ((0, 0), (0, md - x.shape[1])))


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
    cts = [e["counted_target"] for e in edits]
    dims = [int(e["dim"]) for e in edits]
    kernel, md = _build_kernel(cts, dims)

    results: list[dict[str, Any]] = []
    key = jax.random.PRNGKey(seed)
    draws: np.ndarray | None = None
    logp: np.ndarray | None = None
    cache_scale: np.ndarray | None = None

    for tag, edit in enumerate(edits):
        dim = dims[tag]
        key, sub = jax.random.split(key)
        strategy = "cold"
        scale = np.ones(md, dtype=np.float64)

        if draws is None:
            q0 = np.asarray(jax.random.normal(sub, (N_CHAINS, dim), dtype=jnp.float64)) * 0.5
            qf, lp = kernel(sub, jnp.asarray(_pad(q0, md)), tag,
                            jnp.asarray(scale), STEP_SIZE, INIT_STEPS)
            draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
            cache_scale = np.ones(dim)
            log_w_out = None
        elif dim > draws.shape[1]:
            # Dimension lift: carry old coordinates, draw new ones from a
            # wide prior-like initialiser, then polish the full target.
            n_new = dim - draws.shape[1]
            key, new_key = jax.random.split(key)
            extra = np.asarray(
                jax.random.normal(new_key, (draws.shape[0], n_new), dtype=jnp.float64)
            ) * 1.5
            q0 = np.hstack([draws, extra])
            scale[:dim] = np.concatenate([cache_scale, np.full(n_new, 2.0)])
            qf, lp = kernel(sub, jnp.asarray(_pad(q0, md)), tag,
                            jnp.asarray(scale), STEP_SIZE, LIFT_STEPS)
            draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
            cache_scale = scale[:dim].copy()
            log_w_out = None
            strategy = "dim_lift"
        else:
            # Same dimension: exact importance delta from cached log-probs.
            # active=0 gives one batched log-prob sweep with zero MCMC.
            q_pad = jnp.asarray(_pad(draws, md))
            _, lp_new = kernel(sub, q_pad, tag, jnp.asarray(scale), STEP_SIZE, 0)
            lp_new = np.asarray(lp_new).reshape(-1)
            delta = lp_new - logp
            khat = pareto_khat(delta)
            ess = is_ess(delta)
            if khat < KHAT_MAX and ess >= ESS_MIN_FRAC * len(delta):
                logp = lp_new
                log_w_out = delta
                strategy = "psis"
            else:
                # Warm SMC bridge: resample then short HMC transport.
                rng = np.random.default_rng(seed + tag)
                q0 = _resample(draws, delta, N_CHAINS, rng)
                scale[:dim] = cache_scale
                qf, lp = kernel(sub, jnp.asarray(_pad(q0, md)), tag,
                                jnp.asarray(scale), STEP_SIZE, BRIDGE_STEPS)
                draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
                log_w_out = None
                strategy = "bridge"

        results.append({"draws": draws, "log_w": log_w_out, "strategy": strategy})

    return results
