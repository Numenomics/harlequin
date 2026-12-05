"""[MUTABLE] Incremental "Git-Diff" Hot-Reload Inference.

Reuse cached posterior state from p_{t-1} to reach p_t with minimal cost:
  * Exact chained PSIS importance reweighting when khat < 0.7 and ESS is
    sufficient: tracks cumulative log_w = log p_t(x) - log q_base(x) across
    consecutive PSIS edits so intermediate targets cancel identically.
  * Short warm-transport SMC bridge (resample using cumulative log_w + HMC
    with independent per-chain MH uniforms) when an edit shifts further.
  * Conditional/prior dimension-lifting bridge when new coordinates appear,
    first resampling any pending PSIS weights so carried coordinates follow
    p_{t-1} rather than an earlier stale target.

All edit targets share one compiled, target-dispatched HMC kernel per session:
`lax.switch` selects the target and `lax.cond` selects the active step count.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat

N_CHAINS = 108
N_LEAPFROG = 3
INIT_STEPS = 14
BRIDGE_STEPS = 4
LIFT_STEPS = 7
MAX_STEPS = max(INIT_STEPS, BRIDGE_STEPS, LIFT_STEPS)
STEP_SIZE = 0.11
KHAT_MAX = 0.7
ESS_MIN_FRAC = 0.20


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
            u = jax.random.uniform(ka, shape=log_a.shape, dtype=jnp.float64)
            accept = jnp.isfinite(log_a) & (jnp.log(u) < log_a)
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
    """Systematic resampling of particles according to their log importance weights."""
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
    log_w: np.ndarray = np.zeros(N_CHAINS, dtype=np.float64)
    cache_scale: np.ndarray | None = None

    for tag, edit in enumerate(edits):
        dim = dims[tag]
        key, sub = jax.random.split(key)
        strategy = "cold"
        scale = np.ones(md, dtype=np.float64)

        if draws is None:
            q0 = np.asarray(jax.random.normal(sub, (N_CHAINS, dim), dtype=jnp.float64)) * 0.5
            key, k_run = jax.random.split(key)
            qf, lp = kernel(
                k_run, jnp.asarray(_pad(q0, md)), tag, jnp.asarray(scale), STEP_SIZE, INIT_STEPS
            )
            draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
            log_w = np.zeros(N_CHAINS, dtype=np.float64)
            cache_scale = np.ones(dim, dtype=np.float64)
            log_w_out = None
        elif dim > draws.shape[1]:
            # Dimension-lifting conditional bridge: carry exact p_{t-1} particles,
            # propose new coordinates from q_lift, weight by p_t(x, u) / (p_{t-1}(x) q_lift(u)),
            # systematically resample to p_t, and rejuvenate with HMC.
            assert logp is not None
            base_draws = draws
            base_logp = logp
            if np.any(log_w != 0.0):
                rng_carry = np.random.default_rng(seed + 1000 + tag)
                w_carry = np.exp(log_w - logsumexp(log_w))
                cdf = np.cumsum(w_carry)
                cdf[-1] = 1.0
                u0 = rng_carry.uniform(0.0, 1.0 / N_CHAINS)
                idx_c = np.clip(
                    np.searchsorted(cdf, u0 + np.arange(N_CHAINS) / N_CHAINS),
                    0,
                    len(draws) - 1,
                )
                base_draws = draws[idx_c].copy()
                base_logp = logp[idx_c].copy()

            n_new = dim - base_draws.shape[1]
            lift_std = 1.5
            key, new_key, k_eval, k_run = jax.random.split(key, 4)
            extra = (
                np.asarray(
                    jax.random.normal(new_key, (base_draws.shape[0], n_new), dtype=jnp.float64)
                )
                * lift_std
            )
            log_q_lift = -0.5 * np.sum((extra / lift_std) ** 2, axis=1) - n_new * np.log(
                lift_std * np.sqrt(2.0 * np.pi)
            )
            q_cand = np.hstack([base_draws, extra])
            _, lp_cand = kernel(k_eval, jnp.asarray(_pad(q_cand, md)), tag, jnp.asarray(scale), STEP_SIZE, 0)
            lp_cand = np.asarray(lp_cand).reshape(-1)
            log_w_lift = lp_cand - base_logp - log_q_lift
            rng_lift = np.random.default_rng(seed + 2000 + tag)
            q0 = _resample(q_cand, log_w_lift, N_CHAINS, rng_lift)

            assert cache_scale is not None
            scale[:dim] = np.concatenate([cache_scale, np.full(n_new, 2.0)])
            qf, lp = kernel(
                k_run, jnp.asarray(_pad(q0, md)), tag, jnp.asarray(scale), STEP_SIZE, LIFT_STEPS
            )
            draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
            log_w = np.zeros(N_CHAINS, dtype=np.float64)
            cache_scale = scale[:dim].copy()
            log_w_out = None
            strategy = "dim_lift"
        else:
            # Same dimension: accumulate exact importance log-weights relative to the
            # underlying particle distribution (log_w_new = log_w + lp_new - logp).
            q_pad = jnp.asarray(_pad(draws, md))
            _, lp_new = kernel(sub, q_pad, tag, jnp.asarray(scale), STEP_SIZE, 0)
            lp_new = np.asarray(lp_new).reshape(-1)
            assert logp is not None
            log_w_new = log_w + (lp_new - logp)
            khat = pareto_khat(log_w_new)
            ess = is_ess(log_w_new)
            if khat < KHAT_MAX and ess >= ESS_MIN_FRAC * len(log_w_new):
                logp = lp_new
                log_w = log_w_new
                log_w_out = log_w.copy()
                strategy = "psis"
            else:
                # Warm SMC bridge: resample using cumulative log_w_new, then HMC transport.
                rng = np.random.default_rng(seed + tag)
                q0 = _resample(draws, log_w_new, N_CHAINS, rng)
                assert cache_scale is not None
                scale[:dim] = cache_scale
                key, k_run = jax.random.split(key)
                qf, lp = kernel(
                    k_run,
                    jnp.asarray(_pad(q0, md)),
                    tag,
                    jnp.asarray(scale),
                    STEP_SIZE,
                    BRIDGE_STEPS,
                )
                draws, logp = np.asarray(qf)[:, :dim], np.asarray(lp)
                log_w = np.zeros(N_CHAINS, dtype=np.float64)
                log_w_out = None
                strategy = "bridge"

        results.append({"draws": draws, "log_w": log_w_out, "strategy": strategy})

    return results
