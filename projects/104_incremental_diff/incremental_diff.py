"""[MUTABLE] Incremental "Git-Diff" Hot-Reload Inference (baseline: cold-start HMC per edit)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

N_CHAINS = 4
N_WARMUP = 150
N_SAMPLES = 250
STEP_SIZE = 0.06
N_LEAPFROG = 8


def _cold_start_hmc(ct: CountedTarget, dim: int, seed: int) -> np.ndarray:
    """Run fresh leapfrog HMC from scratch on a single target."""
    def one_chain(key: jax.Array, q0: jax.Array) -> jax.Array:
        lp0, g0 = ct.value_and_grad(q0)

        def leapfrog(q, p, lp, g):
            def body(_, state):
                qs, ps, gs, lps = state
                ph = ps + 0.5 * STEP_SIZE * gs
                qn = qs + STEP_SIZE * ph
                lpn, gn = ct.value_and_grad(qn)
                pn = ph + 0.5 * STEP_SIZE * gn
                return qn, pn, gn, lpn

            return jax.lax.fori_loop(0, N_LEAPFROG, body, (q, p, g, lp))

        def step_fn(carry, k):
            q, lp, g = carry
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(p0**2)
            qp, pp, gp, lpp = leapfrog(q, p0, lp, g)
            hp = -lpp + 0.5 * jnp.sum(pp**2)
            la = h0 - hp
            acc = jnp.isfinite(la) & jnp.all(jnp.isfinite(qp)) & (jnp.log(jax.random.uniform(ka)) < la)
            qn = jnp.where(acc, qp, q)
            lpn = jnp.where(acc, lpp, lp)
            gn = jnp.where(acc, gp, g)
            return (qn, lpn, gn), qn

        keys = jax.random.split(key, N_WARMUP + N_SAMPLES)
        _, traj = jax.lax.scan(step_fn, (q0, lp0, g0), keys)
        return traj[N_WARMUP:]

    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    q_init = 0.1 * jax.random.normal(k1, (N_CHAINS, dim), dtype=jnp.float64)
    chains = jax.jit(jax.vmap(one_chain))(jax.random.split(k2, N_CHAINS), q_init)
    return np.asarray(chains, dtype=np.float64).reshape(-1, dim)


def run_session(edits: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Cold-start baseline: re-run HMC from scratch for every edit."""
    results: list[dict[str, Any]] = []
    for idx, edit in enumerate(edits):
        draws = _cold_start_hmc(edit["counted_target"], edit["dim"], seed=seed + idx)
        results.append({"draws": draws, "log_w": None})
    return results
