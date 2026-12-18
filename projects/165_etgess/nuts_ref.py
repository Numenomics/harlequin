"""Gradient baseline: blackjax NUTS with window adaptation, several chains (vmap)."""

from __future__ import annotations

import time

import blackjax
import jax
import jax.numpy as jnp
import numpy as np


def run_nuts(log_prob, x0, key, n_warm=1000, n_samp=1000, n_chains=4):
    d = x0.shape[-1]
    t0 = time.perf_counter()
    keys = jax.random.split(key, n_chains + 1)
    inits = x0[None] + 0.1 * jax.random.normal(keys[0], (n_chains, d))

    def one(k, x):
        k1, k2 = jax.random.split(k)
        warm = blackjax.window_adaptation(blackjax.nuts, log_prob)
        (state, params), winfo = warm.run(k1, x, num_steps=n_warm)
        kern = blackjax.nuts(log_prob, **params).step

        def step(s, kk):
            s, info = kern(kk, s)
            return s, (s.position, info.num_integration_steps)

        _, (xs, nsteps) = jax.lax.scan(step, state, jax.random.split(k2, n_samp))
        return xs, nsteps.sum() + winfo.info.num_integration_steps.sum()

    xs, ngrad = jax.jit(jax.vmap(one))(keys[1:], inits)
    return np.asarray(xs), int(np.sum(ngrad)), time.perf_counter() - t0
