"""
projects/110_model_fep_graph/model_fep_graph.py
Baseline: M independent Tempered SMC evidence runs (matched total evaluation budget).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import shared  # noqa: F401  # Ensures jax_enable_x64=True

assert jax.config.jax_enable_x64, (
    "model_fep_graph.py requires jax_enable_x64=True for stable bridge & Laplacian solves."
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    param_names: tuple[str, ...]
    log_prob: Callable[[jax.Array], jax.Array]

    @property
    def dim(self) -> int:
        return len(self.param_names)


def _independent_tempered_smc(
    model: ModelSpec,
    key: jax.Array,
    n_particles: int = 256,
    n_temps: int = 16,
    n_rwm_steps: int = 3,
    ref_sd: float = 1.2,
) -> tuple[float, float]:
    """Independent Tempered SMC from N(0, ref_sd^2 I) to model.log_prob."""
    d = model.dim
    betas = np.linspace(0.0, 1.0, n_temps + 1) ** 2
    inv_2s2 = 0.5 / (ref_sd**2)
    c_ref = -0.5 * d * np.log(2.0 * np.pi * (ref_sd**2))

    def log_q0(x: jax.Array) -> jax.Array:
        return c_ref - inv_2s2 * jnp.sum(x**2, axis=-1)

    lp_vmap = jax.jit(jax.vmap(model.log_prob))

    key, k0 = jax.random.split(key)
    x = ref_sd * jax.random.normal(k0, (n_particles, d), dtype=jnp.float64)
    lp_cur = lp_vmap(x)
    lq_cur = log_q0(x)
    log_z = 0.0
    var_z = 0.0

    for t in range(n_temps):
        db = float(betas[t + 1] - betas[t])
        log_inc = db * (lp_cur - lq_cur)
        lse = float(logsumexp(log_inc))
        log_z += lse - np.log(n_particles)

        w = np.exp(np.asarray(log_inc) - lse)
        ess = 1.0 / max(float(np.sum(w**2)), 1e-12)
        var_z += max(1.0 / ess - 1.0 / n_particles, 1e-5)

        key, k_res = jax.random.split(key)
        u0 = float(jax.random.uniform(k_res))
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx_j = jnp.asarray(np.searchsorted(cdf, (u0 + np.arange(n_particles)) / n_particles))
        x, lp_cur, lq_cur = x[idx_j], lp_cur[idx_j], lq_cur[idx_j]

        b_next = float(betas[t + 1])
        step_sd = max(0.15, float(np.mean(np.std(np.asarray(x), axis=0))) * (2.38 / np.sqrt(max(d, 1))))
        for _ in range(n_rwm_steps):
            key, k_prop, k_acc = jax.random.split(key, 3)
            x_prop = x + step_sd * jax.random.normal(k_prop, x.shape, dtype=jnp.float64)
            lp_prop = lp_vmap(x_prop)
            lq_prop = log_q0(x_prop)
            cur_e = b_next * lp_cur + (1.0 - b_next) * lq_cur
            prop_e = b_next * lp_prop + (1.0 - b_next) * lq_prop
            acc = jnp.log(jax.random.uniform(k_acc, (n_particles,), dtype=jnp.float64)) < (prop_e - cur_e)
            x = jnp.where(acc[:, None], x_prop, x)
            lp_cur = jnp.where(acc, lp_prop, lp_cur)
            lq_cur = jnp.where(acc, lq_prop, lq_cur)

    return float(log_z), float(max(var_z, 1e-4))


def diagnose_cycle_closure(
    edges: list[tuple[int, int]],
    tree_indices: list[int],
    cycles: list[list[tuple[int, int]]],
    delta_hat: np.ndarray,
    var_hat: np.ndarray,
    holonomy_threshold: float = 3.0,
) -> dict[str, Any]:
    """Basic cycle-closure holonomy check."""
    if not cycles:
        return {
            "alarm": False,
            "max_holonomy": 0.0,
            "cycle_holonomies": np.zeros(0, dtype=np.float64),
            "blame_scores": np.zeros(len(edges), dtype=np.float64),
        }
    hols = []
    for cyc in cycles:
        c_sum = sum(sgn * float(delta_hat[e_idx]) for e_idx, sgn in cyc)
        c_var = sum(float(var_hat[e_idx]) for e_idx, _ in cyc)
        hols.append(abs(c_sum) / np.sqrt(max(c_var, 1e-12)))
    hol_arr = np.array(hols, dtype=np.float64)
    max_h = float(np.max(hol_arr))
    return {
        "alarm": bool(max_h > holonomy_threshold),
        "max_holonomy": max_h,
        "cycle_holonomies": hol_arr,
        "blame_scores": np.zeros(len(edges), dtype=np.float64),
    }


def estimate_model_family(
    models: list[ModelSpec],
    plan_key: jax.Array,
    exec_key: jax.Array,
) -> dict[str, Any]:
    """Baseline: run M independent Tempered SMC estimators (no perturbation graph bridges)."""
    M = len(models)
    keys = jax.random.split(exec_key, M)
    log_z = np.zeros(M, dtype=np.float64)
    vars_z = np.zeros(M, dtype=np.float64)
    for m_idx, model in enumerate(models):
        lz, vz = _independent_tempered_smc(model, keys[m_idx])
        log_z[m_idx] = lz
        vars_z[m_idx] = vz

    edges = [(i, (i + 1) % M) for i in range(M)]
    tree_indices = list(range(M - 1))
    cycles = [[(i, +1) for i in range(M)]]
    delta_hat = np.array([log_z[j] - log_z[i] for i, j in edges], dtype=np.float64)
    var_hat = np.array([vars_z[i] + vars_z[j] for i, j in edges], dtype=np.float64)

    return {
        "log_z": log_z,
        "graph": {
            "edges": edges,
            "tree_indices": tree_indices,
            "cycles": cycles,
            "delta_hat": delta_hat,
            "var_hat": var_hat,
        },
    }
