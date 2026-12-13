"""[IMMUTABLE] Model edit session definitions for 104_incremental_diff."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Callable
import zipfile

import blackjax
import jax
import jax.numpy as jnp
import numpy as np

from shared.targets import Target


@dataclass(frozen=True)
class EditSpec:
    name: str
    dim: int
    edit_type: str
    prev_dim: int | None
    target: Target


def _make_held_in_edits() -> list[EditSpec]:
    rng = np.random.default_rng(42)
    n_obs = 60
    x_base = rng.normal(0.0, 1.0, size=(n_obs, 6))
    x_inter = np.column_stack([x_base[:, 0] * x_base[:, 1], x_base[:, 2] * x_base[:, 3]])
    x_full = np.hstack([x_base, x_inter])
    true_w = np.array([1.2, -0.8, 0.5, 0.0, -0.4, 0.9, 0.6, -0.5])
    y_full = x_full @ true_w + rng.normal(0.0, 0.8, size=n_obs)
    outlier_idx = [5, 19, 42]
    y_full[outlier_idx] += np.array([5.5, -6.0, 4.8])

    keep_mask = np.ones(n_obs, dtype=bool)
    keep_mask[outlier_idx] = False
    x_clean_6 = jnp.asarray(x_base[keep_mask], dtype=jnp.float64)
    y_clean = jnp.asarray(y_full[keep_mask], dtype=jnp.float64)
    x_clean_8 = jnp.asarray(x_full[keep_mask], dtype=jnp.float64)
    x_all_6 = jnp.asarray(x_base, dtype=jnp.float64)
    y_all = jnp.asarray(y_full, dtype=jnp.float64)

    def make_linreg_target(
        name: str,
        x_mat: jax.Array,
        y_vec: jax.Array,
        sigma: float,
        prior: str,
        prior_scale: float,
    ) -> Target:
        dim = int(x_mat.shape[1])

        def log_prob(theta: jax.Array) -> jax.Array:
            resid = y_vec - x_mat @ theta
            ll = -0.5 * jnp.sum(resid**2) / (sigma**2)
            if prior == "normal":
                lp = -0.5 * jnp.sum(theta**2) / (prior_scale**2)
            else:
                nu = 3.0
                lp = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((theta**2) / (nu * prior_scale**2)))
            return ll + lp

        return Target(name=name, dim=dim, split="held_in", log_prob=log_prob)

    return [
        EditSpec("hi_p0_init", 6, "init", None, make_linreg_target("hi_p0_init", x_all_6, y_all, 1.0, "normal", 2.0)),
        EditSpec("hi_p1_noise", 6, "likelihood_scale", 6, make_linreg_target("hi_p1_noise", x_all_6, y_all, 0.7, "normal", 2.0)),
        EditSpec("hi_p2_drop_outliers", 6, "drop_outliers", 6, make_linreg_target("hi_p2_drop_outliers", x_clean_6, y_clean, 0.7, "normal", 2.0)),
        EditSpec("hi_p3_student_t_prior", 6, "prior_swap", 6, make_linreg_target("hi_p3_student_t_prior", x_clean_6, y_clean, 0.7, "student_t", 1.5)),
        EditSpec("hi_p4_dim_lift", 8, "dim_lift", 6, make_linreg_target("hi_p4_dim_lift", x_clean_8, y_clean, 0.7, "student_t", 1.5)),
        EditSpec("hi_p5_tighten", 8, "prior_scale", 8, make_linreg_target("hi_p5_tighten", x_clean_8, y_clean, 0.6, "student_t", 0.8)),
    ]


def _make_held_out_edits() -> list[EditSpec]:
    rng = np.random.default_rng(108)
    n_groups = 6
    n_per = 8
    group_ids = np.repeat(np.arange(n_groups), n_per)
    covs = rng.normal(0.0, 1.0, size=(n_groups * n_per, 2))
    true_mu = 0.8
    true_u = rng.normal(0.0, 0.6, size=n_groups)
    true_b = np.array([0.9, -0.7])
    y = true_mu + true_u[group_ids] + covs @ true_b + rng.normal(0.0, 0.7, size=n_groups * n_per)
    y[[3, 27]] += np.array([4.5, -4.0])

    keep = np.ones(len(y), dtype=bool)
    keep[[3, 27]] = False

    gid_all = jnp.asarray(group_ids)
    y_all = jnp.asarray(y, dtype=jnp.float64)
    gid_clean = jnp.asarray(group_ids[keep])
    y_clean = jnp.asarray(y[keep], dtype=jnp.float64)
    covs_clean = jnp.asarray(covs[keep], dtype=jnp.float64)

    def make_hier_target(
        name: str,
        gid: jax.Array,
        y_vec: jax.Array,
        cov_mat: jax.Array | None,
        likelihood: str,
    ) -> Target:
        dim = 8 if cov_mat is None else 10

        def log_prob(theta: jax.Array) -> jax.Array:
            mu = theta[0]
            log_tau = theta[1]
            tau = jnp.exp(jnp.clip(log_tau, -4.0, 4.0))
            z = theta[2:8]
            u = mu + tau * z
            pred = u[gid]
            if cov_mat is not None:
                beta = theta[8:10]
                pred = pred + cov_mat @ beta
                lp_beta = -0.5 * jnp.sum(beta**2) / 4.0
            else:
                lp_beta = 0.0

            resid = (y_vec - pred) / 0.7
            if likelihood == "normal":
                ll = -0.5 * jnp.sum(resid**2)
            else:
                nu = 4.0
                ll = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((resid**2) / nu))

            lp_prior = -0.5 * (mu / 2.0) ** 2 - 0.5 * (log_tau / 1.0) ** 2 - 0.5 * jnp.sum(z**2)
            return ll + lp_prior + lp_beta

        return Target(name=name, dim=dim, split="held_out", log_prob=log_prob)

    return [
        EditSpec("ho_p0_init", 8, "init", None, make_hier_target("ho_p0_init", gid_all, y_all, None, "normal")),
        EditSpec("ho_p1_student_t_ll", 8, "likelihood_swap", 8, make_hier_target("ho_p1_student_t_ll", gid_all, y_all, None, "student_t")),
        EditSpec("ho_p2_drop_obs", 8, "drop_outliers", 8, make_hier_target("ho_p2_drop_obs", gid_clean, y_clean, None, "student_t")),
        EditSpec("ho_p3_dim_lift", 10, "dim_lift", 8, make_hier_target("ho_p3_dim_lift", gid_clean, y_clean, covs_clean, "student_t")),
    ]


HELD_IN_EDITS = _make_held_in_edits()
HELD_OUT_EDITS = _make_held_out_edits()

DEFAULT_REF_CACHE_PATH = (
    Path(__file__).resolve().parents[2] / ".cache" / "104_incremental_diff" / "ref_sessions.npz"
)


def _sample_edit_reference(ed: EditSpec, seed: int, n_chains: int = 4, n_warmup: int = 600, n_samples: int = 500) -> np.ndarray:
    """Deterministically draw (n_chains * n_samples, dim) NUTS reference draws for an edit."""
    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(key, 3)
    init_pos = 0.25 * jax.random.normal(k_init, (n_chains, ed.dim), dtype=jnp.float64)
    warmup = blackjax.window_adaptation(blackjax.nuts, ed.target.log_prob)

    def _run_one(pos0: jax.Array, kw: jax.Array, ks: jax.Array) -> jax.Array:
        (state, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
        step_fn = blackjax.nuts(ed.target.log_prob, **params).step

        def _body(st, k):
            st, _ = step_fn(k, st)
            return st, st.position

        _, draws = jax.lax.scan(_body, state, jax.random.split(ks, n_samples))
        return draws

    chains = jax.jit(jax.vmap(_run_one))(
        init_pos,
        jax.random.split(k_warm, n_chains),
        jax.random.split(k_samp, n_chains),
    )
    chains.block_until_ready()
    return np.asarray(chains, dtype=np.float64).reshape(-1, ed.dim)


def load_or_build_ref_sessions(cache_path: Path = DEFAULT_REF_CACHE_PATH) -> dict[str, np.ndarray]:
    """Load cached reference session draws or generate them deterministically on first run."""
    all_edits = HELD_IN_EDITS + HELD_OUT_EDITS
    if cache_path.exists():
        try:
            loaded = np.load(cache_path, allow_pickle=False)
            if isinstance(loaded, np.lib.npyio.NpzFile):
                with loaded as data:
                    if all(ed.name in data.files for ed in all_edits):
                        return {ed.name: np.asarray(data[ed.name], dtype=np.float64) for ed in all_edits}
        except (OSError, ValueError, zipfile.BadZipFile):
            pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    refs: dict[str, np.ndarray] = {}
    for idx, ed in enumerate(all_edits):
        refs[ed.name] = _sample_edit_reference(ed, seed=10400 + idx)

    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), suffix=".npz")
    os.close(tmp_fd)
    try:
        np.savez(tmp_name, **refs)
        os.replace(tmp_name, cache_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return refs
