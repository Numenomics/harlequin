"""PyTree interfaces shared by the wbpce stages (spec section 2)."""

from __future__ import annotations

import os

# OpenBLAS with many threads makes small dense solves ~1000x slower on this host.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray


class CompiledTarget(NamedTuple):
    dim_total: int
    dim_reduced: int
    active_idx: Array  # indices retained after analytic leaf collapse
    collapsed_idx: Array  # indices marginalized via Schur complement
    forward_bijection: Callable[[Array], tuple[Array, Array]]  # u -> (theta_active, log_det_J)
    inverse_bijection: Callable[[Array], Array]  # theta_active -> u
    log_prob_u: Callable[[Array], Array]  # straightened marginal log p_0(u)
    sample_collapsed: Callable[[Array, jax.Array], Array]  # (u, key) -> theta in R^dim_total
    color_groups: tuple[Array, ...]  # chromatic variable blocks of the reduced graph
    blanket_log_probs: tuple[Callable[[Array], Array], ...]  # log_prob per colour group


class SubspaceDecomposition(NamedTuple):
    landmarks_u: Array  # (N, d_red) Pauli-excluded landmarks
    log_p_landmarks: Array  # (N,)
    scores_landmarks: Array  # (N, d_red)
    ksd_weights: Array  # (N,) simplex weights
    V_par: Array  # (d_red, d_act) orthonormal active basis
    V_perp: Array  # (d_red, d_perp) Gaussian-complement basis
    J_lin: Array  # (d_red, d_red) SPD linear score slope
    b_lin: Array  # (d_red,) affine score intercept
    cond_prec_perp: Array  # (d_perp, d_perp) Omega_perp^{-1}
    cond_chol_perp: Array  # (d_perp, d_perp) Cholesky of Omega_perp^{-1}
    sigma_diag: Array  # (d_red,) diagonal preconditioner Sigma
    mean_lin: Array  # (d_red,) mean of the affine-score Gaussian, J^{-1} b


class BornTTProposal(NamedTuple):
    cores: tuple[Array, ...]  # G_k of shape (r_{k-1}, M, r_k); G_2..G_d right-orthogonal
    centers: Array  # (d_act,)
    scales: Array  # (d_act,)
    log_Z_tt: Array  # log ||G_1||_F^2 before normalisation
    log_shift: Array  # log-density stabilisation offset used in the fit
    defensive_eps: float = 0.02
    defensive_df: float = 4.0


class WBPCEResult(NamedTuple):
    samples: Array  # (S, dim_total)
    log_weights: Array  # (S,) normalised log-weights
    log_Z_est: Array
    pareto_k: float
    ksd_stat: float
    tier_reached: str  # "T1_COMPILED_IID" or "T0_SIMD_POLISHED"
    n_evals: int  # gradient equivalents of the original target
    chains: Array | None = None  # (K, T, dim_total) polish chains when T0
    info: dict | None = None
