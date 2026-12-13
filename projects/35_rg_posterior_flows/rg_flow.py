"""[MUTABLE] Renormalization-Group (RG) Posterior Flows.

A genuine multi-scale nonlinear Renormalization-Group (RG) posterior flow for
importance sampling with exact normalized ``log_q(theta)``.

Architecture
------------
1. Mode & local precision: damped Adam ascent finds a bulk center ``mu``;
   ``d`` counted directional gradient probes (via ``CountedTarget``) estimate
   the local precision matrix ``P = -Hessian(log_prob)(mu)`` without bypassing
   evaluation counting.
2. Multi-scale RG Schur-complement hierarchy: across ``L = ceil(log2(dim))``
   levels, greedy maximum-weight matching on the normalized coupling matrix
   pairs strongly coupled variables into ``(coarse, fine)`` blocks. At each
   level, integrating out the fine fluctuations gives the exact linear
   conditional ``A_l = -P_ff^{-1} P_fc``, precision factor ``L_ff = chol(P_ff)``,
   and renormalized coarse precision ``P^{(l+1)} = P_cc - P_cf P_ff^{-1} P_fc``
   (Schur complement) passed to the next coarser scale until the top level has
   at most 2 variables.
3. Multi-scale nonlinear RG wavelet-lifting couplings: on top of the exact
   Schur-complement linear hierarchy, every RG level applies a two-stage
   invertible nonlinear coupling (fine conditioned on coarse, then coarse
   lifting update conditioned on fine) using linear-skip + 1-hidden-layer SiLU
   MLPs with bounded log-scales and exact analytical log-det-Jacobian.
4. Reverse-KL training: for non-Gaussian targets, all multi-scale nonlinear
   parameters are trained jointly by reverse-KL (ELBO) using exact analytical
   backpropagation in NumPy + Adam, with target gradients evaluated in batches
   through ``CountedTarget``.
5. Exact importance sampling: draws from a multivariate Student-t (non-Gaussian)
   or Gaussian (quadratic) base are mapped through the full RG hierarchy with
   exact closed-form ``log_q`` and ``log_q_fn``.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla
from scipy.special import gammaln

from shared.gates import CountedTarget

_EIG_FLOOR = 1e-6
_LOG_SCALE_CAP = 3.5


# ---------------------------------------------------------------------------
# 1. Local center, counted finite-difference precision, and Gaussianity check
# ---------------------------------------------------------------------------


def _spd_floor(precision: np.ndarray, floor_abs: float = 1e-6, cap: float | None = None) -> np.ndarray:
    """Symmetrize and clip eigenvalues of a precision matrix to be safely SPD."""
    p = 0.5 * (precision + precision.T)
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    evals, evecs = np.linalg.eigh(p)
    scale = max(float(np.max(np.abs(evals))), 1.0)
    floor = max(floor_abs, _EIG_FLOOR * scale)
    evals = np.clip(evals, floor, cap if cap is not None else None)
    return (evecs * evals[None, :]) @ evecs.T


def _find_center(
    vmap_vag: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    dim: int,
    n_steps: int = 25,
    lr: float = 0.18,
) -> np.ndarray:
    """Damped Adam ascent on log_prob to find a bulk center (counted via vmap_vag)."""
    theta = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    best_theta = theta.copy()
    best_val = -np.inf
    for t in range(1, n_steps + 1):
        vals, gs = vmap_vag(jnp.asarray(theta[None, :], dtype=jnp.float64))
        g = np.asarray(gs[0], dtype=np.float64)
        val_f = float(vals[0])
        if not np.all(np.isfinite(g)) or not np.isfinite(val_f):
            break
        if val_f > best_val:
            best_val = val_f
            best_theta = theta.copy()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g ** 2)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        step = lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        nstep = float(np.linalg.norm(step))
        if nstep > 0.4:
            step = step * (0.4 / nstep)
        theta = np.clip(theta + step, -8.0, 8.0)
    return best_theta


def _estimate_precision_and_quad_fd(
    mu: np.ndarray,
    dim: int,
    vmap_vag: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    rng: np.random.Generator,
    eps: float = 1e-4,
) -> tuple[np.ndarray, bool]:
    """Estimate local precision P = -H(mu) and test quadraticity in ONE batched vmap_vag call."""
    scale = 0.05 * (1.0 + np.abs(mu))
    d1 = rng.standard_normal(dim) * scale
    d2 = rng.standard_normal(dim) * scale
    # Batch layout: [mu, mu + eps*e_0..e_{d-1}, mu+d1, mu-d1, mu+d2, mu-d2] -> (d + 5, dim)
    pts = np.vstack(
        [
            mu[None, :],
            mu[None, :] + eps * np.eye(dim, dtype=np.float64),
            (mu + d1)[None, :],
            (mu - d1)[None, :],
            (mu + d2)[None, :],
            (mu - d2)[None, :],
        ]
    )
    vals_j, gs_j = vmap_vag(jnp.asarray(pts, dtype=jnp.float64))
    vals = np.asarray(vals_j, dtype=np.float64)
    gs = np.asarray(gs_j, dtype=np.float64)

    g0 = gs[0]
    g_fd = gs[1 : dim + 1]
    h = (g_fd - g0[None, :]) / eps
    h = 0.5 * (h + h.T)
    precision = _spd_floor(-h)

    lp0 = float(vals[0])
    is_quad = bool(np.isfinite(lp0))
    if is_quad:
        for idx, delta in enumerate((d1, d2)):
            lp_p = float(vals[dim + 1 + 2 * idx])
            lp_m = float(vals[dim + 2 + 2 * idx])
            if not (np.isfinite(lp_p) and np.isfinite(lp_m)):
                is_quad = False
                break
            numer = lp_p + lp_m - 2.0 * lp0
            pred = -float(delta @ precision @ delta)
            denom = 1.0 + abs(numer) + abs(pred)
            if abs(numer - pred) / denom > 1e-4:
                is_quad = False
                break

    return precision, is_quad


# ---------------------------------------------------------------------------
# 2. Multi-scale RG Schur-complement hierarchy
# ---------------------------------------------------------------------------


def _coupling_from_precision(precision: np.ndarray) -> np.ndarray:
    diag = np.maximum(np.diag(precision), _EIG_FLOOR)
    denom = np.sqrt(np.outer(diag, diag))
    c = np.abs(precision) / np.maximum(denom, _EIG_FLOOR)
    np.fill_diagonal(c, 0.0)
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)


def _greedy_max_weight_pairs(coupling: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy maximum-weight matching splitting d variables into (coarse_idx, fine_idx)."""
    d = coupling.shape[0]
    iu, ju = np.triu_indices(d, k=1)
    weights = coupling[iu, ju]
    order = np.argsort(-weights)
    used = np.zeros(d, dtype=bool)
    coarse: list[int] = []
    fine: list[int] = []
    degree = np.sum(coupling, axis=1)

    for idx in order:
        i = int(iu[idx])
        j = int(ju[idx])
        if not used[i] and not used[j]:
            used[i] = True
            used[j] = True
            if degree[i] >= degree[j]:
                coarse.append(i)
                fine.append(j)
            else:
                coarse.append(j)
                fine.append(i)

    for i in range(d):
        if not used[i]:
            coarse.append(i)

    return np.asarray(coarse, dtype=np.int32), np.asarray(fine, dtype=np.int32)


def _build_rg_schur_hierarchy(precision: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build multi-scale RG Schur-complement hierarchy across L = ceil(log2(d)) levels."""
    levels: list[dict[str, Any]] = []
    curr_p = _spd_floor(precision)
    d = curr_p.shape[0]

    while d > 2:
        coup = _coupling_from_precision(curr_p)
        coarse_idx, fine_idx = _greedy_max_weight_pairs(coup)
        d_c = len(coarse_idx)
        d_f = len(fine_idx)

        inv_perm = np.empty(d, dtype=np.int32)
        inv_perm[coarse_idx] = np.arange(d_c, dtype=np.int32)
        inv_perm[fine_idx] = np.arange(d_c, d_c + d_f, dtype=np.int32)

        p_cc = curr_p[np.ix_(coarse_idx, coarse_idx)]
        p_cf = curr_p[np.ix_(coarse_idx, fine_idx)]
        p_ff = _spd_floor(curr_p[np.ix_(fine_idx, fine_idx)])

        l_ff = sla.cholesky(p_ff, lower=True)
        y_tmp = sla.solve_triangular(l_ff, p_cf.T, lower=True)
        a_lin = -sla.solve_triangular(l_ff.T, y_tmp, lower=False)
        l_ff_inv_t = sla.solve_triangular(l_ff.T, np.eye(d_f, dtype=np.float64), lower=False)
        log_det_lff = float(np.sum(np.log(np.maximum(np.diag(l_ff), _EIG_FLOOR))))

        p_coarse = _spd_floor(p_cc - y_tmp.T @ y_tmp)

        levels.append(
            {
                "dim": d,
                "d_c": d_c,
                "d_f": d_f,
                "coarse_idx": coarse_idx,
                "fine_idx": fine_idx,
                "inv_perm": inv_perm,
                "a_lin": a_lin,
                "l_ff": l_ff,
                "l_ff_inv_t": l_ff_inv_t,
                "log_det_lff": log_det_lff,
            }
        )
        curr_p = p_coarse
        d = d_c

    l_top = sla.cholesky(_spd_floor(curr_p), lower=True)
    return levels, l_top


# ---------------------------------------------------------------------------
# 3. Pure-NumPy multi-scale nonlinear RG wavelet-lifting flow + exact backprop
# ---------------------------------------------------------------------------


def _init_net_np(rng: np.random.Generator, d_in: int, d_out: int, hidden: int) -> dict[str, np.ndarray]:
    scale1 = 0.5 / np.sqrt(max(d_in, 1))
    return {
        "W_lin": np.zeros((d_in, 2 * d_out), dtype=np.float64),
        "W1": rng.standard_normal((d_in, hidden)).astype(np.float64) * scale1,
        "b1": np.zeros((hidden,), dtype=np.float64),
        "W2": np.zeros((hidden, 2 * d_out), dtype=np.float64),
        "b_out": np.zeros((2 * d_out,), dtype=np.float64),
    }


def _net_fwd_np(
    net: dict[str, np.ndarray],
    x: np.ndarray,
    d_out: int,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    a1 = x @ net["W1"] + net["b1"][None, :]
    sig = 1.0 / (1.0 + np.exp(-np.clip(a1, -30.0, 30.0)))
    h = a1 * sig
    out = x @ net["W_lin"] + h @ net["W2"] + net["b_out"][None, :]
    shift = out[:, :d_out]
    raw_s = out[:, d_out:]
    t_s = np.tanh(raw_s / _LOG_SCALE_CAP)
    log_s = _LOG_SCALE_CAP * t_s
    return shift, log_s, (x, a1, sig, h, t_s)


def _net_bwd_np(
    net: dict[str, np.ndarray],
    cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    g_shift: np.ndarray,
    g_log_s: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x, a1, sig, h, t_s = cache
    g_raw_s = g_log_s * (1.0 - t_s * t_s)
    g_out = np.concatenate([g_shift, g_raw_s], axis=1)
    g_W_lin = x.T @ g_out
    g_W2 = h.T @ g_out
    g_b_out = np.sum(g_out, axis=0)
    g_h = g_out @ net["W2"].T
    g_a1 = g_h * (sig * (1.0 + a1 * (1.0 - sig)))
    g_W1 = x.T @ g_a1
    g_b1 = np.sum(g_a1, axis=0)
    g_x = g_out @ net["W_lin"].T + g_a1 @ net["W1"].T
    grads = {
        "W_lin": g_W_lin,
        "W1": g_W1,
        "b1": g_b1,
        "W2": g_W2,
        "b_out": g_b_out,
    }
    return g_x, grads


class MultiscaleRGFlow:
    """Multi-scale nonlinear RG wavelet-lifting flow with exact inverse and backprop."""

    def __init__(
        self,
        levels: list[dict[str, Any]],
        l_top: np.ndarray,
        mu: np.ndarray,
        dim: int,
        rng: np.random.Generator,
    ) -> None:
        self.levels = levels
        self.l_top = l_top
        top_dim = l_top.shape[0]
        self.l_top_inv_t = sla.solve_triangular(l_top.T, np.eye(top_dim, dtype=np.float64), lower=False)
        self.log_det_ltop = float(np.sum(np.log(np.maximum(np.diag(l_top), _EIG_FLOOR))))
        self.mu = np.asarray(mu, dtype=np.float64)
        self.dim = dim

        # Flat list of trainable arrays for clean, fast Adam updates
        self.level_nets: list[dict[str, dict[str, np.ndarray]]] = []
        for lv in levels:
            d_c, d_f = lv["d_c"], lv["d_f"]
            h_f = min(14, max(8, d_c // 2))
            h_c = min(14, max(8, d_f // 2))
            self.level_nets.append(
                {
                    "fine": _init_net_np(rng, d_c, d_f, h_f),
                    "coarse": _init_net_np(rng, d_f, d_c, h_c),
                }
            )
        self.top_shift = np.zeros((top_dim,), dtype=np.float64)
        self.top_log_scale = np.zeros((top_dim,), dtype=np.float64)
        self.global_shift = np.zeros((dim,), dtype=np.float64)
        self.global_log_scale = np.zeros((dim,), dtype=np.float64)

    def _param_refs(self) -> list[np.ndarray]:
        refs: list[np.ndarray] = [
            self.top_shift,
            self.top_log_scale,
            self.global_shift,
            self.global_log_scale,
        ]
        for ln in self.level_nets:
            for key in ("fine", "coarse"):
                net = ln[key]
                for pname in ("W_lin", "W1", "b1", "W2", "b_out"):
                    refs.append(net[pname])
        return refs

    def forward(self, u: np.ndarray, need_cache: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
        """Map base u (B, dim) -> target x (B, dim) and exact log|det dx/du|."""
        bsz = u.shape[0]
        log_det = np.zeros((bsz,), dtype=np.float64)

        offset = 0
        u_fines: list[np.ndarray] = []
        for lv in self.levels:
            u_fines.append(u[:, offset : offset + lv["d_f"]])
            offset += lv["d_f"]
        u_top = u[:, offset:]

        t_top = np.tanh(self.top_log_scale / _LOG_SCALE_CAP)
        log_s_top = _LOG_SCALE_CAP * t_top
        s_top = np.exp(log_s_top)
        z_top = self.top_shift[None, :] + s_top[None, :] * u_top
        z = z_top @ self.l_top_inv_t.T
        log_det += float(np.sum(log_s_top)) - self.log_det_ltop

        level_caches: list[dict[str, Any]] = []
        for l_idx in range(len(self.levels) - 1, -1, -1):
            lv = self.levels[l_idx]
            ln = self.level_nets[l_idx]
            c = z
            u_f = u_fines[l_idx]

            shift_f, log_s_f, cache_f = _net_fwd_np(ln["fine"], c, lv["d_f"])
            s_f = np.exp(log_s_f)
            e_f = s_f * u_f
            f = c @ lv["a_lin"].T + shift_f + e_f @ lv["l_ff_inv_t"].T
            log_det += np.sum(log_s_f, axis=1) - lv["log_det_lff"]

            shift_c, log_s_c, cache_c = _net_fwd_np(ln["coarse"], f, lv["d_c"])
            s_c = np.exp(log_s_c)
            c_out = shift_c + s_c * c
            log_det += np.sum(log_s_c, axis=1)

            cf = np.concatenate([c_out, f], axis=1)
            z = cf[:, lv["inv_perm"]]

            if need_cache:
                level_caches.append(
                    {
                        "l_idx": l_idx,
                        "c": c,
                        "e_f": e_f,
                        "s_c": s_c,
                        "cache_f": cache_f,
                        "cache_c": cache_c,
                    }
                )

        t_g = np.tanh(self.global_log_scale / _LOG_SCALE_CAP)
        log_s_g = _LOG_SCALE_CAP * t_g
        s_g = np.exp(log_s_g)
        x = self.mu[None, :] + self.global_shift[None, :] + s_g[None, :] * z
        log_det += float(np.sum(log_s_g))

        if not need_cache:
            return x, log_det, None
        cache = {
            "u_top": u_top,
            "t_top": t_top,
            "s_top": s_top,
            "z_pre_global": z,
            "t_g": t_g,
            "s_g": s_g,
            "level_caches": level_caches,
        }
        return x, log_det, cache

    def backward_kl(self, cache: dict[str, Any], grad_log_p_x: np.ndarray) -> list[np.ndarray]:
        """Exact analytical gradient of reverse-KL E[-log_det - x . grad_log_p(x)]."""
        bsz = grad_log_p_x.shape[0]
        g_safe = np.where(np.isfinite(grad_log_p_x), grad_log_p_x, 0.0)
        gn = np.linalg.norm(g_safe, axis=1, keepdims=True)
        g_safe = g_safe * np.minimum(1.0, 50.0 / (gn + 1e-8))

        g_x = -g_safe / float(bsz)
        g_ld = -1.0 / float(bsz)

        # Backprop through global affine
        g_global_shift = np.sum(g_x, axis=0)
        z_pre = cache["z_pre_global"]
        s_g = cache["s_g"]
        t_g = cache["t_g"]
        g_log_s_g = np.sum(g_x * (s_g[None, :] * z_pre), axis=0) + g_ld * float(bsz)
        g_global_log_scale = g_log_s_g * (1.0 - t_g * t_g)
        g_z = g_x * s_g[None, :]

        # Backprop from finest level (0) to coarsest level (L-1)
        level_grads: list[dict[str, dict[str, np.ndarray]] | None] = [None] * len(self.levels)
        for lc in reversed(cache["level_caches"]):
            l_idx = lc["l_idx"]
            lv = self.levels[l_idx]
            ln = self.level_nets[l_idx]

            g_c_out = g_z[:, lv["coarse_idx"]]
            g_f = g_z[:, lv["fine_idx"]]

            # Coarse lifting: c_out = shift_c + s_c * c
            g_shift_c = g_c_out
            g_log_s_c = g_c_out * (lc["s_c"] * lc["c"]) + g_ld
            g_c = g_c_out * lc["s_c"]
            g_f_from_c, grads_c = _net_bwd_np(ln["coarse"], lc["cache_c"], g_shift_c, g_log_s_c)
            g_f = g_f + g_f_from_c

            # Fine coupling: f = c @ a_lin.T + shift_f + e_f @ l_ff_inv_t.T
            g_shift_f = g_f
            g_e_f = g_f @ lv["l_ff_inv_t"]
            g_log_s_f = g_e_f * lc["e_f"] + g_ld
            g_c = g_c + g_f @ lv["a_lin"]
            g_c_from_f, grads_f = _net_bwd_np(ln["fine"], lc["cache_f"], g_shift_f, g_log_s_f)
            g_c = g_c + g_c_from_f

            level_grads[l_idx] = {"fine": grads_f, "coarse": grads_c}
            g_z = g_c

        # Backprop through top level: z = z_top @ l_top_inv_t.T
        g_z_top = g_z @ self.l_top_inv_t
        g_top_shift = np.sum(g_z_top, axis=0)
        g_log_s_top = np.sum(g_z_top * (cache["s_top"][None, :] * cache["u_top"]), axis=0) + g_ld * float(bsz)
        g_top_log_scale = g_log_s_top * (1.0 - cache["t_top"] * cache["t_top"])

        flat_grads: list[np.ndarray] = [
            g_top_shift,
            g_top_log_scale,
            g_global_shift,
            g_global_log_scale,
        ]
        for lg in level_grads:
            assert lg is not None
            for key in ("fine", "coarse"):
                gd = lg[key]
                for pname in ("W_lin", "W1", "b1", "W2", "b_out"):
                    flat_grads.append(gd[pname])
        return flat_grads

    def inverse(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact closed-form inverse: x (B, dim) -> (u, log|det du/dx|)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        bsz = x.shape[0]
        log_det_inv = np.zeros((bsz,), dtype=np.float64)

        log_s_g = _LOG_SCALE_CAP * np.tanh(self.global_log_scale / _LOG_SCALE_CAP)
        z = (x - self.mu[None, :] - self.global_shift[None, :]) * np.exp(-log_s_g)[None, :]
        log_det_inv -= float(np.sum(log_s_g))

        u_fines: list[np.ndarray] = []
        for l_idx, lv in enumerate(self.levels):
            ln = self.level_nets[l_idx]
            c_out = z[:, lv["coarse_idx"]]
            f = z[:, lv["fine_idx"]]

            shift_c, log_s_c, _ = _net_fwd_np(ln["coarse"], f, lv["d_c"])
            c = (c_out - shift_c) * np.exp(-log_s_c)
            log_det_inv -= np.sum(log_s_c, axis=1)

            shift_f, log_s_f, _ = _net_fwd_np(ln["fine"], c, lv["d_f"])
            resid_f = f - c @ lv["a_lin"].T - shift_f
            u_f = (resid_f @ lv["l_ff"]) * np.exp(-log_s_f)
            log_det_inv += lv["log_det_lff"] - np.sum(log_s_f, axis=1)

            u_fines.append(u_f)
            z = c

        log_s_top = _LOG_SCALE_CAP * np.tanh(self.top_log_scale / _LOG_SCALE_CAP)
        z_top = z @ self.l_top
        u_top = (z_top - self.top_shift[None, :]) * np.exp(-log_s_top)[None, :]
        log_det_inv += self.log_det_ltop - float(np.sum(log_s_top))

        u = np.concatenate(u_fines + [u_top], axis=1)
        return u, log_det_inv


# ---------------------------------------------------------------------------
# 4. Multivariate Student-t / Gaussian base
# ---------------------------------------------------------------------------


def _sample_mvt(rng: np.random.Generator, n: int, dim: int, nu: float | None) -> np.ndarray:
    """Antithetic draws from N(0, I_d) if nu is None, else multivariate Student-t(nu, 0, I_d)."""
    half = (n + 1) // 2
    z = rng.standard_normal((half, dim)).astype(np.float64)
    if nu is not None:
        chi2 = rng.chisquare(nu, size=(half, 1)).astype(np.float64)
        z = z / np.sqrt(chi2 / nu)
    anti = np.stack([z, -z], axis=1).reshape(2 * half, dim)[:n]
    return anti


def _mvt_log_prob(u: np.ndarray, nu: float | None) -> np.ndarray:
    u = np.atleast_2d(np.asarray(u, dtype=np.float64))
    d = u.shape[1]
    r2 = np.sum(u ** 2, axis=1)
    if nu is None:
        return -0.5 * (d * np.log(2.0 * np.pi) + r2)
    const = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu) - 0.5 * d * np.log(nu * np.pi))
    return const - 0.5 * (nu + d) * np.log1p(r2 / nu)


# ---------------------------------------------------------------------------
# 5. Public API
# ---------------------------------------------------------------------------


def rg_importance_sample(
    target: CountedTarget,
    dim: int,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Multi-scale nonlinear RG posterior flow with exact normalized ``log_q``."""
    rng = np.random.default_rng(seed)
    dim = int(dim)

    vmap_vag = jax.jit(jax.vmap(target.value_and_grad))

    # 1. Local center and counted finite-difference precision + quadraticity (single vmap_vag JIT)
    mu = _find_center(vmap_vag, dim, n_steps=25, lr=0.18)
    precision, is_quad = _estimate_precision_and_quad_fd(mu, dim, vmap_vag, rng)

    # 2. Multi-scale RG Schur-complement hierarchy across all L = ceil(log2(d)) levels
    init_prec = precision if is_quad else _spd_floor(precision, floor_abs=0.05, cap=2.5)
    levels, l_top = _build_rg_schur_hierarchy(init_prec)
    flow = MultiscaleRGFlow(levels, l_top, mu, dim, rng)

    # 3. For non-Gaussian targets, train all multi-scale nonlinear RG couplings by reverse-KL
    if not is_quad:
        n_steps = 96
        batch_size = 32
        half = batch_size // 2
        base_lr = 0.032
        params = flow._param_refs()
        m_state = [np.zeros_like(p) for p in params]
        v_state = [np.zeros_like(p) for p in params]

        for step in range(n_steps):
            u_half = rng.standard_normal((half, dim)).astype(np.float64)
            u_batch = np.concatenate([u_half, -u_half], axis=0)
            x_batch, _, cache = flow.forward(u_batch, need_cache=True)
            _, g_batch_j = vmap_vag(jnp.asarray(x_batch, dtype=jnp.float64))
            g_batch = np.asarray(g_batch_j, dtype=np.float64)

            assert cache is not None
            grads = flow.backward_kl(cache, g_batch)

            # Sanitize and clip global gradient norm
            gnorm_sq = 0.0
            for idx, g in enumerate(grads):
                g_clean = np.where(np.isfinite(g), g, 0.0)
                grads[idx] = g_clean
                gnorm_sq += float(np.sum(g_clean * g_clean))
            gnorm = np.sqrt(gnorm_sq + 1e-12)
            clip_scale = min(1.0, 10.0 / gnorm)

            t = step + 1
            lr_t = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / float(n_steps))))
            bc1 = 1.0 - 0.9 ** t
            bc2 = 1.0 - 0.999 ** t

            for p, m, v, g in zip(params, m_state, v_state, grads):
                gs = g * clip_scale
                m *= 0.9
                m += 0.1 * gs
                v *= 0.999
                v += 0.001 * (gs * gs)
                p -= lr_t * (m / bc1) / (np.sqrt(v / bc2) + 1e-8)

    # 4. Exact importance sampling from the trained multi-scale RG flow
    nu = None if is_quad else 14.0
    u_samples = _sample_mvt(rng, n_samples, dim, nu=nu)
    samples, _, _ = flow.forward(u_samples, need_cache=False)

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        u_inv, log_det_inv = flow.inverse(x)
        return _mvt_log_prob(u_inv, nu=nu) + log_det_inv

    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
