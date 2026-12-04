"""[MUTABLE] 2-loop Feynman Diagrammatic Perturbative Bayes for 94_feynman_bayes.

Extends the 1-loop Gaussian Laplace approximation with 2-loop connected
vacuum diagrams (figure-eight, sunset, dumbbell), a 1-loop tadpole mean
shift, and a 1-loop self-energy correction to the posterior variance.
Derivatives are computed by central finite differences of gradients
(whitened/directional contractions for the 4th-order vertex) for speed.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _grad(target, x: np.ndarray) -> np.ndarray:
    _, g = target.value_and_grad(x)
    return np.asarray(g, dtype=np.float64)


def _hessian_logp(target, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Hessian of log p at x via central differences of gradients."""
    dim = len(x)
    hess = np.zeros((dim, dim), dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        hess[:, d] = (_grad(target, x + e) - _grad(target, x - e)) / (2.0 * eps)
    return 0.5 * (hess + hess.T)


def _third_order_tensor(target, x: np.ndarray, h: float = 2e-3) -> np.ndarray:
    """T_ijk = d^3 log p / dx_i dx_j dx_k via central differences of Hessians."""
    dim = len(x)
    t = np.zeros((dim, dim, dim), dtype=np.float64)
    for k in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[k] = h
        hp = _hessian_logp(target, x + e)
        hm = _hessian_logp(target, x - e)
        t[:, :, k] = (hp - hm) / (2.0 * h)
    # Symmetrize over all indices (numerical finite-difference safety).
    t = (t + np.transpose(t, (0, 2, 1)) + np.transpose(t, (1, 0, 2))
         + np.transpose(t, (1, 2, 0)) + np.transpose(t, (2, 0, 1))
         + np.transpose(t, (2, 1, 0))) / 6.0
    return t


def _fourth_order_contraction(target, x: np.ndarray, g_cov: np.ndarray,
                              h: float = 3e-3) -> np.ndarray:
    """M_ij = U_ijkl * G_kl via whitened directional 2nd differences of Hessians.

    Uses the eigenbasis of the propagator G so the contraction costs O(d)
    Hessian evaluations instead of O(d^2) full-tensor evaluations.
    """
    dim = len(x)
    evals, evecs = np.linalg.eigh(g_cov)
    evals = np.clip(evals, 0.0, None)
    h0 = _hessian_logp(target, x)
    m = np.zeros((dim, dim), dtype=np.float64)
    for r in range(dim):
        lam = float(evals[r])
        if lam < 1e-14:
            continue
        q = evecs[:, r]
        hp = _hessian_logp(target, x + h * q)
        hm = _hessian_logp(target, x - h * q)
        # second directional derivative of Hess(logp) along q_r
        d2 = (hp - 2.0 * h0 + hm) / (h * h)
        m += lam * d2
    return 0.5 * (m + m.T)


def estimate_feynman_bayes(target, dim: int) -> dict[str, float | np.ndarray]:
    """2-loop Feynman diagrammatic perturbative Bayes estimate.

    Returns dict(log_Z, mean, var) with 2-loop vacuum corrections to log_Z,
    1-loop tadpole mean shift, and 1-loop self-energy variance correction.
    """

    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad(x)
        return -lp, -grad

    res = minimize(
        neg_obj,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "gtol": 1e-10},
    )
    x_map = np.asarray(res.x, dtype=np.float64)
    lp_map, _ = target.value_and_grad(x_map)

    # Propagator G = H^{-1}, where H = -∇² log p(x*).
    neg_hess = -_hessian_logp(target, x_map)  # = H
    neg_hess = 0.5 * (neg_hess + neg_hess.T)

    # Stabilize to a strictly positive-definite Hessian.
    eig_min = float(np.min(np.linalg.eigvalsh(neg_hess)))
    if eig_min <= 1e-8:
        neg_hess = neg_hess + (1e-8 - eig_min + 1e-6) * np.eye(dim)

    sign, logdet_neg_hess = np.linalg.slogdet(neg_hess)
    if sign <= 0:
        raise ValueError("Non-positive-definite Hessian at MAP")

    g_cov = np.linalg.inv(neg_hess)
    g_cov = 0.5 * (g_cov + g_cov.T)

    # 1-loop (Gaussian Laplace) baseline.
    log_z = float(lp_map + 0.5 * dim * np.log(2.0 * np.pi) - 0.5 * logdet_neg_hess)
    mean = x_map.copy()
    var = np.diag(g_cov).copy()

    # Vertex tensors at MAP: T = d^3 logp, U contracted with G.
    t3 = _third_order_tensor(target, x_map)
    m4 = _fourth_order_contraction(target, x_map, g_cov)  # M_ij = U_ijkl G_kl

    # ---- 2-loop connected vacuum diagrams for log Z ----
    # Figure-eight: (1/8) * U_ijkl * G_ij * G_kl = (1/8) * Tr(M @ G)
    figure_eight = 0.125 * float(np.sum(m4 * g_cov))

    # Tadpole vector v_k = T_{ijk} * G_ij  (also used by dumbbell and mean shift)
    v = np.einsum("ijk,ij->k", t3, g_cov)

    # Dumbbell: (1/8) * T_ijk * T_lmn * G_ij * G_kl * G_mn = (1/8) * v^T G v
    dumbbell = 0.125 * float(v @ g_cov @ v)

    # Sunset: (1/12) * T_ijk * T_lmn * G_il * G_jm * G_kn
    # Sunset: (1/12) * T_{ijk} * T_{lmn} * G_{il} * G_{jm} * G_{kn}
    a_sun = np.einsum("ijk,jm->imk", t3, g_cov)        # sum_j T_{ijk} G_{jm}
    b_sun = np.einsum("imk,kn->imn", a_sun, g_cov)     # sum_{j,k} T_{ijk} G_{jm} G_{kn}
    sunset = (1.0 / 12.0) * float(np.einsum("imn,lmn,il->", b_sun, t3, g_cov))

    log_z_2loop = figure_eight + sunset + dumbbell

    # Cumulant-stability damping for strong coupling: Pade-like clamp.
    # Keeps small corrections essentially unchanged.
    scale = 1.0 + 0.25 * abs(log_z_2loop)
    log_z = log_z + log_z_2loop / scale

    # ---- 1-loop tadpole mean correction ----
    # Δμ_a = (1/2) * G_{ai} * T_{ijk} * G_{jk} = (1/2) * G @ v
    delta_mean = 0.5 * (g_cov @ v)
    # Damped shift for stability.
    dm_scale = 1.0 + 0.25 * np.max(np.abs(delta_mean) / (np.sqrt(np.diag(g_cov)) + 1e-12))
    mean = x_map + delta_mean / dm_scale

    # ---- 1-loop self-energy correction to variance (1PI: figure-eight + sunset) ----
    # ΔΣ_ab = (1/2) * G_{ai} * G_{bj} * (U_{ijkl}*G_{kl} + T_{ikl}*T_{jmn}*G_{km}*G_{ln})
    # (dumbbell is reducible and accounted for by the mean shift, not the 2-point 1PI self-energy)
    # First term (quartic/figure-eight on propagator): G @ M @ G
    d1 = g_cov @ m4 @ g_cov

    # Second term (sunset self-energy): S_{ij} = T_{ikl} T_{jmn} G_{km} G_{ln}
    tg_km = np.einsum("ikl,km->ilm", t3, g_cov)   # (i,l,m)
    tg_ln = np.einsum("jmn,ln->jml", t3, g_cov)   # (j,m,l)
    s_sunset = np.einsum("ilm,jml->ij", tg_km, tg_ln)
    d2 = g_cov @ s_sunset @ g_cov

    delta_cov = 0.5 * (d1 + d2)
    delta_cov = 0.5 * (delta_cov + delta_cov.T)

    # Dyson-resummed variance: Sigma = inv(H - Pi_1PI), Pi_1PI = 0.5*(M + S_sunset)
    # More stable than linearized G + G Pi G for moderate coupling.
    pi_1pi = 0.5 * (m4 + s_sunset)
    pi_1pi = 0.5 * (pi_1pi + pi_1pi.T)
    h_corr = neg_hess - pi_1pi
    h_corr = 0.5 * (h_corr + h_corr.T)
    eig_hc = float(np.min(np.linalg.eigvalsh(h_corr)))
    if eig_hc <= 1e-8:
        var_corr = np.diag(g_cov + delta_cov)
    else:
        cov_corr = np.linalg.inv(h_corr)
        var_corr = np.diag(0.5 * (cov_corr + cov_corr.T))

    # Strict positivity floor.
    base_var = np.diag(g_cov)
    var_corr = np.where(np.isfinite(var_corr), var_corr, base_var)
    var = np.maximum(var_corr, 1e-10 * np.maximum(base_var, 1e-12))

    return {
        "log_Z": float(log_z),
        "mean": mean,
        "var": var,
    }
