"""[MUTABLE] 2-loop 2PI Feynman Diagrammatic Perturbative Bayes for 94_feynman_bayes.

Extends the 1-loop Gaussian Laplace approximation using the 2-Particle-Irreducible
(2PI / Cornwall-Jackiw-Tomboulis) effective action:
1. Solves the 1-loop Dyson-Schwinger gap equations (Hartree-Fock self-consistent
   propagator G^{-1} = H(mu) - 0.5 * M(mu, G) and tadpole cancellation
   grad log p(mu) + 0.5 * T(mu):G = 0), resumming all figure-eight (daisy)
   and tadpole (lollipop) diagrams to all orders.
2. Adds the 2-loop 2PI sunset vacuum diagram (and any residual dumbbell) with
   extensive per-eigenmode damping for log_Z.
3. Adds the 1PI sunset and residual tadpole-on-propagator self-energies via
   Dyson resummation for the posterior variance.

Derivatives are computed by central finite differences of gradients
(whitened directional 2nd differences for the 4th-order contraction M_ij = U_ijkl G_kl).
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
    t = (
        t
        + np.transpose(t, (0, 2, 1))
        + np.transpose(t, (1, 0, 2))
        + np.transpose(t, (1, 2, 0))
        + np.transpose(t, (2, 0, 1))
        + np.transpose(t, (2, 1, 0))
    ) / 6.0
    return t


def _fourth_order_contraction(
    target,
    x: np.ndarray,
    g_cov: np.ndarray,
    h0: np.ndarray | None = None,
    h: float = 3e-3,
) -> np.ndarray:
    """M_ij = U_ijkl * G_kl via whitened directional 2nd differences of Hessians.

    Uses the eigenbasis of the propagator G so the contraction costs O(d)
    Hessian evaluations instead of O(d^2) full-tensor evaluations.
    """
    dim = len(x)
    evals, evecs = np.linalg.eigh(g_cov)
    evals = np.clip(evals, 0.0, None)
    if h0 is None:
        h0 = _hessian_logp(target, x)
    m = np.zeros((dim, dim), dtype=np.float64)
    for r in range(dim):
        lam = float(evals[r])
        if lam < 1e-14:
            continue
        q = evecs[:, r]
        hp = _hessian_logp(target, x + h * q)
        hm = _hessian_logp(target, x - h * q)
        d2 = (hp - 2.0 * h0 + hm) / (h * h)
        m += lam * d2
    return 0.5 * (m + m.T)


def _stabilize_pd(mat: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Symmetrize and shift a matrix to be strictly positive definite."""
    sym = 0.5 * (mat + mat.T)
    eig_min = float(np.min(np.linalg.eigvalsh(sym)))
    if eig_min <= floor:
        sym = sym + (floor - eig_min + 1e-6) * np.eye(sym.shape[0])
    return sym


def estimate_feynman_bayes(target, dim: int) -> dict[str, float | np.ndarray]:
    """2-loop 2PI Feynman diagrammatic perturbative Bayes estimate.

    Returns dict(log_Z, mean, var) using self-consistent Dyson-Schwinger
    resummation of figure-eight and tadpole diagrams plus 2-loop sunset
    vacuum and 1PI self-energy corrections.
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
    mu = np.asarray(res.x, dtype=np.float64)

    # Initial 1-loop Laplace propagator at MAP.
    h_map = _hessian_logp(target, mu)
    neg_hess = _stabilize_pd(-h_map)
    g_cov = np.linalg.inv(neg_hess)
    g_cov = 0.5 * (g_cov + g_cov.T)

    # ---- 1-loop 2PI Dyson-Schwinger (Hartree-Fock + tadpole cancellation) ----
    # Fixed-point equations:
    #   G^{-1} = -Hess log p(mu) - 0.5 * M(mu, G)
    #   grad log p(mu) + 0.5 * T(mu):G = 0
    for _ in range(4):
        _, g = target.value_and_grad(mu)
        h_cur = _hessian_logp(target, mu)
        neg_h = -h_cur
        t3 = _third_order_tensor(target, mu)
        m4 = _fourth_order_contraction(target, mu, g_cov, h0=h_cur)

        h_eff = _stabilize_pd(neg_h - 0.5 * m4)
        g_new = np.linalg.inv(h_eff)
        g_new = 0.5 * (g_new + g_new.T)

        v = np.einsum("ijk,ij->k", t3, g_new)
        residual = g + 0.5 * v
        step = g_new @ residual

        # Extensive per-mode step damping to prevent overshoot on stiff targets.
        g_evals, g_evecs = np.linalg.eigh(g_new)
        g_evals = np.clip(g_evals, 1e-12, None)
        s_proj = g_evecs.T @ step
        s_norm = np.abs(s_proj) / np.sqrt(g_evals)
        s_damped = g_evecs @ (s_proj / np.maximum(1.0, s_norm))

        mu = mu + s_damped
        g_cov = g_new
        if float(np.max(s_norm)) < 1e-4:
            break

    # Final evaluation of vertices and self-consistent propagator at converged mu.
    lp_mu, g_mu = target.value_and_grad(mu)
    h_mu = _hessian_logp(target, mu)
    neg_h = -h_mu
    t3 = _third_order_tensor(target, mu)
    m4 = _fourth_order_contraction(target, mu, g_cov, h0=h_mu)

    h_eff = _stabilize_pd(neg_h - 0.5 * m4)
    g_cov = np.linalg.inv(h_eff)
    g_cov = 0.5 * (g_cov + g_cov.T)

    sign, logdet_g = np.linalg.slogdet(g_cov)
    if sign <= 0:
        raise ValueError("Non-positive-definite self-consistent propagator")

    # 2PI 1-loop + resummed figure-eight + resummed tadpole log_Z:
    # E_q[log p] + H(q) where q = N(mu, G).
    log_z_2pi = float(
        lp_mu
        - 0.5 * float(np.sum(neg_h * g_cov))
        + 0.125 * float(np.sum(m4 * g_cov))
        + 0.5 * dim * (1.0 + np.log(2.0 * np.pi))
        + 0.5 * logdet_g
    )

    # Residual tadpole vector r = grad log p(mu) + 0.5 * T(mu):G (zero at convergence).
    v = np.einsum("ijk,ij->k", t3, g_cov)
    r_tad = g_mu + 0.5 * v

    # ---- 2-loop 2PI sunset diagram + residual dumbbell (extensive per-mode damping) ----
    tg_km = np.einsum("ikl,km->ilm", t3, g_cov)
    tg_ln = np.einsum("jmn,ln->jml", t3, g_cov)
    s_sunset = np.einsum("ilm,jml->ij", tg_km, tg_ln)
    s_sunset = 0.5 * (s_sunset + s_sunset.T)

    g_evals, g_evecs = np.linalg.eigh(g_cov)
    g_evals = np.clip(g_evals, 0.0, None)
    s_diag = np.einsum("ir,ij,jr->r", g_evecs, s_sunset, g_evecs)
    r_proj = g_evecs.T @ r_tad

    mode_2loop = (1.0 / 12.0) * g_evals * s_diag + 0.5 * g_evals * (r_proj ** 2)
    mode_scale = 1.0 + 0.25 * np.abs(mode_2loop)
    log_z = log_z_2pi + float(np.sum(mode_2loop / mode_scale))

    # Mean: converged 2PI mean plus damped residual tadpole shift.
    delta_mean = g_cov @ r_tad
    dm_proj = g_evecs.T @ delta_mean
    dm_norm = np.abs(dm_proj) / (np.sqrt(g_evals) + 1e-12)
    mean = mu + g_evecs @ (dm_proj / (1.0 + 0.25 * dm_norm))

    # ---- 1PI self-energy correction to variance ----
    # H_eff already includes -0.5 * M (figure-eight).
    # Add remaining 1PI diagrams: sunset (0.5 * S_sunset) and residual
    # tadpole-on-propagator / lollipop (T_{ijk} * (G r)_k).
    t_tad = np.einsum("ijk,k->ij", t3, g_cov @ r_tad)
    t_tad = 0.5 * (t_tad + t_tad.T)
    pi_rem = 0.5 * s_sunset + t_tad
    pi_rem = 0.5 * (pi_rem + pi_rem.T)

    h_corr = 0.5 * ((h_eff - pi_rem) + (h_eff - pi_rem).T)
    eig_hc = float(np.min(np.linalg.eigvalsh(h_corr)))
    if eig_hc <= 1e-8:
        var_corr = np.diag(g_cov + g_cov @ pi_rem @ g_cov)
    else:
        cov_corr = np.linalg.inv(h_corr)
        var_corr = np.diag(0.5 * (cov_corr + cov_corr.T))

    base_var = np.diag(g_cov)
    var_corr = np.where(np.isfinite(var_corr), var_corr, base_var)
    var = np.maximum(var_corr, 1e-10 * np.maximum(base_var, 1e-12))

    return {
        "log_Z": float(log_z),
        "mean": mean,
        "var": var,
    }
