"""Stage 2: score-space Fermi-sea scout, KSD simplex cubature and affine-score split."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc
from scipy.stats import t as student_t

from core import SubspaceDecomposition


@dataclass
class ScoutConfig:
    n_lbfgs: int = 12
    lbfgs_memory: int = 6
    gamma_tilt: float = 0.25
    eta: float = 1.0
    beta: float = 0.5
    n_landmarks: int | None = None  # default min(256, max(64, 4d))
    second_wave: bool = True
    qp_steps: int = 400
    max_active: int = 24
    full_active_below: int = 12
    trace_frac: float = 0.99
    reg_uniform_mix: float = 0.5  # regression weights: mix of KSD and uniform (KSD weights are sparse)
    # Above full_active_below, anchor the affine score at the best scouted point with an
    # exact Hessian (d HVPs) instead of a d^2-parameter regression on correlated paths.
    hessian_anchor: bool = True


class Meter:
    """Counts gradient equivalents of the original target."""

    def __init__(self, unit_cost: int = 1):
        self.unit = unit_cost
        self.n = 0
        self.by_stage: dict[str, int] = {}

    def add(self, n_calls: int, stage: str, unit: int | None = None):
        c = int(n_calls) * (self.unit if unit is None else unit)
        self.n += c
        self.by_stage[stage] = self.by_stage.get(stage, 0) + c


def value_and_grad_batch(log_prob_u):
    vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob_u)))

    def f(U):
        U = np.asarray(U)
        n = U.shape[0]
        n_pad = max(64, 1 << int(np.ceil(np.log2(max(n, 1)))))  # bucketed shapes: few recompiles
        Up = np.concatenate([U, np.repeat(U[:1], n_pad - n, axis=0)]) if n_pad > n else U
        lp, g = vg(jnp.asarray(Up))
        lp, g = lp[:n], g[:n]
        lp = jnp.where(jnp.isfinite(lp) & jnp.all(jnp.isfinite(g), axis=1), lp, -jnp.inf)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        return np.asarray(lp), np.asarray(g)

    return f


# ----------------------------------------------------------------------------- 4.1 seeding + L-BFGS paths


def lbfgs_paths(vg, seeds, n_steps, memory):
    """Batched damped L-BFGS ascent; returns every evaluated iterate."""
    M, d = seeds.shape
    x = seeds.copy()
    f, g = vg(x)
    pool_x, pool_f, pool_g = [x.copy()], [f.copy()], [g.copy()]
    S = np.zeros((M, memory, d))
    Y = np.zeros((M, memory, d))
    n_mem = np.zeros(M, dtype=int)
    radius = np.full(M, 1.0)
    for _ in range(n_steps):
        q = -g.copy()  # minimise -log p: gradient of objective is -g
        alpha = np.zeros((M, memory))
        for k in range(memory - 1, -1, -1):
            s, y = S[:, k], Y[:, k]
            sy = np.sum(s * y, 1)
            rho = np.where(sy > 1e-12, 1.0 / np.maximum(sy, 1e-12), 0.0)
            alpha[:, k] = rho * np.sum(s * q, 1)
            q = q - alpha[:, k : k + 1] * y
        sy_last = np.sum(S[:, -1] * Y[:, -1], 1)
        yy_last = np.sum(Y[:, -1] ** 2, 1)
        gamma = np.where((n_mem > 0) & (sy_last > 1e-12), sy_last / np.maximum(yy_last, 1e-300), 1.0)
        r = gamma[:, None] * q
        for k in range(memory):
            s, y = S[:, k], Y[:, k]
            sy = np.sum(s * y, 1)
            rho = np.where(sy > 1e-12, 1.0 / np.maximum(sy, 1e-12), 0.0)
            b = rho * np.sum(y * r, 1)
            r = r + s * (alpha[:, k] - b)[:, None]
        step = -r
        nrm = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, radius / np.maximum(nrm, 1e-300))[:, None]
        x_new = x + step
        f_new, g_new = vg(x_new)
        pool_x.append(x_new.copy()), pool_f.append(f_new.copy()), pool_g.append(g_new.copy())
        ok = np.isfinite(f_new) & (f_new >= f - 1e-12)
        s_new, y_new = x_new - x, -(g_new - g)
        curv = np.sum(s_new * y_new, 1) > 1e-10
        upd = ok & curv
        S[upd] = np.roll(S[upd], -1, axis=1)
        Y[upd] = np.roll(Y[upd], -1, axis=1)
        S[upd, -1], Y[upd, -1] = s_new[upd], y_new[upd]
        n_mem[upd] += 1
        x = np.where(ok[:, None], x_new, x)
        f = np.where(ok, f_new, f)
        g = np.where(ok[:, None], g_new, g)
        radius = np.where(ok, np.minimum(radius * 2.0, 1e3), radius * 0.25)
    return np.concatenate(pool_x), np.concatenate(pool_f), np.concatenate(pool_g), (x, f)


# ----------------------------------------------------------------------------- 4.2 exclusion kernel


def _tilt_scores(lp, g, sig, gamma, l_max):
    w_tilt = np.clip(np.exp(gamma * (lp - l_max)), 1e-6, None)
    s_sig = g * np.sqrt(sig)[None, :]
    s_t = s_sig / np.sqrt(1.0 + np.sum(g * g * sig[None, :], 1))[:, None]
    return w_tilt, s_t


def excl_column(X, w_tilt, s_t, sig, c0, beta, eta, j):
    diff = X - X[j][None, :]
    r2 = np.sum(diff * diff / sig[None, :], 1)
    imq = (c0**2 + r2) ** (-beta)
    return w_tilt * w_tilt[j] * imq * (1.0 + eta * s_t @ s_t[j])


def pivoted_cholesky(X, w_tilt, s_t, sig, n_piv, c0, beta, eta, tol=1e-10, fixed=()):
    n = X.shape[0]
    diag = w_tilt**2 * c0 ** (-2 * beta) * (1.0 + eta * np.sum(s_t**2, 1))
    L = np.zeros((n, n_piv))
    piv = []
    for m in range(n_piv):
        p = fixed[m] if m < len(fixed) else int(np.argmax(diag))
        if diag[p] < tol:
            break
        col = excl_column(X, w_tilt, s_t, sig, c0, beta, eta, p)
        L[:, m] = (col - L[:, :m] @ L[p, :m]) / np.sqrt(diag[p])
        diag = np.maximum(0.0, diag - L[:, m] ** 2)
        diag[p] = 0.0
        piv.append(p)
    return np.asarray(piv, dtype=int)


# ----------------------------------------------------------------------------- 4.3 Stein kernel + QP


def stein_kernel(X, S, sig, c0, beta=0.5):
    """Preconditioned IMQ Langevin-Stein kernel matrix (N, N)."""
    X = jnp.asarray(X)
    S = jnp.asarray(S)
    sig = jnp.asarray(sig)
    d = X.shape[1]
    delta = X[:, None, :] - X[None, :, :]
    r2 = jnp.sum(delta**2 / sig, -1)
    q = c0**2 + r2
    ss = (S * sig) @ S.T
    cross = jnp.einsum("id,ijd->ij", S, delta) - jnp.einsum("jd,ijd->ij", S, delta)
    K = ss * q ** (-beta) + 2 * beta * q ** (-beta - 1) * cross + 2 * beta * d * q ** (-beta - 1)
    K = K - 4 * beta * (beta + 1) * r2 * q ** (-beta - 2)
    return np.asarray(K)


def _proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.arange(1, v.size + 1)
    cond = u - (css - 1.0) / k > 0
    rho = k[cond][-1]
    tau = (css[cond][-1] - 1.0) / rho
    return np.maximum(v - tau, 0.0)


def ksd_simplex_weights(K, steps=400):
    """min_w w^T K w on the simplex with FISTA + Euclidean projection."""
    n = K.shape[0]
    K = 0.5 * (K + K.T)
    L = max(2.0 * np.linalg.eigvalsh(K)[-1], 1e-12)
    w = np.full(n, 1.0 / n)
    z, t = w.copy(), 1.0
    for _ in range(steps):
        w_new = _proj_simplex(z - (2.0 * K @ z) / L)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = w_new + ((t - 1) / t_new) * (w_new - w)
        w, t = w_new, t_new
    return w, float(w @ K @ w)


# ----------------------------------------------------------------------------- 4.4 affine-score split


def psd_clip(J, lam_min=1e-4):
    J = 0.5 * (J + J.T)
    ev, U = np.linalg.eigh(J)
    lam = max(lam_min, lam_min * ev.max()) if ev.max() > 0 else lam_min
    return (U * np.maximum(ev, lam)) @ U.T


def affine_score_fit(X, S, w, ridge=1e-6):
    """Weighted ridge regression -s(u) ~ J u - b."""
    n, d = X.shape
    A = np.column_stack([X, np.ones(n)])
    W = w / w.sum()
    G = (A * W[:, None]).T @ A
    reg = ridge * np.trace(G) / (d + 1) * np.eye(d + 1)
    coef = np.linalg.solve(G + reg, (A * W[:, None]).T @ (-S))  # (d+1, d)
    J = psd_clip(coef[:d].T)
    b = -coef[d]
    return J, b


def split_subspace(X, S, w, J, b, cfg: ScoutConfig, sig):
    d = X.shape[1]
    resid = S - (b[None, :] - X @ J.T)
    # residuals in the Sigma-whitened metric so units match across coordinates
    rs = resid * np.sqrt(sig)[None, :]
    Mact = (rs * w[:, None]).T @ rs
    ev, U = np.linalg.eigh(Mact)
    ev, U = ev[::-1], U[:, ::-1]
    if d <= cfg.full_active_below:
        d_act = d
    else:
        frac = np.cumsum(np.maximum(ev, 0)) / max(np.sum(np.maximum(ev, 0)), 1e-300)
        d_act = int(min(cfg.max_active, np.searchsorted(frac, cfg.trace_frac) + 1))
        d_act = max(d_act, 1)
    # map whitened directions back to an orthonormal basis of u-space
    # residuals are covectors: r in span(V_par) means D r in span(D V_par), so undo with D^{-1}
    Vw = U[:, :d_act] / np.sqrt(sig)[:, None]
    V_par, _ = np.linalg.qr(Vw)
    if d_act < d:
        Qfull, _ = np.linalg.qr(np.column_stack([V_par, np.eye(d)]))
        V_perp = Qfull[:, d_act:d]
    else:
        V_perp = np.zeros((d, 0))
    return V_par, V_perp, ev


def refit_complement(X, S, w, J, m_lin, V_par, V_perp, ridge=1e-8):
    """Re-estimate the Gaussian complement from the projected scores alone.

    ``V_perp^T s(u)`` is exactly affine when the split is right, so regressing it on
    ``u`` identifies the complement precision and its coupling to ``v_par`` without
    the non-Gaussian rows that the symmetrised full fit mixes in.
    """
    n, d = X.shape
    A = np.column_stack([X, np.ones(n)])
    W = w / w.sum()
    Gm = (A * W[:, None]).T @ A
    Gm += ridge * np.trace(Gm) / (d + 1) * np.eye(d + 1)
    coef = np.linalg.solve(Gm, (A * W[:, None]).T @ (S @ V_perp))  # (d+1, d_perp)
    K = -coef[:d].T  # V_perp^T s ~ c - K u
    c = coef[d]
    P_pp = psd_clip(K @ V_perp)
    P_pa = K @ V_par  # (d_perp, d_act)
    J_aa = V_par.T @ J @ V_par
    # keep the joint precision SPD: the active block must dominate the coupling
    schur = J_aa - P_pa.T @ np.linalg.solve(P_pp, P_pa)
    ev = np.linalg.eigvalsh(0.5 * (schur + schur.T))
    floor = 1e-3 * max(ev.max(), np.linalg.eigvalsh(P_pp).max() * 1e-3)
    if ev.min() < floor:
        J_aa = J_aa + (floor - ev.min()) * np.eye(J_aa.shape[0])
    Vf = np.column_stack([V_par, V_perp])
    J_rot = np.block([[J_aa, P_pa.T], [P_pa, P_pp]])
    J_new = Vf @ J_rot @ Vf.T
    J_new = 0.5 * (J_new + J_new.T)
    m_a = V_par.T @ m_lin
    m_p = np.linalg.solve(P_pp, c - P_pa @ m_a)
    m_new = V_par @ m_a + V_perp @ m_p
    return J_new, J_new @ m_new, m_new


# ----------------------------------------------------------------------------- driver


def _relevant(F, G, d, f_best=None):
    """Mask of pool points that carry posterior information: finite, within 1000 + 50 d
    nats of the best point, and with scores far from overflow."""
    ok = np.isfinite(F) & np.all(np.isfinite(G), 1) & np.all(np.abs(G) < 1e150, 1)
    if not ok.any():
        return ok
    best = F[ok].max() if f_best is None else max(f_best, F[ok].max())
    return ok & (F >= best - (1000.0 + 50.0 * d))


def scout(log_prob_u, u0, key, meter: Meter, cfg: ScoutConfig | None = None):
    """Run Stage 2 and return (SubspaceDecomposition, info)."""
    cfg = cfg or ScoutConfig()
    u0 = np.asarray(u0, float)
    d = u0.size
    vg = value_and_grad_batch(log_prob_u)
    rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel()[-1].item())

    # 4.1 seeds: scrambled Sobol mapped through a Student-t4(0, 2^2) quantile
    m_seed = int(min(64, max(16, 2 * d)))
    sob = qmc.Sobol(d, scramble=True, seed=rng).random(m_seed)
    seeds = u0[None, :] + 2.0 * student_t.ppf(np.clip(sob, 1e-6, 1 - 1e-6), df=4)
    X, F, G, finals = lbfgs_paths(vg, seeds, cfg.n_lbfgs, cfg.lbfgs_memory)
    meter.add(X.shape[0], "scout_lbfgs")
    # Seeds in explosive regions (e.g. |phi| > 1 in ARMA(1,1)) return finite log densities
    # of -1e100 with scores near overflow; they carry no posterior information but wreck
    # every second-moment fit below. Keep points within 1000 + 50 d nats of the best.
    ok = _relevant(F, G, d)
    X, F, G = X[ok], F[ok], G[ok]
    top = F >= np.quantile(F, 0.75)
    sig = np.var(X[top], axis=0) if top.sum() > 2 else np.zeros(d)
    # Ascent paths converge, so the top quartile can collapse onto one point. Floor the
    # spread with the curvature of a preliminary affine score fit (exact for Gaussians).
    # The fit is unreliable on multimodal pools (nearly singular J0), so the floor is
    # capped by the spread of the whole scouted pool.
    J0, _ = affine_score_fit(X, G, np.ones(X.shape[0]))
    sig = np.maximum(sig, np.minimum(np.abs(np.diag(np.linalg.inv(J0))), np.var(X, axis=0)))
    sig = np.maximum(sig, 1e-6 * max(sig.mean(), 1e-12))

    n_land = cfg.n_landmarks or int(min(256, max(64, 4 * d)))
    c0 = np.sqrt(d)
    l_max = F.max()
    w_tilt, s_t = _tilt_scores(F, G, sig, cfg.gamma_tilt, l_max)
    n_first = min(n_land // 4 if cfg.second_wave else n_land, X.shape[0])
    piv = pivoted_cholesky(X, w_tilt, s_t, sig, n_first, c0, cfg.beta, cfg.eta)

    # optional second wave: 4 antithetic tangent probes per first-wave pivot
    if cfg.second_wave and piv.size > 0:
        P = []
        for p in piv:
            sdir = G[p] * np.sqrt(sig)
            for _ in range(2):
                t = rng.standard_normal(d)
                if np.linalg.norm(sdir) > 0:
                    t -= (t @ sdir) / (sdir @ sdir) * sdir  # tangent to the level set (whitened)
                t /= np.linalg.norm(t) + 1e-300
                step = np.sqrt(sig) * t
                P += [X[p] + step, X[p] - step]
        P = np.asarray(P)
        fp, gp = vg(P)
        meter.add(P.shape[0], "scout_second_wave")
        okp = _relevant(fp, gp, d, F.max())
        X = np.concatenate([X, P[okp]])
        F = np.concatenate([F, fp[okp]])
        G = np.concatenate([G, gp[okp]])
        l_max = F.max()
        w_tilt, s_t = _tilt_scores(F, G, sig, cfg.gamma_tilt, l_max)
        piv = pivoted_cholesky(X, w_tilt, s_t, sig, min(n_land, X.shape[0]), c0, cfg.beta, cfg.eta, fixed=())
    XL, FL, GL = X[piv], F[piv], G[piv]

    # 4.3 KSD simplex weights
    K = stein_kernel(XL, GL, sig, c0, cfg.beta)
    w_ksd, ksd2 = ksd_simplex_weights(K, cfg.qp_steps)

    # 4.4 affine-score regression and active-subspace split (on the whole scouted pool:
    # every evaluated score is an exact sample of the score field)
    w_reg = cfg.reg_uniform_mix / X.shape[0] * np.ones(X.shape[0])
    w_reg[piv] += (1 - cfg.reg_uniform_mix) * w_ksd
    if cfg.hessian_anchor and d > cfg.full_active_below:
        i_star = int(np.argmax(F))
        H = np.asarray(jax.jit(jax.hessian(log_prob_u))(jnp.asarray(X[i_star])))
        meter.add(d, "scout_hessian")
        J = psd_clip(-H)
        b = G[i_star] + J @ X[i_star]
    else:
        J, b = affine_score_fit(X, G, w_reg)
    V_par, V_perp, ev = split_subspace(X, G, w_reg, J, b, cfg, sig)
    m_lin = np.linalg.solve(J, b)
    d_perp = V_perp.shape[1]
    if d_perp:
        if not (cfg.hessian_anchor and d > cfg.full_active_below):
            J, b, m_lin = refit_complement(X, G, w_reg, J, m_lin, V_par, V_perp)
        prec_perp = V_perp.T @ J @ V_perp
        prec_perp = 0.5 * (prec_perp + prec_perp.T)
        chol_perp = np.linalg.cholesky(prec_perp)
    else:
        prec_perp = np.zeros((0, 0))
        chol_perp = np.zeros((0, 0))
    sd = SubspaceDecomposition(
        landmarks_u=jnp.asarray(XL),
        log_p_landmarks=jnp.asarray(FL),
        scores_landmarks=jnp.asarray(GL),
        ksd_weights=jnp.asarray(w_ksd),
        V_par=jnp.asarray(V_par),
        V_perp=jnp.asarray(V_perp),
        J_lin=jnp.asarray(J),
        b_lin=jnp.asarray(b),
        cond_prec_perp=jnp.asarray(prec_perp),
        cond_chol_perp=jnp.asarray(chol_perp),
        sigma_diag=jnp.asarray(sig),
        mean_lin=jnp.asarray(m_lin),
    )
    info = {
        "pool_size": int(X.shape[0]),
        "n_landmarks": int(piv.size),
        "ksd2_landmarks": ksd2,
        "d_act": int(V_par.shape[1]),
        "m_act_eigs": ev[: min(8, ev.size)].tolist(),
        "pool": (X, F, G),
        "finals": finals,
    }
    return sd, info
