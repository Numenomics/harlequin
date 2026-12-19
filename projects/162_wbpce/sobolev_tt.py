"""Stage 3: L2(R)-orthonormal Sobolev Born Tensor-Train on the active subspace.

Basis: phi_m(v) = P~_m(xi(v)) sqrt(xi'(v)) with xi = x / sqrt(1 + x^2),
x = (v - c) / s and orthonormal Legendre P~_m. The phi_m are orthonormal on the
whole real line, so with right-orthogonal cores Z = int psi^2 = ||G_1||_F^2
exactly, and |phi_m(v)|^2 ~ |v|^-3 gives algebraic tails.

The amplitude psi ~ sqrt(p) is fitted by ALS on values plus directional derivatives
(Sobolev least squares); every core update is a closed-form ridge solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as npleg

from core import BornTTProposal, SubspaceDecomposition


@dataclass
class TTConfig:
    # Basis size and rank: None = adaptive (spec defaults 12 / 10 when d_act > low_dim,
    # 32 / 24 for a low-dimensional active subspace, where they are cheap).
    M: int | None = None
    r_max: int | None = None
    low_dim: int = 3
    L_scale: float = 2.5
    n_sweeps: int = 4
    mu_grad: float = 0.25
    n_dirs: int = 4  # directional derivatives per training point
    # Because the basis is orthonormal on R, the ridge on a core is a penalty on the
    # total mass int psi^2: it suppresses spurious lobes where there is no data.
    ridge: float = 1e-2
    n_fill_factor: float = 2.0  # space-filling points per landmark
    refine_rounds: int = 6  # maximum adaptive cross rounds
    refine_batch: int = 256
    refine_stop_ess: float = 0.9  # stop once a fresh batch reaches this IS-ESS fraction
    # Ridge chosen per refinement round on the fresh batch (a holdout drawn from the
    # previous proposal): minimise the importance estimate of chi^2(p || q_ridge).
    # Smaller ridges win on the 256-point holdout but let the polynomial amplitude
    # oscillate in the tails, which PSIS punishes; keep the grid mass-penalising.
    ridge_grid: tuple = (1e-3, 1e-2)
    defensive_eps: float = 0.05  # spec: 0.02
    defensive_df: float = 4.0
    # Extension: weight of the Stage-2 basin Laplace mixture. The spec has no basin
    # component (0.0) and then cannot represent well-separated modes; see README.
    basin_eps: float = 0.5
    # With a single scouted basin the component only pays off in low dimension: in the
    # 100-D banana its d + 1 Hessian probes per Newton step doubled the cost of Stage 3
    # and its Laplace t replaced half of a better proposal. Above this reduced
    # dimension it is used only when the scout ends in several distinct basins.
    basin_single_max_dim: int = 12


# ----------------------------------------------------------------------------- basis


def legendre_orthonormal(xi, M):
    P = [jnp.ones_like(xi), xi]
    for m in range(1, M - 1):
        P.append(((2 * m + 1) * xi * P[m] - m * P[m - 1]) / (m + 1))
    P = jnp.stack(P[:M], axis=-1)
    return P * jnp.sqrt((2 * jnp.arange(M) + 1) / 2.0)


def basis(v, c, s, M):
    """phi_m(v) for scalar or array v -> (..., M)."""
    x = (v - c) / s
    xi = x / jnp.sqrt(1.0 + x * x)
    jac = (1.0 + x * x) ** (-1.5) / s
    return legendre_orthonormal(xi, M) * jnp.sqrt(jac)[..., None]


def basis_and_deriv(v, c, s, M):
    return jax.jvp(lambda vv: basis(vv, c, s, M), (v,), (jnp.ones_like(v),))


def features(V, centers, scales, M):
    """V (N, d) -> Phi, dPhi each (d, N, M)."""
    f = jax.vmap(lambda col, c, s: basis_and_deriv(col, c, s, M), in_axes=(1, 0, 0))
    Phi, dPhi = f(jnp.asarray(V), jnp.asarray(centers), jnp.asarray(scales))
    return np.asarray(Phi), np.asarray(dPhi)


# ----------------------------------------------------------------------------- TT helpers


def tt_ranks(d, M, r_max):
    return [1] + [int(min(r_max, M ** min(k, d - k))) for k in range(1, d)] + [1]


def tt_eval_np(cores, Phi):
    L = np.ones((Phi.shape[1], 1))
    for k, G in enumerate(cores):
        L = np.einsum("na,amb,nm->nb", L, G, Phi[k])
    return L[:, 0]


def right_orthogonalize(cores):
    cores = [c.copy() for c in cores]
    for k in range(len(cores) - 1, 0, -1):
        a, m, b = cores[k].shape
        mat = cores[k].reshape(a, m * b)
        q, r = np.linalg.qr(mat.T)  # mat = r^T q^T
        cores[k] = q.T.reshape(-1, m, b)
        cores[k - 1] = np.einsum("xmy,yz->xmz", cores[k - 1], r.T)
    return cores


def _left_envs(cores, Phi, dPhi, dirs):
    """L_k (N, r_{k-1}) and directional derivatives LD_k (N, n_dir, r_{k-1}) for k = 0..d."""
    N = Phi.shape[1]
    nd = dirs.shape[1]
    L = [np.ones((N, 1))]
    LD = [np.zeros((N, nd, 1))]
    for k, G in enumerate(cores):
        A = np.einsum("amb,nm->nab", G, Phi[k])
        dA = np.einsum("amb,nm->nab", G, dPhi[k])
        L.append(np.einsum("na,nab->nb", L[-1], A))
        LD.append(np.einsum("nia,nab->nib", LD[-1], A) + dirs[:, :, k][:, :, None] * np.einsum("na,nab->nb", L[-2], dA)[:, None, :])
    return L, LD


def _right_envs(cores, Phi, dPhi, dirs):
    N = Phi.shape[1]
    nd = dirs.shape[1]
    d = len(cores)
    R = [None] * (d + 1)
    RD = [None] * (d + 1)
    R[d] = np.ones((N, 1))
    RD[d] = np.zeros((N, nd, 1))
    for k in range(d - 1, -1, -1):
        A = np.einsum("amb,nm->nab", cores[k], Phi[k])
        dA = np.einsum("amb,nm->nab", cores[k], dPhi[k])
        R[k] = np.einsum("nab,nb->na", A, R[k + 1])
        RD[k] = np.einsum("nab,nib->nia", A, RD[k + 1]) + dirs[:, :, k][:, :, None] * np.einsum("nab,nb->na", dA, R[k + 1])[:, None, :]
    return R, RD


def _solve_core(k, L, LD, R, RD, Phi, dPhi, dirs, y, dy, mu, ridge):
    """Ridge Sobolev least squares for core k (all other cores fixed)."""
    Lk, LDk, Rk, RDk = L[k], LD[k], R[k + 1], RD[k + 1]
    ph, dph = Phi[k], dPhi[k]
    N = ph.shape[0]
    A0 = jnp.asarray(np.einsum("na,nm,nb->namb", Lk, ph, Rk).reshape(N, -1))
    AtA = A0.T @ A0  # XLA matmuls (multi-threaded); the small solve stays in NumPy
    Aty = A0.T @ y
    for i in range(dirs.shape[1]):
        Ai = (
            np.einsum("na,nm,nb->namb", LDk[:, i], ph, Rk)
            + np.einsum("na,nm,nb->namb", Lk, dph * dirs[:, i, k][:, None], Rk)
            + np.einsum("na,nm,nb->namb", Lk, ph, RDk[:, i])
        ).reshape(N, -1)
        Ai = jnp.asarray(Ai)
        AtA += mu * Ai.T @ Ai
        Aty += mu * Ai.T @ dy[:, i]
    AtA, Aty = np.asarray(AtA), np.asarray(Aty)
    lam = ridge * np.trace(AtA) / AtA.shape[0] + 1e-300
    sol = np.linalg.solve(AtA + lam * np.eye(AtA.shape[0]), Aty)
    return sol.reshape(Lk.shape[1], ph.shape[1], Rk.shape[1])


def als_fit(cores, Phi, dPhi, dirs, y, dy, cfg: TTConfig, n_sweeps=None, ridge=None):
    d = len(cores)
    ridge = cfg.ridge if ridge is None else ridge
    cores = right_orthogonalize(cores)
    for _ in range(n_sweeps or cfg.n_sweeps):
        R, RD = _right_envs(cores, Phi, dPhi, dirs)
        L, LD = [np.ones((Phi.shape[1], 1))], [np.zeros((Phi.shape[1], dirs.shape[1], 1))]
        for k in range(d):
            G = _solve_core(k, L, LD, R, RD, Phi, dPhi, dirs, y, dy, cfg.mu_grad, ridge)
            if k < d - 1:
                a, m, b = G.shape
                q, r = np.linalg.qr(G.reshape(a * m, b))
                cores[k] = q.reshape(a, m, -1)
                cores[k + 1] = np.einsum("xy,ymz->xmz", r, cores[k + 1])
            else:
                cores[k] = G
            A = np.einsum("amb,nm->nab", cores[k], Phi[k])
            dA = np.einsum("amb,nm->nab", cores[k], dPhi[k])
            LD.append(np.einsum("nia,nab->nib", LD[-1], A) + dirs[:, :, k][:, :, None] * np.einsum("na,nab->nb", L[-1], dA)[:, None, :])
            L.append(np.einsum("na,nab->nb", L[-1], A))
        if d > 1:
            # right-to-left half sweep (the centre already sits on the last core)
            R, RD = [None] * (d + 1), [None] * (d + 1)
            R[d] = np.ones((Phi.shape[1], 1))
            RD[d] = np.zeros((Phi.shape[1], dirs.shape[1], 1))
            Lf, LDf = _left_envs(cores, Phi, dPhi, dirs)
            for k in range(d - 1, -1, -1):
                G = _solve_core(k, Lf, LDf, R, RD, Phi, dPhi, dirs, y, dy, cfg.mu_grad, ridge)
                if k > 0:
                    a, m, b = G.shape
                    q, r = np.linalg.qr(G.reshape(a, m * b).T)
                    cores[k] = q.T.reshape(-1, m, b)
                    cores[k - 1] = np.einsum("xmy,yz->xmz", cores[k - 1], r.T)
                else:
                    cores[k] = G
                A = np.einsum("amb,nm->nab", cores[k], Phi[k])
                dA = np.einsum("amb,nm->nab", cores[k], dPhi[k])
                RD[k] = np.einsum("nab,nib->nia", A, RD[k + 1]) + dirs[:, :, k][:, :, None] * np.einsum("nab,nb->na", dA, R[k + 1])[:, None, :]
                R[k] = np.einsum("nab,nb->na", A, R[k + 1])
    return right_orthogonalize(cores)


def _left_orthogonalize(cores):
    cores = [c.copy() for c in cores]
    for k in range(len(cores) - 1):
        a, m, b = cores[k].shape
        q, r = np.linalg.qr(cores[k].reshape(a * m, b))
        cores[k] = q.reshape(a, m, -1)
        cores[k + 1] = np.einsum("xy,ymz->xmz", r, cores[k + 1])
    return cores


# ----------------------------------------------------------------------------- CDF tables


def cdf_table(M):
    """T[m, n, j]: Legendre coefficients of int_{-1}^xi P~_m P~_n."""
    T = np.zeros((M, M, 2 * M))
    for m in range(M):
        for n in range(M):
            cm = np.zeros(m + 1)
            cm[m] = np.sqrt((2 * m + 1) / 2)
            cn = np.zeros(n + 1)
            cn[n] = np.sqrt((2 * n + 1) / 2)
            c = npleg.legint(npleg.legmul(cm, cn), lbnd=-1)
            T[m, n, : c.size] = c
    return T


def _legendre_std(xi, K):
    P = [jnp.ones_like(xi), xi]
    for m in range(1, K - 1):
        P.append(((2 * m + 1) * xi * P[m] - m * P[m - 1]) / (m + 1))
    return jnp.stack(P[:K], axis=-1)


# ----------------------------------------------------------------------------- proposal object


class BornTT:
    """Normalised Born-TT density on v_par plus the Gaussian complement and defensive t."""

    def __init__(self, prop: BornTTProposal, sd: SubspaceDecomposition, u_bar, M, basins=None, basin_eps=0.0):
        self.basins = basins
        self.basin_eps = float(basin_eps) if basins is not None else 0.0
        self.prop = prop
        self.sd = sd
        self.M = M
        self.T = jnp.asarray(cdf_table(M))
        self.u_bar = jnp.asarray(u_bar)
        V = sd.V_par
        self.d = V.shape[0]
        self.d_act = V.shape[1]
        self.d_perp = sd.V_perp.shape[1]
        J = np.asarray(sd.J_lin)
        m = np.asarray(sd.mean_lin)
        Vp, Vq = np.asarray(sd.V_par), np.asarray(sd.V_perp)
        if self.d_perp:
            Om = np.linalg.inv(np.asarray(sd.cond_prec_perp))
            self.A = jnp.asarray(-Om @ Vq.T @ J @ Vp)
        else:
            self.A = jnp.zeros((0, self.d_act))
        self.m_par = jnp.asarray(Vp.T @ m)
        self.m_perp = jnp.asarray(Vq.T @ m)
        # defensive Student-t(u_bar, 2 J^{-1})
        ev, Ue = np.linalg.eigh(0.5 * (J + J.T))
        cov = (Ue * (2.0 / np.maximum(ev, 1e-12 * ev.max()))) @ Ue.T
        self.t_chol = jnp.asarray(np.linalg.cholesky(0.5 * (cov + cov.T)))
        self.t_logdet = float(np.sum(np.log(np.diag(np.asarray(self.t_chol)))))

    # -- active part
    def mu_perp(self, v_par):
        return self.m_perp + self.A @ (v_par - self.m_par)

    def lift(self, v_par):
        return self.sd.V_par @ v_par + self.sd.V_perp @ self.mu_perp(v_par)

    def log_q_tt(self, v_par):
        """log psi(v)^2 with ||G_1||_F = 1 (exactly normalised)."""
        eta = jnp.ones((1,))
        for k, G in enumerate(self.prop.cores):
            phi = basis(v_par[k], self.prop.centers[k], self.prop.scales[k], self.M)
            eta = jnp.einsum("a,amb,m->b", eta, G, phi)
        return 2.0 * jnp.log(jnp.abs(eta[0]) + 1e-300)

    def log_gauss_perp(self, v_par, v_perp):
        if self.d_perp == 0:
            return 0.0
        L = self.sd.cond_chol_perp
        z = L.T @ (v_perp - self.mu_perp(v_par))
        return -0.5 * self.d_perp * jnp.log(2 * jnp.pi) + jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * z @ z

    def log_t(self, u):
        nu = self.prop.defensive_df
        d = self.d
        z = jax.scipy.linalg.solve_triangular(self.t_chol, u - self.u_bar, lower=True)
        return (
            jax.scipy.special.gammaln((nu + d) / 2)
            - jax.scipy.special.gammaln(nu / 2)
            - 0.5 * d * jnp.log(nu * jnp.pi)
            - self.t_logdet
            - 0.5 * (nu + d) * jnp.log1p(z @ z / nu)
        )

    def log_q(self, u):
        v_par = self.sd.V_par.T @ u
        v_perp = self.sd.V_perp.T @ u
        eps = self.prop.defensive_eps
        a = jnp.log1p(-eps - self.basin_eps) + self.log_q_tt(v_par) + self.log_gauss_perp(v_par, v_perp)
        out = jnp.logaddexp(a, jnp.log(eps) + self.log_t(u))
        if self.basin_eps > 0:
            from basins import log_t_mix

            out = jnp.logaddexp(out, jnp.log(self.basin_eps) + log_t_mix(self.basins, u))
        return out

    # -- sampling
    def sample_v_par(self, key, n):
        M = self.M
        keys = jax.random.split(key, self.d_act)
        eta = jnp.ones((n, 1))
        out = []
        for k, G in enumerate(self.prop.cores):
            C = jnp.einsum("na,amb->nmb", eta, G)  # (n, M, r_k)
            A = jnp.einsum("nmb,nlb->nml", C, C)
            nrm = jnp.einsum("nmm->n", A)
            B = jnp.einsum("nml,mlj->nj", A, self.T) / nrm[:, None]
            U = jax.random.uniform(keys[k], (n,))

            def F(xi):
                return jnp.sum(B * _legendre_std(xi, 2 * M), -1)

            lo, hi = -jnp.ones(n), jnp.ones(n)

            def body(_, lh):
                lo, hi = lh
                mid = 0.5 * (lo + hi)
                go_right = F(mid) < U
                return jnp.where(go_right, mid, lo), jnp.where(go_right, hi, mid)

            lo, hi = jax.lax.fori_loop(0, 52, body, (lo, hi))
            xi = jnp.clip(0.5 * (lo + hi), -1 + 1e-15, 1 - 1e-15)
            v = self.prop.centers[k] + self.prop.scales[k] * xi / jnp.sqrt(1 - xi * xi)
            phi = basis(v, self.prop.centers[k], self.prop.scales[k], M)  # (n, M)
            eta = jnp.einsum("nmb,nm->nb", C, phi)
            eta = eta / (jnp.linalg.norm(eta, axis=1, keepdims=True) + 1e-300)
            out.append(v)
        return jnp.stack(out, axis=1)

    def sample(self, key, n):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        v_par = self.sample_v_par(k1, n)
        if self.d_perp:
            mu = jax.vmap(self.mu_perp)(v_par)
            z = jax.random.normal(k2, (n, self.d_perp))
            v_perp = mu + jax.vmap(
                lambda zz: jax.scipy.linalg.solve_triangular(self.sd.cond_chol_perp.T, zz, lower=False)
            )(z)
            u_tt = v_par @ self.sd.V_par.T + v_perp @ self.sd.V_perp.T
        else:
            u_tt = v_par @ self.sd.V_par.T
        nu = self.prop.defensive_df
        g = jax.random.gamma(k3, nu / 2, (n,)) / (nu / 2)
        zt = jax.random.normal(k4, (n, self.d)) @ self.t_chol.T / jnp.sqrt(g)[:, None]
        u_t = self.u_bar + zt
        r = jax.random.uniform(jax.random.fold_in(key, 7), (n,))
        out = jnp.where((r < self.prop.defensive_eps)[:, None], u_t, u_tt)
        if self.basin_eps > 0:
            from basins import sample_t_mix

            u_b = sample_t_mix(self.basins, jax.random.fold_in(key, 11), n)
            pick_b = (r >= self.prop.defensive_eps) & (r < self.prop.defensive_eps + self.basin_eps)
            out = jnp.where(pick_b[:, None], u_b, out)
        return out


# ----------------------------------------------------------------------------- driver


def _lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))



def fit_born_tt(log_prob_u, sd: SubspaceDecomposition, scout_info, key, meter, cfg: TTConfig | None = None):
    from fermi_stein import value_and_grad_batch

    cfg = cfg or TTConfig()
    rng = np.random.default_rng(int(np.asarray(jax.random.key_data(key)).ravel()[-1]))
    Vp = np.asarray(sd.V_par)
    d_act = Vp.shape[1]
    d_perp = sd.V_perp.shape[1]
    XL = np.asarray(sd.landmarks_u)
    w = 0.5 * np.asarray(sd.ksd_weights) + 0.5 / XL.shape[0]
    VL = XL @ Vp
    c = w @ VL
    sdv = np.sqrt(np.maximum(w @ (VL - c) ** 2, 1e-12))
    # never narrower than the affine-score Gaussian's marginal spread
    sd_lin = np.sqrt(np.diag(Vp.T @ np.linalg.inv(np.asarray(sd.J_lin)) @ Vp))
    sdv = np.maximum(sdv, sd_lin)
    scales = cfg.L_scale * sdv
    u_bar = w @ XL
    basins = None
    if cfg.basin_eps > 0:
        from basins import count_basin_candidates, find_basins

        d_red = np.asarray(sd.sigma_diag).size
        if d_red <= cfg.basin_single_max_dim or count_basin_candidates(scout_info["finals"], np.asarray(sd.sigma_diag)) > 1:
            basins = find_basins(log_prob_u, scout_info["finals"], np.asarray(sd.sigma_diag), meter)
            # L-BFGS end points along a curved ridge are distinct before Newton but merge
            # after it; a single basin in high dimension is dropped (its cost is already paid).
            if basins.log_w.shape[0] == 0 or (d_red > cfg.basin_single_max_dim and basins.log_w.shape[0] < 2):
                basins = None
    low = d_act <= cfg.low_dim
    M = cfg.M or (32 if low else 12)
    r_max = cfg.r_max or (24 if low else 10)

    proto = BornTT(
        BornTTProposal((), jnp.asarray(c), jnp.asarray(scales), jnp.asarray(0.0), jnp.asarray(0.0), cfg.defensive_eps, cfg.defensive_df),
        sd,
        u_bar,
        M,
        basins,
        cfg.basin_eps,
    )
    lift = jax.jit(jax.vmap(proto.lift))
    vg_u = value_and_grad_batch(log_prob_u)
    Vq = np.asarray(sd.V_perp)
    A = np.asarray(proto.A)
    dlift = Vp + (Vq @ A if d_perp else 0.0)  # du/dv_par (d, d_act)

    def eval_slice(Vpts, stage):
        U = np.asarray(lift(jnp.asarray(Vpts)))
        lp, g = vg_u(U)
        meter.add(U.shape[0], stage)
        return lp, g @ dlift

    # training set 1: projected landmarks (exact slice values when d_perp > 0)
    if d_perp == 0:
        V_tr, lp_tr, g_tr = VL, np.asarray(sd.log_p_landmarks), np.asarray(sd.scores_landmarks) @ Vp
    else:
        V_tr = VL
        lp_tr, g_tr = eval_slice(VL, "tt_slice")
    # training set 2: space-filling heavy-tailed fill around the landmark cloud
    n_fill = int(cfg.n_fill_factor * XL.shape[0])
    t4 = rng.standard_t(4, size=(n_fill, d_act))
    V_fill = c + 1.2 * sdv * t4
    lp_f, g_f = eval_slice(V_fill, "tt_fill")
    V_tr = np.concatenate([V_tr, V_fill])
    lp_tr = np.concatenate([lp_tr, lp_f])
    g_tr = np.concatenate([g_tr, g_f])

    ranks = tt_ranks(d_act, M, r_max)
    # rank-1 initialisation with the sqrt of a Gaussian, plus small noise in the other ranks
    xi_q, wq = npleg.leggauss(200)
    cores = []
    for k in range(d_act):
        v = c[k] + scales[k] * xi_q / np.sqrt(1 - xi_q**2)
        dv = scales[k] * (1 - xi_q**2) ** (-1.5)
        phi = np.asarray(basis(jnp.asarray(v), c[k], scales[k], M))
        amp = np.exp(-0.25 * ((v - c[k]) / sdv[k]) ** 2)
        coef = (phi * (amp * wq * dv)[:, None]).sum(0)
        G = 1e-3 * rng.standard_normal((ranks[k], M, ranks[k + 1]))
        G[0, :, 0] = coef
        cores.append(G)

    def fit(cores, V_tr, lp_tr, g_tr, n_sweeps=None, ridge=None):
        ok = np.isfinite(lp_tr)
        V_tr, lp_tr, g_tr = V_tr[ok], lp_tr[ok], g_tr[ok]
        shift = lp_tr.max()
        y = np.exp(0.5 * (lp_tr - shift))
        dirs = rng.standard_normal((V_tr.shape[0], cfg.n_dirs, d_act))
        dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
        dirs_v = dirs * scales[None, None, :]  # derivative directions in v units
        dy = 0.5 * y[:, None] * np.einsum("nid,nd->ni", dirs_v, g_tr)
        Phi, dPhi = features(V_tr, c, scales, M)
        cores = als_fit(cores, Phi, dPhi, dirs_v, y, dy, cfg, n_sweeps, ridge)
        return cores, shift

    cores, shift = fit(cores, V_tr, lp_tr, g_tr)

    def make(cores, shift):
        nrm2 = float(np.sum(cores[0] ** 2))
        cs = [jnp.asarray(cores[0] / np.sqrt(nrm2))] + [jnp.asarray(G) for G in cores[1:]]
        prop = BornTTProposal(tuple(cs), jnp.asarray(c), jnp.asarray(scales), jnp.asarray(np.log(nrm2)), jnp.asarray(shift), cfg.defensive_eps, cfg.defensive_df)
        return BornTT(prop, sd, u_bar, M, basins, cfg.basin_eps)

    q = make(cores, shift)
    # adaptive cross: evaluate where the current proposal puts mass, refit, and stop once
    # a fresh batch is already well matched (its importance ESS is free to compute)
    batch_ess, ridges = [], []
    cur_ridge = cfg.ridge
    for r in range(cfg.refine_rounds):
        Vn = np.asarray(q.sample_v_par(jax.random.fold_in(key, 100 + r), cfg.refine_batch))
        lp_n, g_n = eval_slice(Vn, "tt_refine")
        lw = lp_n - np.asarray(jax.vmap(q.log_q_tt)(jnp.asarray(Vn)))
        lw = lw[np.isfinite(lw)]
        frac = float(np.exp(2 * _lse(lw) - _lse(2 * lw)) / max(len(lp_n), 1)) if lw.size else 0.0
        batch_ess.append(frac)
        lq_prev = np.asarray(jax.vmap(q.log_q_tt)(jnp.asarray(Vn)))
        okb = np.isfinite(lp_n) & np.isfinite(lq_prev)
        if len(cfg.ridge_grid) > 1 and d_act <= cfg.low_dim and okb.sum() >= 8:
            scores = []
            for lam in cfg.ridge_grid:
                c_l, s_l = fit(cores, V_tr, lp_tr, g_tr, n_sweeps=2, ridge=lam)
                lq_l = np.asarray(jax.vmap(make(c_l, s_l).log_q_tt)(jnp.asarray(Vn[okb])))
                a = lp_n[okb] - lq_prev[okb]
                scores.append(_lse(2 * lp_n[okb] - lq_l - lq_prev[okb]) - 2 * _lse(a) + np.log(okb.sum()))
            cur_ridge = cfg.ridge_grid[int(np.argmin(scores))]
            ridges.append(cur_ridge)
        V_tr = np.concatenate([V_tr, Vn])
        lp_tr = np.concatenate([lp_tr, lp_n])
        g_tr = np.concatenate([g_tr, g_n])
        cores, shift = fit(cores, V_tr, lp_tr, g_tr, n_sweeps=2, ridge=cur_ridge)  # warm start
        q = make(cores, shift)
        if frac >= cfg.refine_stop_ess:
            break
    info = {
        "tt_ranks": ranks,
        "M": M,
        "n_train": int(V_tr.shape[0]),
        "log_Z_tt": float(q.prop.log_Z_tt),
        "refine_batch_ess": batch_ess,
        "ridges": ridges,
        "n_basins": 0 if basins is None else int(basins.log_w.shape[0]),
    }
    return q, info
