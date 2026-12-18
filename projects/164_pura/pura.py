"""PURA: Partition-of-Unity Riemannian Atlas sampler (single-file prototype).

K = 2M particles split into Red and Black halves. While one half moves, the
other half is frozen and defines M affine charts x = c_m + L_m y with chart
densities phi_m(x) = N(x | c_m, L_m L_m^T) and partition sum Phi = sum_m phi_m.
Augmenting x with a chart index m ~ phi_m(x)/Phi(x) and pulling back into
whitened coordinates gives one target on (y, m):

    pi(y, m)  ∝  N(y; 0, I) * exp(ell_m(y)),   ell_m(y) = log p(x) - log Phi(x),
    x = c_m + L_m y.

Each Red half-sweep applies three kernels, each invariant for p_beta(x):
  1. Gibbs chart draw       m ~ phi_m(x) / Phi(x)
  2. Fixed-y chart swap     Suwa-Todo over a random block of P charts
  3. Harmonic-split HMC     in y, inside chart m (exact rotation + residual kicks)

The Black half then moves with the Red half frozen. An adaptive-ESS tempering
bridge from pi_0 = N(mu0, diag(s0^2)) to p supplies cold starts and log Z.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

LOG_2PI = float(np.log(2.0 * np.pi))


# ----------------------------------------------------------------------------- secant SPD


def secant_spd(Fa, Fb):
    """Return Sigma = A # B^{-1} with A = Fa Fa^T and B = Fb Fb^T, in factor form.

    For a Gaussian, centred scores are S = -H Z, so B = H A H and A # B^{-1} = H^{-1}
    whatever the spread A. Working on the factors (two SVDs, no eigh of B) keeps the
    relative error near eps * cond(H) instead of eps * cond(H)^2 * cond(A).
    """
    U, s, _ = jnp.linalg.svd(Fa, full_matrices=False)
    Ah = (U * s) @ U.T  # A^{1/2}
    W, sig, _ = jnp.linalg.svd(Ah @ Fb, full_matrices=False)  # (A^{1/2} B A^{1/2})^{1/2} = W sig W^T
    G = Ah @ W
    Sigma = (G / sig) @ G.T
    return 0.5 * (Sigma + Sigma.T)


# ----------------------------------------------------------------------------- atlas


class Atlas(NamedTuple):
    c: jnp.ndarray  # (M, d) chart centres
    dsc: jnp.ndarray  # (M, d) diagonal scales d_m
    Q: jnp.ndarray  # (M, d, r) orthonormal low-rank basis
    RmI: jnp.ndarray  # (M, r, r) Sigma_Q^{1/2} - I
    RinvmI: jnp.ndarray  # (M, r, r) Sigma_Q^{-1/2} - I
    logdet: jnp.ndarray  # (M,) log|det L_m|


def _chart(atlas: Atlas, m):
    return jax.tree.map(lambda a: a[m], atlas)


def apply_L(ch: Atlas, y):
    return ch.dsc * (y + ch.Q @ (ch.RmI @ (ch.Q.T @ y)))


def apply_L_T(ch: Atlas, g):
    v = ch.dsc * g
    return v + ch.Q @ (ch.RmI.T @ (ch.Q.T @ v))


def apply_L_inv(ch: Atlas, v):
    t = v / ch.dsc
    return t + ch.Q @ (ch.RinvmI @ (ch.Q.T @ t))


def _dlr_diag(Za, Sa, r, iters):
    """Diagonal part lam of a precision H ~ diag(lam) + rank-r from secant pairs.

    Za, Sa: (k, d) centred positions and scores, Sa ~ -Za H. The residual
    R = -Sa - Za diag(lam) = Za (H - diag(lam)) has row space of dimension <= r,
    so on the complement Pp of that row space Pp^T Sa_l = -lam_l Pp^T Za_l. Block
    coordinate descent on J = sum_l ||Pp^T (Sa_l + lam_l Za_l)||^2 / lam_l (the
    whitened residual) alternates an eigh for Pp with a closed-form lam step.
    J >= 0 decreases monotonically and is 0 at the truth: exact for Gaussians
    with diag + rank-r precision, whatever the particle spread.
    """
    k = Za.shape[0]
    lam0 = jnp.sqrt((jnp.sum(Sa**2, 0) + 1e-24) / (jnp.sum(Za**2, 0) + 1e-24))

    def body(_, x):
        lam = jnp.exp(x)
        Rn = (-Sa - Za * lam) * jnp.exp(-0.5 * x)
        _, V = jnp.linalg.eigh(Rn @ Rn.T)  # ascending
        Pp = V[:, : k - r]
        Zp, Sp = Pp.T @ Za, Pp.T @ Sa
        # argmin_lam sum ||Pp^T (Sa_l + lam_l Za_l)||^2 / lam_l  (same objective as the P-step)
        return 0.5 * jnp.log((jnp.sum(Sp**2, 0) + 1e-300) / (jnp.sum(Zp**2, 0) + 1e-300))

    return jax.lax.fori_loop(0, iters, body, jnp.log(lam0))


def build_atlas(Z, S, k, r, ridge=1e-4, clip=(1e-3, 1e3), shrink="local", newton=True, trust=2.0,
                geometry="auto", dlr_iters=64, score_fn=None, key=None, n_probe=2):
    """Charts from a frozen cloud Z (M, d) and its tempered scores S (M, d).

    geometry="geomean": the spec's diagonal Fisher ratio + rank-r A # B^{-1} factor.
    geometry="dlr":     diagonal + rank-r *precision* fitted to the secant pairs
                        (exact on diag + low-rank Gaussians in any dimension d >> k).
    geometry="auto":    both, chosen per anchor by in-sample Fisher misfit.
    """
    M, d = Z.shape
    eps = 1e-12
    dbar = jnp.exp(0.25 * jnp.log((Z.var(0) + eps) / (S.var(0) + eps)))
    Zw = Z / dbar
    sq = jnp.sum(Zw**2, 1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * Zw @ Zw.T
    D2 = D2.at[jnp.arange(M), jnp.arange(M)].set(-1.0)  # self always included
    negd2, idx = jax.lax.top_k(-D2, k)
    # Gap mask: keep the r+5 nearest, drop neighbours far beyond that distance. Squared
    # distances concentrate with relative spread sqrt(2/d), so the tolerance
    # shrinks with d; this keeps neighbourhoods from straddling separated modes.
    d2s = -negd2
    keep_min = min(k, min(r, k - 2) + 5)  # enough rows for the rank-r secant fit
    ref = d2s[:, keep_min - 1]
    wts = ((d2s <= (1.5 + 6.0 * np.sqrt(2.0 / d)) * ref[:, None]) | (jnp.arange(k) < keep_min)).astype(Z.dtype)
    k_eff = wts.sum(1)
    Zn, Sn = Z[idx], S[idx]  # (M, k, d)
    zbar = jnp.einsum("mk,mkd->md", wts, Zn) / k_eff[:, None]
    sbar = jnp.einsum("mk,mkd->md", wts, Sn) / k_eff[:, None]
    Za = (Zn - zbar[:, None]) * wts[..., None]
    Sa = (Sn - sbar[:, None]) * wts[..., None]
    vz = jnp.sum(Za**2, 1) / (k_eff[:, None] - 1)
    vs = jnp.sum(Sa**2, 1) / (k_eff[:, None] - 1)
    ell_ratio = 0.25 * jnp.log((vz + eps) / (vs + eps))  # (M, d) diagonal Fisher ratio
    r = min(r, k - 2)
    I = jnp.eye(r)

    def shrink_ell(ell_raw):
        if shrink == "js" and M > 1:  # spec: James-Stein toward the global mean (mixes modes)
            ell_mean = ell_raw.mean(0)
            gamma = jnp.clip(1.0 - (1.0 / (4.0 * (k - 1))) / (ell_raw.var(0) + 1e-300), 0.0, 1.0)
            return ell_mean + gamma * (ell_raw - ell_mean)
        if shrink in ("local", True):  # average over the anchor's own masked neighbourhood
            return jnp.einsum("mk,mkd->md", wts, ell_raw[idx]) / k_eff[:, None]
        return ell_raw

    def one_geomean(zt, st):
        Y = jnp.concatenate([zt, st], 0) / jnp.sqrt(k)  # (2k, d)
        _, _, Vh = jnp.linalg.svd(Y, full_matrices=False)
        Q = Vh[:r].T  # (d, r)
        rid = jnp.sqrt(ridge) * I
        Fa = jnp.concatenate([Q.T @ zt.T / jnp.sqrt(k - 1), rid], 1)
        Fb = jnp.concatenate([Q.T @ st.T / jnp.sqrt(k - 1), rid], 1)
        w, V = jnp.linalg.eigh(secant_spd(Fa, Fb))
        sh = jnp.clip(jnp.sqrt(jnp.maximum(w, 0.0)), clip[0], clip[1])
        return Q, (V * sh) @ V.T - I, (V / sh) @ V.T - I, jnp.sum(jnp.log(sh))

    def one_dlr(zt, st):
        # whitened precision Hw = I + Q K Q^T with Rw = -(St + Zt) = Q K Q^T Zt
        Rw = -(st + zt).T  # (d, k)
        w, V = jnp.linalg.eigh(Rw.T @ Rw)
        Vt = V[:, ::-1][:, :r]
        Q = Rw @ Vt / jnp.sqrt(jnp.maximum(w[::-1][:r], 1e-300))
        Q, _ = jnp.linalg.qr(Q)
        A, B = Q.T @ zt.T, Q.T @ Rw  # B = K A
        K = jnp.linalg.solve(A @ A.T + ridge * k * I, A @ B.T).T
        K = 0.5 * (K + K.T)
        mu, V2 = jnp.linalg.eigh(I + K)
        sh = jnp.clip(1.0 / jnp.sqrt(jnp.maximum(mu, 1e-300)), clip[0], clip[1])  # eig of (I+K)^{-1/2}
        return Q, (V2 * sh) @ V2.T - I, (V2 / sh) @ V2.T - I, jnp.sum(jnp.log(sh))

    def charts(geo):
        if geo == "dlr":
            ell_dlr = -0.5 * jax.vmap(lambda za, sa: _dlr_diag(za, sa, r, dlr_iters))(Za, Sa)
            ell = shrink_ell(jnp.where((k_eff >= r + 5)[:, None], ell_dlr, ell_ratio))
        else:
            ell = shrink_ell(ell_ratio)
        dsc = jnp.exp(ell)
        Zt, St = Za / dsc[:, None, :], Sa * dsc[:, None, :]
        Q, RmI, RinvmI, ldR = jax.vmap(one_dlr if geo == "dlr" else one_geomean)(Zt, St)
        atlas = Atlas(zbar, dsc, Q, RmI, RinvmI, ell.sum(1) + ldR)
        if newton:
            rho = trust * np.sqrt(d)
            g = jax.vmap(apply_L_T)(atlas, sbar)
            g = g * jnp.minimum(1.0, rho / (jnp.linalg.norm(g, axis=1, keepdims=True) + 1e-300))
            atlas = atlas._replace(c=zbar + jax.vmap(apply_L)(atlas, g))

        # In-sample Fisher misfit: mean_j ||L^T s_j + L^{-1}(z_j - c)||^2 = |grad_y log p + y|^2
        # over the neighbours, i.e. the residual force HMC in y would feel without Phi.
        def misfit(ch, zn, sn, w):
            res = jax.vmap(lambda z, s_: apply_L_T(ch, s_) + apply_L_inv(ch, z - ch.c))(zn, sn)
            return jnp.sum(w * jnp.sum(res**2, 1)) / jnp.sum(w)

        return atlas, jax.vmap(misfit)(atlas, Zn, Sn, wts)

    if geometry == "auto":  # per-anchor choice by Fisher misfit
        at_g, f_g = charts("geomean")
        at_d, f_d = charts("dlr")
        if score_fn is not None:
            # Out-of-sample misfit on the chart's own typical shell: y ~ N(0, I), x = c + L y,
            # residual |L^T grad log p(x) + y|^2 (the force HMC in y feels). The in-sample
            # version overfits when k < d. Common probes for both geometries.
            ys = jax.random.normal(key, (M, n_probe, d))

            def shell(at):
                def one(ch, yy):
                    def f(y):
                        x = ch.c + apply_L(ch, y)
                        return jnp.sum((apply_L_T(ch, score_fn(x)) + y) ** 2)

                    v = jax.vmap(f)(yy)
                    return jnp.mean(jnp.where(jnp.isfinite(v), v, 1e300))

                return jax.vmap(one)(at, ys)

            f_g, f_d = shell(at_g), shell(at_d)
        pick = f_d <= f_g
        return jax.tree.map(lambda a_, b_: jnp.where(pick.reshape((-1,) + (1,) * (a_.ndim - 1)), a_, b_), at_d, at_g)
    return charts(geometry)[0]


def log_phi_all(atlas: Atlas, x):
    """log phi_m(x) for every chart m, shape (M,)."""
    d = x.shape[0]
    y = jax.vmap(lambda ch: apply_L_inv(ch, x - ch.c))(atlas)
    return -0.5 * jnp.sum(y**2, 1) - 0.5 * d * LOG_2PI - atlas.logdet


def log_Phi(atlas: Atlas, x):
    return jax.nn.logsumexp(log_phi_all(atlas, x))


# ----------------------------------------------------------------------------- Suwa-Todo


def suwa_todo_matrix(w):
    """Rejection-free Suwa-Todo flows v[i, j] (rows sum to w_i, columns to w_j).

    Assumes w[0] is the largest weight.
    """
    S = jnp.cumsum(w)
    S_prev = jnp.concatenate([S[-1:], S[:-1]])  # S_0 := S_n (periodic)
    Delta = S[:, None] - S_prev[None, :] + w[0]
    tot = S[-1]
    Delta = jnp.where(Delta < 0, Delta + tot, Delta)  # periodic wrap
    v = jnp.minimum(jnp.minimum(Delta, w[:, None] + w[None, :] - Delta), jnp.minimum(w[:, None], w[None, :]))
    return jnp.maximum(v, 0.0)


def suwa_todo_index_step(ell, a, key):
    P = ell.shape[0]
    w = jnp.exp(ell - jnp.max(ell))
    s = jnp.argmax(w)
    order = (s + jnp.arange(P)) % P
    v = suwa_todo_matrix(w[order])
    ar = (a - s) % P
    j = jax.random.categorical(key, jnp.log(v[ar] + 1e-300))
    return order[j]


# ----------------------------------------------------------------------------- sampler


class Swarm(NamedTuple):
    X: jnp.ndarray  # (K, d)
    lp: jnp.ndarray  # (K,) log p (untempered)
    gp: jnp.ndarray  # (K, d) grad log p


@dataclass(frozen=True)
class Config:
    M: int = 128  # particles per half (K = 2M)
    k: int = 20
    r: int = 8
    P: int = 4  # Suwa-Todo block size
    L_steps: int = 4
    theta_lo: float = np.pi / 3
    theta_hi: float = 2 * np.pi / 3
    ridge: float = 1e-4
    shrink: str = "local"  # "local", "js" (spec) or "none"
    newton: bool = True
    trust: float = 2.0  # Newton trust radius, in units of sqrt(d) whitened
    geometry: str = "auto"  # "auto" (per-anchor Fisher choice), "dlr" or "geomean" (spec)
    dlr_iters: int = 64
    ess_frac: float = 0.7
    sweeps_per_temp: int = 1
    n_polish: int = 12
    adapt_L: bool = True  # double L_steps during the bridge while acceptance < acc_target
    acc_target: float = 0.75
    L_max: int = 32
    div_threshold: float = 1000.0


class PURA:
    def __init__(self, log_prob: Callable, dim: int, mu0=0.0, s0=1.0, cfg: Config = Config()):
        self.log_prob, self.d, self.cfg = log_prob, dim, cfg
        self.mu0 = jnp.broadcast_to(jnp.asarray(mu0, float), (dim,))
        self.s0 = jnp.broadcast_to(jnp.asarray(s0, float), (dim,))
        self.vg = jax.vmap(jax.value_and_grad(log_prob))
        self.sweep = jax.jit(self._sweep)
        self.half = jax.jit(self._half_sweep)

    # -- reference and tempered target
    def log_pi0(self, x):
        z = (x - self.mu0) / self.s0
        return -0.5 * jnp.sum(z**2) - 0.5 * self.d * LOG_2PI - jnp.sum(jnp.log(self.s0))

    def grad_pi0(self, x):
        return -(x - self.mu0) / self.s0**2

    def tempered(self, x, lp, gp, beta):
        return (1 - beta) * self.log_pi0(x) + beta * lp, (1 - beta) * self.grad_pi0(x) + beta * gp

    def init(self, key):
        X = self.mu0 + self.s0 * jax.random.normal(key, (2 * self.cfg.M, self.d))
        return self.make_swarm(X)

    def make_swarm(self, X):
        lp, gp = self.vg(jnp.asarray(X))
        return Swarm(jnp.asarray(X), lp, gp)

    # -- one Red half-sweep against frozen Black
    def _half_sweep(self, red: Swarm, black: Swarm, beta, key):
        cfg = self.cfg
        M, P, Lst = cfg.M, cfg.P, cfg.L_steps
        _, Sb = jax.vmap(lambda x, lp, gp: self.tempered(x, lp, gp, beta))(black.X, black.lp, black.gp)
        atlas = build_atlas(black.X, Sb, min(M, cfg.k), min(self.d, cfg.r), cfg.ridge, shrink=cfg.shrink, newton=cfg.newton, trust=cfg.trust,
                             geometry=cfg.geometry, dlr_iters=cfg.dlr_iters,
                             score_fn=lambda x: self.tempered(x, *jax.value_and_grad(self.log_prob)(x), beta)[1],
                             key=jax.random.fold_in(key, 7))

        kperm, kpart = jax.random.split(key)
        perm = jax.random.permutation(kperm, M)
        blocks = perm.reshape(M // P, P)
        pos = jnp.argsort(perm)  # position of chart m in perm
        block_of, slot_of = pos // P, pos % P

        def eval_point(m, y):
            ch = _chart(atlas, m)
            x = ch.c + apply_L(ch, y)
            lp, gp = jax.value_and_grad(self.log_prob)(x)
            lpb, gpb = self.tempered(x, lp, gp, beta)
            lph, gph = jax.value_and_grad(lambda z: log_Phi(atlas, z))(x)
            return lpb - lph, apply_L_T(ch, gpb - gph), x, lp, gp

        def one(x, lp, gp, k):
            k1, k2, k3, k4 = jax.random.split(k, 4)
            # Move 1: Gibbs chart assignment
            m = jax.random.categorical(k1, log_phi_all(atlas, x))
            y = apply_L_inv(_chart(atlas, m), x - atlas.c[m])
            # Move 2: fixed-y Suwa-Todo chart swap within m's block
            blk, a = blocks[block_of[m]], slot_of[m]
            ells, gys, xs, lps, gps = jax.vmap(eval_point, (0, None))(blk, y)
            ells = jnp.where(jnp.isfinite(ells) | (jnp.arange(P) == a), ells, -jnp.inf)
            q = suwa_todo_index_step(ells, a, k2)
            m_new = blk[q]
            teleported = q != a
            ell0, g0, x0, lp0, gp0 = ells[q], gys[q], xs[q], lps[q], gps[q]
            # Move 3: harmonic-split HMC in chart m_new
            u0 = jax.random.normal(k3, y.shape)
            h = jax.random.uniform(k4, (), minval=cfg.theta_lo, maxval=cfg.theta_hi) / Lst
            ch, sh = jnp.cos(h), jnp.sin(h)

            def step(carry, _):
                yy, uu, g, *_ = carry
                uu = uu + 0.5 * h * g
                yy, uu = ch * yy + sh * uu, -sh * yy + ch * uu
                e, g, xx, lpp, gpp = eval_point(m_new, yy)
                uu = uu + 0.5 * h * g
                return (yy, uu, g, e, xx, lpp, gpp), None

            (y1, u1, g1, e1, x1, lp1, gp1), _ = jax.lax.scan(step, (y, u0, g0, ell0, x0, lp0, gp0), None, Lst)
            H0 = 0.5 * (y @ y + u0 @ u0) - ell0
            H1 = 0.5 * (y1 @ y1 + u1 @ u1) - e1
            dH = H1 - H0
            ok = jnp.isfinite(dH)
            div = (~ok) | (dH > cfg.div_threshold)
            acc_p = jnp.where(ok, jnp.minimum(1.0, jnp.exp(-dH)), 0.0)
            acc = jax.random.uniform(jax.random.fold_in(k4, 1)) < acc_p
            x_o = jnp.where(acc, x1, x0)
            lp_o = jnp.where(acc, lp1, lp0)
            gp_o = jnp.where(acc, gp1, gp0)
            stats = dict(acc=acc_p, tele=teleported, div=div, gnorm=jnp.linalg.norm(g0), ynorm=jnp.linalg.norm(y))
            return x_o, lp_o, gp_o, stats

        keys = jax.random.split(kpart, M)
        X, lp, gp, stats = jax.vmap(one)(red.X, red.lp, red.gp, keys)
        return Swarm(X, lp, gp), jax.tree.map(jnp.mean, stats)

    def _sweep(self, sw: Swarm, beta, key):
        M = self.cfg.M
        k1, k2 = jax.random.split(key)
        red = jax.tree.map(lambda a: a[:M], sw)
        black = jax.tree.map(lambda a: a[M:], sw)
        red, s1 = self._half_sweep(red, black, beta, k1)
        black, s2 = self._half_sweep(black, red, beta, k2)
        out = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), red, black)
        return out, jax.tree.map(lambda a, b: 0.5 * (a + b), s1, s2)

    # -- adaptive-ESS tempering bridge
    def run(self, key, verbose=False, max_temps=10_000):
        cfg = self.cfg
        K = 2 * cfg.M
        key, k0 = jax.random.split(key)
        sw = self.init(k0)
        beta, log_z = 0.0, 0.0
        lpi0 = jax.jit(jax.vmap(self.log_pi0))
        hist = []
        while beta < 1.0 and len(hist) < max_temps:
            inc = np.asarray(sw.lp - lpi0(sw.X))
            inc = np.where(np.isfinite(inc), inc, -np.inf)
            if not np.isfinite(inc).any():
                raise FloatingPointError(f"all particles have non-finite log p at beta={beta}")

            def ess(db):
                lw = db * inc
                lw = lw - lw.max()
                w = np.exp(lw)
                return w.sum() ** 2 / (w**2).sum()

            if ess(1.0 - beta) >= cfg.ess_frac * K:
                db = 1.0 - beta
            else:
                lo, hi = 0.0, 1.0 - beta
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if ess(mid) >= cfg.ess_frac * K else (lo, mid)
                db = max(lo, 1e-12)
            lw = db * inc
            mx = lw.max()
            log_z += float(mx + np.log(np.mean(np.exp(lw - mx))))
            beta = min(1.0, beta + db)
            # systematic resampling, then a state-independent shuffle of Red/Black roles
            w = np.exp(lw - mx)
            w /= w.sum()
            key, kr, ks = jax.random.split(key, 3)
            u = (float(jax.random.uniform(kr)) + np.arange(K)) / K
            idx = np.minimum(np.searchsorted(np.cumsum(w), u), K - 1)
            idx = idx[np.asarray(jax.random.permutation(ks, K))]
            sw = jax.tree.map(lambda a: a[idx], sw)
            for _ in range(cfg.sweeps_per_temp):
                key, kk = jax.random.split(key)
                sw, st = self.sweep(sw, beta, kk)
            # Crack-2 fix: residual non-Gaussianity needs h = O(d^-1/4); grow L_steps while the
            # bridge runs, then freeze it so the polish sweeps use one fixed, invariant kernel.
            if cfg.adapt_L and float(st["acc"]) < cfg.acc_target and self.cfg.L_steps < cfg.L_max:
                self.cfg = replace(self.cfg, L_steps=2 * self.cfg.L_steps)
                self.sweep = jax.jit(self._sweep)
            hist.append(dict(beta=beta, log_z=log_z, L_steps=self.cfg.L_steps, **{k: float(v) for k, v in st.items()}))
            if verbose:
                print(f"beta={beta:.4g} logZ={log_z:.4f} acc={float(st['acc']):.3f} tele={float(st['tele']):.3f}")
        polish = []
        for _ in range(cfg.n_polish):
            key, kk = jax.random.split(key)
            sw, st = self.sweep(sw, 1.0, kk)
            polish.append({k: float(v) for k, v in st.items()})
        return sw, log_z, dict(bridge=hist, polish=polish)
