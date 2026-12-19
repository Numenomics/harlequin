"""Upgrade 5: trigonometric linear-predictor hoisting for affine-bottleneck likelihoods.

``LinearModel``: log p(theta) = log_prior(theta) + sum_n ll(eta_n, y_n) with eta = X theta.
In whitened coordinates theta = mu + L z and eta = X mu + Xt z with Xt = X L. An ellipse on
block S_b of z puts every candidate's eta on a trigonometric curve:

    eta^(j) = eta_rest_b + (Xt_{:,S_b} u_b) cos theta_j + (Xt_{:,S_b} w_b) sin theta_j.

So a block costs two thin matvecs plus O(P N) elementwise work, with no matmul per angle.
eta_rest_b = X mu + L_b + R_b comes from prefix sums of updated block contributions and
suffix sums of the stale ones, recomputed from z at the start of every sweep. Floating-point
drift therefore never accumulates across sweeps. theta is hoisted the same way for the prior.

Tempering is on the likelihood (log prior + beta log lik), starting from exact prior draws,
so log Z is the log marginal likelihood. Rungs use the same adaptive-ESS bisection and
pilot/replay protocol as etgess.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import kernels as K_
import transport as T_
from etgess import next_beta


@dataclass(frozen=True)
class LinearModel:
    X: np.ndarray
    y: np.ndarray
    loglik: Callable  # (eta (N,), y (N,)) -> (N,) elementwise
    log_prior: Callable  # theta -> scalar
    sample_prior: Callable  # (key, n) -> (n, d)


@dataclass(frozen=True)
class HoistConfig:
    K: int = 256
    P: int = 32
    block: int = 16
    nu_ref: float = 4.0
    n_sweeps: int = 2
    n_final: int = 20
    ess_target: float = 0.5
    two_pass: bool = True
    max_rungs: int = 300


def build_sweep(model: LinearModel, cfg: HoistConfig):
    Xd = jnp.asarray(model.X)
    yv = jnp.asarray(model.y)
    N, d = Xd.shape
    m = cfg.block
    B = -(-d // m)
    pad = B * m - d
    theta_t = jnp.asarray(K_.angle_template(cfg.P))
    cos_t, sin_t = jnp.cos(theta_t), jnp.sin(theta_t)

    def sweep_one(key, z, beta, mu, L, Xt, eta_mu):
        """One hoisted block sweep for one particle. z (d,) whitened. Returns z, ll, lprior."""
        Lp = jnp.pad(L, ((0, 0), (0, pad)))  # (d, B*m)
        Xtp = jnp.pad(Xt, ((0, 0), (0, pad)))
        zp = jnp.pad(z, (0, pad)).reshape(B, m)
        Lb = Lp.reshape(d, B, m).transpose(1, 0, 2)  # (B, d, m)
        Xb = Xtp.reshape(N, B, m).transpose(1, 0, 2)  # (B, N, m)
        valid = (jnp.arange(B * m) < d).reshape(B, m)
        # block contributions (eta and theta), suffix sums of the stale ones
        pe = jnp.einsum("bnm,bm->bn", Xb, zp)
        pt = jnp.einsum("bdm,bm->bd", Lb, zp)
        Re = jnp.cumsum(pe[::-1], 0)[::-1] - pe  # sum_{c>b}
        Rt = jnp.cumsum(pt[::-1], 0)[::-1] - pt
        keys = jax.random.split(key, B + 1)
        S = K_.t_scale_gibbs(keys[-1], jnp.pad(z, (0, pad)), cfg.nu_ref).reshape(B, m)

        def blk(carry, inp):
            Le, Lt = carry
            kb, Xbb, Lbb, zb, Sb, re, rt, vb = inp
            eta_rest = eta_mu + Le + re
            th_rest = mu + Lt + rt
            u, w, a = K_.ellipse_candidates(kb, zb, jnp.where(vb, Sb, 1.0), theta_t)
            u = jnp.where(vb, u, 0.0)
            w = jnp.where(vb, w, 0.0)
            du, dw = Xbb @ u, Xbb @ w  # two thin matvecs
            tu, tw = Lbb @ u, Lbb @ w
            eta_j = eta_rest[None] + cos_t[:, None] * du[None] + sin_t[:, None] * dw[None]  # (P, N)
            th_j = th_rest[None] + cos_t[:, None] * tu[None] + sin_t[:, None] * tw[None]
            Zj = cos_t[:, None] * u[None] + sin_t[:, None] * w[None]  # (P, m)
            ll_j = jnp.sum(model.loglik(eta_j, yv[None]), -1)
            lpr_j = jax.vmap(model.log_prior)(th_j)
            ref = jnp.sum(jnp.where(vb[None], K_.log_t1(Zj, cfg.nu_ref), 0.0), -1)
            ell = lpr_j + beta * ll_j - ref
            ell = jnp.where(jnp.isfinite(ell), ell, -jnp.inf)
            # the anchor slot is the current point: same formula up to rounding, so it is
            # used as evaluated (it is a member of the fixed batch, not a fresh call)
            b = K_.suwa_todo_step(ell, a, jax.random.fold_in(kb, 7))
            zb_new = jnp.where(vb, Zj[b], zb)
            pe_new = cos_t[b] * du + sin_t[b] * dw
            pt_new = cos_t[b] * tu + sin_t[b] * tw
            return (Le + pe_new, Lt + pt_new), (zb_new, ll_j[b], lpr_j[b])

        (Le, Lt), (zn, lls, lprs) = jax.lax.scan(
            blk, (jnp.zeros(N), jnp.zeros(d)), (keys[:B], Xb, Lb, zp, S, Re, Rt, valid)
        )
        return zn.reshape(-1)[:d], lls[-1], lprs[-1]

    @jax.jit
    def mutate(key, Th, beta, mu, L, n_sw):
        Linv = jnp.linalg.inv(L)
        Xt = Xd @ L
        eta_mu = Xd @ mu
        Z = (Th - mu) @ Linv.T

        def one(k, z):
            def body(zc, kk):
                z2, ll, lpr = sweep_one(kk, zc, beta, mu, L, Xt, eta_mu)
                return z2, (ll, lpr)

            z, (ll, lpr) = jax.lax.scan(body, z, jax.random.split(k, n_sw.shape[0]))
            return z, ll[-1], lpr[-1]

        Z, LL, LPR = jax.vmap(one)(jax.random.split(key, Th.shape[0]), Z)
        return mu + Z @ L.T, LL, LPR

    def loglik_full(Th):
        return jnp.sum(model.loglik(Th @ Xd.T, yv[None]), -1)

    flops_sweep = 2 * N * d * 2 + 2 * d * d * 2 + cfg.P * N * B  # matvecs + hoisted theta + elementwise
    return mutate, jax.jit(loglik_full), flops_sweep, B


def _pass(model, key, cfg, mutate, llf, plan=None):
    key, k0 = jax.random.split(key)
    Th = jnp.asarray(model.sample_prior(k0, cfg.K))
    LL = llf(Th)
    beta, log_z = 0.0, 0.0
    rec = dict(betas=[], tr=[])
    rung, n_sweeps_total = 0, 0
    while True:
        final = beta >= 1.0
        if not final:
            dl = np.asarray(LL)
            dl = np.where(np.isfinite(dl), dl, -np.inf)
            nb = next_beta(beta, dl, cfg.ess_target * cfg.K) if plan is None else plan["betas"][rung]
            lw = (nb - beta) * dl
            log_z += float(logsumexp(lw) - np.log(cfg.K))
            key, kr, kf = jax.random.split(key, 3)
            X_fit = np.asarray(Th[jax.random.categorical(kf, jnp.asarray(lw), shape=(cfg.K,))])
            idx = K_.systematic_resample(kr, jnp.asarray(lw))
            Th, LL = Th[idx], LL[idx]
            beta = nb
            rec["betas"].append(beta)
        else:
            X_fit = np.asarray(Th)
        if plan is None:
            mu, S = T_.shrink_cov(X_fit)
            L = np.linalg.cholesky(S)
        else:
            mu, L = plan["tr"][min(rung, len(plan["tr"]) - 1)]
        rec["tr"].append((mu, L))
        n_sw = cfg.n_final if final else cfg.n_sweeps
        key, kk = jax.random.split(key)
        Th, LL, _ = mutate(kk, Th, jnp.float64(beta), jnp.asarray(mu), jnp.asarray(L), jnp.zeros(n_sw))
        n_sweeps_total += n_sw
        rung += 1
        if final or rung > cfg.max_rungs:
            break
    return np.asarray(Th), log_z, rec, n_sweeps_total


def run_hoist(model: LinearModel, key, cfg: HoistConfig = HoistConfig()):
    t0 = time.perf_counter()
    mutate, llf, flops_sweep, B = build_sweep(model, cfg)
    k1, k2 = jax.random.split(key)
    Th1, lz1, rec, ns1 = _pass(model, k1, cfg, mutate, llf)
    out = dict(theta=Th1, log_z=lz1, log_z_pilot=lz1, sweeps=ns1, betas=rec["betas"])
    if cfg.two_pass:
        Th2, lz2, _, ns2 = _pass(model, k2, cfg, mutate, llf, rec)
        out.update(theta=np.concatenate([Th1, Th2]), log_z=lz2, sweeps=ns1 + ns2)
    N, d = model.X.shape
    out["flops"] = cfg.K * out["sweeps"] * flops_sweep
    out["grad_equiv"] = out["flops"] / (4.0 * N * d)  # one HMC gradient ~ 2 matvecs fwd + bwd
    out["wall"] = time.perf_counter() - t0
    return out
