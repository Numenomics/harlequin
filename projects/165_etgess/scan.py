"""Escape 1, chains: embedded-HMM path updates contracted by ``jax.lax.associative_scan``.

A ``ChainModel`` has globals phi and a scalar latent path x_1..x_T:

    log p = log_glob(phi) + log_init(phi, x_1) + sum_t log_trans(phi, x_{t-1}, x_t)
            + sum_t log_obs(phi, x_t, t).

Path move (Neal's embedded HMM with an independent pool, exact). At each t, slot 0 holds
the current x_t and slots 1..Q-1 hold iid draws from a fixed proposal rho_t. A new path is
drawn from the Q^T pool paths with probability proportional to p(path) / prod_t rho_t(x_t).
The forward messages are prefix products of Q x Q log-potential matrices, computed by
``associative_scan`` in the (logsumexp, +) semiring in O(log T) parallel depth. Backward
sampling is exact. No autodiff anywhere.

rho_t comes from the *other half* of the chain ensemble (moments inflated by 1.5), so it
never depends on the chain it acts on. The two halves alternate.

phi moves use the shifted-ellipse Suwa-Todo kernel on whitened phi, given the path.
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


@dataclass(frozen=True)
class ChainModel:
    T: int
    d_glob: int
    log_glob: Callable
    log_init: Callable  # (phi, x1) -> scalar
    log_trans: Callable  # (phi, x_prev, x_next) -> scalar
    log_obs: Callable  # (phi, x, t) -> scalar
    phi_init: np.ndarray  # (d_glob,) starting point
    phi_scale: np.ndarray  # (d_glob,)
    x_scale: float = 1.0


@dataclass(frozen=True)
class ScanConfig:
    K: int = 64  # chains (two halves)
    Q: int = 16
    P: int = 32
    nu_ref: float = 4.0
    n_iter: int = 400
    n_warm: int = 100
    phi_moves: int = 2
    inflate: float = 1.5


def _logmatmul(A, B):
    return logsumexp(A[..., :, :, None] + B[..., None, :, :], axis=-2)


def path_logpot(model: ChainModel, phi, pool, rho_m, rho_s):
    """pool (T, Q). Returns v1 (Q,) and M (T-1, Q, Q) with log rho corrections."""
    t_idx = jnp.arange(model.T)
    lobs = jax.vmap(lambda xs, t: jax.vmap(lambda x: model.log_obs(phi, x, t))(xs))(pool, t_idx)
    lrho = -0.5 * ((pool - rho_m[:, None]) / rho_s[:, None]) ** 2 - jnp.log(rho_s)[:, None]
    unary = lobs - lrho
    v1 = jax.vmap(lambda x: model.log_init(phi, x))(pool[0]) + unary[0]
    trans = jax.vmap(
        lambda xp, xn: jax.vmap(lambda a: jax.vmap(lambda b: model.log_trans(phi, a, b))(xn))(xp)
    )(pool[:-1], pool[1:])
    M = trans + unary[1:, None, :]
    return v1, M


def sample_path(key, v1, M):
    """Exact draw of slot indices from the pool distribution via associative_scan prefixes."""
    prefix = jax.lax.associative_scan(_logmatmul, M)  # prefix[t] = M_1 ... M_{t+1}
    alpha = jnp.concatenate([v1[None], logsumexp(v1[None, :, None] + prefix, axis=1)], 0)  # (T, Q)
    T = alpha.shape[0]
    keys = jax.random.split(key, T)
    jT = jax.random.categorical(keys[-1], alpha[-1])

    def back(j_next, inp):
        a_t, M_t, k = inp
        j = jax.random.categorical(k, a_t + M_t[:, j_next])
        return j, j

    _, js = jax.lax.scan(back, jT, (alpha[:-1], M, keys[:-1]), reverse=True)
    return jnp.concatenate([js, jT[None]]), logsumexp(alpha[-1])


def run_scan(model: ChainModel, key, cfg: ScanConfig = ScanConfig(), verbose=False):
    t0 = time.perf_counter()
    T, dg, Q = model.T, model.d_glob, cfg.Q
    theta = jnp.asarray(K_.angle_template(cfg.P))
    half = cfg.K // 2
    t_idx = jnp.arange(T)

    def joint(phi, x):
        lt = jax.vmap(lambda a, b: model.log_trans(phi, a, b))(x[:-1], x[1:])
        lo = jax.vmap(lambda xx, t: model.log_obs(phi, xx, t))(x, t_idx)
        return model.log_glob(phi) + model.log_init(phi, x[0]) + jnp.sum(lt) + jnp.sum(lo)

    def chain_step(key, phi, x, rho_m, rho_s, mu_g, Lg):
        k_pool, k_path, k_phi = jax.random.split(key, 3)
        fresh = rho_m[:, None] + rho_s[:, None] * jax.random.normal(k_pool, (T, Q - 1))
        pool = jnp.concatenate([x[:, None], fresh], 1)
        v1, M = path_logpot(model, phi, pool, rho_m, rho_s)
        js, _ = sample_path(k_path, v1, M)
        x = pool[t_idx, js]
        moved = jnp.mean(js != 0)
        Lginv = jnp.linalg.inv(Lg)

        def phi_move(phi, k):
            k_s, k_e = jax.random.split(k)
            y = Lginv @ (phi - mu_g)
            S = K_.t_scale_gibbs(k_s, y, cfg.nu_ref)

            def logL(Y):
                v = jax.vmap(lambda yy: joint(mu_g + Lg @ yy, x))(Y)
                return v - jnp.sum(K_.log_t1(Y, cfg.nu_ref), -1), None

            ell0 = joint(phi, x) - jnp.sum(K_.log_t1(y, cfg.nu_ref))
            y2, _, _, _ = K_.ellipse_st(k_e, y, ell0, None, S, theta, logL)
            return mu_g + Lg @ y2, None

        phi, _ = jax.lax.scan(phi_move, phi, jax.random.split(k_phi, cfg.phi_moves))
        return phi, x, moved

    step_half = jax.jit(jax.vmap(chain_step, (0, 0, 0, None, None, None, None)))

    key, k0, k1 = jax.random.split(key, 3)
    PHI = jnp.asarray(model.phi_init)[None] + 0.1 * jnp.asarray(model.phi_scale)[None] * jax.random.normal(k0, (cfg.K, dg))
    X = model.x_scale * jax.random.normal(k1, (cfg.K, T))

    def moments(PHI_, X_):
        m = X_.mean(0)
        s = jnp.sqrt(X_.var(0) + 1e-6 * model.x_scale**2) * cfg.inflate
        mu = PHI_.mean(0)
        C = jnp.cov(PHI_.T).reshape(dg, dg) + 1e-8 * jnp.eye(dg)
        if PHI_.shape[0] < 4 * dg:
            C = jnp.diag(jnp.asarray(model.phi_scale) ** 2)
        return m, s, mu, jnp.linalg.cholesky(C)

    # warm-up proposals before the ensemble is informative: broad
    rho = (jnp.zeros(T), jnp.full(T, 2.0 * model.x_scale))
    gpre = (jnp.asarray(model.phi_init), jnp.diag(jnp.asarray(model.phi_scale)))
    trace_phi, moved_all = [], []
    for it in range(cfg.n_iter):
        for h in range(2):
            sl = slice(h * half, (h + 1) * half)
            ot = slice((1 - h) * half, (2 - h) * half)
            if it >= 3:
                m, s, mu, L = moments(PHI[ot], X[ot])
                rho, gpre = (m, s), (mu, L)
            key, kk = jax.random.split(key)
            p2, x2, mv = step_half(jax.random.split(kk, half), PHI[sl], X[sl], rho[0], rho[1], gpre[0], gpre[1])
            PHI = PHI.at[sl].set(p2)
            X = X.at[sl].set(x2)
            moved_all.append(float(mv.mean()))
        if it >= cfg.n_warm:
            trace_phi.append(np.asarray(PHI))
        if verbose and it % 50 == 0:
            print(f"iter {it} phi mean {np.asarray(PHI.mean(0)).round(3)} moved {moved_all[-1]:.3f}", flush=True)
    per_iter_fwd = (Q - 1) + cfg.phi_moves * (cfg.P - 1)  # in units of one full-path forward pass
    return dict(
        phi_trace=np.array(trace_phi),  # (n_keep, K, dg)
        x_final=np.asarray(X),
        n_forward=cfg.K * cfg.n_iter * per_iter_fwd,
        wall=time.perf_counter() - t0,
        moved=float(np.mean(moved_all[-20:])),
    )
