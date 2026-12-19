"""ET-GESS: annealed ensemble transport + shifted-ellipse Suwa-Todo, gradient-free.

    run_etgess(log_prob, dim, key, cfg) -> ETGESSResult

Path: log p_beta = (1 - beta) log p_0 + beta log p, with p_0 a normalised product Student-t
reference, so the running product of mean incremental weights estimates log Z of p.
Each rung:

1. picks beta' by bisection so the ESS of exp((beta' - beta)(log p - log p_0)) hits
   ``ess_target * K`` (cached values, zero target calls);
2. resamples systematically and refits the transport (transport.py) on the cloud;
3. maps x -> (c, z), then runs sweeps of
   per-coordinate t-scale Gibbs -> full-d shifted ellipse -> blocked ellipses -> component
   swap, all at fixed width (P forward calls per ellipse, C per swap).

Every move keeps p_beta invariant for any fitted transport, so the transport only changes
efficiency, never the target. The engine never calls a gradient.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import kernels as K_
import transport as T_


@dataclass(frozen=True)
class ETGESSConfig:
    K: int = 256
    P: int = 32
    theta_min: float = 1e-6
    nu_ref: float = 4.0  # latent reference product t_nu
    ess_target: float = 0.5
    n_sweeps: int = 3
    n_final: int = 30
    block_size: int | None = None
    init_loc: float | np.ndarray = 0.0
    init_scale: float | np.ndarray = 5.0
    init_nu: float = 4.0
    max_rungs: int = 300
    transport: T_.TransportConfig = field(default_factory=T_.TransportConfig)
    two_pass: bool = True


@dataclass
class ETGESSResult:
    x: np.ndarray
    log_z: float
    betas: list
    n_evals: int
    wall: float
    info: dict


def make_p0(dim, loc, scale, nu):
    loc = jnp.broadcast_to(jnp.asarray(loc, jnp.float64), (dim,))
    scale = jnp.broadcast_to(jnp.asarray(scale, jnp.float64), (dim,))

    def log_p0(x):
        return jnp.sum(K_.log_t1((x - loc) / scale, nu) - jnp.log(scale))

    def sample(key, n):
        return loc + scale * jax.random.t(key, nu, (n, dim), jnp.float64)

    return log_p0, sample


def _blocks(d, m):
    if m is None or m >= d:
        return None
    B = -(-d // m)
    M = np.zeros((B, d), bool)
    for b in range(B):
        M[b, b * m : (b + 1) * m] = True
    return jnp.asarray(M)


def build_rung_kernel(log_prob, log_p0, cfg: ETGESSConfig, d: int, C: int, has_tri: bool):
    theta = jnp.asarray(K_.angle_template(cfg.P, cfg.theta_min))
    masks = _blocks(d, cfg.block_size)
    nu_ref = cfg.nu_ref

    def full_params(arrs):
        return dict(
            comp=arrs["comp"],
            logw=arrs["logw"],
            resp_nu=cfg.transport.resp_nu,
            has_tri=has_tri,
            g_max=cfg.transport.g_max,
            q_cap=cfg.transport.q_cap,
        )

    def point_terms(params, c, z, beta):
        x, ld = T_.to_x(params, c, z)
        lp = log_prob(x)
        l0 = log_p0(x)
        lr = T_.log_resp(params, x)[c]
        lpi = (1.0 - beta) * l0 + beta * jnp.where(jnp.isfinite(lp), lp, -jnp.inf) + ld + lr
        return lpi, (lp, l0, x)

    def chain(key, params, beta, c, z, lp, l0, x):
        """n_sweeps of the full kernel for one particle (c, z) with cached (lp, l0, x)."""

        def log_L_batch(Z, c_):
            lpi, aux = jax.vmap(lambda zz: point_terms(params, c_, zz, beta))(Z)
            return lpi - jnp.sum(K_.log_t1(Z, nu_ref), -1), aux

        def ell_of(c_, z_, lp_, l0_, x_):
            ld = T_.to_z(params, c_, x_)[1]
            lr = T_.log_resp(params, x_)[c_]
            return (1.0 - beta) * l0_ + beta * lp_ + ld + lr - jnp.sum(K_.log_t1(z_, nu_ref))

        def sweep(carry, k):
            c_, z_, lp_, l0_, x_, ang = carry
            k_s, k_e, k_b, k_c = jax.random.split(k, 4)
            S = K_.t_scale_gibbs(k_s, z_, nu_ref)
            ell = ell_of(c_, z_, lp_, l0_, x_)
            z_, ell, (lp_, l0_, x_), da = K_.ellipse_st(
                k_e, z_, ell, (lp_, l0_, x_), S, theta, lambda Z: log_L_batch(Z, c_)
            )
            ang = ang + da
            if masks is not None:
                def blk(cb, inp):
                    z2, ell2, aux2 = cb
                    kb, m = inp
                    z2, ell2, aux2, _ = K_.ellipse_st(kb, z2, ell2, aux2, S, theta, lambda Z: log_L_batch(Z, c_), m)
                    return (z2, ell2, aux2), None

                (z_, ell, (lp_, l0_, x_)), _ = jax.lax.scan(
                    blk, (z_, ell, (lp_, l0_, x_)), (jax.random.split(k_b, masks.shape[0]), masks)
                )
            if C > 1:
                cs = jnp.arange(C)
                lpi, aux = jax.vmap(lambda cc: point_terms(params, cc, z_, beta))(cs)
                lpi = jnp.where(jnp.isfinite(lpi), lpi, -jnp.inf)
                c_new = K_.suwa_todo_step(lpi, c_, k_c).astype(c_.dtype)
                lp_, l0_, x_ = jax.tree.map(lambda A: A[c_new], aux)
                c_ = c_new
            return (c_, z_, lp_, l0_, x_, ang), None

        (c, z, lp, l0, x, ang), _ = jax.lax.scan(
            sweep, (c, z, lp, l0, x, 0.0), jax.random.split(key, cfg.n_sweeps)
        )
        return c, z, lp, l0, x, ang

    @partial(jax.jit, static_argnames=("n",))
    def run_rung(key, arrs, beta, X, LP, L0, n):
        params = full_params(arrs)
        k_c, k_m = jax.random.split(key)
        c = T_.assign_components(k_c, params, X) if C > 1 else jnp.zeros(X.shape[0], jnp.int32)
        Z = jax.vmap(lambda cc, xx: T_.to_z(params, cc, xx)[0])(c, X)
        keys = jax.random.split(k_m, X.shape[0])

        def many(key_, c_, z_, lp_, l0_, x_):
            def body(carry, kk):
                c2, z2, lp2, l02, x2, a2 = chain(kk, params, beta, *carry)
                return (c2, z2, lp2, l02, x2), a2

            carry, angs = jax.lax.scan(body, (c_, z_, lp_, l0_, x_), jax.random.split(key_, n))
            return carry, angs

        (c, Z, LP, L0, X), angs = jax.vmap(many)(keys, c, Z, LP, L0, X)
        return X, LP, L0, c, angs

    blocks = 0 if masks is None else int(masks.shape[0])
    evals_per_sweep = (1 + blocks) * (cfg.P - 1) + (C - 1 if C > 1 else 0)
    return run_rung, evals_per_sweep


def next_beta(beta, dl, target):
    """Largest beta' <= 1 with ESS(exp((beta' - beta) dl)) >= target (bisection, no calls)."""
    dl = np.where(np.isfinite(dl), dl, -np.inf)

    def ess(db):
        return K_.ess_of(db * dl) if np.any(np.isfinite(db * dl)) else 0.0

    if ess(1.0 - beta) >= target:
        return 1.0
    lo, hi = 0.0, 1.0 - beta
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ess(mid) >= target:
            lo = mid
        else:
            hi = mid
    return beta + max(lo, 1e-9)


def _smc_pass(log_prob, d, key, cfg, log_p0, sample_p0, kernels, plan=None, verbose=False, tag=""):
    """One annealed pass. With ``plan=None`` it adapts beta and the transports and records
    them; with a recorded plan it replays both, so every kernel is fixed before the pass
    starts and the log Z estimate is unbiased (Del Moral's identity needs fixed kernels)."""
    vlp = jax.jit(jax.vmap(log_prob))
    vl0 = jax.jit(jax.vmap(log_p0))
    key, k0 = jax.random.split(key)
    X = sample_p0(k0, cfg.K)
    LP, L0 = vlp(X), vl0(X)
    n_evals = cfg.K
    beta, log_z, betas = 0.0, 0.0, [0.0]
    rec = dict(betas=[], transports=[])
    info = dict(C=[], angle=[], inc=[], ess=[])
    rung = 0
    while True:
        final = beta >= 1.0
        if not final:
            dl = np.asarray(LP - L0)
            dl = np.where(np.isfinite(dl), dl, -np.inf)
            nb = next_beta(beta, dl, cfg.ess_target * cfg.K) if plan is None else plan["betas"][rung]
            lw = (nb - beta) * dl
            inc = float(logsumexp(lw) - np.log(cfg.K))
            log_z += inc
            info["inc"].append(inc)
            info["ess"].append(K_.ess_of(lw) / cfg.K)
            key, kr, kf = jax.random.split(key, 3)
            fit_idx = jax.random.categorical(kf, jnp.asarray(lw), shape=(cfg.K,))
            X_fit = np.asarray(X[fit_idx])
            idx = K_.systematic_resample(kr, jnp.asarray(lw))
            X, LP, L0 = X[idx], LP[idx], L0[idx]
            beta = nb
            betas.append(beta)
            rec["betas"].append(beta)
        else:
            X_fit = np.asarray(X)
        if plan is None:
            params, C = T_.fit_transport(X_fit, cfg.transport, seed=rung)
        else:
            params, C = plan["transports"][min(rung, len(plan["transports"]) - 1)]
        rec["transports"].append((params, C))
        has_tri = params["has_tri"]
        sig = (C, has_tri)
        if sig not in kernels:
            kernels[sig] = build_rung_kernel(log_prob, log_p0, cfg, d, C, has_tri)
        run_rung, eps = kernels[sig]
        arrs = dict(comp=params["comp"], logw=params["logw"])
        n_rep = cfg.n_final if final else 1
        key, kk = jax.random.split(key)
        X, LP, L0, c, angs = run_rung(kk, arrs, jnp.float64(beta), X, LP, L0, n=n_rep)
        n_evals += cfg.K * eps * cfg.n_sweeps * n_rep
        info["C"].append(C)
        info["angle"].append(float(jnp.mean(angs)) / max(cfg.n_sweeps, 1))
        if verbose:
            print(f"{tag}rung {rung:3d} beta={beta:.4g} C={C} tri={has_tri} logZ={log_z:.3f} "
                  f"mean|dtheta|={info['angle'][-1]:.3g} evals={n_evals}", flush=True)
        rung += 1
        if final or rung > cfg.max_rungs:
            break
    return np.asarray(X), log_z, betas, n_evals, info, rec


def run_etgess(log_prob, dim: int, key, cfg: ETGESSConfig = ETGESSConfig(), verbose: bool = False) -> ETGESSResult:
    """Adaptive pilot pass, then (if ``cfg.two_pass``) a replay pass with the pilot's frozen
    beta schedule and transports. The replay's log Z is unbiased in Z; the pilot's is not
    (its kernels depend on its own particles; measured +0.3..+1.2 nats at K=256, d=10).
    Samples from both passes target p; ``x`` stacks them."""
    t0 = time.perf_counter()
    log_p0, sample_p0 = make_p0(dim, cfg.init_loc, cfg.init_scale, cfg.init_nu)
    kernels = {}
    k1, k2 = jax.random.split(key)
    X1, lz1, betas, n1, info1, rec = _smc_pass(log_prob, dim, k1, cfg, log_p0, sample_p0, kernels, None, verbose, "pilot ")
    info = dict(pilot=info1, log_z_pilot=lz1)
    if not cfg.two_pass:
        return ETGESSResult(X1, lz1, betas, n1, time.perf_counter() - t0, info)
    X2, lz2, _, n2, info2, _ = _smc_pass(log_prob, dim, k2, cfg, log_p0, sample_p0, kernels, rec, verbose, "replay ")
    info["replay"] = info2
    return ETGESSResult(np.concatenate([X1, X2]), lz2, betas, n1 + n2, time.perf_counter() - t0, info)
