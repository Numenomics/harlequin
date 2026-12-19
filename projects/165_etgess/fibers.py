"""Escape 1 / Upgrade 4: integrate latent fibers instead of differentiating them.

A ``FiberModel`` declares globals phi (d_glob) and N conditionally independent latent
blocks z_b (d_b each):

    log p(phi, z) = log_glob(phi) + sum_b log_local(phi, z_b, b).

One "forward pass" evaluates log_local at one point per block for all N blocks at once.

* d_b <= 2: derivative-free finite-difference Newton (a few forward passes) tracks the
  conditional centre m_b(phi) and scale C_b(phi), then a tensor Gauss-Hermite rule integrates
  z_b out. The phi-marginal goes to the ET-GESS bridge (etgess.py), which returns phi
  particles and log Z_GH.
* d_b >= 3: the same Newton step gives a Laplace marginal; it only seeds phi.
* log Z. For d_b <= 2 it is the replay estimate on the GH marginal; the GH error is bounded
  by comparing nested rules (q vs q + 6 nodes) at the posterior mean phi. It is typically
  1e-9 per block, so it stays negligible even at N = 1000 blocks. For d_b >= 3, the lift
  weights p_b / (Z_b q_b) correct the Laplace marginal, and k-hat is reported. The O(N)
  variance wall applies there; the correction is dropped when k-hat > 0.7. An IS lift for
  d_b <= 2 would add O(N) variance for no gain: measured per-block log-weight sd 1.6 with a
  t_5 proposal, against GH error 4e-9.
* lift: z_b | phi ~ t_5(GH or Laplace moments) only seeds the polish chain.
* polish (exact, T0): per-block conditional SIR (Q candidates, Suwa-Todo slot move) for
  z_b | phi in parallel, plus shifted-ellipse phi moves on the centred target
  (phi | z) and, when the model gives a non-centring, on the non-centred target
  (phi | eps) as well: zeroth-order ASIS interweaving.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

import kernels as K_
import transport as T_
from etgess import ETGESSConfig, run_etgess


@dataclass(frozen=True)
class FiberModel:
    d_glob: int
    n_blocks: int
    d_b: int
    log_glob: Callable
    log_local: Callable  # (phi, z_b (d_b,), b) -> scalar
    z_init: np.ndarray  # (N, d_b) Newton start (fixed, so the marginal is a function of phi)
    z_scale: np.ndarray  # (N, d_b)
    to_eps: Optional[Callable] = None  # (phi, z_b, b) -> eps_b
    from_eps: Optional[Callable] = None  # (phi, eps_b, b) -> (z_b, log|dz/deps|)


@dataclass(frozen=True)
class FiberConfig:
    n_newton: int = 4
    gh_nodes: tuple = (0, 15, 9)  # per d_b (index 1 and 2)
    gh_check_extra: int = 6
    s_min: float = 1e-6
    s_max: float = 1e3
    t_nu: float = 5.0
    Q: int = 32
    n_polish: int = 40
    smc: ETGESSConfig = field(default_factory=lambda: ETGESSConfig(K=128, n_sweeps=2, n_final=4, P=16))
    interweave: bool = True


@dataclass
class FiberResult:
    phi: np.ndarray
    z: np.ndarray
    log_z_marg: float
    log_z: float
    khat: float
    n_forward: int
    wall: float
    info: dict


def _local_all(model):
    idx = jnp.arange(model.n_blocks)
    return lambda phi, Z: jax.vmap(model.log_local, (None, 0, 0))(phi, Z, idx)


def _fd_stencil(d_b):
    """Offsets (in units of h) for gradient + Hessian by central / mixed differences."""
    pts = [np.zeros(d_b)]
    for i in range(d_b):
        e = np.zeros(d_b); e[i] = 1.0
        pts += [e, -e]
    for i in range(d_b):
        for j in range(i + 1, d_b):
            e = np.zeros(d_b); e[i] = e[j] = 1.0
            pts.append(e)
    return np.array(pts)


def make_block_geometry(model: FiberModel, cfg: FiberConfig, extra_nodes: int = 0):
    """Returns geom(phi) -> (m (N,d_b), Lc (N,d_b,d_b) cov-Cholesky, logZ (N,), mean, cov) and
    the forward-pass count of one call."""
    d_b = model.d_b
    f_all = _local_all(model)
    st = jnp.asarray(_fd_stencil(d_b))
    n_st = st.shape[0]
    iu = [(i, j) for i in range(d_b) for j in range(i + 1, d_b)]
    use_gh = d_b <= 2
    if use_gh:
        q = cfg.gh_nodes[d_b] + extra_nodes
        x1, w1 = np.polynomial.hermite.hermgauss(q)
        grids = np.meshgrid(*([x1] * d_b), indexing="ij")
        X = np.stack([g.ravel() for g in grids], -1)  # (q^d_b, d_b)
        lW = np.sum(np.log(np.stack(np.meshgrid(*([w1] * d_b), indexing="ij"), -1).reshape(-1, d_b)), -1)
        X, lW = jnp.asarray(X), jnp.asarray(lW)
    z0 = jnp.asarray(model.z_init)
    s0 = jnp.asarray(model.z_scale)

    def newton(phi):
        def body(carry, _):
            m, h = carry
            P = m[None] + st[:, None, :] * h[None]  # (n_st, N, d_b)
            F = jax.vmap(lambda Z: f_all(phi, Z))(P)  # (n_st, N)
            F = jnp.where(jnp.isfinite(F), F, -1e300)
            f0 = F[0]
            fp, fm = F[1 : 1 + 2 * d_b : 2].T, F[2 : 2 + 2 * d_b : 2].T  # (N, d_b)
            g = (fp - fm) / (2 * h)
            Hd = (fp + fm - 2 * f0[:, None]) / h**2
            H = jax.vmap(jnp.diag)(Hd)
            for n_, (i, j) in enumerate(iu):
                fij = F[1 + 2 * d_b + n_]
                hij = (fij - fp[:, i] - fp[:, j] + f0) / (h[:, i] * h[:, j])
                H = H.at[:, i, j].set(hij).at[:, j, i].set(hij)
            lam, V = jnp.linalg.eigh(-H)
            lam = jnp.clip(jnp.where(jnp.isfinite(lam), lam, 1.0), cfg.s_max**-2, cfg.s_min**-2)
            Cov = jnp.einsum("nij,nj,nkj->nik", V, 1.0 / lam, V)
            step = jnp.einsum("nij,nj->ni", Cov, jnp.where(jnp.isfinite(g), g, 0.0))
            sd = jnp.sqrt(jnp.diagonal(Cov, axis1=1, axis2=2))
            step = jnp.clip(step, -3 * sd, 3 * sd)
            return (m + step, sd), Cov

        (m, sd), Covs = jax.lax.scan(body, (z0, s0), None, length=cfg.n_newton)
        Cov = Covs[-1]
        return m, Cov

    def geom(phi):
        m, Cov = newton(phi)
        Lc = jnp.linalg.cholesky(Cov + 1e-300 * jnp.eye(d_b))
        logdetL = jnp.sum(jnp.log(jnp.diagonal(Lc, axis1=1, axis2=2)), -1)
        if use_gh:
            Zq = m[None] + jnp.sqrt(2.0) * jnp.einsum("nij,qj->qni", Lc, X)  # (q, N, d_b)
            Fq = jax.vmap(lambda Z: f_all(phi, Z))(Zq)  # (q, N)
            Fq = jnp.where(jnp.isfinite(Fq), Fq, -jnp.inf)
            lt = Fq + jnp.sum(X**2, -1)[:, None] + lW[:, None]
            logZ = logsumexp(lt, 0) + logdetL + 0.5 * d_b * jnp.log(2.0)
            wq = jnp.exp(lt - logsumexp(lt, 0))  # (q, N)
            mean = jnp.einsum("qn,qni->ni", wq, Zq)
            D = Zq - mean[None]
            cov = jnp.einsum("qn,qni,qnj->nij", wq, D, D)
        else:
            f0 = f_all(phi, m)
            logZ = f0 + 0.5 * d_b * jnp.log(2 * jnp.pi) + logdetL
            mean, cov = m, Cov
        return m, Lc, logZ, mean, cov

    n_fwd = cfg.n_newton * n_st + (X.shape[0] if use_gh else 1)
    return geom, n_fwd


def _mvt_logpdf(x, m, L, nu):
    d = x.shape[-1]
    sol = jax.scipy.linalg.solve_triangular(L, x - m, lower=True)
    q = jnp.sum(sol**2)
    return (
        gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu) - 0.5 * d * jnp.log(nu * jnp.pi)
        - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * (nu + d) * jnp.log1p(q / nu)
    )


def _mvt_sample(key, m, L, nu, n):
    d = m.shape[-1]
    k1, k2 = jax.random.split(key)
    g = jax.random.normal(k1, (n, d), m.dtype)
    s = jnp.sqrt(nu / jax.random.chisquare(k2, nu, (n, 1), m.dtype))
    return m + (g * s) @ L.T


def run_fiber(model: FiberModel, key, cfg: FiberConfig = FiberConfig(), verbose=False) -> FiberResult:
    t0 = time.perf_counter()
    geom, n_geom = make_block_geometry(model, cfg)
    f_all = _local_all(model)
    N, d_b, dg = model.n_blocks, model.d_b, model.d_glob
    nu = cfg.t_nu

    def log_marg(phi):
        return model.log_glob(phi) + jnp.sum(geom(phi)[2])

    key, k1 = jax.random.split(key)
    res = run_etgess(log_marg, dg, k1, cfg.smc, verbose=verbose)
    n_fwd = res.n_evals * n_geom
    PHI = jnp.asarray(res.x)
    Kp = PHI.shape[0]

    # ---------------------------------------------------------------- lift (IS-corrected)
    tl = 1.2  # proposal scale inflation for the t_5 lift / cSIR proposals
    Q_lift = cfg.Q if d_b >= 3 else 1

    def lift_one(key, phi):
        _, _, logZ, mean, cov = geom(phi)
        Lq = jnp.linalg.cholesky(cov * tl**2 + 1e-12 * jnp.eye(d_b))
        k_draw, k_pick = jax.random.split(key)
        keys = jax.random.split(k_draw, N)
        if Q_lift == 1:
            Z = jax.vmap(lambda k, m, L: _mvt_sample(k, m, L, nu, 1)[0])(keys, mean, Lq)
            lq = jax.vmap(lambda z, m, L: _mvt_logpdf(z, m, L, nu))(Z, mean, Lq)
            lw = f_all(phi, Z) - logZ - lq
            return Z, jnp.sum(lw)
        # Factorized per-block SIR (d_b >= 3): average Q_lift draws per block before
        # summing across blocks, avoiding O(N) product-weight Jensen collapse that
        # CLT-masks into a light-tailed Gaussian with misleadingly low Pareto k-hat.
        cand = jax.vmap(lambda k, m, L: _mvt_sample(k, m, L, nu, Q_lift))(keys, mean, Lq)  # (N, Q, d_b)
        Fq = jax.vmap(lambda Zq: f_all(phi, Zq))(jnp.swapaxes(cand, 0, 1)).T  # (N, Q)
        lq = jax.vmap(lambda C_, m, L: jax.vmap(lambda z: _mvt_logpdf(z, m, L, nu))(C_))(cand, mean, Lq)
        lw_b = jnp.where(jnp.isfinite(Fq), Fq - logZ[:, None] - lq, -jnp.inf)  # (N, Q)
        log_ratio_b = logsumexp(lw_b, axis=1) - jnp.log(Q_lift)  # (N,)
        pick = jax.vmap(lambda l, k_: jax.random.categorical(k_, l))(lw_b, jax.random.split(k_pick, N))
        Z = cand[jnp.arange(N), pick]
        return Z, jnp.sum(log_ratio_b)

    key, k2, k3 = jax.random.split(key, 3)
    Z, LW = jax.jit(jax.vmap(lift_one))(jax.random.split(k2, Kp), PHI)
    n_fwd += Kp * (n_geom + Q_lift)
    LW = np.asarray(LW)
    from shared.metrics import pareto_khat

    khat = pareto_khat(LW) if np.all(np.isfinite(LW)) else float("inf")
    info = dict(smc_betas=len(res.betas), smc_evals=res.n_evals, n_geom=n_geom, log_z_pilot=res.info["log_z_pilot"])
    if d_b <= 2:
        geom2, n2 = make_block_geometry(model, cfg, cfg.gh_check_extra)
        phi_bar = jnp.asarray(res.x.mean(0))
        gh_err = float(jnp.sum(jnp.abs(geom2(phi_bar)[2] - geom(phi_bar)[2])))
        n_fwd += n2 + n_geom
        info["gh_err_bound"] = gh_err
        log_z = res.log_z
    else:
        info["log_z_laplace"] = res.log_z
        log_z = res.log_z + float(logsumexp(LW) - np.log(Kp)) if khat < 0.7 else float("nan")
        if khat < 0.7:
            idx = K_.systematic_resample(k3, jnp.asarray(LW))
            PHI, Z = PHI[idx], Z[idx]

    # ---------------------------------------------------------------- polish (exact)
    mu_g, S_g = T_.shrink_cov(np.asarray(PHI))
    Lg = jnp.asarray(np.linalg.cholesky(S_g))
    mu_g = jnp.asarray(mu_g)
    Lginv = jnp.linalg.inv(Lg)
    theta = jnp.asarray(K_.angle_template(cfg.smc.P, cfg.smc.theta_min))
    nu_ref = cfg.smc.nu_ref
    has_nc = cfg.interweave and model.to_eps is not None
    idx_b = jnp.arange(N)

    def joint(phi, Zb):
        return model.log_glob(phi) + jnp.sum(f_all(phi, Zb))

    def phi_move(key, phi, target):
        """Shifted-ellipse move on whitened phi with per-coordinate t scales."""
        k_s, k_e = jax.random.split(key)
        y = Lginv @ (phi - mu_g)
        S = K_.t_scale_gibbs(k_s, y, nu_ref)

        def logL(Y):
            P_ = mu_g[None] + Y @ Lg.T
            v = jax.vmap(target)(P_)
            return v - jnp.sum(K_.log_t1(Y, nu_ref), -1), None

        ell0 = target(phi) - jnp.sum(K_.log_t1(y, nu_ref))
        y2, _, _, _ = K_.ellipse_st(k_e, y, ell0, None, S, theta, logL)
        return mu_g + Lg @ y2

    def polish_one(key, phi, Zb):
        def sweep(carry, k):
            phi, Zb, acc = carry
            k_z, k_c, k_n = jax.random.split(k, 3)
            # (a) z_b | phi: per-block cSIR, all blocks in parallel
            _, _, _, mean, cov = geom(phi)
            Lq = jnp.linalg.cholesky(cov * tl**2 + 1e-12 * jnp.eye(d_b))
            kb = jax.random.split(k_z, N)
            cand = jax.vmap(lambda k_, m, L: _mvt_sample(k_, m, L, nu, cfg.Q - 1))(kb, mean, Lq)  # (N,Q-1,d_b)
            cand_t = jnp.swapaxes(cand, 0, 1)  # (Q-1, N, d_b)
            Fc = jax.vmap(lambda Zc: f_all(phi, Zc))(cand_t).T  # (N, Q-1)
            lqc = jax.vmap(lambda C_, m, L: jax.vmap(lambda z: _mvt_logpdf(z, m, L, nu))(C_))(cand, mean, Lq)
            f0 = f_all(phi, Zb)
            lq0 = jax.vmap(lambda z, m, L: _mvt_logpdf(z, m, L, nu))(Zb, mean, Lq)
            ell = jnp.concatenate([(f0 - lq0)[:, None], jnp.where(jnp.isfinite(Fc), Fc - lqc, -jnp.inf)], 1)
            allc = jnp.concatenate([Zb[:, None], cand], 1)  # (N, Q, d_b)
            bsel = jax.vmap(lambda l, k_: K_.suwa_todo_step(l, 0, k_))(ell, jax.random.split(k_st := jax.random.fold_in(k_z, 1), N))
            Zb = allc[idx_b, bsel]
            acc = acc + jnp.mean(bsel != 0)
            # (b) centred phi | z
            phi = phi_move(k_c, phi, lambda p: joint(p, Zb))
            # (c) non-centred phi | eps
            if has_nc:
                E = jax.vmap(model.to_eps, (None, 0, 0))(phi, Zb, idx_b)

                def nc_target(p):
                    Zp, ld = jax.vmap(model.from_eps, (None, 0, 0))(p, E, idx_b)
                    return joint(p, Zp) + jnp.sum(ld)

                phi = phi_move(k_n, phi, nc_target)
                Zb = jax.vmap(model.from_eps, (None, 0, 0))(phi, E, idx_b)[0]
            return (phi, Zb, acc), None

        (phi, Zb, acc), _ = jax.lax.scan(sweep, (phi, Zb, 0.0), jax.random.split(key, cfg.n_polish))
        return phi, Zb, acc / cfg.n_polish

    key, k4 = jax.random.split(key)
    PHI, Z, acc = jax.jit(jax.vmap(polish_one))(jax.random.split(k4, Kp), PHI, Z)
    per_sweep = n_geom + cfg.Q + 1 + 2 * (cfg.smc.P - 1) * (1 + int(has_nc))
    n_fwd += Kp * cfg.n_polish * per_sweep
    info["csir_moved"] = float(jnp.mean(acc))
    return FiberResult(np.asarray(PHI), np.asarray(Z), res.log_z, log_z, khat, int(n_fwd), time.perf_counter() - t0, info)
