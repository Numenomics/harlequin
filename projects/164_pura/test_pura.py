"""Falsification tests for pura.py.

Run all:   uv run pytest -q -s projects/164_pura/test_pura.py
Fast ones: uv run pytest -q -s projects/164_pura/test_pura.py -m "not slow"
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from pura import PURA, Config, apply_L, build_atlas, secant_spd, suwa_todo_matrix  # noqa: E402


def _chart_cov(atlas, m, d):
    ch = jax.tree.map(lambda a: a[m], atlas)
    L = np.asarray(jax.vmap(lambda e: apply_L(ch, e))(jnp.eye(d))).T
    return L, L @ L.T


def _rot45_sigma(d, cond):
    R = np.eye(d)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    for i in range(0, d - 1, 2):
        R[i : i + 2, i : i + 2] = [[c, -s], [s, c]]
    return R @ np.diag(np.logspace(-0.5, 0.5, d) * np.sqrt(cond) ** np.linspace(-1, 1, d) / np.logspace(-0.5, 0.5, d)) @ R.T


def _spiked(d, rng, spikes, lo=-1.0, hi=1.0):
    U, _ = np.linalg.qr(rng.normal(size=(d, len(spikes))))
    return np.diag(np.logspace(lo, hi, d) ** 2) + U @ np.diag(spikes) @ U.T


# ----------------------------------------------------------------------------- primitives


def test_suwa_todo_balance():
    rng = np.random.default_rng(0)
    for P in (2, 3, 4, 7):
        for _ in range(100):
            w = rng.exponential(size=P) ** 3
            w = np.r_[w.max(), np.delete(w, w.argmax())]
            v = np.asarray(suwa_todo_matrix(jnp.asarray(w)))
            assert np.allclose(v.sum(1), w) and np.allclose(v.sum(0), w)
            assert (v >= -1e-15).all()


# ----------------------------------------------------------------------------- test 1


def test_secant_nonequilibrium_cancellation():
    """Wrong anisotropic cloud N(b, A) in 8-D, scores of N(0, Sigma) with cond 1e5 rotated 45 deg."""
    d, k = 8, 20
    rng = np.random.default_rng(1)
    Sig = _rot45_sigma(d, 1e5)
    assert 0.9e5 < np.linalg.cond(Sig) < 1.1e5
    H = np.linalg.inv(Sig)
    A = np.diag(rng.uniform(0.1, 10.0, d))
    Z = rng.multivariate_normal(rng.normal(size=d) * 3, A, size=k)
    S = -Z @ H
    Za = (Z - Z.mean(0)).T / np.sqrt(k - 1)
    Sa = (S - S.mean(0)).T / np.sqrt(k - 1)
    E = np.asarray(secant_spd(jnp.asarray(Za), jnp.asarray(Sa)))
    rel = np.linalg.norm(E - Sig) / np.linalg.norm(Sig)
    print(f"\n[T1] bare A#B^-1 rel err {rel:.2e}")
    assert rel < 1e-10
    for geo in ("geomean", "dlr"):
        at = build_atlas(jnp.asarray(Z), jnp.asarray(S), k, d, ridge=0.0, clip=(1e-300, 1e300),
                         trust=1e9, geometry=geo, dlr_iters=200)
        _, C = _chart_cov(at, 0, d)
        rel = np.linalg.norm(C - Sig) / np.linalg.norm(Sig)
        cerr = np.abs(np.asarray(at.c[0])).max()
        print(f"[T1] build_atlas[{geo}] chart rel err {rel:.2e}, centre err {cerr:.1e}")
        assert rel < 1e-8 and cerr < 1e-6


def test_dlr_high_dim_exact():
    """d=200 >> k=20: geomean is not exact, dlr is (diag + rank-6 Gaussian, off-equilibrium cloud)."""
    d, k = 200, 20
    rng = np.random.default_rng(2)
    Sig = _spiked(d, rng, [1e2, 3e2, 1e3, 3e3, 1e4, 3e4])
    H = np.linalg.inv(Sig)
    Z = rng.normal(size=(64, d)) @ np.linalg.cholesky(0.3 * Sig + np.diag(rng.uniform(0.2, 5, d))).T + 4.0
    S = -Z @ H
    out = {}
    for geo in ("geomean", "dlr"):
        at = build_atlas(jnp.asarray(Z), jnp.asarray(S), k, 8, shrink="none", trust=1e9, geometry=geo, dlr_iters=200)
        L, _ = _chart_cov(at, 0, d)
        ev = np.linalg.eigvalsh(L.T @ H @ L)
        out[geo] = np.sqrt(0.5 * np.sum((ev - 1) ** 2))  # sd of ell_m(y) over the typical shell
    print(f"\n[T1b] sd of log-weight over sqrt(d) shell: geomean {out['geomean']:.2f}, dlr {out['dlr']:.2e}")
    assert out["dlr"] < 1e-2 < 1.0 < out["geomean"]


# ----------------------------------------------------------------------------- test 2


@pytest.mark.slow
def test_gaussian_one_step_200d():
    d = 200
    rng = np.random.default_rng(3)
    Sig = _spiked(d, rng, [1e2, 3e2, 1e3, 3e3, 1e4, 3e4])
    Lc = np.linalg.cholesky(Sig)
    Hj = jnp.asarray(np.linalg.inv(Sig))
    cfg = Config(L_steps=1, theta_lo=np.pi / 2, theta_hi=np.pi / 2)
    s = PURA(lambda x: -0.5 * x @ Hj @ x, d, cfg=cfg)
    sw = s.make_swarm(rng.normal(size=(2 * cfg.M, d)) @ Lc.T)
    key = jax.random.PRNGKey(0)
    xs, acc, gn, div = [], [], [], []
    for _ in range(12):
        key, k = jax.random.split(key)
        sw, st = s.sweep(sw, 1.0, k)
        xs.append(np.asarray(sw.X))
        acc.append(float(st["acc"])), gn.append(float(st["gnorm"])), div.append(float(st["div"]))
    W = np.array(xs) @ np.linalg.inv(Lc).T
    ac = np.mean([np.corrcoef(W[:-1, :, j].ravel(), W[1:, :, j].ravel())[0, 1] for j in range(d)])
    print(f"\n[T2] acc {np.mean(acc):.4f}  |grad_y ell| {np.mean(gn):.2e} (|y|~{np.sqrt(d):.1f})  "
          f"lag-1 {ac:+.4f}  whitened var {W.var((0, 1)).mean():.3f}  div {np.mean(div):.3f}")
    assert np.mean(acc) > 0.95 and abs(ac) < 0.05 and np.mean(gn) < 0.1 and max(div) == 0


# ----------------------------------------------------------------------------- test 3


def bimodal_200d(seed=3):
    d = 200
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    S1 = np.diag(np.logspace(-0.5, 0.5, d) ** 2) + U[:, :2] @ np.diag([20.0, 50.0]) @ U[:, :2].T
    S2 = np.diag(np.logspace(0.5, -0.5, d) ** 2 * 2.0) + np.outer(U[:, 2], U[:, 2]) * 10
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    sep = 30 * max(np.sqrt(u @ S1 @ u), np.sqrt(u @ S2 @ u))
    mus = [np.zeros(d), sep * u]
    w = np.array([0.2, 0.8])
    Ls = [np.linalg.cholesky(S) for S in (S1, S2)]
    Hs = [jnp.asarray(np.linalg.inv(S)) for S in (S1, S2)]
    lc = [np.log(w[i]) - 0.5 * d * np.log(2 * np.pi) - np.sum(np.log(np.diag(Ls[i]))) for i in range(2)]
    mj = [jnp.asarray(m) for m in mus]

    def lp(x):
        a = [lc[i] - 0.5 * (x - mj[i]) @ Hs[i] @ (x - mj[i]) for i in range(2)]
        return jnp.logaddexp(a[0], a[1])

    return lp, mus, Ls, u, sep, rng


@pytest.mark.slow
def test_multimodal_teleport_200d():
    lp, mus, Ls, u, sep, rng = bimodal_200d()
    d, K = 200, 256
    n1 = int(0.75 * K)  # 75% of the swarm in the light mode (true weight 0.2)
    X = np.vstack([mus[0] + rng.normal(size=(n1, d)) @ Ls[0].T, mus[1] + rng.normal(size=(K - n1, d)) @ Ls[1].T])
    s = PURA(lp, d)
    sw = s.make_swarm(X[rng.permutation(K)])
    key = jax.random.PRNGKey(1)
    shares, divs = [], []
    for _ in range(10):
        key, k = jax.random.split(key)
        sw, st = s.sweep(sw, 1.0, k)
        shares.append(float(np.mean(np.asarray(sw.X) @ u > sep / 2)))
        divs.append(float(st["div"]))
    print(f"\n[T3] heavy-mode share by sweep: {np.round(shares, 3).tolist()}  max div rate {max(divs):.3f}")
    # binomial sd of a share at K=256 is 0.025, so +-0.03 is ~1.2 sd: judge the last 4 sweeps' mean
    assert abs(np.mean(shares[-4:]) - 0.8) < 0.03
    assert max(divs) < 0.02


# ----------------------------------------------------------------------------- test 4


def _targets():
    sys.path.insert(0, os.path.join(HERE, "..", "162_wbpce"))
    import targets

    return targets


@pytest.mark.slow
def test_eight_schools_logz_and_marginals():
    t = _targets().eight_schools()
    log_2pi = float(np.log(2.0 * np.pi))

    def es_log_prior(th):
        mu, lt, theta = th[0], th[1], th[2:]
        tau = jnp.exp(lt)
        lp = -0.5 * (mu / 5.0) ** 2 - jnp.log(5.0) - 0.5 * log_2pi
        lp += jnp.log(2.0 / jnp.pi) - jnp.log(5.0) - jnp.log1p((tau / 5.0) ** 2) + lt
        lp += jnp.sum(-0.5 * ((theta - mu) / tau) ** 2 - lt - 0.5 * log_2pi)
        return lp

    def es_sample_prior(key, n):
        k1, k2, k3 = jax.random.split(key, 3)
        mu = 5.0 * jax.random.normal(k1, (n,))
        tau = jnp.clip(5.0 * jnp.abs(jax.random.cauchy(k2, (n,))), 1e-3, 1e3)
        lt = jnp.log(tau)
        theta = mu[:, None] + tau[:, None] * jax.random.normal(k3, (n, 8))
        return jnp.column_stack([mu, lt, theta])

    errs, pdivs, X = [], [], []
    for seed in range(4):
        sw, lz, diag = PURA(
            t.log_prob, t.dim, log_prior=es_log_prior, sample_prior=es_sample_prior
        ).run(jax.random.PRNGKey(seed), need_log_z=True)
        errs.append(lz - t.log_z)
        pdivs.append(float(np.mean([h["div"] for h in diag["polish"]])))
        X.append(np.asarray(sw.X))
    X = np.vstack(X)
    se = np.std(errs, ddof=1) / np.sqrt(len(errs))
    print(f"\n[T4a] logZ errors {np.round(errs, 3).tolist()}  mean {np.mean(errs):+.3f} +- {se:.3f}; "
          f"log_tau mean/sd {X[:, 1].mean():.3f}/{X[:, 1].std():.3f} vs {t.gold[:, 1].mean():.3f}/{t.gold[:, 1].std():.3f}; "
          f"polish div {np.round(pdivs, 4).tolist()}")
    assert abs(np.mean(errs)) < max(0.05, 3 * se)
    assert abs(X[:, 1].mean() - t.gold[:, 1].mean()) < 0.15 and abs(X[:, 1].std() / t.gold[:, 1].std() - 1) < 0.15
    assert max(pdivs) < 0.05


@pytest.mark.slow
def test_funnel_100d():
    t = _targets().funnel(dim=100)

    def funnel_sample_prior(key, n):
        k1, k2 = jax.random.split(key)
        v = 3.0 * jax.random.normal(k1, (n, 1))
        x = jnp.exp(0.5 * v) * jax.random.normal(k2, (n, t.dim - 1))
        return jnp.concatenate([v, x], axis=1)

    # 1. Likelihood-only tempering against the hierarchical prior avoids the 114-nat isotropic bridge barrier.
    errs, X, divs, accs = [], [], [], []
    for seed in range(2):
        sw, lz, diag = PURA(
            t.log_prob, t.dim, log_prior=t.log_prob, sample_prior=funnel_sample_prior
        ).run(jax.random.PRNGKey(seed), need_log_z=True)
        errs.append(lz - t.log_z)
        X.append(np.asarray(sw.X))
        divs.append(float(np.mean([h["div"] for h in diag["polish"]])))
        accs.append(float(np.mean([h["acc"] for h in diag["polish"]])))
    X = np.vstack(X)
    print(f"\n[T4b] lik-only/prior logZ errors {np.round(errs, 3).tolist()}; v mean/sd {X[:, 0].mean():.3f}/{X[:, 0].std():.3f} "
          f"vs 0/3; polish acc {np.round(accs, 3).tolist()} div {np.round(divs, 4).tolist()}")
    assert abs(X[:, 0].mean()) < 0.5 and abs(X[:, 0].std() / 3.0 - 1) < 0.15
    assert abs(np.mean(errs)) < 0.25 and min(accs) > 0.85 and max(divs) < 0.05

    # 2. Default lazy beta=1 initialization skips the tempering bridge when log Z is not requested.
    sw_lazy, lz_lazy, diag_lazy = PURA(t.log_prob, t.dim, s0=3.0, cfg=Config(n_warmup=12, n_polish=4)).run(jax.random.PRNGKey(0))
    assert np.isnan(lz_lazy)
    assert np.all(np.isfinite(sw_lazy.X))
    assert float(np.mean([h["acc"] for h in diag_lazy["polish"]])) > 0.85
