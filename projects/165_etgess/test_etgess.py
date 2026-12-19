"""Exactness tests for the ET-GESS kernels. Run: uv run pytest projects/165_etgess -q"""

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.scipy.special import logsumexp  # noqa: E402

import shared  # noqa: E402,F401
import etgess as E  # noqa: E402
import kernels as K  # noqa: E402
import transport as T  # noqa: E402


def test_suwa_todo_preserves_weights():
    lw = jnp.log(jnp.array([0.05, 0.3, 0.0, 0.1, 0.55, 0.02]))
    w = np.exp(np.asarray(lw))
    w /= w.sum()
    n = 200_000
    a = jax.random.categorical(jax.random.PRNGKey(0), lw, shape=(n,))
    b = jax.vmap(lambda aa, k: K.suwa_todo_step(lw, aa, k))(a, jax.random.split(jax.random.PRNGKey(1), n))
    freq = np.bincount(np.asarray(b), minlength=6) / n
    assert np.all(np.abs(freq - w) < 4 * np.sqrt(w * (1 - w) / n) + 1e-12)
    assert freq[2] == 0.0


def test_transport_roundtrip_and_logdet():
    rng = np.random.default_rng(0)
    n, d = 2000, 4
    v = 1.5 * rng.normal(size=n)
    x1 = np.exp(v / 2) * rng.normal(size=n)  # funnel child
    x2 = 0.5 * v**2 + rng.normal(size=n)  # banana child
    x3 = rng.normal(size=n)
    X = np.column_stack([x1, x3, v, x2])  # parent deliberately not first
    params, C = T.fit_transport(X, T.TransportConfig())
    assert params["has_tri"] and C == 1
    perm = np.asarray(params["comp"]["perm"][0])
    assert list(perm).index(2) < list(perm).index(0)  # variance-DAG puts v before its child
    x = jnp.asarray(X[:5])
    for xi in x:
        z, ld_fwd = T.to_z(params, 0, xi)
        xb, ld_inv = T.to_x(params, 0, z)
        assert np.allclose(xb, xi, atol=1e-8)
        assert np.isclose(ld_fwd, ld_inv, atol=1e-8)
        J = jax.jacfwd(lambda zz: T.to_x(params, 0, zz)[0])(z)
        assert np.isclose(np.linalg.slogdet(np.asarray(J))[1], ld_inv, atol=1e-6)


def _exact_kernel_check(log_prob, X, transport_X, d, beta=1.0, n=10):
    log_p0, _ = E.make_p0(d, 0.0, 5.0, 4.0)
    params, C = T.fit_transport(transport_X, T.TransportConfig())
    cfg = E.ETGESSConfig(K=X.shape[0], n_sweeps=1)
    run, _ = E.build_rung_kernel(log_prob, log_p0, cfg, d, C, params["has_tri"])
    LP, L0 = jax.vmap(log_prob)(X), jax.vmap(log_p0)(X)
    Y, LPy, _, _, _ = run(jax.random.PRNGKey(3), dict(comp=params["comp"], logw=params["logw"]), jnp.float64(beta), X, LP, L0, n=n)
    assert np.allclose(LPy, jax.vmap(log_prob)(Y), atol=1e-8)
    return np.asarray(Y)


def test_ellipse_kernel_invariant_under_wrong_transport():
    d = 3
    rng = np.random.default_rng(1)
    A = np.array([[1.0, 0, 0], [0.9, 0.5, 0], [0.0, -0.3, 2.0]])
    lp = lambda x: -0.5 * jnp.sum(jnp.linalg.solve(jnp.asarray(A), x - 1.0) ** 2)  # noqa: E731
    X = 1.0 + rng.normal(size=(20000, d)) @ A.T
    Xbad = rng.standard_t(3, size=(3000, d)) * 3 + 2  # transport fitted to the wrong cloud
    Y = _exact_kernel_check(lp, jnp.asarray(X), Xbad, d)
    se = np.sqrt(np.diag(A @ A.T) / 20000)
    assert np.all(np.abs(Y.mean(0) - 1.0) < 5 * se)
    assert np.allclose(np.cov(Y.T), A @ A.T, atol=0.1)


def test_two_pass_log_z_close_on_gaussian():
    d = 5
    s = np.linspace(0.3, 2.0, d)
    lp = lambda x: -0.5 * jnp.sum((x / s) ** 2) - jnp.sum(jnp.log(s)) - 0.5 * d * jnp.log(2 * jnp.pi)  # noqa: E731
    zs = [E.run_etgess(lp, d, jax.random.PRNGKey(k), E.ETGESSConfig(K=128, n_final=1)).log_z for k in range(6)]
    assert abs(np.mean(zs)) < 0.3, zs  # replay sd ~0.25 per run at K=128


def test_associative_scan_matches_enumeration():
    import scan as S

    rng = np.random.default_rng(0)
    Tn, Q = 4, 3
    v1 = jnp.asarray(rng.normal(size=Q))
    M = jnp.asarray(rng.normal(size=(Tn - 1, Q, Q)))
    lw = {}
    for path in itertools.product(range(Q), repeat=Tn):
        lw[path] = float(v1[path[0]] + sum(M[t, path[t], path[t + 1]] for t in range(Tn - 1)))
    logZ = logsumexp(np.array(list(lw.values())))
    n = 60000
    js, lz = jax.vmap(lambda k: S.sample_path(k, v1, M))(jax.random.split(jax.random.PRNGKey(0), n))
    assert np.isclose(float(lz[0]), logZ, atol=1e-10)
    codes = np.asarray(js) @ (Q ** np.arange(Tn)[::-1])
    freq = np.bincount(codes, minlength=Q**Tn) / n
    probs = np.array([np.exp(lw[p] - logZ) for p in itertools.product(range(Q), repeat=Tn)])
    assert np.max(np.abs(freq - probs)) < 5 * np.sqrt(probs.max() / n)


def test_hoisted_sweep_tracks_exact_loglik():
    import hoist as H
    import models as Mo

    lm, flat, d = Mo.logistic(N=200, d=21)
    cfg = H.HoistConfig(block=8)
    mutate, llf, _, _ = H.build_sweep(lm, cfg)
    Th = jnp.asarray(lm.sample_prior(jax.random.PRNGKey(0), 16)) * 0.1
    mu, S = T.shrink_cov(np.asarray(Th) + np.random.default_rng(0).normal(size=Th.shape))
    Th2, LL, LPR = mutate(jax.random.PRNGKey(1), Th, jnp.float64(0.7), jnp.asarray(mu), jnp.asarray(np.linalg.cholesky(S)), jnp.zeros(3))
    assert np.allclose(LL, llf(Th2), atol=1e-7)
    assert np.allclose(LPR, jax.vmap(lm.log_prior)(Th2), atol=1e-7)
    assert np.mean(np.any(np.asarray(Th2) != np.asarray(Th), 1)) > 0.9


def test_gauss_hermite_marginal_exact_for_gaussian_fibers():
    import fibers as F

    N = 5
    yb = jnp.arange(N, dtype=jnp.float64)

    def log_local(phi, z, b):  # z ~ N(phi0, 1), y_b ~ N(z, 0.5^2): integral is Gaussian
        return -0.5 * (z[0] - phi[0]) ** 2 - 0.5 * ((yb[b] - z[0]) / 0.5) ** 2

    fm = F.FiberModel(1, N, 1, lambda p: 0.0, log_local, np.zeros((N, 1)), np.ones((N, 1)))
    geom, _ = F.make_block_geometry(fm, F.FiberConfig())
    phi = jnp.array([0.7])
    _, _, logZ, mean, cov = geom(phi)
    v = 1.0 + 0.25
    exact = -0.5 * (yb - 0.7) ** 2 / v + 0.5 * np.log(2 * np.pi * 0.25 / v)
    assert np.allclose(logZ, exact, atol=1e-9)
    assert np.allclose(mean[:, 0], (0.7 * 0.25 + yb) / 1.25, atol=1e-9)
