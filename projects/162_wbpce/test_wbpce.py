"""Verification and falsification suite for wbpce (spec section 8).

    uv run pytest projects/162_wbpce/test_wbpce.py -q

Tests 1-3 check exact mathematical invariants. Tests 4-6 check the spec's empirical
claims; where a claim does not hold, the test records the measured value in the
assertion message rather than loosening the claim.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

import core  # noqa: E402,F401
from core import BornTTProposal, SubspaceDecomposition  # noqa: E402
from ir_compiler import compile_target, u_init  # noqa: E402
from simd_polish import suwa_todo_index_step  # noqa: E402
from sobolev_tt import BornTT, basis, right_orthogonalize  # noqa: E402
from targets import ALL_TARGETS  # noqa: E402
from wbpce import WBPCEConfig, run_wbpce  # noqa: E402

# ----------------------------------------------------------------------------- 1. bijection + Schur collapse

N_C, N_B = 3, 4
Y_B = np.array([0.8, -0.4, 1.3, 0.2])
S_LOGIT = np.array([1.0, -1.0, 0.5])


def hier_model(th):
    """v -> funnel children c (weak logistic likelihood) ; linear-Gaussian leaves b."""
    v, c, b = th[0], th[1 : 1 + N_C], th[1 + N_C :]
    lp = -0.5 * v**2 / 1.5**2 - 0.5 * jnp.log(2 * jnp.pi * 1.5**2)
    lp += jnp.sum(-0.5 * c**2 * jnp.exp(-v) - 0.5 * v - 0.5 * jnp.log(2 * jnp.pi))
    lp += 0.1 * jnp.sum(jax.nn.log_sigmoid(c * jnp.asarray(S_LOGIT)))
    lp += jnp.sum(-0.5 * (b - 0.3) ** 2 - 0.5 * jnp.log(2 * jnp.pi))
    lp += jnp.sum(-0.5 * (jnp.asarray(Y_B) - b - 0.5 * v) ** 2 / 0.25 - 0.5 * jnp.log(2 * jnp.pi * 0.25))
    return lp


def brute_force_marginal(rest):
    """Integrate each b_j with 200-node Gauss-Hermite quadrature (no Hessian machinery)."""
    v, c = rest[0], rest[1:]
    x, w = np.polynomial.hermite_e.hermegauss(200)
    out = -0.5 * v**2 / 1.5**2 - 0.5 * np.log(2 * np.pi * 1.5**2)
    out += np.sum(-0.5 * c**2 * np.exp(-v) - 0.5 * v - 0.5 * np.log(2 * np.pi))
    out += 0.1 * np.sum(np.log(1 / (1 + np.exp(-c * S_LOGIT))))
    for j in range(N_B):
        b = 0.3 + x  # weight exp(-(b-0.3)^2/2) is the prior kernel
        like = np.exp(-0.5 * (Y_B[j] - b - 0.5 * v) ** 2 / 0.25 - 0.5 * np.log(2 * np.pi * 0.25))
        out += np.log(np.sum(w * like) / np.sqrt(2 * np.pi))
    return out


def test_bijection_and_schur_collapse_exact():
    d = 1 + N_C + N_B
    ct, rep = compile_target(hier_model, np.zeros(d), jax.random.PRNGKey(0))
    assert sorted(np.asarray(ct.collapsed_idx).tolist()) == list(range(1 + N_C, d)), rep.collapsed_idx
    assert {f[1] for f in rep.funnels} == {1, 2, 3}, f"funnel children not straightened: {rep.funnels}"
    rng = np.random.default_rng(1)
    fwd = jax.jit(ct.forward_bijection)
    for _ in range(5):
        u = jnp.asarray(rng.normal(size=ct.dim_reduced))
        th, ld = fwd(u)
        assert np.max(np.abs(np.asarray(ct.inverse_bijection(th)) - np.asarray(u))) < 1e-11
        jac = jax.jacfwd(lambda z: ct.forward_bijection(z)[0])(u)
        assert abs(np.linalg.slogdet(np.asarray(jac))[1] - float(ld)) < 1e-8
        # finite-difference Jacobian agrees too
        h = 1e-6
        fd = np.column_stack([(np.asarray(fwd(u + h * e)[0]) - np.asarray(fwd(u - h * e)[0])) / (2 * h) for e in np.eye(ct.dim_reduced)])
        assert abs(np.linalg.slogdet(fd)[1] - float(ld)) < 1e-7
        rest = np.asarray(th)
        exact = brute_force_marginal(rest)
        got = float(ct.log_prob_u(u)) - float(ld)
        assert abs(got - exact) < 1e-10, (got, exact)


# ----------------------------------------------------------------------------- 2. Born-TT normalisation + sampling


def _random_tt(d=3, M=8, r=4, seed=0):
    rng = np.random.default_rng(seed)
    ranks = [1] + [r] * (d - 1) + [1]
    cores = right_orthogonalize([rng.standard_normal((ranks[k], M, ranks[k + 1])) for k in range(d)])
    cores[0] = cores[0] / np.linalg.norm(cores[0])
    centers = rng.normal(size=d)
    scales = np.full(d, 0.5)
    prop = BornTTProposal(tuple(jnp.asarray(c) for c in cores), jnp.asarray(centers), jnp.asarray(scales), jnp.asarray(0.0), jnp.asarray(0.0))
    eye = jnp.eye(d)
    sd = SubspaceDecomposition(*([jnp.zeros((1, d))] * 4), eye, jnp.zeros((d, 0)), eye, jnp.zeros(d), jnp.zeros((0, 0)), jnp.zeros((0, 0)), jnp.ones(d), jnp.zeros(d))
    return BornTT(prop, sd, np.zeros(d), M), cores, centers, scales


def test_born_tt_normalisation_and_ancestral_sampling():
    q, cores, centers, scales = _random_tt()
    M = cores[0].shape[1]
    # Gauss-Legendre in xi restricted to the image of [-50, 50] in every coordinate
    lim = [(np.asarray((-50 - c) / s), np.asarray((50 - c) / s)) for c, s in zip(centers, scales)]
    xg, wg = np.polynomial.legendre.leggauss(160)
    nodes, weights = [], []
    for (lo, hi), c, s in zip(lim, centers, scales):
        a, b = lo / np.sqrt(1 + lo**2), hi / np.sqrt(1 + hi**2)
        xi = 0.5 * (b - a) * xg + 0.5 * (b + a)
        v = c + s * xi / np.sqrt(1 - xi**2)
        dv = s * (1 - xi**2) ** -1.5 * 0.5 * (b - a)
        nodes.append(v)
        weights.append(wg * dv)
    phis = [np.asarray(basis(jnp.asarray(n), c, s, M)) for n, c, s in zip(nodes, centers, scales)]
    psi = np.einsum("am,bn,cp,xmy,ynz,zpw->abc", phis[0], phis[1], phis[2], cores[0], cores[1], cores[2], optimize=True)
    box = np.einsum("abc,a,b,c->", psi**2, *weights)
    # Over the whole line the xi-substitution makes the integrand polynomial, so
    # Gauss-Legendre is exact: Z_TT = ||G_1||_F^2 = 1 to rounding.
    xf, wf = np.polynomial.legendre.leggauss(M + 2)
    full_phis, full_w = [], []
    for c, s in zip(centers, scales):
        v = c + s * xf / np.sqrt(1 - xf**2)
        full_phis.append(np.asarray(basis(jnp.asarray(v), c, s, M)))
        full_w.append(wf * s * (1 - xf**2) ** -1.5)
    psi_f = np.einsum("am,bn,cp,xmy,ynz,zpw->abc", *full_phis, *cores, optimize=True)
    total = np.einsum("abc,a,b,c->", psi_f**2, *full_w)
    assert abs(total - 1.0) < 1e-12, total
    # The spec asks for 1 +- 5e-4 on [-50, 50]^3, but |phi|^2 ~ |v|^-3 leaves
    # O(s^2 / 50^2) of the mass outside the box by design (1.2e-3 for these cores).
    assert 1.0 - box < 2e-3, box
    # log_q_TT agrees with the contraction
    v = jnp.asarray([nodes[0][3], nodes[1][7], nodes[2][11]])
    assert abs(float(jnp.exp(q.log_q_tt(v))) - psi[3, 7, 11] ** 2) < 1e-10
    # KS: ancestral v_1 against its exact marginal ||G_1[phi(v_1)]||^2
    draws = np.asarray(q.sample_v_par(jax.random.PRNGKey(5), 4000))
    xs = np.linspace(-1 + 1e-9, 1 - 1e-9, 20001)
    vv = centers[0] + scales[0] * xs / np.sqrt(1 - xs**2)
    ph = np.asarray(basis(jnp.asarray(vv), centers[0], scales[0], M))
    dens = np.sum(np.einsum("nm,amb->nb", ph, cores[0]) ** 2, 1)  # phi already carries sqrt(dxi/dv)
    dens_xi = dens * scales[0] * (1 - xs**2) ** -1.5  # integrate on the uniform xi grid
    cdf = np.concatenate([[0], np.cumsum(0.5 * (dens_xi[1:] + dens_xi[:-1]) * np.diff(xs))])
    assert abs(cdf[-1] - 1.0) < 1e-6, cdf[-1]
    cdf /= cdf[-1]
    p = stats.kstest(draws[:, 0], lambda t: np.interp(t, vv, cdf)).pvalue
    assert p > 0.05, p
    # the last coordinate is conditional on the others: check E[tanh(v_3)] by quadrature
    mc = np.mean(np.tanh(draws[:, 2]))
    quad = np.einsum("abc,a,b,c,c->", psi**2, *weights, np.tanh(nodes[2]))
    assert abs(mc - quad) < 4 * np.std(np.tanh(draws[:, 2])) / np.sqrt(4000)


# ----------------------------------------------------------------------------- 3. Suwa-Todo balance


@pytest.mark.parametrize("weights,no_self", [([1, 2, 3, 1.5, 2.5, 0.5, 2], True), ([30, 1, 2, 1, 3, 2, 1], False)])
def test_suwa_todo_global_balance(weights, no_self):
    w = np.asarray(weights, float)
    w /= w.sum()
    assert (w.max() < 0.5) == no_self
    n = 200_000
    step = jax.jit(jax.vmap(suwa_todo_index_step, in_axes=(None, None, 0)))
    T = np.zeros((7, 7))
    for a in range(7):
        b = np.asarray(step(jnp.log(jnp.asarray(w)), a, jax.random.split(jax.random.PRNGKey(a), n)))
        T[a] = np.bincount(b, minlength=7) / n
    assert np.max(np.abs(w @ T - w)) < 2e-3
    if no_self:
        assert np.all(np.diag(T) == 0.0)


# ----------------------------------------------------------------------------- 4-6 empirical claims


def _moments(r):
    w = np.exp(r.log_weights - np.max(r.log_weights))
    w /= w.sum()
    m = w @ r.samples
    s = np.sqrt(w @ (r.samples - m) ** 2)
    ess = 1.0 / np.sum(w**2)
    return m, s, ess


FALSIFIED_T1 = pytest.mark.xfail(
    reason="spec claim falsified: PSIS k-hat sits at 0.55-1.0 (0.71 / 0.70 at seed 0) although the "
    "importance ESS is 50-98 %; a few tail draws where the Born amplitude is near zero dominate the GPD fit",
    strict=False,
)

PRESETS = {"spec": WBPCEConfig.spec, "default": WBPCEConfig}


@pytest.mark.parametrize(
    "preset,name",
    [
        pytest.param("spec", "eight_schools_centered", marks=FALSIFIED_T1),
        ("spec", "neals_funnel_10d"),
        pytest.param("spec", "rosenbrock_banana_rot45_2d", marks=FALSIFIED_T1),
        ("default", "eight_schools_centered"),
        ("default", "neals_funnel_10d"),
        ("default", "rosenbrock_banana_rot45_2d"),
    ],
)
def test_fast_exit_T1(preset, name):
    t = ALL_TARGETS[name]()
    r = run_wbpce(t.log_prob, t.theta_init, jax.random.PRNGKey(0), PRESETS[preset]())
    assert r.tier_reached == "T1_COMPILED_IID", f"{name}: k_hat={r.pareto_k:.2f}, ksd={r.ksd_stat:.2f}"
    assert r.pareto_k <= r.info["gate_khat_max"]
    m, s, ess = _moments(r)
    gm = t.gold.mean(0)
    # 3 Monte Carlo standard errors (importance ESS for wbpce, plus the gold sample's own)
    scale = t.gold.std(0)
    assert np.all(np.abs(m - gm) < 3 * scale / np.sqrt(ess) + 3 * scale / np.sqrt(len(t.gold))), (m - gm) / scale


@pytest.mark.parametrize(
    "preset",
    [
        pytest.param(
            "spec",
            marks=pytest.mark.xfail(
                reason="spec claim falsified: with M = 12, r = 10 the Born TT resolves one or two of the three "
                "modes (masses 0.90 / 0.0005 / 0.10 at seed 0) and the polish cannot teleport to a mode q misses",
                strict=False,
            ),
        ),
        "default",
    ],
)
def test_multimodal_mode_masses(preset):
    t = ALL_TARGETS["mixture_3mode_10d"]()
    r = run_wbpce(t.log_prob, t.theta_init, jax.random.PRNGKey(0), PRESETS[preset]())
    w = np.exp(r.log_weights - np.max(r.log_weights))
    w /= w.sum()
    lab = np.argmin(((r.samples[:, None] - t.mode_means[None]) ** 2).sum(-1), 1)
    masses = np.array([w[lab == k].sum() for k in range(3)])
    assert np.max(np.abs(masses - t.mode_weights)) < 0.04, (masses, r.tier_reached)
    assert abs(r.log_Z_est - t.log_z) < 0.08, r.log_Z_est


def test_intra_logsumexp_recovers_narrow_needle_20d():
    """Intra-logsumexp scouting recovers the 3 % narrow needle mode in 20-D at T1."""
    sys.path.insert(0, str(HERE.parent / "163_rnc"))
    from targets_rnc import mixture_unbalanced_20d

    t = mixture_unbalanced_20d()
    r = run_wbpce(t.log_prob, t.theta_init, jax.random.PRNGKey(0), WBPCEConfig())
    assert r.tier_reached == "T1_COMPILED_IID", (r.tier_reached, r.pareto_k)
    assert r.info["tt"]["n_basins"] == 2
    w = np.exp(r.log_weights - np.max(r.log_weights))
    w /= w.sum()
    lab = np.argmin(((r.samples[:, None] - t.mode_means[None]) ** 2).sum(-1), 1)
    masses = np.array([w[lab == k].sum() for k in range(2)])
    assert np.max(np.abs(masses - t.mode_weights)) < 0.015, masses
    assert abs(r.log_Z_est - t.log_z) < 0.08, r.log_Z_est


@pytest.mark.xfail(
    reason="spec claim falsified: Langevin-Stein discrepancies barely see the masses of separated modes; "
    "the KSD weights give 0.54 / 0.26 / 0.20 for true 0.60 / 0.30 / 0.10",
    strict=False,
)
def test_ksd_weights_calibrate_modes():
    """Spec claim: Stage-2 KSD weights alone calibrate the mode masses."""
    from fermi_stein import Meter, scout

    t = ALL_TARGETS["mixture_3mode_10d"]()
    ct, _ = compile_target(t.log_prob, t.theta_init, jax.random.PRNGKey(0))
    sd, _ = scout(ct.log_prob_u, np.asarray(u_init(ct, t.theta_init)), jax.random.PRNGKey(1), Meter())
    X = np.asarray(sd.landmarks_u)
    lab = np.argmin(((X[:, None] - t.mode_means[None]) ** 2).sum(-1), 1)
    w = np.asarray(sd.ksd_weights)
    masses = np.array([w[lab == k].sum() for k in range(3)])
    assert np.max(np.abs(masses - t.mode_weights)) < 0.04, masses


@pytest.fixture(scope="module")
def banana100d_run():
    t = ALL_TARGETS["rotated_banana_100d"]()
    return t, run_wbpce(t.log_prob, t.theta_init, jax.random.PRNGKey(0), WBPCEConfig(force_polish=True))


def test_high_dim_active_subspace_and_polish(banana100d_run):
    t, r = banana100d_run
    # active subspace: the true banana plane lies inside span(V_par)
    from fermi_stein import Meter, scout

    ct, _ = compile_target(t.log_prob, t.theta_init, jax.random.PRNGKey(0))
    sd, _ = scout(ct.log_prob_u, np.zeros(100), jax.random.PRNGKey(1), Meter())
    Vp = np.asarray(sd.V_par)
    B = t.notes["active_basis"]
    captured = np.linalg.norm(Vp.T @ B, axis=0)  # cosines of the banana axes onto span(V_par)
    assert Vp.shape[1] <= 24 and np.min(captured) > 0.95, (Vp.shape[1], captured)
    assert r.tier_reached == "T0_SIMD_POLISHED"
    assert np.all(np.isfinite(r.samples))


@pytest.mark.xfail(
    strict=False,
    reason="Borderline at the 100k-call budget: seeds 0-2 give min p 6.5e-5 / 3.5e-6 / 1.8e-5 (spec) "
    "and 1.5e-6 / 3.3e-7 / 1.4e-4 (default) against 1e-5, so either preset passes 2 of 3 seeds.",
)
def test_high_dim_polish_rank_uniformity(banana100d_run):
    t, r = banana100d_run
    # rank uniformity per coordinate: ranks of independent gold draws among thinned chains
    K, T, d = r.chains.shape
    thin = r.chains[:, T // 4 :: 4].reshape(-1, d)
    gold = t.gold[:400]
    ranks = np.array([[np.sum(thin[:, j] < g[j]) for j in range(d)] for g in gold]) / len(thin)
    pvals = np.array([stats.kstest(ranks[:, j], "uniform").pvalue for j in range(d)])
    assert np.min(pvals) > 1e-3 / d, np.sort(pvals)[:5]
