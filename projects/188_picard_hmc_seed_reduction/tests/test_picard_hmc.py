"""Comprehensive unit & mathematical-invariance tests for Track C (#85).

Covers:
1. Chebyshev-Lobatto quadrature exactness on polynomials up to degree J-1 (J in {4, 6, 8}).
2. Symplectic Gauss-Legendre & Lobatto IIIA-IIIB collocation:
   - Exact algebraic symplecticity (b_i A_{ij} + b_j A_hat_{ji} = b_i b_j)
   - Exact phase-space symplectic form J^T Omega J = Omega and |det J| = 1
   - Exact time-reversibility Phi_h(q1, -p1) = (q0, -p0)
   - Exact theoretical order of accuracy (2J for Gauss-Legendre, 2J-2 for Lobatto IIIA-IIIB)
3. Variant 1A proximal shift accuracy (0-step vs 1-step vs k-step vs exact Gaussian score)
   and target stability.
4. Variant 1B reversibility guard (rejects non-converged / non-reversible steps on huge h
   and Neal's funnel) + exact target invariance (R-hat, z_mean, z_var).
5. Exact Pathwise Seed-Covariance Reduction:
   - Algebraic identity P^2 + (n/r)^2 v v^T = I_m
   - Exact zero distributional bias on quadratic, quartic, and Rosenbrock potentials (KS + moments)
   - Strict variance reduction vs fresh i.i.d. seeds
6. Recursive Variance-Halving RGO De-Smoothing:
   - Exact Gaussian Bayes precision doubling
   - Exact marginal variance recovery vs smoothed input Y ~ pi * N(0, a0 I)
7. Strict CountedTarget / MeteredTarget budget accounting & BudgetExceededError enforcement.
8. Exact Leapfrog HMC and Multinomial NUTS baseline invariance.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(PROJECT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import shared  # noqa: F401
from shared.gates import BudgetExceededError, CountedTarget, MeteredTarget
from shared.metrics import min_ess
from shared.targets import Target, get_target

from method import (
    OracleAdapter,
    apply_rank1_seed_downdate,
    chebyshev_lobatto_weights,
    compute_seed_downdate_coeff,
    gauss_legendre_collocation,
    lobatto_iiia_iiib_collocation,
    m_probe_smoothed_grad,
    moment_z_scores,
    rgo_desmooth_direct_rejection,
    rgo_desmooth_variance_halving,
    run_leapfrog_hmc,
    run_nuts,
    run_picard_collocation_1b,
    run_picard_hmc_1a,
    split_rhat,
    _symplectic_collocation_step,
)


# ---------------------------------------------------------------------------
# 1. Chebyshev-Lobatto Quadrature Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("J", [4, 6, 8])
@pytest.mark.parametrize("h", [0.35, 1.0, 2.5])
def test_chebyshev_lobatto_quadrature_exactness(J: int, h: float) -> None:
    """Verify omega_j and omega_{i,j} integrate all polynomials up to degree J-1 exactly."""
    rule = chebyshev_lobatto_weights(J, h)
    t = rule.nodes
    assert rule.nodes.shape == (J,)
    assert rule.omega.shape == (J,)
    assert rule.omega_mat.shape == (J, J)
    assert np.isclose(t[0], 0.0, atol=1e-15)
    assert np.isclose(t[-1], h, atol=1e-15)
    assert np.all(np.diff(t) > 0.0)
    # Row 0 (t_0 = 0) must be identically zero
    assert np.allclose(rule.omega_mat[0], 0.0, atol=1e-15)

    for p in range(J):
        f_vals = t**p
        # int_0^h t^p dt = h^{p+1} / (p+1)
        exact_v = (h ** (p + 1)) / (p + 1)
        quad_v = float(rule.omega @ f_vals)
        assert np.isclose(quad_v, exact_v, rtol=1e-13, atol=1e-14), (
            f"Velocity weight mismatch J={J}, h={h}, deg={p}: {quad_v} vs {exact_v}"
        )

        # int_0^{t_i} (t_i - t) t^p dt = t_i^{p+2} / ((p+1)(p+2))
        exact_pos = (t ** (p + 2)) / ((p + 1) * (p + 2))
        quad_pos = rule.omega_mat @ f_vals
        assert np.allclose(quad_pos, exact_pos, rtol=1e-13, atol=1e-14), (
            f"Position weight mismatch J={J}, h={h}, deg={p}"
        )


# ---------------------------------------------------------------------------
# 2. Symplectic Collocation Tables, Phase-Space Symplecticity & Order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("J", [3, 4, 5])
def test_gauss_legendre_and_lobatto_algebraic_symplecticity(J: int) -> None:
    """Verify b_i A_{ij} + b_j A_hat_{ji} = b_i b_j and symmetry for both collocation families."""
    for rule in (gauss_legendre_collocation(J), lobatto_iiia_iiib_collocation(J)):
        lhs = rule.b[:, None] * rule.A + rule.b[None, :] * rule.A_hat.T
        rhs = np.outer(rule.b, rule.b)
        assert np.allclose(lhs, rhs, atol=1e-14), f"Symplectic condition failed for {rule.name}"
        # Symmetric nodes: c_{J-1-j} = 1 - c_j, b_{J-1-j} = b_j
        assert np.allclose(rule.c[::-1], 1.0 - rule.c, atol=1e-14)
        assert np.allclose(rule.b[::-1], rule.b, atol=1e-14)
        assert np.isclose(np.sum(rule.b), 1.0, atol=1e-14)
        assert np.allclose(rule.d, rule.b * (1.0 - rule.c), atol=1e-14)


@pytest.mark.parametrize(
    "scheme,J",
    [
        ("gauss_legendre", 3),
        ("gauss_legendre", 4),
        ("lobatto_iiia_iiib", 3),
        ("lobatto_iiia_iiib", 4),
    ],
)
def test_collocation_symplectic_jacobian_and_reversibility(scheme: str, J: int) -> None:
    """Verify phase-space symplecticity (J^T Omega J = Omega, det J = 1) and time reversibility
    on a nonlinear coupled 2D anharmonic potential."""
    rule = gauss_legendre_collocation(J) if scheme == "gauss_legendre" else lobatto_iiia_iiib_collocation(J)

    def grad_V_jax(q: jax.Array) -> jax.Array:
        # Coupled quartic + cubic-like nonlinear smooth potential
        return jnp.array([
            1.3 * q[0] + 0.4 * q[1] + 0.35 * q[0] ** 3 + 0.2 * q[0] * q[1] ** 2,
            0.4 * q[0] + 0.8 * q[1] + 0.25 * q[1] ** 3 + 0.2 * q[1] * q[0] ** 2,
        ])

    M_j = jnp.asarray(rule.M)
    c_j = jnp.asarray(rule.c)
    d_j = jnp.asarray(rule.d)
    b_j = jnp.asarray(rule.b)
    h = 0.45

    def phi_h(qp: jax.Array) -> jax.Array:
        q0, p0 = qp[:2], qp[2:]
        Q_lin = q0[None, :] + (c_j * h)[:, None] * p0[None, :]
        Q = Q_lin
        # Fixed-point iteration to machine precision
        for _ in range(30):
            G = jax.vmap(grad_V_jax)(Q)
            Q = Q_lin - (h * h) * (M_j @ G)
        G = jax.vmap(grad_V_jax)(Q)
        q1 = q0 + h * p0 - (h * h) * (d_j @ G)
        p1 = p0 - h * (b_j @ G)
        return jnp.concatenate([q1, p1])

    qp0 = jnp.array([0.7, -0.5, 0.9, -0.3], dtype=jnp.float64)
    qp1 = phi_h(qp0)

    # 1. Exact time reversibility: Phi_h(q1, -p1) == (q0, -p0)
    qp1_rev = jnp.concatenate([qp1[:2], -qp1[2:]])
    qp0_back = phi_h(qp1_rev)
    assert np.allclose(qp0_back[:2], qp0[:2], atol=1e-12)
    assert np.allclose(qp0_back[2:], -qp0[2:], atol=1e-12)

    # 2. Exact symplecticity: J^T Omega J = Omega and det(J) = 1
    Jac = np.asarray(jax.jacfwd(phi_h)(qp0))
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    Omega = np.block([[Z2, I2], [-I2, Z2]])
    symp_err = float(np.max(np.abs(Jac.T @ Omega @ Jac - Omega)))
    det_err = abs(float(np.linalg.det(Jac)) - 1.0)
    assert symp_err < 1e-11, f"{rule.name} symplecticity error {symp_err}"
    assert det_err < 1e-11, f"{rule.name} volume error {det_err}"


def test_collocation_convergence_order() -> None:
    """Verify Gauss-Legendre J=3 is order 6 and Lobatto IIIA-IIIB J=3 is order 4 on 1D oscillator."""
    # Exact flow for V(q) = 0.5 * q^2 + 0.1 * q^4? Use pure harmonic oscillator V(q) = 0.5 q^2
    # where exact solution is q(h) = q0 cos(h) + p0 sin(h), p(h) = -q0 sin(h) + p0 cos(h).
    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, x)), x.copy()

    oracle = OracleAdapter(dim=1, vg_fn=vg)
    q0 = np.array([1.2])
    p0 = np.array([-0.7])
    g0 = q0.copy()

    for rule, expected_order in [
        (gauss_legendre_collocation(3), 6),
        (lobatto_iiia_iiib_collocation(3), 4),
    ]:
        errs = []
        hs = [0.4, 0.2]
        for h in hs:
            q1, p1, ok, _, _ = _symplectic_collocation_step(
                oracle, q0, p0, g0, rule=rule, h=h, max_sweeps=30, tol=1e-14
            )
            assert ok
            q_exact = q0 * math.cos(h) + p0 * math.sin(h)
            p_exact = -q0 * math.sin(h) + p0 * math.cos(h)
            err = math.hypot(float(q1[0] - q_exact[0]), float(p1[0] - p_exact[0]))
            errs.append(err)
        emp_order = math.log2(errs[0] / errs[1])
        # Local truncation error of order-p method is O(h^{p+1})
        assert emp_order > expected_order + 0.7, (
            f"{rule.name}: expected local order {expected_order + 1}, got {emp_order:.2f}"
        )


# ---------------------------------------------------------------------------
# 3. Variant 1A Proximal Shift Accuracy
# ---------------------------------------------------------------------------


def test_variant_1a_proximal_shift_accuracy_on_quadratic() -> None:
    """Verify 1-step and k-step proximal shifts converge to exact smoothed score grad V_eta(y)."""
    rng = np.random.default_rng(42)
    d = 8
    eigvals = np.linspace(0.5, 2.0, d)
    A = np.diag(eigvals)
    eta = 0.15

    # Exact score of pi_eta = N(0, A^{-1} + eta I) is (A^{-1} + eta I)^{-1} y = A (I + eta A)^{-1} y
    y = rng.standard_normal(d)
    exact_score = (eigvals / (1.0 + eta * eigvals)) * y

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(x @ (eigvals * x)), eigvals * x

    oracle = OracleAdapter(dim=d, vg_fn=vg)
    errs = {}
    for prox_steps in (0, 1, 5):
        # Expectation over G cancels for quadratic V, so a single zero-noise or averaged probe shows bias
        # Average over 2000 probes so Monte Carlo SE is tiny
        samples = []
        for _ in range(2000):
            x_tilde = y.copy()
            for _ in range(prox_steps):
                x_tilde = y - eta * oracle.grad_V(x_tilde)
            g = oracle.grad_V(x_tilde + math.sqrt(eta) * rng.standard_normal(d))
            samples.append(g)
        mean_g = np.mean(samples, axis=0)
        errs[prox_steps] = float(np.linalg.norm(mean_g - exact_score))

    # 0-step has O(eta) bias, 1-step has O(eta^2) bias, 5-step matches exact score up to MC noise
    assert errs[1] < 0.35 * errs[0], f"1-step should slash bias: {errs}"
    assert errs[5] < 0.5 * errs[1], f"5-step should match exact score: {errs}"


# ---------------------------------------------------------------------------
# 4. Variant 1B Reversibility Guard & Exact Target Invariance
# ---------------------------------------------------------------------------


def test_variant_1b_reversibility_guard_rejects_nonconverged_and_funnel() -> None:
    """Verify Variant 1B cleanly rejects non-converged steps (huge h & Neal's funnel) with zero NaN."""
    # Case A: Huge h violating Picard contraction on standard Gaussian
    def vg_gauss(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, x)), x.copy()

    oracle = OracleAdapter(dim=4, vg_fn=vg_gauss)
    res_huge = run_picard_collocation_1b(
        oracle,
        x0=np.zeros(4),
        n_steps=40,
        h=6.0,  # h^2 * rho(M) > 1 -> Picard diverges!
        scheme="gauss_legendre",
        J=3,
        max_sweeps=4,
        tol=1e-8,
        check_reversibility=True,
        seed=0,
    )
    assert np.all(np.isfinite(res_huge.chains))
    assert res_huge.fwd_fail_rate > 0.8, f"Expected high fwd_fail_rate on h=6, got {res_huge.fwd_fail_rate}"
    assert res_huge.accept_rate < 0.1

    # Case B: Neal's funnel 10d from shared/targets.py using CountedTarget
    funnel = get_target("neals_funnel_10d")
    ct = CountedTarget(funnel, max_evals=50_000)
    oracle_f = OracleAdapter(dim=funnel.dim, counted_target=ct)
    # Start deep inside the funnel neck (v = -5 -> exp(-v) = 148!)
    x_neck = np.zeros(10)
    x_neck[0] = -5.0
    res_f = run_picard_collocation_1b(
        oracle_f,
        x0=x_neck,
        n_steps=30,
        h=0.5,
        scheme="gauss_legendre",
        J=3,
        max_sweeps=4,
        tol=1e-8,
        check_reversibility=True,
        seed=1,
    )
    assert np.all(np.isfinite(res_f.chains))
    assert (res_f.fwd_fail_rate + res_f.rev_fail_rate) > 0.0
    assert ct.grad_count == oracle_f.grad_evals


def test_variant_1b_exact_target_invariance() -> None:
    """Verify Variant 1B (Gauss-Legendre & Lobatto IIIA-IIIB) satisfies R-hat <= 1.02, |z_mean|,|z_var| <= 2.5."""
    rng = np.random.default_rng(7)
    d = 6
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eigvals = np.linspace(0.5, 2.0, d)  # precision eigenvalues (kappa = 4)
    P_mat = Q @ np.diag(eigvals) @ Q.T
    cov_true = Q @ np.diag(1.0 / eigvals) @ Q.T
    var_true = np.diag(cov_true)
    mean_true = np.zeros(d)

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        Px = P_mat @ x
        return 0.5 * float(np.dot(x, Px)), Px

    for scheme, J, h, n_macro, max_sw in [
        ("gauss_legendre", 3, 0.75, 2, 8),
        ("gauss_legendre", 5, 1.0, 2, 8),
        ("lobatto_iiia_iiib", 3, 0.75, 2, 8),
        ("lobatto_iiia_iiib", 5, 1.0, 2, 8),
    ]:
        oracle = OracleAdapter(dim=d, vg_fn=vg)
        res = run_picard_collocation_1b(
            oracle,
            x0=rng.standard_normal((4, d)),
            n_steps=600,
            burn_in=100,
            h=h,
            n_macro_steps=n_macro,
            scheme=scheme,  # type: ignore[arg-type]
            J=J,
            max_sweeps=max_sw,
            tol=1e-8,
            rev_tol=1e-6,
            jitter=0.15,
            check_reversibility=True,
            seed=123,
        )
        rhat = split_rhat(res.chains)
        z_m, z_v = moment_z_scores(res.chains, mean_true, var_true)
        assert res.accept_rate > 0.95, f"{scheme} J={J} low accept rate {res.accept_rate}"
        assert rhat <= 1.01, f"{scheme} J={J} R-hat={rhat}"
        assert z_m <= 2.5, f"{scheme} J={J} z_mean={z_m}"
        assert z_v <= 2.5, f"{scheme} J={J} z_var={z_v}"


# ---------------------------------------------------------------------------
# 5. Exact Pathwise Seed-Covariance Reduction (Family 139, lem:compiler-absorption)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [2, 4, 8])
def test_seed_downdate_algebraic_identity(m: int) -> None:
    """Verify P = I_m - c v v^T satisfies P^2 + (n/r)^2 v v^T = I_m identically."""
    v = -np.ones(m, dtype=np.float64)
    r = 0.5
    D_s = math.sqrt(m)
    n = r / (2.0 * D_s)  # boundary of Lemma lem:compiler-absorption
    c = compute_seed_downdate_coeff(v, noise_std=n, probe_radius=r, d_s=D_s)

    P = np.eye(m) - c * np.outer(v, v)
    lhs = P @ P + (n / r) ** 2 * np.outer(v, v)
    assert np.allclose(lhs, np.eye(m), atol=1e-14)
    # Also verify exact match with 1/(4 D_s^2)
    lhs_ds = P @ P + np.outer(v, v) / (4.0 * D_s * D_s)
    assert np.allclose(lhs_ds, np.eye(m), atol=1e-14)

    # Verify O(md) apply_rank1_seed_downdate matches dense P @ G
    rng = np.random.default_rng(0)
    G = rng.standard_normal((10, m, 7))
    G_fast = apply_rank1_seed_downdate(G, v, c)
    G_dense = np.einsum("ij,bjd->bid", P, G)
    assert np.allclose(G_fast, G_dense, atol=1e-14)


@pytest.mark.parametrize("potential_name", ["quadratic", "quartic", "rosenbrock"])
def test_seed_covariance_reduction_zero_bias_and_variance_reduction(potential_name: str) -> None:
    """Empirically verify ZERO distributional bias vs exact known-center calls (KS + moments)
    and STRICT variance reduction vs naive i.i.d. seeds across quadratic, quartic, and Rosenbrock."""
    rng = np.random.default_rng(2026)
    d = 4
    m = 4
    r = 0.6
    # Use boundary n = r / (2 sqrt(m)) = 0.15
    n = r / (2.0 * math.sqrt(m))
    x_true = np.array([0.8, -0.6, 0.5, -0.4], dtype=np.float64)

    if potential_name == "quadratic":
        A = np.diag([1.0, 2.0, 0.7, 1.5])

        def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
            return 0.5 * float(x @ (A @ x)), A @ x

    elif potential_name == "quartic":
        def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
            return 0.5 * float(np.sum(x**2)) + 0.25 * float(np.sum(x**4)), x + x**3

    else:  # rosenbrock
        b = 5.0

        def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
            x0, x1 = x[0::2], x[1::2]
            v = 0.5 * float(np.sum((x0 - 1.0) ** 2 + b * (x1 - x0**2) ** 2))
            g = np.empty_like(x)
            g[0::2] = (x0 - 1.0) - 2.0 * b * x0 * (x1 - x0**2)
            g[1::2] = b * (x1 - x0**2)
            return v, g

    n_mc = 4000
    oracle = OracleAdapter(dim=d, vg_fn=vg)

    # Vectorized Monte Carlo for speed and tight SE
    exact_q = np.empty((n_mc, d))
    down_q = np.empty((n_mc, d))
    naive_q = np.empty((n_mc, d))

    for i in range(n_mc):
        exact_q[i] = m_probe_smoothed_grad(oracle, x_true, r, m, rng, noise_std=0.0, use_downdate=False)
        y_noisy = x_true + n * rng.standard_normal(d)
        down_q[i] = m_probe_smoothed_grad(oracle, y_noisy, r, m, rng, noise_std=n, use_downdate=True)
        y_noisy2 = x_true + n * rng.standard_normal(d)
        naive_q[i] = m_probe_smoothed_grad(oracle, y_noisy2, r, m, rng, noise_std=n, use_downdate=False)

    # 1. Zero distributional bias: mean & variance match exact known-center within 3.5 SE
    se_mean = np.sqrt(np.var(exact_q, axis=0, ddof=1) / n_mc + np.var(down_q, axis=0, ddof=1) / n_mc)
    z_mean_diff = np.max(np.abs(np.mean(down_q, axis=0) - np.mean(exact_q, axis=0)) / se_mean)
    assert z_mean_diff < 3.5, f"{potential_name}: downdated mean z-diff = {z_mean_diff:.2f}"

    # 2. KS test across every coordinate: downdated matches exact known-center distribution!
    min_ks_p = min(float(ks_2samp(exact_q[:, j], down_q[:, j]).pvalue) for j in range(d))
    assert min_ks_p > 0.005, f"{potential_name}: KS test rejected downdated == exact (min p={min_ks_p:.4g})"

    # 3. Strict variance reduction vs naive fresh i.i.d. seeds
    var_exact = float(np.sum(np.var(exact_q, axis=0, ddof=1)))
    var_down = float(np.sum(np.var(down_q, axis=0, ddof=1)))
    var_naive = float(np.sum(np.var(naive_q, axis=0, ddof=1)))
    assert var_down < var_naive * 0.92, (
        f"{potential_name}: expected strict variance reduction, got down={var_down:.4f} vs naive={var_naive:.4f}"
    )
    assert abs(var_down - var_exact) / var_exact < 0.08, (
        f"{potential_name}: downdated variance {var_down:.4f} should match exact {var_exact:.4f}"
    )


# ---------------------------------------------------------------------------
# 6. Recursive Variance-Halving RGO De-Smoothing
# ---------------------------------------------------------------------------


def test_variance_halving_rgo_exact_desmoothing() -> None:
    """Verify variance-halving RGO removes Gaussian smoothing variance a0 on correlated Gaussian."""
    rng = np.random.default_rng(99)
    d = 8
    eigvals = np.linspace(0.5, 1.5, d)  # precision eigenvalues (L=1.5, mu=0.5)
    true_var = 1.0 / eigvals
    a0 = 0.6  # large smoothing variance (+60% to +90% variance inflation in Y!)

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, eigvals * x)), eigvals * x

    # Draw exact smoothed samples Y ~ pi * N(0, a0 I)
    n_s = 250
    X_true = rng.standard_normal((n_s, d)) * np.sqrt(true_var)[None, :]
    Y_smooth = X_true + math.sqrt(a0) * rng.standard_normal((n_s, d))

    oracle = OracleAdapter(dim=d, vg_fn=vg)
    res_vh = rgo_desmooth_variance_halving(
        oracle,
        y_samples=Y_smooth,
        a0=a0,
        a_base=0.08,
        L_est=1.5,
        mu_lb=0.5,
        steps_per_level=6,
        J=4,
        prox_steps=1,
        base_sampler="rejection",
        seed=42,
    )
    assert res_vh.mean_levels >= 2.0
    assert res_vh.fallback_rate < 0.05

    var_smooth = np.mean(np.var(Y_smooth, axis=0, ddof=1))
    var_desmoothed = np.mean(np.var(res_vh.samples, axis=0, ddof=1))
    var_expected = float(np.mean(true_var))

    # Y_smooth has inflated variance (~var_expected + a0); de-smoothed should match var_expected closely!
    assert abs(var_smooth - (var_expected + a0)) < 0.25
    assert abs(var_desmoothed - var_expected) < 0.22, (
        f"RGO de-smoothed var={var_desmoothed:.3f} vs true={var_expected:.3f} (smoothed={var_smooth:.3f})"
    )


# ---------------------------------------------------------------------------
# 7. Strict Budget Accounting (CountedTarget & MeteredTarget)
# ---------------------------------------------------------------------------


def test_counted_and_metered_target_budget_enforcement() -> None:
    """Verify OracleAdapter strictly tracks and enforces budgets via CountedTarget and MeteredTarget."""
    target = get_target("student_t_10d")

    # Test CountedTarget exact sync + BudgetExceededError
    ct = CountedTarget(target, max_evals=25)
    oracle = OracleAdapter(dim=target.dim, counted_target=ct)
    with pytest.raises(BudgetExceededError):
        run_picard_hmc_1a(oracle, x0=np.zeros(target.dim), n_steps=10, h=0.2, eta=0.05, J=4, prox_steps=0)
    assert ct.total_calls <= 25

    # Test MeteredTarget exact sync
    mt = MeteredTarget(target, max_evals=500)
    oracle_m = OracleAdapter(dim=target.dim, counted_target=mt)
    res_1a = run_picard_hmc_1a(
        oracle_m, x0=np.zeros(target.dim), n_steps=5, h=0.1, eta=0.01, J=4, prox_steps=0
    )
    assert mt.grad_count == oracle_m.grad_evals == res_1a.grad_evals
    # 5 steps * 2 batches * J=4 evals = 40 grad evals, batch_depth = 10
    assert res_1a.grad_evals == 5 * 2 * 4
    assert res_1a.batch_depth == 5 * 2


# ---------------------------------------------------------------------------
# 8. Exact Baselines (Leapfrog HMC & Multinomial NUTS)
# ---------------------------------------------------------------------------


def test_baselines_leapfrog_and_nuts_invariance() -> None:
    """Verify Leapfrog HMC and Multinomial NUTS baselines recover exact Gaussian moments."""
    rng = np.random.default_rng(11)
    d = 5
    eigvals = np.linspace(0.5, 2.0, d)
    var_true = 1.0 / eigvals
    mean_true = np.zeros(d)

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, eigvals * x)), eigvals * x

    o_hmc = OracleAdapter(dim=d, vg_fn=vg)
    r_hmc = run_leapfrog_hmc(
        o_hmc, x0=rng.standard_normal((2, d)), n_steps=600, burn_in=100, step_size=0.25, n_leapfrog=5, seed=0
    )
    z_m, z_v = moment_z_scores(r_hmc.chains, mean_true, var_true)
    assert r_hmc.accept_rate > 0.7
    assert split_rhat(r_hmc.chains) <= 1.02
    assert z_m <= 2.5 and z_v <= 2.5

    o_nuts = OracleAdapter(dim=d, vg_fn=vg)
    r_nuts = run_nuts(
        o_nuts,
        x0=rng.standard_normal((2, d)),
        n_steps=400,
        burn_in=100,
        adapt_steps=80,
        step_size=0.2,
        max_tree_depth=6,
        seed=1,
    )
    z_m2, z_v2 = moment_z_scores(r_nuts.chains, mean_true, var_true)
    assert split_rhat(r_nuts.chains) <= 1.02
    assert z_m2 <= 2.5 and z_v2 <= 2.5
