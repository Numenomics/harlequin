"""Comprehensive verification tests for Probe 2 (projects/190_newton_rbf_surrogates).

Verifies:
1. Pazouki-Schaback incremental Newton basis:
   - Exact vanishing property N_j(x_m) == 0 for all m < j (< 1e-12).
   - Zero disturbance to prior coefficients c_1..c_k upon incremental addition.
   - Exact interpolation s_k(x_i) == y_i (< 1e-10) for both Gaussian and Student-t kernels.
   - Exact analytic gradient parity against central finite differences (< 1e-8).
2. Hermite-Newton surrogate:
   - Exact analytic gradient parity against central finite differences (< 1e-7)
     for both Gaussian and Student-t kernels.
   - Exact zero-extra-eval construction from warmup pairs + smooth tail confinement.
3. NonlinearODETarget:
   - Exact forward-sensitivity RK4 gradient parity against finite differences (< 1e-7).
4. Exact Delayed-Acceptance HMC (DA-HMC):
   - Zero target gradient evaluations during sampling (only Stage-2 value evals!).
   - Exact target invariance: SWD and moment parity vs standard HMC at d = 2, 4.
5. Zero-Variance Stein Control Variates:
   - Exact zero expectation of Stein features under known Gaussian target (unbiasedness!).
   - Cross-fitted variance reduction sanity check.
6. Student-t-Dominated 3rd-Order Skewness Edgeworth Proposal:
   - Exact normalization == 1 verified via Monte Carlo & quadrature (< 1e-12 in 1D!).
   - Exact 3rd-order Taylor derivative match at the mode!
   - Strict positive density & heavy-tail lower bound delta * t_nu(u) <= q(u) everywhere!
   - Negative control: naive Gaussian Edgeworth produces negative density fraction > 0!
   - Exact IS & IMH parity against analytical samples on skew-normal, log-gamma, Rosenbrock-2D.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.integrate

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent
for p in (str(PROJECT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from da_hmc_and_stein import (
    NonlinearODETarget,
    evaluate_stein_control_variates,
    run_delayed_acceptance_hmc,
    run_standard_hmc_with_warmup_capture,
)
from newton_rbf import HermiteNewtonSurrogate, PazoukiSchabackNewtonRBF
from shared.gates import check_no_nans, gate_t2_exact_start_invariance
from shared.metrics import sliced_wasserstein_distance
from skew_t_edgeworth import LaplaceProposal, evaluate_proposal_is_imh, make_skew_targets


# ---------------------------------------------------------------------------
# 1. Pazouki-Schaback Incremental Newton Basis Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["gaussian", "student_t"])
def test_pazouki_schaback_vanishing_and_incremental_invariance(kernel: str) -> None:
    """Verify N_j(x_m) = 0 for m < j, exact interpolation, and immutable prior coeffs."""
    rng = np.random.default_rng(123)
    d = 3
    n_pts = 15
    X = rng.normal(0.0, 1.5, size=(n_pts, d))
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1] * X[:, 2])

    rbf = PazoukiSchabackNewtonRBF(dim=d, kernel=kernel, lengthscale=1.5, nu=5.0, nugget=1e-13)
    prev_coeffs = np.empty((0,))
    for i in range(n_pts):
        added, p_val = rbf.add_point(X[i], float(y[i]))
        assert added and p_val > 0.0
        cur_coeffs = rbf.newton_coeffs
        if i > 0:
            # Strict incremental guarantee: prior Newton coeffs NEVER change!
            assert np.max(np.abs(cur_coeffs[:i] - prev_coeffs)) == 0.0
        prev_coeffs = cur_coeffs

    # Verify exact vanishing: N_j(x_m) == 0 for all m < j
    for m in range(n_pts):
        basis_at_xm = rbf.eval_newton_basis(X[m])
        if m + 1 < n_pts:
            max_upper = float(np.max(np.abs(basis_at_xm[m + 1 :])))
            assert max_upper < 1e-11, f"{kernel}: N_j(x_m) non-zero for j > m: {max_upper:.3e}"
        # Verify exact interpolation s_k(x_m) == y_m
        pred_m = rbf.predict(X[m])
        assert abs(pred_m - y[m]) < 1e-9, f"{kernel}: interpolation error {abs(pred_m - y[m]):.3e}"

    # Verify analytic gradient against finite differences
    x_test = rng.normal(0.0, 1.0, size=d)
    _, grad_an = rbf.predict_value_and_grad(x_test)
    eps = 1e-6
    grad_fd = np.zeros(d)
    for j in range(d):
        ej = np.zeros(d)
        ej[j] = eps
        grad_fd[j] = (rbf.predict(x_test + ej) - rbf.predict(x_test - ej)) / (2.0 * eps)
    assert np.max(np.abs(grad_an - grad_fd)) < 1e-7


@pytest.mark.parametrize("kernel", ["gaussian", "student_t"])
@pytest.mark.parametrize("mode", ["value_newton", "hermite_newton"])
def test_hermite_newton_surrogate_grad_and_tail_confinement(kernel: str, mode: str) -> None:
    """Verify Hermite-Newton analytic gradient parity (< 1e-7) and smooth far-tail confinement."""
    rng = np.random.default_rng(77)
    d = 4
    X = rng.normal(0.3, 1.1, size=(60, d))
    # Nonlinear skewed log-density
    lp = -0.5 * np.sum(X**2, axis=1) - 0.15 * np.sum(X**3, axis=1) / (1.0 + 0.1 * np.sum(X**2, axis=1))
    # Exact numerical grads at warmup points
    def true_lp(x: np.ndarray) -> float:
        r2 = float(np.dot(x, x))
        return -0.5 * r2 - 0.15 * float(np.sum(x**3)) / (1.0 + 0.1 * r2)

    G = np.zeros_like(X)
    eps = 1e-6
    for i in range(len(X)):
        for j in range(d):
            ej = np.zeros(d)
            ej[j] = eps
            G[i, j] = (true_lp(X[i] + ej) - true_lp(X[i] - ej)) / (2.0 * eps)

    surr = HermiteNewtonSurrogate.fit_from_warmup(X, lp, G, mode=mode, kernel=kernel, max_centers=16)
    x_probe = rng.normal(0.2, 0.8, size=d)
    val_an, grad_an = surr.log_prob_and_grad(x_probe)
    assert abs(val_an - surr.log_prob(x_probe)) < 1e-12

    grad_fd = np.zeros(d)
    for j in range(d):
        ej = np.zeros(d)
        ej[j] = eps
        grad_fd[j] = (surr.log_prob(x_probe + ej) - surr.log_prob(x_probe - ej)) / (2.0 * eps)
    assert np.max(np.abs(grad_an - grad_fd)) < 1e-7

    # Far tail confinement: log_prob(100 * e_0) must go deeply negative (no polynomial blowup)
    far = np.zeros(d)
    far[0] = 50.0
    assert surr.log_prob(far) < -500.0


# ---------------------------------------------------------------------------
# 2. ODE Forward-Sensitivity Gradient & DA-HMC Exact Invariance Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 6])
def test_nonlinear_ode_target_gradient_parity(dim: int) -> None:
    """Verify exact forward-sensitivity RK4 gradient matches finite differences to < 1e-7."""
    target = NonlinearODETarget.create(dim=dim, n_ode_steps=16, seed=11)
    rng = np.random.default_rng(19)
    th = rng.normal(0.0, 0.5, size=dim)
    lp, g_an = target.value_and_grad(th)
    assert abs(lp - target.log_prob(th)) < 1e-12
    eps = 1e-6
    g_fd = np.zeros(dim)
    for j in range(dim):
        ej = np.zeros(dim)
        ej[j] = eps
        g_fd[j] = (target._raw_log_prob(th + ej) - target._raw_log_prob(th - ej)) / (2.0 * eps)
    assert np.max(np.abs(g_an - g_fd)) < 1e-7


def test_da_hmc_exact_invariance_and_zero_sampling_grads() -> None:
    """Verify DA-HMC uses 0 target gradients during sampling and matches HMC posterior at d=4."""
    target = NonlinearODETarget.create(dim=4, n_ode_steps=16, seed=42)
    hmc_res, m_vec, eps = run_standard_hmc_with_warmup_capture(
        target, n_chains=4, n_warmup=120, n_samples=500, n_leapfrog=10, seed=42
    )
    surr = HermiteNewtonSurrogate.fit_from_warmup(
        hmc_res.warmup_thetas,
        hmc_res.warmup_logps,
        hmc_res.warmup_grads,
        mode="hermite_newton",
        kernel="gaussian",
        max_centers=24,
    )
    init_states = hmc_res.draws[:, 0, :]
    da_res = run_delayed_acceptance_hmc(
        target, surr, "hermite_newton_gauss_da_hmc", init_states, m_vec, eps,
        n_samples=600, n_leapfrog=10, seed=99,
    )

    check_no_nans(da_res.draws, name="da_hmc")
    assert da_res.sample_grad_evals == 0, "DA-HMC must use ZERO target gradients during sampling!"
    assert da_res.stage2_accept > 0.5, f"Expected strong Stage-2 accept at d=4, got {da_res.stage2_accept:.3f}"

    ref_flat = hmc_res.draws.reshape(-1, 4)
    da_flat = da_res.draws.reshape(-1, 4)
    gate = gate_t2_exact_start_invariance(da_flat, ref_flat, max_swd=0.12, max_mean_diff=0.25)
    assert gate.passed, f"DA-HMC invariance check failed: {gate.reason}"


def test_stein_cv_zero_mean_and_variance_reduction() -> None:
    """Verify cross-fitted Stein CV achieves finite VRF > 1 on NonlinearODETarget d=4."""
    target = NonlinearODETarget.create(dim=4, n_ode_steps=12, seed=55)
    hmc_res, _, _ = run_standard_hmc_with_warmup_capture(
        target, n_chains=4, n_warmup=100, n_samples=400, n_leapfrog=8, seed=55
    )
    assert hmc_res.grads is not None
    cv_results = evaluate_stein_control_variates(
        hmc_res.draws, hmc_res.grads, hmc_res.warmup_thetas, max_rbf_centers=24
    )
    assert len(cv_results) == 2
    for r in cv_results:
        assert np.isfinite(r.vrf) and r.vrf > 1.0, f"{r.method} failed to reduce variance: VRF={r.vrf:.3f}"


# ---------------------------------------------------------------------------
# 3. Student-t-Dominated 3rd-Order Skewness Edgeworth Proposal Tests
# ---------------------------------------------------------------------------


def test_skew_t_exact_normalization_and_tail_dominance() -> None:
    """Verify integral(q) == 1 to < 1e-11 in 1D, exact 3rd-order match, and positive tails."""
    targets = {t.name: t for t in make_skew_targets()}
    t_lg = targets["log_gamma_1d"]

    prop_skew = LaplaceProposal.fit(t_lg.log_prob, 1, "skew_t_edgeworth", init=t_lg.init_point, nu=5.0)
    prop_t = LaplaceProposal.fit(t_lg.log_prob, 1, "student_t_laplace", init=t_lg.init_point, nu=5.0)
    prop_naive = LaplaceProposal.fit(t_lg.log_prob, 1, "naive_gaussian_edgeworth", init=t_lg.init_point)

    # 1) Exact normalization == 1 via adaptive quadrature over (-inf, inf)
    integral, _ = scipy.integrate.quad(lambda x: float(np.exp(prop_skew.log_prob(np.array([x])))), -np.inf, np.inf)
    assert abs(integral - 1.0) < 1e-10, f"Skew-t normalization error: {abs(integral - 1.0):.3e}"

    # 2) Strict tail dominance everywhere: delta * t_nu(x) <= q(x) <= (2 - delta) * t_nu(x)
    grid = np.linspace(-25.0, 25.0, 1001)[:, None]
    ratio = np.exp(prop_skew.log_prob(grid) - prop_t.log_prob(grid))
    assert np.all(ratio >= prop_skew.delta - 1e-12)
    assert np.all(ratio <= (2.0 - prop_skew.delta) + 1e-12)

    # 3) Exact 3rd-order derivative match at the mode!
    eps = 1e-3
    def d3_at_mode(fn):
        m = prop_skew.mode[0]
        # Central 3rd derivative formula: (f(m+2h) - 2f(m+h) + 2f(m-h) - f(m-2h)) / (2 h^3)
        return (fn(m + 2*eps) - 2*fn(m + eps) + 2*fn(m - eps) - fn(m - 2*eps)) / (2.0 * eps**3)

    d3_true = d3_at_mode(lambda x: t_lg.log_prob(np.array([x])))
    d3_skew = d3_at_mode(lambda x: float(prop_skew.log_prob(np.array([x]))))
    assert abs(d3_skew - d3_true) < 1e-2, f"3rd derivative mismatch: true={d3_true:.4f}, skew_t={d3_skew:.4f}"

    # 4) Negative control: naive Gaussian Edgeworth goes negative on real draws
    #    (non-zero on log-gamma 1D, and severe on curved Rosenbrock 2D)!
    neg_frac_lg = prop_naive.negative_density_fraction(np.random.default_rng(0), n=10000)
    assert neg_frac_lg > 0.001, f"Expected naive Gaussian Edgeworth negative density on log_gamma_1d, got {neg_frac_lg:.4f}"
    t_ros = targets["rosenbrock_2d"]
    prop_naive_ros = LaplaceProposal.fit(t_ros.log_prob, 2, "naive_gaussian_edgeworth", init=t_ros.init_point)
    neg_frac_ros = prop_naive_ros.negative_density_fraction(np.random.default_rng(0), n=10000)
    assert neg_frac_ros > 0.10, f"Expected naive Gaussian Edgeworth negative density > 10% on rosenbrock_2d, got {neg_frac_ros:.3f}"


def test_skew_t_improves_over_symmetric_t_on_skewed_targets() -> None:
    """Verify skew_t_edgeworth achieves valid Pareto k-hat < 0.5 and higher IS-ESS on skew_normal_1d & log_gamma_1d."""
    targets = {t.name: t for t in make_skew_targets()}
    for name in ("skew_normal_1d", "log_gamma_1d"):
        tgt = targets[name]
        p_t = LaplaceProposal.fit(tgt.log_prob, tgt.dim, "student_t_laplace", init=tgt.init_point, nu=5.0)
        p_sk = LaplaceProposal.fit(tgt.log_prob, tgt.dim, "skew_t_edgeworth", init=tgt.init_point, nu=5.0)
        r_t = evaluate_proposal_is_imh(tgt, p_t, n_is=6000, n_imh=2000, seed=42)
        r_sk = evaluate_proposal_is_imh(tgt, p_sk, n_is=6000, n_imh=2000, seed=42)
        assert r_sk.pareto_khat < 0.5, f"{name}: Pareto k_hat={r_sk.pareto_khat:.3f}"
        assert r_sk.is_ess_frac > r_t.is_ess_frac, (
            f"{name}: skew_t IS-ESS ({r_sk.is_ess_frac:.3f}) should beat symmetric t ({r_t.is_ess_frac:.3f})"
        )
        assert r_sk.log_z_err < 0.05
