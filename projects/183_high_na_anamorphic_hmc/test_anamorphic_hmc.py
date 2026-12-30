"""Falsification & benchmark tests for 183 · High-NA Anamorphic Rank-1 Lens HMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from anamorphic_hmc import (  # noqa: E402
    ConstantDirectorField,
    FittedLinearRidgeDirectorField,
    FunnelDirectorField,
    RadialDirectorField,
    Rank1AnamorphicMetric,
    RidgeNormalDirectorField,
    integrate_glf,
    make_atlas_banana,
    make_atlas_four_modes,
    make_atlas_funnel,
    make_atlas_ring,
    make_curved_ridge_nd,
    run_anamorphic_hmc,
    run_isotropic_hmc,
    run_stitched_half_field_mis,
)


def test_sherman_morrison_and_determinant_identities():
    """Verify O(d) Sherman-Morrison inverse, M^{1/2}, and det M == alpha to machine precision."""
    rng = np.random.default_rng(42)
    for d in (2, 8, 32):
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        alpha = 4.0  # High-NA 4x/8x (8/4)^2
        metric = Rank1AnamorphicMetric(ConstantDirectorField(u), alpha=alpha)
        q = rng.standard_normal(d)

        M_dense = np.eye(d) + (alpha - 1.0) * np.outer(u, u)
        assert abs(metric.det(q) - alpha) < 1e-13
        assert abs(metric.det(q) - np.linalg.det(M_dense)) < 1e-12

        v = rng.standard_normal(d)
        assert np.allclose(metric.matvec(q, v), M_dense @ v, atol=1e-13)
        assert np.allclose(metric.inv_matvec(q, v), np.linalg.solve(M_dense, v), atol=1e-13)
        # Round-trip M (M^-1 v) == v
        assert np.allclose(metric.matvec(q, metric.inv_matvec(q, v)), v, atol=1e-13)
        # M^{1/2} M^{1/2} v == M v
        sv = metric.sqrt_matvec(q, metric.sqrt_matvec(q, v))
        assert np.allclose(sv, M_dense @ v, atol=1e-13)


def test_grad_q_kinetic_matches_finite_differences():
    """Verify exact O(d) gradient of 0.5*logdet(M(q)) + 0.5*p^T M(q)^-1 p against central FD."""
    rng = np.random.default_rng(7)
    eps = 1e-6
    fields = [
        (RidgeNormalDirectorField(dim=2, bend=0.45), 2, 16.0),
        (RidgeNormalDirectorField(dim=10, bend=0.30), 10, 25.0),
        (RadialDirectorField(delta=0.25), 4, 4.0),
        (FunnelDirectorField(dim=2, y_idx=1), 2, 9.0),
        (FittedLinearRidgeDirectorField(rng.normal(scale=0.3, size=(5, 5)), rng.normal(size=5)), 5, 6.0),
    ]
    for field, d, alpha in fields:
        metric = Rank1AnamorphicMetric(field, alpha=alpha)
        q = rng.standard_normal(d)
        p = rng.standard_normal(d)
        g_exact = metric.grad_q_kinetic_and_logdet(q, p)
        g_fd = np.zeros(d)
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps
            f_plus = metric.kinetic_and_logdet(q + e, p)
            f_minus = metric.kinetic_and_logdet(q - e, p)
            g_fd[j] = (f_plus - f_minus) / (2.0 * eps)
        err = float(np.max(np.abs(g_exact - g_fd)))
        assert err < 1e-8, f"FD mismatch {err} for {type(field).__name__}"


def test_glf_exact_time_reversibility_and_symplectic_volume():
    """Verify Generalized Leapfrog is strictly time-reversible (T^-1 o T = I to <1e-11)
    and volume-preserving (|det d(q',p')/d(q,p)| == 1 to <1e-7)."""
    target = make_atlas_banana()
    metric = Rank1AnamorphicMetric(RidgeNormalDirectorField(dim=2, bend=0.45), alpha=16.0)
    grad_u = lambda x: -target.grad_log_prob(x)

    q0 = np.array([1.1, 0.3], dtype=np.float64)
    p0 = np.array([-0.7, 1.4], dtype=np.float64)
    gu0 = grad_u(q0)

    q1, p1, gu1, ok1, _ = integrate_glf(q0, p0, gu0, grad_u, metric, step_size=0.18, n_steps=10)
    assert ok1
    # Flip momentum and integrate backward
    q_back, p_back, _, ok2, _ = integrate_glf(q1, -p1, gu1, grad_u, metric, step_size=0.18, n_steps=10)
    assert ok2
    rev_err = max(float(np.max(np.abs(q_back - q0))), float(np.max(np.abs(p_back + p0))))
    assert rev_err < 1e-11, f"Reversibility error {rev_err:.2e}"

    # Symplectic Jacobian determinant check via central differences in phase space (q, p)
    z0 = np.concatenate([q0, p0])
    J = np.zeros((4, 4))
    h = 1e-6
    for i in range(4):
        e = np.zeros(4)
        e[i] = h
        zp = z0 + e
        zm = z0 - e
        qp, pp, _, okp, _ = integrate_glf(zp[:2], zp[2:], grad_u(zp[:2]), grad_u, metric, 0.15, 6)
        qm, pm, _, okm, _ = integrate_glf(zm[:2], zm[2:], grad_u(zm[:2]), grad_u, metric, 0.15, 6)
        assert okp and okm
        J[:, i] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * h)
    det_j = abs(float(np.linalg.det(J)))
    assert abs(det_j - 1.0) < 1e-7, f"Volume error |det J - 1| = {abs(det_j - 1.0):.2e}"


def test_anamorphic_vs_isotropic_banana_2d():
    """On 2D Atlas Banana, Rank-1 Anamorphic HMC recovers exact moments and beats isotropic HMC in ESS/grad."""
    target = make_atlas_banana()
    # Verify black-box pilot director fit recovers the ridge normal field
    rng = np.random.default_rng(10)
    pilot_x = rng.normal(0.0, 1.5, size=200)
    pilot_y = 0.45 * (pilot_x**2 - 1.0) + rng.normal(0.0, 0.35, size=200)
    pilot_pts = np.column_stack([pilot_x, pilot_y])
    pilot_grads = np.array([target.grad_log_prob(p) for p in pilot_pts])
    fitted_field = FittedLinearRidgeDirectorField.fit_from_pilot(pilot_pts, pilot_grads, delta=0.25)
    # Pilot director aligns closely with true ridge normal (-0.9*x, 1)/norm at test points
    u_fit = fitted_field.value(np.array([1.0, 0.0]))
    u_true = RidgeNormalDirectorField(dim=2, bend=0.45).value(np.array([1.0, 0.0]))
    assert abs(float(np.dot(u_fit / np.linalg.norm(u_fit), u_true))) > 0.90

    metric = Rank1AnamorphicMetric(RidgeNormalDirectorField(dim=2, bend=0.45), alpha=16.0)
    res_ana = run_anamorphic_hmc(
        target, metric, q_init=np.array([-1.5, 0.5]),
        n_samples=2200, n_warmup=350, step_size=0.55, n_steps=8,
        geodesic_substeps=4, check_reversibility=False, seed=1,
    )
    res_iso = run_isotropic_hmc(
        target, q_init=np.array([-1.5, 0.5]),
        n_samples=2200, n_warmup=350, step_size=0.20, n_steps=8, seed=1,
    )

    mean_err = np.abs(np.mean(res_ana.samples, axis=0) - target.true_mean)
    var_err = np.abs(np.var(res_ana.samples, axis=0) - target.true_var)
    gain = res_ana.ess_per_grad / max(res_iso.ess_per_grad, 1e-12)
    print(
        f"\n[183 Banana 2D] acc={res_ana.accept_rate:.3f}, mean_err={mean_err.round(3)}, "
        f"var_err={var_err.round(3)}, ESS/grad ana={res_ana.ess_per_grad:.4f} vs iso={res_iso.ess_per_grad:.4f} "
        f"({gain:.2f}x)"
    )
    assert res_ana.accept_rate > 0.75
    assert np.all(mean_err < 0.16)
    assert var_err[0] < 0.30 and var_err[1] < 0.45
    assert gain > 2.0


def test_anamorphic_vs_isotropic_funnel_2d():
    """On 2D Funnel (sigma_y=1.8), Funnel-adapted Anamorphic HMC improves throat exploration & ESS/grad."""
    target = make_atlas_funnel(sigma_y=1.8)
    metric = Rank1AnamorphicMetric(FunnelDirectorField(dim=2, y_idx=1, y0=-0.2, scale=0.8), alpha=16.0)

    res_ana = run_anamorphic_hmc(
        target, metric, q_init=np.array([0.3, 0.5]),
        n_samples=2500, n_warmup=400, step_size=0.45, n_steps=10,
        geodesic_substeps=3, seed=2,
    )
    res_iso = run_isotropic_hmc(
        target, q_init=np.array([0.3, 0.5]),
        n_samples=2500, n_warmup=400, step_size=0.14, n_steps=10, seed=2,
    )

    y_mean_err = abs(float(np.mean(res_ana.samples[:, 1])) - target.true_mean[1])
    y_var_err = abs(float(np.var(res_ana.samples[:, 1])) - target.true_var[1])
    x_mean_err = abs(float(np.mean(res_ana.samples[:, 0])) - target.true_mean[0])
    gain = res_ana.ess_per_grad / max(res_iso.ess_per_grad, 1e-12)
    print(
        f"\n[183 Funnel 2D] acc={res_ana.accept_rate:.3f}, y_mean={np.mean(res_ana.samples[:,1]):+.3f} "
        f"(var={np.var(res_ana.samples[:,1]):.3f}, true {target.true_var[1]:.3f}), "
        f"ESS/grad ana={res_ana.ess_per_grad:.4f} vs iso={res_iso.ess_per_grad:.4f} ({gain:.2f}x)"
    )
    assert res_ana.accept_rate > 0.70
    assert y_mean_err < 0.25 and y_var_err < 0.50 and x_mean_err < 0.30
    assert gain > 1.5


def test_anamorphic_curved_ridge_10d():
    """d=10 curved parabolic ridge: O(d) rank-1 lens gives huge ESS/grad gain over isotropic HMC."""
    target = make_curved_ridge_nd(dim=10, sigma_tan=1.5, sigma_perp=0.20, bend=0.30)
    metric = Rank1AnamorphicMetric(
        RidgeNormalDirectorField(dim=10, bend=0.30, idx_x=0, idx_y=9), alpha=36.0
    )
    q0 = np.zeros(10, dtype=np.float64)
    q0[0] = 1.0
    q0[-1] = 0.30 * (1.0 - 1.5**2)

    res_ana = run_anamorphic_hmc(
        target, metric, q_init=q0,
        n_samples=1800, n_warmup=350, step_size=0.55, n_steps=8,
        geodesic_substeps=5, seed=3,
    )
    res_iso = run_isotropic_hmc(
        target, q_init=q0,
        n_samples=1800, n_warmup=350, step_size=0.14, n_steps=8, seed=3,
    )

    mean_err = float(np.max(np.abs(np.mean(res_ana.samples, axis=0) - target.true_mean)))
    var_x0_err = abs(float(np.var(res_ana.samples[:, 0])) - target.true_var[0])
    gain = res_ana.ess_per_grad / max(res_iso.ess_per_grad, 1e-12)
    print(
        f"\n[183 Ridge 10D] acc={res_ana.accept_rate:.3f}, max_mean_err={mean_err:.3f}, "
        f"var_x0={np.var(res_ana.samples[:,0]):.3f} (true {target.true_var[0]:.3f}), "
        f"ESS/grad ana={res_ana.ess_per_grad:.4f} vs iso={res_iso.ess_per_grad:.4f} ({gain:.2f}x)"
    )
    assert res_ana.accept_rate > 0.70
    assert mean_err < 0.25 and var_x0_err < 0.45
    assert gain > 2.5


def test_stitched_half_field_mis_banana_and_four_modes_and_ring():
    """Verify High-NA stitched half-field balance-heuristic MIS recovers exact log Z & moments."""
    # 1. Banana stitched across 3 overlapping half-fields (left arm, apex, right arm)
    banana = make_atlas_banana()
    b_res = run_stitched_half_field_mis(
        banana,
        field_seeds=[
            np.array([-2.2, 1.73]),
            np.array([-1.0, 0.0]),
            np.array([0.0, -0.45]),
            np.array([1.0, 0.0]),
            np.array([2.2, 1.73]),
        ],
        field_normals=[
            np.array([1.98, 1.0]),
            np.array([0.90, 1.0]),
            np.array([0.0, 1.0]),
            np.array([-0.90, 1.0]),
            np.array([-1.98, 1.0]),
        ],
        alpha=16.0, n_chain_per_field=250, n_mis_per_field=1500, seed=11,
    )
    b_logz_err = abs(b_res.log_z - banana.true_log_z)
    b_mean_err = float(np.max(np.abs(b_res.mean - banana.true_mean)))
    print(f"\n[183 Stitched Banana] logZ={b_res.log_z:.4f} (true {banana.true_log_z:.4f}, err={b_logz_err:.4f}), ESS={b_res.ess:.0f}")
    assert b_logz_err < 0.05 and b_mean_err < 0.12

    # 2. Four Modes stitched across 4 fields
    fm = make_atlas_four_modes()
    fm_res = run_stitched_half_field_mis(
        fm,
        field_seeds=[np.array([-2.5, -2.2]), np.array([2.5, -2.0]), np.array([2.4, 2.3]), np.array([-2.2, 2.5])],
        field_normals=[np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, -1.0])],
        alpha=4.0, n_chain_per_field=200, n_mis_per_field=1200, step_size=0.25, seed=12,
    )
    fm_logz_err = abs(fm_res.log_z - fm.true_log_z)
    fm_mean_err = float(np.max(np.abs(fm_res.mean - fm.true_mean)))
    print(f"[183 Stitched FourModes] logZ={fm_res.log_z:.4f} (true {fm.true_log_z:.4f}, err={fm_logz_err:.4f}), ESS={fm_res.ess:.0f}")
    assert fm_logz_err < 0.05 and fm_mean_err < 0.12

    # 3. Ring via radial director field Anamorphic HMC
    ring = make_atlas_ring()
    metric_r = Rank1AnamorphicMetric(RadialDirectorField(delta=0.2), alpha=16.0)
    r_res = run_anamorphic_hmc(
        ring, metric_r, q_init=np.array([2.5, 0.0]),
        n_samples=2000, n_warmup=300, step_size=0.45, n_steps=10, seed=13,
    )
    r_mean_err = float(np.max(np.abs(np.mean(r_res.samples, axis=0) - ring.true_mean)))
    r_var_err = float(np.max(np.abs(np.var(r_res.samples, axis=0) - ring.true_var)))
    print(f"[183 Ring 2D] acc={r_res.accept_rate:.3f}, mean_err={r_mean_err:.3f}, var_err={r_var_err:.3f}")
    assert r_res.accept_rate > 0.75 and r_mean_err < 0.25 and r_var_err < 0.35
