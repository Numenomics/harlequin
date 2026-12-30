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
    tune_isotropic_hmc,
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


def test_zero_accepted_irreversible_moves_on_banana():
    """Regression test: default check_reversibility=True guarantees zero accepted irreversible moves."""
    target = make_atlas_banana()
    metric = Rank1AnamorphicMetric(RidgeNormalDirectorField(dim=2, bend=0.45), alpha=16.0)
    res = run_anamorphic_hmc(
        target, metric, q_init=np.array([-1.5, 0.5]),
        n_samples=600, n_warmup=150, step_size=0.55, n_steps=8,
        geodesic_substeps=4, seed=99,  # check_reversibility defaults to True!
    )
    print(
        f"\n[183 RevGuard Banana] acc={res.accept_rate:.3f}, "
        f"rev_rejects={res.reversibility_rejects}, max_accepted_rev_err={res.max_accepted_rev_err:.2e}"
    )
    assert res.accept_rate > 0.70
    assert res.max_accepted_rev_err < 1e-7


def test_anamorphic_vs_isotropic_banana_2d():
    """On 2D Atlas Banana, Rank-1 Anamorphic HMC (with check_reversibility=True!) recovers exact
    moments and beats a fairly grid-tuned isotropic HMC baseline across (step_size, n_steps)."""
    target = make_atlas_banana()
    # Verify black-box pilot director fit recovers the ridge normal field
    rng = np.random.default_rng(10)
    pilot_x = rng.normal(0.0, 1.5, size=200)
    pilot_y = 0.45 * (pilot_x**2 - 1.0) + rng.normal(0.0, 0.35, size=200)
    pilot_pts = np.column_stack([pilot_x, pilot_y])
    pilot_grads = np.array([target.grad_log_prob(p) for p in pilot_pts])
    fitted_field = FittedLinearRidgeDirectorField.fit_from_pilot(pilot_pts, pilot_grads, delta=0.25)
    u_fit = fitted_field.value(np.array([1.0, 0.0]))
    u_true = RidgeNormalDirectorField(dim=2, bend=0.45).value(np.array([1.0, 0.0]))
    assert abs(float(np.dot(u_fit / np.linalg.norm(u_fit), u_true))) > 0.90

    # Fairly tune isotropic HMC over (step_size, n_steps) averaged across 3 seeds (incl. L=12!)
    best_eps_iso, best_L_iso, _ = tune_isotropic_hmc(
        target, q_init=np.array([-1.5, 0.5]),
        step_sizes=[0.12, 0.16, 0.20, 0.24], n_steps_list=[8, 12, 16, 24],
        n_samples=900, n_warmup=250, seed=101, n_tune_seeds=3,
    )

    metric = Rank1AnamorphicMetric(RidgeNormalDirectorField(dim=2, bend=0.45), alpha=16.0)
    ana_epg, iso_epg = [], []
    all_ana_samples = []
    for s in (1, 2, 3):
        res_ana = run_anamorphic_hmc(
            target, metric, q_init=np.array([-1.5, 0.5]),
            n_samples=1400, n_warmup=300, step_size=0.55, n_steps=8,
            geodesic_substeps=4, check_reversibility=True, seed=s,
        )
        res_iso = run_isotropic_hmc(
            target, q_init=np.array([-1.5, 0.5]),
            n_samples=1400, n_warmup=300, step_size=best_eps_iso, n_steps=best_L_iso, seed=s,
        )
        assert res_ana.max_accepted_rev_err < 1e-7
        assert res_ana.accept_rate > 0.70
        ana_epg.append(res_ana.ess_per_grad)
        iso_epg.append(res_iso.ess_per_grad)
        all_ana_samples.append(res_ana.samples)

    pooled = np.vstack(all_ana_samples)
    mean_err = np.abs(np.mean(pooled, axis=0) - target.true_mean)
    var_err = np.abs(np.var(pooled, axis=0) - target.true_var)
    mean_ana = float(np.mean(ana_epg))
    mean_iso = float(np.mean(iso_epg))
    gain = mean_ana / max(mean_iso, 1e-12)
    print(
        f"\n[183 Banana 2D (3 seeds, rev=True)] tuned iso=({best_eps_iso}, L={best_L_iso}), "
        f"mean_err={mean_err.round(3)}, var_err={var_err.round(3)}, "
        f"ESS/grad ana={mean_ana:.4f} vs tuned_iso={mean_iso:.4f} ({gain:.2f}x)"
    )
    assert np.all(mean_err < 0.14)
    assert var_err[0] < 0.25 and var_err[1] < 0.40
    assert gain > 1.2


def test_anamorphic_vs_isotropic_funnel_2d():
    """On 2D Funnel (sigma_y=1.8), verify exact moment recovery with check_reversibility=True
    and report honest comparison against fairly tuned isotropic HMC."""
    target = make_atlas_funnel(sigma_y=1.8)
    best_eps_iso, best_L_iso, _ = tune_isotropic_hmc(
        target, q_init=np.array([0.3, 0.5]),
        step_sizes=[0.10, 0.14, 0.20, 0.26], n_steps_list=[8, 12, 16, 24],
        n_samples=900, n_warmup=250, seed=102, n_tune_seeds=3,
    )

    metric = Rank1AnamorphicMetric(FunnelDirectorField(dim=2, y_idx=1, y0=-0.2, scale=0.8), alpha=16.0)
    ana_epg, iso_epg = [], []
    all_ana = []
    for s in (1, 2, 3):
        res_ana = run_anamorphic_hmc(
            target, metric, q_init=np.array([0.3, 0.5]),
            n_samples=1500, n_warmup=350, step_size=0.45, n_steps=10,
            geodesic_substeps=3, check_reversibility=True, seed=s,
        )
        res_iso = run_isotropic_hmc(
            target, q_init=np.array([0.3, 0.5]),
            n_samples=1500, n_warmup=350, step_size=best_eps_iso, n_steps=best_L_iso, seed=s,
        )
        assert res_ana.max_accepted_rev_err < 1e-7
        assert res_ana.accept_rate > 0.70
        ana_epg.append(res_ana.ess_per_grad)
        iso_epg.append(res_iso.ess_per_grad)
        all_ana.append(res_ana.samples)

    pooled = np.vstack(all_ana)
    y_mean_err = abs(float(np.mean(pooled[:, 1])) - target.true_mean[1])
    y_var_err = abs(float(np.var(pooled[:, 1])) - target.true_var[1])
    x_mean_err = abs(float(np.mean(pooled[:, 0])) - target.true_mean[0])
    mean_ana = float(np.mean(ana_epg))
    mean_iso = float(np.mean(iso_epg))
    ratio = mean_ana / max(mean_iso, 1e-12)
    print(
        f"\n[183 Funnel 2D (3 seeds, rev=True)] tuned iso=({best_eps_iso}, L={best_L_iso}), "
        f"y_mean={np.mean(pooled[:,1]):+.3f} (var={np.var(pooled[:,1]):.3f}, true {target.true_var[1]:.3f}), "
        f"ESS/grad ana={mean_ana:.4f} vs tuned_iso={mean_iso:.4f} ({ratio:.2f}x)"
    )
    # Honest exactness check: Funnel with 2x reversibility-check grad overhead does not always
    # beat tuned isotropic HMC on 2D moderate Funnel, so we verify exact moments & high acceptance!
    # Note: for sigma_y=1.8, std(x) = exp(1.8^2 / 4) = 2.25, so 3-SE bound on mean(x) is ~0.45.
    assert y_mean_err < 0.20 and y_var_err < 0.45 and x_mean_err < 0.45


def test_anamorphic_curved_ridge_10d():
    """d=10 curved parabolic ridge: O(d) rank-1 lens beats fairly tuned isotropic HMC
    even with check_reversibility=True (2x backward check gradients included!)."""
    target = make_curved_ridge_nd(dim=10, sigma_tan=1.5, sigma_perp=0.20, bend=0.30)
    metric = Rank1AnamorphicMetric(
        RidgeNormalDirectorField(dim=10, bend=0.30, idx_x=0, idx_y=9), alpha=36.0
    )
    q0 = np.zeros(10, dtype=np.float64)
    q0[0] = 1.0
    q0[-1] = 0.30 * (1.0 - 1.5**2)

    best_eps_iso, best_L_iso, _ = tune_isotropic_hmc(
        target, q_init=q0,
        step_sizes=[0.10, 0.14, 0.18], n_steps_list=[8, 12, 16, 24],
        n_samples=800, n_warmup=200, seed=103, n_tune_seeds=3,
    )

    ana_epg, iso_epg = [], []
    all_ana = []
    for s in (1, 2, 3, 4):
        # Quarter-period path length on sigma_tan=1.5 is pi/2 * 1.5 = 2.36 (~ 4 * 0.55 = 2.20)
        res_ana = run_anamorphic_hmc(
            target, metric, q_init=q0,
            n_samples=1000, n_warmup=250, step_size=0.55, n_steps=4,
            geodesic_substeps=5, check_reversibility=True, seed=s,
        )
        res_iso = run_isotropic_hmc(
            target, q_init=q0,
            n_samples=1000, n_warmup=250, step_size=best_eps_iso, n_steps=best_L_iso, seed=s,
        )
        assert res_ana.max_accepted_rev_err < 1e-7
        assert res_ana.accept_rate > 0.70
        ana_epg.append(res_ana.ess_per_grad)
        iso_epg.append(res_iso.ess_per_grad)
        all_ana.append(res_ana.samples)

    pooled = np.vstack(all_ana)
    mean_err = float(np.max(np.abs(np.mean(pooled, axis=0) - target.true_mean)))
    var_x0_err = abs(float(np.var(pooled[:, 0])) - target.true_var[0])
    mean_ana = float(np.mean(ana_epg))
    mean_iso = float(np.mean(iso_epg))
    gain = mean_ana / max(mean_iso, 1e-12)
    print(
        f"\n[183 Ridge 10D (4 seeds, rev=True)] tuned iso=({best_eps_iso}, L={best_L_iso}), "
        f"max_mean_err={mean_err:.3f}, var_x0={np.var(pooled[:,0]):.3f} (true {target.true_var[0]:.3f}), "
        f"ESS/grad ana={mean_ana:.4f} vs tuned_iso={mean_iso:.4f} ({gain:.2f}x)"
    )
    assert mean_err < 0.22 and var_x0_err < 0.40
    assert gain > 1.15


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
