"""Tests for 174 · Autonomous Beckmann Transport / Training-Free Coulomb Flow."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from coulomb_flow import (  # noqa: E402
    AutonomousCoulombFlow,
    banana_log_prob_batch,
    four_modes_log_prob_batch,
    gmm_6d_log_prob_batch,
    ring_log_prob_batch,
    sample_upper_hemisphere,
)


def test_exact_coulomb_divergence_and_ode_jacobian():
    """Verify exact div_{(x,z)} E = 0 in z > 0 AND exact div_x v(x, z) vs finite differences."""
    rng = np.random.default_rng(174)
    anchors = rng.standard_normal((12, 2))
    weights = rng.uniform(0.5, 1.5, size=12)
    # Zero softening => exact fundamental solution in R^3
    flow_exact = AutonomousCoulombFlow(anchors, weights, softening=0.0)

    x_test = rng.standard_normal((8, 2))
    z_test = rng.uniform(0.4, 3.0, size=8)

    # 1. Exact analytical divergence == 0
    div_analytic = flow_exact.field_divergence(x_test, z_test)
    assert np.allclose(div_analytic, 0.0, atol=1e-13)

    # 2. Central finite-difference check of div_{(x,z)} E(x, z) == 0
    eps = 1e-6
    div_fd = np.zeros(len(x_test))
    for j in range(2):
        xp = x_test.copy()
        xm = x_test.copy()
        xp[:, j] += eps
        xm[:, j] -= eps
        Ex_p, _ = flow_exact.field(xp, z_test)
        Ex_m, _ = flow_exact.field(xm, z_test)
        div_fd += (Ex_p[:, j] - Ex_m[:, j]) / (2.0 * eps)
    _, Ez_p = flow_exact.field(x_test, z_test + eps)
    _, Ez_m = flow_exact.field(x_test, z_test - eps)
    div_fd += (Ez_p - Ez_m) / (2.0 * eps)
    print(f"\n[174 exact div E] max |div_fd|={np.max(np.abs(div_fd)):.2e}")
    assert np.allclose(div_fd, 0.0, atol=1e-9)

    # 3. Verify exact div_x v(x, z) against finite differences (with softening > 0 too)
    flow_soft = AutonomousCoulombFlow(anchors, weights, softening=0.1)
    z_val = 0.75
    _, div_v = flow_soft.velocity_and_x_div(x_test, z_val)
    div_v_fd = np.zeros(len(x_test))
    for j in range(2):
        xp = x_test.copy()
        xm = x_test.copy()
        xp[:, j] += eps
        xm[:, j] -= eps
        vp, _ = flow_soft.velocity_and_x_div(xp, z_val)
        vm, _ = flow_soft.velocity_and_x_div(xm, z_val)
        div_v_fd += (vp[:, j] - vm[:, j]) / (2.0 * eps)
    assert np.allclose(div_v, div_v_fd, rtol=1e-6, atol=1e-7)

    # 4. Verify RK4-integrated continuous Liouville log|det dT/dx0| converges at O(h^4)
    # to the discrete map's finite-difference Jacobian under step halving!
    x0 = np.array([[0.8, -0.5], [-1.2, 0.9]])
    eps_j = 1e-6
    errs_by_steps: dict[int, float] = {}
    for n_st in (16, 32):
        _, log_det_ode, _ = flow_soft.transport_from_slice(x0, z0=4.0, z_end=0.1, n_steps=n_st)
        max_err = 0.0
        for i in range(len(x0)):
            J = np.zeros((2, 2))
            for j in range(2):
                xp = x0[i : i + 1].copy()
                xm = x0[i : i + 1].copy()
                xp[0, j] += eps_j
                xm[0, j] -= eps_j
                yp, _, _ = flow_soft.transport_from_slice(xp, z0=4.0, z_end=0.1, n_steps=n_st)
                ym, _, _ = flow_soft.transport_from_slice(xm, z0=4.0, z_end=0.1, n_steps=n_st)
                J[:, j] = (yp[0] - ym[0]) / (2.0 * eps_j)
            _, log_det_fd = np.linalg.slogdet(J)
            max_err = max(max_err, abs(float(log_det_ode[i] - log_det_fd)))
        errs_by_steps[n_st] = max_err
    print(
        f"[174 RK4 Liouville convergence] err(16)={errs_by_steps[16]:.2e}, "
        f"err(32)={errs_by_steps[32]:.2e} (ratio={errs_by_steps[16] / max(errs_by_steps[32], 1e-16):.1f}x)"
    )
    assert errs_by_steps[32] < 2e-5
    assert errs_by_steps[32] < 0.25 * errs_by_steps[16]


def test_hemisphere_streamline_landing_on_four_modes():
    """Verify autonomous hemisphere streamlines land cleanly on z=0 across all 4 modes."""
    rng = np.random.default_rng(1740)
    flow = AutonomousCoulombFlow.from_unnormalized_target(
        four_modes_log_prob_batch,
        dim=2,
        n_anchors=1200,
        proposal_scale=3.0,
        softening=0.05,
        seed=5,
    )
    p0 = sample_upper_hemisphere(rng, n=1200, dim=2, radius=18.0)
    x_land, traj = flow.integrate_hemisphere_streamlines(
        p0, dt=0.15, max_steps=600, record_every=10
    )
    assert traj is not None
    # Check all streamlines landed strictly on z=0 and cover all 4 quadrants!
    centers = np.array([[-2.5, -2.5], [-2.5, 2.5], [2.5, -2.5], [2.5, 2.5]])
    true_w = np.array([0.2, 0.3, 0.3, 0.2])
    dists = np.linalg.norm(x_land[:, None, :] - centers[None, :, :], axis=2)
    assign = np.argmin(dists, axis=1)
    raw_w = np.bincount(assign, minlength=4) / len(assign)
    raw_tv = 0.5 * float(np.sum(np.abs(raw_w - true_w)))
    print(
        f"\n[174 Hemisphere FourModes] raw_weights={np.round(raw_w, 4)} "
        f"(true {true_w.tolist()}) raw_TV={raw_tv:.4f}"
    )
    assert np.all(np.isfinite(x_land))
    assert raw_tv < 0.08


def test_slice_transport_and_is_polish_four_modes_banana_ring():
    """Record raw transport TV/moments & T2 IS-corrected ESS/moments on Four Modes, Banana, Ring."""
    # 1. Four Modes
    centers = np.array([[-2.5, -2.5], [-2.5, 2.5], [2.5, -2.5], [2.5, 2.5]])
    true_w = np.array([0.2, 0.3, 0.3, 0.2])
    flow_4m = AutonomousCoulombFlow.from_unnormalized_target(
        four_modes_log_prob_batch, dim=2, n_anchors=900, proposal_scale=3.0, softening=0.18, seed=10
    )
    res_4m = flow_4m.sample_and_polish(
        four_modes_log_prob_batch, n_samples=1600, z0=8.0, z_end=0.08, n_steps=26, seed=11
    )
    assign = np.argmin(
        np.linalg.norm(res_4m.samples[:, None, :] - centers[None, :, :], axis=2), axis=1
    )
    raw_w = np.bincount(assign, minlength=4) / len(assign)
    is_w = np.array([res_4m.norm_weights[assign == k].sum() for k in range(4)])
    raw_tv = 0.5 * float(np.sum(np.abs(raw_w - true_w)))
    is_tv = 0.5 * float(np.sum(np.abs(is_w - true_w)))
    print(
        f"\n[174 FourModes] raw_TV={raw_tv:.4f} is_TV={is_tv:.4f} "
        f"ESS={res_4m.ess:.0f}/{len(res_4m.samples)} ({100*res_4m.ess_fraction:.1f}%) "
        f"logZ={res_4m.log_z_est:+.3f} (true 0.000)"
    )
    assert raw_tv < 0.08
    assert is_tv < 0.045
    assert res_4m.ess_fraction > 0.35
    assert abs(res_4m.log_z_est) < 0.12

    # 2. Banana (a=1.0, b=0.8, c=0.45): E=[0, 0], Var=[1.0, 0.8^2 + 2*0.45^2 = 1.045]
    true_var_b = np.array([1.0, 0.8**2 + 2.0 * 0.45**2])
    flow_b = AutonomousCoulombFlow.from_unnormalized_target(
        banana_log_prob_batch, dim=2, n_anchors=900, proposal_scale=2.5, softening=0.18, seed=20
    )
    res_b = flow_b.sample_and_polish(
        banana_log_prob_batch, n_samples=1600, z0=7.0, z_end=0.08, n_steps=26, seed=21
    )
    raw_mean_b = res_b.samples.mean(0)
    is_mean_b = np.sum(res_b.norm_weights[:, None] * res_b.samples, axis=0)
    is_var_b = np.sum(
        res_b.norm_weights[:, None] * (res_b.samples - is_mean_b) ** 2, axis=0
    )
    print(
        f"[174 Banana] raw_mean={np.round(raw_mean_b, 3)} is_mean={np.round(is_mean_b, 3)} "
        f"is_var={np.round(is_var_b, 3)} (true {np.round(true_var_b, 3)}) "
        f"ESS={res_b.ess:.0f} ({100*res_b.ess_fraction:.1f}%) logZ={res_b.log_z_est:+.3f}"
    )
    assert res_b.ess_fraction > 0.35
    assert np.allclose(is_mean_b, [0.0, 0.0], atol=0.10)
    assert np.allclose(is_var_b, true_var_b, atol=0.15)
    assert abs(res_b.log_z_est) < 0.12

    # 3. Ring (radius=2.6, width=0.38)
    flow_r = AutonomousCoulombFlow.from_unnormalized_target(
        ring_log_prob_batch, dim=2, n_anchors=900, proposal_scale=3.0, softening=0.18, seed=30
    )
    res_r = flow_r.sample_and_polish(
        ring_log_prob_batch, n_samples=1600, z0=8.0, z_end=0.08, n_steps=26, seed=31
    )
    radii = np.linalg.norm(res_r.samples, axis=1)
    is_r_mean = float(np.sum(res_r.norm_weights * radii))
    is_r_std = float(np.sqrt(np.sum(res_r.norm_weights * (radii - is_r_mean) ** 2)))
    print(
        f"[174 Ring] raw_r={radii.mean():.3f} is_r={is_r_mean:.3f} (true ~2.65) "
        f"is_std_r={is_r_std:.3f} (true ~0.38) ESS={res_r.ess:.0f} ({100*res_r.ess_fraction:.1f}%)"
    )
    assert res_r.ess_fraction > 0.30
    assert abs(is_r_mean - 2.65) < 0.08
    assert abs(is_r_std - 0.38) < 0.06


def test_coulomb_flow_6d_sanity():
    """d = 6 sanity check: bimodal 6D GMM with training-free Coulomb transport + IS polish."""
    # Broad anchors in 6D with anchor-scale softening so landing density is smooth
    flow6 = AutonomousCoulombFlow.from_unnormalized_target(
        gmm_6d_log_prob_batch, dim=6, n_anchors=1200, proposal_scale=1.6, softening=0.40, seed=60
    )
    res6 = flow6.sample_and_polish(
        gmm_6d_log_prob_batch, n_samples=2200, z0=5.0, z_end=0.25, n_steps=24, seed=61
    )
    # True E[x0] = 0.4*(-2) + 0.6*(+2) = +0.4
    is_mean6 = np.sum(res6.norm_weights[:, None] * res6.samples, axis=0)
    right_share = float(np.sum(res6.norm_weights[res6.samples[:, 0] > 0.0]))
    print(
        f"\n[174 GMM-6D] is_mean[0]={is_mean6[0]:.3f} (true 0.400) "
        f"right_share={right_share:.3f} (true 0.600) "
        f"ESS={res6.ess:.0f} ({100*res6.ess_fraction:.1f}%) logZ={res6.log_z_est:+.3f}"
    )
    assert res6.ess > 100
    assert abs(is_mean6[0] - 0.4) < 0.25
    assert abs(right_share - 0.6) < 0.08
