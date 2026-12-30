"""Tests for 175 · Bohmian Quantum-Potential Score-Matching Trajectories."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bohmian_pilot import (  # noqa: E402
    BohmianConfig,
    BohmianPilotWave,
    count_1d_crossings,
    count_2d_step_segment_crossings,
    double_well_1d_log_prob_and_grad_u,
    fit_hyvarinen_score_model,
    four_modes_log_prob_and_grad_u,
    gaussian_log_prob_and_grad_u,
    kde_quantum_potential_and_grad,
    neals_funnel_2d_log_prob_and_grad_u,
)


def test_exact_quantum_potential_and_gradient_vs_finite_differences():
    """Verify exact closed-form score, Q(x), and grad Q(x) against finite differences."""
    rng = np.random.default_rng(1751)
    X_part = rng.standard_normal((24, 3))
    X_eval = rng.standard_normal((5, 3))
    h = 0.75
    hbar = 1.9
    mass = 1.3

    log_rho, score, Q, grad_Q = kde_quantum_potential_and_grad(
        X_eval, X_part, bandwidth=h, hbar=hbar, mass=mass
    )

    eps = 1e-6
    eps_lap = 1e-4  # Optimal step for second-order finite differences in FP64
    score_fd = np.zeros_like(score)
    grad_Q_fd = np.zeros_like(grad_Q)
    lap_sqrt_rho_fd = np.zeros(len(X_eval))

    for j in range(3):
        xp = X_eval.copy()
        xm = X_eval.copy()
        xp[:, j] += eps
        xm[:, j] -= eps
        lr_p, _, Q_p, _ = kde_quantum_potential_and_grad(xp, X_part, h, hbar, mass)
        lr_m, _, Q_m, _ = kde_quantum_potential_and_grad(xm, X_part, h, hbar, mass)
        score_fd[:, j] = (lr_p - lr_m) / (2.0 * eps)
        grad_Q_fd[:, j] = (Q_p - Q_m) / (2.0 * eps)
        # Direct second derivative of sqrt(rho) = exp(0.5 * log_rho)
        xpl = X_eval.copy()
        xml = X_eval.copy()
        xpl[:, j] += eps_lap
        xml[:, j] -= eps_lap
        lr_pl, _, _, _ = kde_quantum_potential_and_grad(xpl, X_part, h, hbar, mass)
        lr_ml, _, _, _ = kde_quantum_potential_and_grad(xml, X_part, h, hbar, mass)
        sr_0 = np.exp(0.5 * log_rho)
        sr_p = np.exp(0.5 * lr_pl)
        sr_m = np.exp(0.5 * lr_ml)
        lap_sqrt_rho_fd += (sr_p - 2.0 * sr_0 + sr_m) / (eps_lap * eps_lap)

    Q_direct = -(hbar**2 / (2.0 * mass)) * (lap_sqrt_rho_fd / np.exp(0.5 * log_rho))

    assert np.allclose(score, score_fd, rtol=1e-6, atol=1e-7)
    assert np.allclose(Q, Q_direct, rtol=1e-6, atol=1e-6)
    assert np.allclose(grad_Q, grad_Q_fd, rtol=1e-5, atol=1e-6)

    # Also verify closed-form Hyvarinen ScoreMatchedModel grad Q against finite differences!
    sm = fit_hyvarinen_score_model(X_part, n_rbf=6, ridge=1e-2)
    _, Q_sm, grad_Q_sm = sm.eval_score_Q_gradQ(X_eval, hbar=hbar, mass=mass)
    grad_Q_sm_fd = np.zeros_like(grad_Q_sm)
    for j in range(3):
        xp = X_eval.copy()
        xm = X_eval.copy()
        xp[:, j] += eps
        xm[:, j] -= eps
        _, Q_p, _ = sm.eval_score_Q_gradQ(xp, hbar=hbar, mass=mass)
        _, Q_m, _ = sm.eval_score_Q_gradQ(xm, hbar=hbar, mass=mass)
        grad_Q_sm_fd[:, j] = (Q_p - Q_m) / (2.0 * eps)
    assert np.allclose(grad_Q_sm, grad_Q_sm_fd, rtol=1e-6, atol=1e-7)
    print(
        f"\n[175 exact grad Q] KDE max |grad_Q - fd|={np.max(np.abs(grad_Q - grad_Q_fd)):.2e}, "
        f"SM max |grad_Q - fd|={np.max(np.abs(grad_Q_sm - grad_Q_sm_fd)):.2e}"
    )


def test_strict_zero_crossings_1d_and_2d():
    """Verify STRICTLY ZERO trajectory crossings in 1D double-well and 2D Four Modes."""
    # 1. 1D double-well mode-splitting from tight central wavepacket (pure Bohmian!)
    x0_1d = np.linspace(-0.6, 0.6, 48)[:, None]
    pilot_1d = BohmianPilotWave(
        double_well_1d_log_prob_and_grad_u,
        dim=1,
        cfg=BohmianConfig(
            t_final=6.0,
            max_steps=1200,
            dt_max=0.05,
            hbar=1.6,
            damping=4.0,
            n_rbf=6,
            cfl=0.35,
        ),
    )
    res_1d = pilot_1d.evolve(x0_1d)
    assert res_1d.trajectory is not None
    assert res_1d.t_reached >= pilot_1d.cfg.t_final - 1e-9, (
        f"1D evolution terminated early: t_reached={res_1d.t_reached:.3f} < {pilot_1d.cfg.t_final}"
    )
    cross_1d = count_1d_crossings(res_1d.trajectory)
    n_left = int(np.sum(res_1d.particles[:, 0] < 0.0))
    n_right = int(np.sum(res_1d.particles[:, 0] > 0.0))
    print(
        f"\n[175 1D Double-Well] crossings={cross_1d}, split={n_left}/{n_right}, "
        f"left_mean={res_1d.particles[res_1d.particles[:, 0] < 0, 0].mean():.3f}, "
        f"right_mean={res_1d.particles[res_1d.particles[:, 0] > 0, 0].mean():.3f}"
    )
    assert cross_1d == 0
    assert abs(n_left - n_right) <= 2
    assert res_1d.particles[res_1d.particles[:, 0] < 0, 0].mean() < -1.5
    assert res_1d.particles[res_1d.particles[:, 0] > 0, 0].mean() > 1.5

    # 2. 2D Four Modes repulsive mode-splitting from a single tight origin packet
    rng = np.random.default_rng(1752)
    g = np.linspace(-0.55, 0.55, 10)
    gx, gy = np.meshgrid(g, g)
    x0_2d = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.015, size=(100, 2))
    pilot_2d = BohmianPilotWave(
        four_modes_log_prob_and_grad_u,
        dim=2,
        cfg=BohmianConfig(
            t_final=8.0,
            max_steps=1500,
            dt_max=0.05,
            hbar=2.2,
            damping=3.0,
            n_rbf=8,
            cfl=0.35,
        ),
    )
    res_2d = pilot_2d.evolve(x0_2d)
    assert res_2d.trajectory is not None
    assert res_2d.t_reached >= pilot_2d.cfg.t_final - 1e-9, (
        f"2D FourModes evolution terminated early: t_reached={res_2d.t_reached:.3f} < {pilot_2d.cfg.t_final}"
    )
    cross_2d = count_2d_step_segment_crossings(res_2d.trajectory)

    # Check all 4 modes are populated symmetrically around (+/-2.2, +/-2.2)
    X = res_2d.particles
    quads = [
        (X[:, 0] < 0) & (X[:, 1] < 0),
        (X[:, 0] < 0) & (X[:, 1] >= 0),
        (X[:, 0] >= 0) & (X[:, 1] < 0),
        (X[:, 0] >= 0) & (X[:, 1] >= 0),
    ]
    counts = [int(np.sum(q)) for q in quads]
    mode_radii = [float(np.mean(np.linalg.norm(X[q], axis=1))) for q in quads]
    true_radius = float(np.sqrt(2.2**2 + 2.2**2))  # ~3.11
    print(
        f"[175 2D FourModes split] crossings={cross_2d}, counts={counts}, "
        f"quad_radii={np.round(mode_radii, 2).tolist()} (true ~{true_radius:.2f}), "
        f"IS_ESS={res_2d.is_ess:.1f}/{len(X)}"
    )
    assert cross_2d == 0
    assert min(counts) >= 18
    assert all(r > 2.0 for r in mode_radii)


def test_funnel_throat_compression_honest_t3_vs_is_polish():
    """Quantify honest T3 Bohmian Funnel throat approximation error vs KDE-IS polish."""
    rng = np.random.default_rng(1753)
    sigma_v = 1.5
    # Start from a well-spaced 2D grid spanning the funnel neck and mouth (no overlapping random pairs!)
    gv = np.linspace(-2.5, 2.5, 12)
    gz = np.linspace(-2.5, 2.5, 12)
    vv, zz = np.meshgrid(gv, gz)
    x0 = np.column_stack([vv.ravel(), zz.ravel()]) + rng.normal(0.0, 0.04, size=(144, 2))

    pilot = BohmianPilotWave(
        lambda X: neals_funnel_2d_log_prob_and_grad_u(X, sigma_v=sigma_v),
        dim=2,
        cfg=BohmianConfig(
            t_final=6.0,
            max_steps=1500,
            dt_max=0.05,
            hbar=1.8,
            damping=3.2,
            n_rbf=10,
            osmotic_weight=0.3,
            cfl=0.35,
            force_clip=25.0,
        ),
    )
    res = pilot.evolve(x0)
    assert res.trajectory is not None
    assert res.t_reached >= pilot.cfg.t_final - 1e-9, (
        f"2D Funnel evolution terminated early: t_reached={res.t_reached:.3f} < {pilot.cfg.t_final}"
    )
    crossings = count_2d_step_segment_crossings(res.trajectory)

    X = res.particles
    v, z = X[:, 0], X[:, 1]
    # Throat compression metric: conditional std of z when v < -0.5 vs when v > +0.5
    throat_mask = v < -0.5
    mouth_mask = v > 0.5
    std_throat = float(np.std(z[throat_mask]))
    std_mouth = float(np.std(z[mouth_mask]))

    # Compare raw T3 moments vs IS-polished moments (truth: E[v]=0, Var(v)=2.25, E[z]=0)
    raw_v_mean, raw_v_var = float(v.mean()), float(v.var())
    w = res.is_weights
    is_v_mean = float(np.sum(w * v))
    is_v_var = float(np.sum(w * (v - is_v_mean) ** 2))
    print(
        f"\n[175 Funnel-2D] crossings={crossings}, "
        f"throat std_z(v<-0.5)={std_throat:.3f} < mouth std_z(v>0.5)={std_mouth:.3f}; "
        f"raw T3 v={raw_v_mean:+.3f} (var={raw_v_var:.3f}) vs "
        f"IS-polished v={is_v_mean:+.3f} (var={is_v_var:.3f}, truth 0.0 / 2.25), "
        f"IS_ESS={res.is_ess:.1f}/{len(X)}"
    )
    assert crossings == 0
    assert np.sum(throat_mask) >= 15 and np.sum(mouth_mask) >= 15
    # Genuine funnel throat compression occurs!
    assert std_throat < 0.6 * std_mouth
    # Honest T3 Funnel check: genuine throat compression & meaningful IS ESS
    assert res.is_ess > 20.0
    assert abs(raw_v_mean) < 0.35
    assert abs(is_v_mean) < 0.60


def test_bohmian_6d_gaussian_sanity():
    """d = 6 sanity check: Bohmian equilibrium on 6D Gaussian with calibrated hbar."""
    rng = np.random.default_rng(1756)
    d = 6
    mu = np.array([1.0, -0.5, 0.5, -1.0, 0.0, 0.8])
    var = np.ones(d)
    # Start off-center from a tight cloud near origin
    x0 = rng.normal(0.0, 0.4, size=(120, d))

    pilot = BohmianPilotWave(
        lambda X: gaussian_log_prob_and_grad_u(X, mu, var),
        dim=d,
        cfg=BohmianConfig(
            t_final=12.0,
            max_steps=700,
            dt_max=0.06,
            hbar=2.0,  # Exact unit-Gaussian balance: (hbar^2 / 4m)^{1/4} = 1.0!
            damping=2.2,
            n_rbf=0,  # Pure Hyvarinen Gaussian score matching in 6D
            osmotic_weight=0.0,  # Pure Bohmian -grad U - grad Q!
            cfl=0.4,
            record_trajectory=False,
        ),
    )
    res = pilot.evolve(x0)
    assert res.t_reached >= pilot.cfg.t_final - 1e-9, (
        f"6D Gaussian evolution terminated early: t_reached={res.t_reached:.3f} < {pilot.cfg.t_final}"
    )
    mean_raw = res.particles.mean(axis=0)
    var_raw = res.particles.var(axis=0)
    mean_err = float(np.linalg.norm(mean_raw - mu))
    print(
        f"\n[175 Gauss-6D] mean_err={mean_err:.3f}, "
        f"raw_var_mean={var_raw.mean():.3f} (truth 1.0), "
        f"IS_ESS={res.is_ess:.1f}/{len(x0)}"
    )
    assert mean_err < 0.35
    assert 0.55 < var_raw.mean() < 1.50
    assert res.is_ess > 20.0
