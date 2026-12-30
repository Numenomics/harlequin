"""Tests for 178_att_psm_interference: Att-PSM complex-amplitude mixture IS & IMH."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from att_psm import (  # noqa: E402
    AttPSMMixture,
    DefensiveStudentT,
    assign_2color_phases,
    bhattacharyya_gram,
    fit_concave_att_psm,
    importance_sample,
    make_banana_2d,
    make_four_modes,
    make_four_modes_att_psm,
    make_neals_funnel,
    make_ring_2d,
    run_imh,
)


def test_analytic_gram_normalization_1d_and_2d():
    """Verify int |A(x)|^2 / Z_A dx == 1 to < 1e-10 via exact quadrature, including general phases."""
    # 1D with arbitrary non-binary phases and unequal variances
    means_1d = np.array([[-1.2], [0.3], [1.7]])
    covs_1d = np.array([[[0.7]], [[1.4]], [[0.5]]])
    amps_1d = np.array([1.2, 0.9, 1.5])
    phases_1d = np.array([0.0, 2.1, 4.7])
    psm_1d = AttPSMMixture(means_1d, covs_1d, amps_1d, phases_1d, eps=0.0)

    val_1d, _ = integrate.quad(
        lambda x: float(np.exp(psm_1d.log_intensity(np.array([[x]]))[0])),
        -15.0,
        15.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    assert abs(val_1d - 1.0) < 1e-10, f"1D integral err: {abs(val_1d - 1.0):.3e}"

    # 2D with full correlated covariances and pi phase shifts
    means_2d = np.array([[-1.0, -0.5], [0.8, 0.4], [0.0, 1.1]])
    covs_2d = np.array(
        [
            [[1.0, 0.4], [0.4, 0.8]],
            [[0.9, -0.3], [-0.3, 1.2]],
            [[0.6, 0.2], [0.2, 0.7]],
        ]
    )
    amps_2d = np.array([1.0, 1.3, 0.8])
    phases_2d = np.array([0.0, np.pi, 1.2])
    psm_2d = AttPSMMixture(means_2d, covs_2d, amps_2d, phases_2d, eps=0.0)

    # Check Gram symmetry, unit diagonal, and positive definiteness
    G = bhattacharyya_gram(means_2d, covs_2d)
    assert np.allclose(G, G.T, atol=1e-14)
    assert np.allclose(np.diag(G), 1.0, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(G)) > 0.0

    # 2D tensor Gauss-Hermite / midpoint quadrature on [-10, 10]^2
    grid = np.linspace(-10.0, 10.0, 321)
    dx = grid[1] - grid[0]
    xx, yy = np.meshgrid(grid, grid)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    integral_2d = float(np.sum(np.exp(psm_2d.log_intensity(pts))) * dx * dx)
    assert abs(integral_2d - 1.0) < 1e-10, f"2D integral err: {abs(integral_2d - 1.0):.3e}"


def test_strict_positivity_and_nodal_zero_carving():
    """Verify exact destructive nodal trough where |A(x)| = 0 AND strictly positive q(x) > 0."""
    att_psm, plain_gmm, phi0_wave = make_four_modes_att_psm(dim=2, sep=2.0, lobe_sigma=1.1, eps=0.04)

    # 2-coloring must assign opposite phases to adjacent modes across x=0 and y=0
    phases = att_psm.phases
    assert np.isclose(np.cos(phases[0] - phases[1]), -1.0)
    assert np.isclose(np.cos(phases[0] - phases[2]), -1.0)
    assert np.isclose(np.cos(phases[0] - phases[3]), 1.0)

    # Along the saddle axes x=0 and y=0, |A(x)|^2 vanishes identically while q(x) stays > 0!
    saddle_pts = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [-2.0, 0.0], [0.0, -2.0]])
    wave_density = np.exp(att_psm.log_intensity(saddle_pts))
    assert np.all(wave_density < 1e-28), f"Expected nodal zero at saddles, got {wave_density}"

    q_att = np.exp(att_psm.log_prob(saddle_pts))
    q_gmm = np.exp(plain_gmm.log_prob(saddle_pts))
    q_phi0 = np.exp(phi0_wave.log_prob(saddle_pts))
    assert np.all(np.isfinite(np.log(q_att))) and np.all(q_att > 0.0)
    # Att-PSM carves saddle mass by > 10x compared to plain GMM and constructive phi=0 wave
    assert np.mean(q_att) < 0.1 * np.mean(q_gmm)
    assert np.mean(q_att) < 0.1 * np.mean(q_phi0)


def test_exact_rejection_sampler_matches_density_and_rate():
    """Cauchy-Schwarz rejection sampler produces exact i.i.d. draws from |A|^2 / Z_A."""
    rng = np.random.default_rng(7)
    att_psm, _, _ = make_four_modes_att_psm(dim=2, sep=1.8, lobe_sigma=1.0, eps=0.0)
    draws, stats = att_psm.sample_wave(25000, rng, tight_majorant=True)
    # Empirical rejection rate matches analytic Z_A / (sum c_k)^2
    assert abs(stats["empirical_rej_rate"] - stats["theoretical_rej_rate"]) < 0.015
    # Verify loose majorant also works cleanly
    _, stats_loose = att_psm.sample_wave(2000, rng, tight_majorant=False)
    assert stats_loose["empirical_rej_rate"] <= stats["theoretical_rej_rate"] + 0.03
    # Symmetry check: sample mean ~ 0 and all 4 quadrants equally populated
    assert np.all(np.abs(np.mean(draws, axis=0)) < 0.05)
    quads = [
        np.mean((draws[:, 0] > 0) & (draws[:, 1] > 0)),
        np.mean((draws[:, 0] > 0) & (draws[:, 1] < 0)),
        np.mean((draws[:, 0] < 0) & (draws[:, 1] > 0)),
        np.mean((draws[:, 0] < 0) & (draws[:, 1] < 0)),
    ]
    assert all(abs(q - 0.25) < 0.015 for q in quads)


def test_four_modes_2d_and_6d_ess_and_khat_gain():
    """2-colored Att-PSM beats plain GMM and phi=0 wave on Four Modes in 2D and 6D."""
    for dim in (2, 6):
        rng = np.random.default_rng(100 + dim)
        target = make_four_modes(dim=dim, sep=2.0, sigma=0.65)
        att_psm, plain_gmm, phi0_wave = make_four_modes_att_psm(
            dim=dim, sep=2.0, lobe_sigma=1.15, eps=0.03
        )
        n = 12000
        res_att = importance_sample(att_psm, target.log_prob, n, np.random.default_rng(42 + dim))
        res_gmm = importance_sample(plain_gmm, target.log_prob, n, np.random.default_rng(42 + dim))
        res_p0 = importance_sample(phi0_wave, target.log_prob, n, np.random.default_rng(42 + dim))

        print(
            f"\n[FourModes {dim}D] Att-PSM ESS={res_att.ess_frac:.3f} (k={res_att.pareto_k:.3f}, "
            f"logZ={res_att.log_z_hat:+.4f}) | GMM ESS={res_gmm.ess_frac:.3f} (k={res_gmm.pareto_k:.3f}) | "
            f"phi=0 ESS={res_p0.ess_frac:.3f} (k={res_p0.pareto_k:.3f})"
        )
        assert res_att.ess_frac > res_gmm.ess_frac * 1.15
        assert res_att.ess_frac > res_p0.ess_frac * 1.20
        assert res_att.pareto_k < 0.5
        assert abs(res_att.log_z_hat - target.log_z) < 0.04
        assert np.all(np.abs(res_att.mean - target.true_mean) < 0.12)
        assert np.all(np.abs(res_att.var - target.true_var) / target.true_var < 0.08)

        # Verify IMH exactness
        imh = run_imh(att_psm, target.log_prob, n_steps=6000, rng=rng, burnin=300)
        assert imh.accept_rate > 0.50
        assert np.all(np.abs(imh.mean - target.true_mean) < 0.18)


def test_concave_banana_and_ring_destructive_carving():
    """Signed Att-PSM places negative-phase cavity lobes inside concave Banana and Ring."""
    # 1) Concave Banana: 7 ridge lobes spanning +-2.2*sigma_x + 2 interior concave bowl lobes
    banana = make_banana_2d(b=0.35, sigma_x=1.8, sigma_y=0.35)
    xs_ridge = np.linspace(-3.9, 3.9, 7)
    ys_ridge = 0.35 * (xs_ridge**2 - 1.8**2)
    ridge_centers = np.column_stack([xs_ridge, ys_ridge])
    cavity_centers = np.array([[0.0, 0.8], [0.0, 2.6]])
    centers_b = np.vstack([ridge_centers, cavity_centers])
    covs_b = np.array(
        [np.diag([0.85**2, 0.70**2]) for _ in range(len(ridge_centers))]
        + [np.diag([1.2**2, 1.0**2]) for _ in range(len(cavity_centers))]
    )
    att_b, p0_b, gmm_b = fit_concave_att_psm(
        banana, centers_b, covs_b, n_pilot=5000, eps=0.05, rng=np.random.default_rng(11)
    )
    res_att_b = importance_sample(att_b, banana.log_prob, 12000, np.random.default_rng(12))
    res_p0_b = importance_sample(p0_b, banana.log_prob, 12000, np.random.default_rng(12))
    res_gmm_b = importance_sample(gmm_b, banana.log_prob, 12000, np.random.default_rng(12))

    print(
        f"\n[Banana 2D] Att-PSM ESS={res_att_b.ess_frac:.3f} (k={res_att_b.pareto_k:.3f}, "
        f"logZ={res_att_b.log_z_hat:+.4f}) | GMM ESS={res_gmm_b.ess_frac:.3f} (k={res_gmm_b.pareto_k:.3f}) | "
        f"phi=0 ESS={res_p0_b.ess_frac:.3f} (k={res_p0_b.pareto_k:.3f})"
    )
    assert np.any(np.isclose(att_b.phases, np.pi)), "Expected destructive pi-phase assist lobe"
    assert res_att_b.ess_frac > res_gmm_b.ess_frac * 1.15
    assert res_att_b.ess_frac > res_p0_b.ess_frac
    assert res_att_b.pareto_k < 0.7
    assert abs(res_att_b.log_z_hat - banana.log_z) < 0.05
    assert np.all(np.abs(res_att_b.mean - banana.true_mean) < 0.12)

    # 2) Concave Ring: 6 perimeter lobes + 1 localized central pi-phase destructive core
    ring = make_ring_2d(radius=2.2, width=0.35)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    perim = 2.2 * np.column_stack([np.cos(angles), np.sin(angles)])
    centers_r = np.vstack([perim, np.array([[0.0, 0.0]])])
    covs_r = np.array(
        [np.diag([1.10**2, 1.10**2]) for _ in range(6)] + [np.diag([0.75**2, 0.75**2])]
    )
    att_r, p0_r, gmm_r = fit_concave_att_psm(
        ring, centers_r, covs_r, n_pilot=5000, eps=0.04, rng=np.random.default_rng(21)
    )
    res_att_r = importance_sample(att_r, ring.log_prob, 12000, np.random.default_rng(22))
    res_gmm_r = importance_sample(gmm_r, ring.log_prob, 12000, np.random.default_rng(22))
    res_p0_r = importance_sample(p0_r, ring.log_prob, 12000, np.random.default_rng(22))

    # Check interior hole carving at origin (0, 0)
    q0_att = float(np.exp(att_r.log_prob(np.array([[0.0, 0.0]]))[0]))
    q0_gmm = float(np.exp(gmm_r.log_prob(np.array([[0.0, 0.0]]))[0]))

    print(
        f"\n[Ring 2D] Att-PSM ESS={res_att_r.ess_frac:.3f} (k={res_att_r.pareto_k:.3f}, "
        f"logZ={res_att_r.log_z_hat:+.4f}, q(0)={q0_att:.5f}) | GMM ESS={res_gmm_r.ess_frac:.3f} "
        f"(k={res_gmm_r.pareto_k:.3f}, q(0)={q0_gmm:.5f}) | phi=0 ESS={res_p0_r.ess_frac:.3f}"
    )
    assert q0_att < 0.1 * q0_gmm, "Expected destructive core to carve Ring interior by >10x"
    assert res_att_r.ess_frac > res_gmm_r.ess_frac * 1.08
    assert res_att_r.ess_frac > res_p0_r.ess_frac * 1.12
    assert abs(res_att_r.log_z_hat - ring.log_z) < 0.04
    assert np.all(np.abs(res_att_r.mean - ring.true_mean) < 0.12)


def test_neals_funnel_2d_exactness():
    """Verify Att-PSM with defensive Student-t floor recovers exact moments & log Z on 2D Funnel."""
    funnel = make_neals_funnel(dim=2, sigma_v=1.6)
    vs = np.array([-2.2, -1.0, 0.0, 1.2, 2.4])
    centers = np.column_stack([vs, np.zeros_like(vs)])
    covs = np.array([np.diag([0.85**2, max(np.exp(v), 0.15**2)]) for v in vs])
    # Add two flank negative lobes beside the narrow neck to sharpen throat containment
    flanks = np.array([[-1.6, 0.9], [-1.6, -0.9]])
    centers = np.vstack([centers, flanks])
    covs = np.concatenate([covs, np.array([np.diag([0.7**2, 0.45**2])] * 2)], axis=0)

    att_f, _, gmm_f = fit_concave_att_psm(
        funnel, centers, covs, n_pilot=5000, eps=0.06, rng=np.random.default_rng(31)
    )
    res_att = importance_sample(att_f, funnel.log_prob, 15000, np.random.default_rng(32))
    res_gmm = importance_sample(gmm_f, funnel.log_prob, 15000, np.random.default_rng(32))
    print(
        f"\n[Funnel 2D] Att-PSM ESS={res_att.ess_frac:.3f} (k={res_att.pareto_k:.3f}, "
        f"logZ={res_att.log_z_hat:+.4f}) | GMM ESS={res_gmm.ess_frac:.3f}"
    )
    assert res_att.ess_frac > 0.35
    assert abs(res_att.log_z_hat - funnel.log_z) < 0.05
    assert abs(res_att.mean[0] - funnel.true_mean[0]) < 0.10
    assert abs(res_att.var[0] - funnel.true_var[0]) / funnel.true_var[0] < 0.10
