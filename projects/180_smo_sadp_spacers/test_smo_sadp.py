"""Tests for 180_smo_sadp_spacers: SMO off-axis pupil steering + SADP/SAQP normal-bundle IS."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from smo_sadp import (  # noqa: E402
    CircleMandrel,
    DefensiveStudentT,
    HybridSMOSADPProposal,
    PolynomialMandrel,
    SADPNormalBundleProposal,
    TruncatedGaussian1D,
    TruncatedSpacerMixture1D,
    build_isotropic_baseline,
    build_smo_steered_mixture,
    estimate_smo_pupil,
    evaluate_is,
    fit_sadp_circle_from_pilot,
    fit_sadp_polynomial_from_pilot,
    make_banana_nd,
    make_four_modes_2d,
    make_ring_2d,
    make_two_moons_2d,
)


def test_exact_normal_bundle_jacobian_and_roundtrip():
    """Verify |det DPhi(t, r)| == ||gamma'(t)|| |1 - kappa(t) r| against 4th-order FD to < 1e-11."""
    h = 1e-4

    def richardson_d_t(m, t_val: float, r_val: float) -> np.ndarray:
        f_m2 = m.forward(np.array([t_val - 2 * h]), np.array([r_val]))[0]
        f_m1 = m.forward(np.array([t_val - h]), np.array([r_val]))[0]
        f_p1 = m.forward(np.array([t_val + h]), np.array([r_val]))[0]
        f_p2 = m.forward(np.array([t_val + 2 * h]), np.array([r_val]))[0]
        return (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)

    def richardson_d_r(m, t_val: float, r_val: float) -> np.ndarray:
        f_m2 = m.forward(np.array([t_val]), np.array([r_val - 2 * h]))[0]
        f_m1 = m.forward(np.array([t_val]), np.array([r_val - h]))[0]
        f_p1 = m.forward(np.array([t_val]), np.array([r_val + h]))[0]
        f_p2 = m.forward(np.array([t_val]), np.array([r_val + 2 * h]))[0]
        return (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)

    # 1) Curved cubic/quadratic polynomial mandrel
    mandrel = PolynomialMandrel(coeffs=np.array([0.04, 0.25, -0.1, 0.3]), t_min=-2.5, t_max=2.5)
    ts = np.linspace(-2.0, 2.0, 9)
    rs = np.linspace(-0.7 * mandrel.r_max, 0.7 * mandrel.r_max, 9)

    for t, r in zip(ts, rs):
        J_fd = np.column_stack([richardson_d_t(mandrel, float(t), float(r)), richardson_d_r(mandrel, float(t), float(r))])
        det_fd = abs(float(np.linalg.det(J_fd)))
        det_exact = float(mandrel.jacobian_det(np.array([t]), np.array([r]))[0])
        assert abs(det_fd - det_exact) < 1e-10, f"Poly Jacobian err: {abs(det_fd - det_exact):.3e}"

        # Round-trip inverse check
        pt = mandrel.forward(np.array([t]), np.array([r]))
        t_rec, r_rec, inside = mandrel.inverse(pt)
        assert bool(inside[0])
        assert abs(float(t_rec[0]) - t) < 1e-11
        assert abs(float(r_rec[0]) - r) < 1e-11

    # 2) Circle mandrel exact Jacobian
    circ = CircleMandrel(center=np.array([0.5, -0.3]), radius=2.8)
    for th, r in zip(np.linspace(-2.8, 2.8, 7), np.linspace(-1.2, 1.2, 7)):
        J_fd = np.column_stack([richardson_d_t(circ, float(th), float(r)), richardson_d_r(circ, float(th), float(r))])
        det_fd = abs(float(np.linalg.det(J_fd)))
        det_exact = float(circ.jacobian_det(np.array([th]), np.array([r]))[0])
        assert abs(det_fd - det_exact) < 1e-10
        pt = circ.forward(np.array([th]), np.array([r]))
        th_rec, r_rec, inside = circ.inverse(pt)
        assert bool(inside[0]) and abs(float(th_rec[0]) - th) < 1e-12 and abs(float(r_rec[0]) - r) < 1e-12


def test_collar_density_normalization_via_2d_quadrature():
    """Verify int_C q_collar(x) dx == 1 via 2D Cartesian quadrature for both Circle & Polynomial."""
    # 1) Circle mandrel with SADP twin spacers
    circ = CircleMandrel(center=np.array([0.0, 0.0]), radius=2.5, r_max=1.5)
    spacers_c = TruncatedSpacerMixture1D(
        offsets=np.array([-0.45, 0.45]), stds=np.array([0.18, 0.18]), weights=np.array([0.5, 0.5]), r_max=circ.r_max
    )
    prop_c = SADPNormalBundleProposal(mandrel=circ, spacer_r=spacers_c, dim=2)
    grid = np.linspace(-4.5, 4.5, 301)
    dx = grid[1] - grid[0]
    xx, yy = np.meshgrid(grid, grid)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    integral_c = float(np.sum(np.exp(prop_c.log_prob(pts))) * dx * dx)
    assert abs(integral_c - 1.0) < 2e-3, f"Circle collar integral {integral_c}"

    # 2) Polynomial mandrel with SAQP quadruple spacers
    poly = PolynomialMandrel(coeffs=np.array([0.22, 0.0, 0.0]), t_min=-2.6, t_max=2.6, r_max_cap=1.1)
    spacers_p = TruncatedSpacerMixture1D(
        offsets=np.array([-0.6, -0.2, 0.2, 0.6]),
        stds=np.array([0.12, 0.12, 0.12, 0.12]),
        weights=np.array([0.25, 0.25, 0.25, 0.25]),
        r_max=poly.r_max,
    )
    along_t = TruncatedGaussian1D(mean=0.0, std=0.85, lo=-2.6, hi=2.6)
    prop_p = SADPNormalBundleProposal(mandrel=poly, spacer_r=spacers_p, along_t=along_t, dim=2)
    gx = np.linspace(-3.5, 3.5, 281)
    gy = np.linspace(-2.0, 3.5, 241)
    dxp, dyp = gx[1] - gx[0], gy[1] - gy[0]
    xxp, yyp = np.meshgrid(gx, gy)
    pts_p = np.column_stack([xxp.ravel(), yyp.ravel()])
    integral_p = float(np.sum(np.exp(prop_p.log_prob(pts_p))) * dxp * dyp)
    assert abs(integral_p - 1.0) < 3e-3, f"Poly SAQP collar integral {integral_p}"


def test_smo_off_axis_pupil_steering_four_modes_and_dipole():
    """SMO detects quadrupole (Four Modes), dipole (Two-Moons), and annular (Ring) pupils.

    Note: Pilot clouds below are oracle draws from target.exact_sample, shared identically
    between SMO and the isotropic baseline to isolate off-axis spectral steering gain.
    """
    rng = np.random.default_rng(10)
    # 1) Four Modes -> quadrupole pupil
    four_modes = make_four_modes_2d(sep=2.2, sigma=0.50)
    pilot_4m = four_modes.exact_sample(2000, rng)
    smo_mix, analysis_4m = build_smo_steered_mixture(pilot_4m)
    def_4m = DefensiveStudentT(mean=np.zeros(2), cov=12.0 * np.eye(2), df=3.5)
    prop_smo = HybridSMOSADPProposal([smo_mix, def_4m], np.array([0.96, 0.04]))
    prop_iso = build_isotropic_baseline(pilot_4m, eps_def=0.04)

    res_smo = evaluate_is(prop_smo, four_modes, 10000, np.random.default_rng(11))
    res_iso = evaluate_is(prop_iso, four_modes, 10000, np.random.default_rng(11))
    print(
        f"\n[FourModes 2D SMO] pupil={analysis_4m.pupil_type} (poles={len(analysis_4m.dominant_k)}) | "
        f"SMO ESS={res_smo.ess_frac:.3f} (logZ={res_smo.log_z_hat:+.4f}) vs ISO ESS={res_iso.ess_frac:.3f} "
        f"({res_smo.ess_frac / res_iso.ess_frac:.1f}x)"
    )
    assert analysis_4m.pupil_type == "quadrupole"
    assert res_smo.ess_frac > 0.70
    assert res_smo.ess_frac > res_iso.ess_frac * 4.0
    assert res_smo.log_z_err < 0.03

    # 2) Twin curved bands (Two-Moons) -> dipole pupil
    moons = make_two_moons_2d(curvature=0.12, spacer_offset=0.85, sigma_t=1.2, sigma_r=0.18)
    pilot_m = moons.exact_sample(2000, np.random.default_rng(12))
    analysis_m = estimate_smo_pupil(pilot_m)
    assert analysis_m.pupil_type == "dipole", f"Expected dipole on Two-Moons, got {analysis_m.pupil_type}"
    assert analysis_m.excess_power[0] > 0.05

    # 3) Ring -> annular pupil
    ring = make_ring_2d(radius=3.0, width=0.25)
    pilot_r = ring.exact_sample(2000, np.random.default_rng(13))
    analysis_r = estimate_smo_pupil(pilot_r)
    assert analysis_r.pupil_type == "annular", f"Expected annular on Ring, got {analysis_r.pupil_type}"


def test_sadp_resolution_gain_ring_twomoons_banana_and_6d():
    """SADP normal-bundle spacer patterning achieves large ESS gain over isotropic exposure.

    Note: Both SADP and isotropic baseline are fitted on the same oracle pilot draws from
    target.exact_sample to isolate normal-bundle proposal geometry gain.
    """
    # 1) Ring 2D (closed circular mandrel)
    ring = make_ring_2d(radius=3.0, width=0.25)
    pilot_r = ring.exact_sample(1500, np.random.default_rng(20))
    prop_r = fit_sadp_circle_from_pilot(pilot_r, n_spacers=1, eps_def=0.04)
    iso_r = build_isotropic_baseline(pilot_r, eps_def=0.04)
    res_r = evaluate_is(prop_r, ring, 10000, np.random.default_rng(21))
    res_r_iso = evaluate_is(iso_r, ring, 10000, np.random.default_rng(21))
    print(
        f"\n[Ring 2D SADP] ESS={res_r.ess_frac:.3f} (logZ={res_r.log_z_hat:+.4f}) "
        f"vs ISO ESS={res_r_iso.ess_frac:.3f} ({res_r.ess_frac / res_r_iso.ess_frac:.1f}x)"
    )
    assert res_r.ess_frac > 0.80
    assert res_r.ess_frac > res_r_iso.ess_frac * 3.0
    assert res_r.log_z_err < 0.03
    assert np.all(np.abs(res_r.mean - ring.true_mean) < 0.10)

    # 2) Two-Moons 2D (SADP pitch-doubling: single midline mandrel -> 2 conformal sidewall spacers!)
    moons = make_two_moons_2d(curvature=0.22, spacer_offset=0.75, sigma_t=1.35, sigma_r=0.16)
    pilot_m = moons.exact_sample(2000, np.random.default_rng(30))
    prop_m = fit_sadp_polynomial_from_pilot(pilot_m, n_spacers=2, poly_deg=2, eps_def=0.04)
    iso_m = build_isotropic_baseline(pilot_m, eps_def=0.04)
    res_m = evaluate_is(prop_m, moons, 10000, np.random.default_rng(31))
    res_m_iso = evaluate_is(iso_m, moons, 10000, np.random.default_rng(31))
    print(
        f"\n[TwoMoons 2D SADP] ESS={res_m.ess_frac:.3f} (logZ={res_m.log_z_hat:+.4f}) "
        f"vs ISO ESS={res_m_iso.ess_frac:.3f} ({res_m.ess_frac / res_m_iso.ess_frac:.1f}x)"
    )
    assert res_m.ess_frac > 0.55
    assert res_m.ess_frac > res_m_iso.ess_frac * 2.5
    assert res_m.log_z_err < 0.04
    assert np.all(np.abs(res_m.mean - moons.true_mean) < 0.10)

    # 3) Banana 2D & Banana 6D (embedded 2D normal-bundle mandrel + 4D orthogonal fiber)
    for dim in (2, 6):
        ban = make_banana_nd(dim=dim, b=0.25, sigma_x=1.6, sigma_y=0.22)
        pilot_b = ban.exact_sample(2000, np.random.default_rng(40 + dim))
        prop_b = fit_sadp_polynomial_from_pilot(pilot_b, n_spacers=1, poly_deg=2, eps_def=0.04)
        iso_b = build_isotropic_baseline(pilot_b, eps_def=0.04)
        res_b = evaluate_is(prop_b, ban, 12000, np.random.default_rng(50 + dim))
        res_b_iso = evaluate_is(iso_b, ban, 12000, np.random.default_rng(50 + dim))
        print(
            f"\n[Banana {dim}D SADP] ESS={res_b.ess_frac:.3f} (logZ={res_b.log_z_hat:+.4f}) "
            f"vs ISO ESS={res_b_iso.ess_frac:.3f} ({res_b.ess_frac / res_b_iso.ess_frac:.1f}x)"
        )
        assert res_b.ess_frac > 0.60
        assert res_b.ess_frac > res_b_iso.ess_frac * 3.0
        assert res_b.log_z_err < 0.05
        assert np.all(np.abs(res_b.mean - ban.true_mean) < 0.12)
