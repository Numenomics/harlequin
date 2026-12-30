"""Verification & falsification tests for Lorentz-Magnetic Symplectic HMC (#169)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lorentz_magnetic_hmc import (  # noqa: E402
    LorentzMagneticHMC,
    MagneticField,
    MagneticHMCConfig,
    compute_ess_1d,
    grad_log_prob_banana_2d,
    log_prob_banana_2d,
    make_anisotropic_gaussian,
)


def test_zero_work_and_orthogonal_rotation_matches_expm():
    """Verify p^T G p = 0, ||exp(eps G) p|| = ||p||, and O(d) rotation matches scipy expm."""
    rng = np.random.default_rng(7)

    # 1) Block Givens in d=10
    omegas = rng.uniform(0.3, 3.0, size=5)
    field_g = MagneticField.block_givens(dim=10, omega=omegas)
    G_dense = field_g.to_dense()
    assert np.max(np.abs(G_dense + G_dense.T)) < 1e-14

    for _ in range(20):
        p = rng.standard_normal(10)
        gp = field_g.apply(p)
        # Zero work: p^T (G p) = 0
        assert abs(float(np.dot(p, gp))) < 1e-13
        eps = float(rng.uniform(0.05, 1.5))
        p_rot = field_g.rotate_p(p, eps)
        # Exact norm preservation
        assert abs(float(np.linalg.norm(p_rot)) - float(np.linalg.norm(p))) < 1e-13
        # Exact agreement with dense expm(eps * G) @ p
        p_expm = expm(eps * G_dense) @ p
        assert np.max(np.abs(p_rot - p_expm)) < 1e-13

    # 2) Rodrigues rank-2 plane in d=7
    u = rng.standard_normal(7)
    v = rng.standard_normal(7)
    field_r = MagneticField.rodrigues_rank2(u, v, omega=2.3)
    Gr = field_r.to_dense()
    assert np.max(np.abs(Gr + Gr.T)) < 1e-14
    p = rng.standard_normal(7)
    assert abs(float(np.dot(p, field_r.apply(p)))) < 1e-13
    p_rot = field_r.rotate_p(p, 0.4)
    assert abs(float(np.linalg.norm(p_rot)) - float(np.linalg.norm(p))) < 1e-13
    assert np.max(np.abs(p_rot - expm(0.4 * Gr) @ p)) < 1e-13


def test_exact_generalized_reversibility_and_volume_preservation():
    """Verify exact reversibility under (q, p, G) -> (q, -p, -G) and det J = 1 for both splittings."""
    rng = np.random.default_rng(19)
    field = MagneticField.block_givens(dim=2, omega=1.7)

    for integrator in ("split3", "exact_arc"):
        cfg = MagneticHMCConfig(step_size=0.08, n_steps=18, integrator=integrator)
        hmc = LorentzMagneticHMC(log_prob_banana_2d, grad_log_prob_banana_2d, 2, field, cfg)

        max_err = 0.0
        for _ in range(15):
            q0 = rng.normal(0.0, 1.0, size=2)
            p0 = rng.standard_normal(2)
            q1, p1, ok1, _ = hmc.integrate(q0, p0, sign=+1.0)
            assert ok1
            # Reverse requires flipping BOTH p -> -p AND G -> -G (sign = -1.0)
            q2, p2, ok2, _ = hmc.integrate(q1, -p1, sign=-1.0)
            assert ok2
            max_err = max(max_err, float(np.linalg.norm(q2 - q0)), float(np.linalg.norm(p2 + p0)))

        assert max_err < 1e-11, f"{integrator} generalized reversibility error: {max_err}"

        # Confirm flipping p WITHOUT flipping G breaks reversibility (falsification check!)
        q0 = np.array([0.4, 0.2])
        p0 = np.array([0.8, -0.5])
        q1, p1, _, _ = hmc.integrate(q0, p0, sign=+1.0)
        q_bad, _, _, _ = hmc.integrate(q1, -p1, sign=+1.0)
        assert float(np.linalg.norm(q_bad - q0)) > 0.1, "Without G -> -G flip, flow must not reverse"

        # Verify unit Jacobian determinant via finite differences
        delta = 1e-6
        z0 = np.array([0.3, -0.2, 0.6, -0.7])
        J = np.zeros((4, 4))
        for j in range(4):
            dz = np.zeros(4)
            dz[j] = delta
            qp, pp, _, _ = hmc.integrate(z0[:2] + dz[:2], z0[2:] + dz[2:], eps=0.06, n_steps=10, sign=1.0)
            qm, pm, _, _ = hmc.integrate(z0[:2] - dz[:2], z0[2:] - dz[2:], eps=0.06, n_steps=10, sign=1.0)
            J[:, j] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * delta)
        assert abs(float(np.linalg.det(J)) - 1.0) < 1e-8


def test_anisotropic_gaussian_d2_and_d10_chatter_reduction_and_exactness():
    """Verify exact marginals and resonance/chatter mitigation on d=2 and d=10 anisotropic Gaussians."""
    for d in (2, 10):
        # Alternating wide (3.0) and narrow (0.25) axes paired by 2x2 magnetic Givens blocks.
        # At T = L * eps = 1.56 (~ 2*pi*0.25), standard HMC hits exact narrow-axis U-turn resonance!
        scales = np.array([3.0 if k % 2 == 0 else 0.25 for k in range(d)], dtype=np.float64)
        lp, glp = make_anisotropic_gaussian(scales)

        cfg = MagneticHMCConfig(step_size=0.13, n_steps=12, integrator="split3")
        hmc_zero = LorentzMagneticHMC(lp, glp, d, MagneticField.block_givens(d, omega=0.0), cfg)
        hmc_mag = LorentzMagneticHMC(lp, glp, d, MagneticField.block_givens(d, omega=2.2), cfg)

        res0 = hmc_zero.sample(np.zeros(d), n_samples=3500, burn_in=400, seed=100 + d)
        resM = hmc_mag.sample(np.zeros(d), n_samples=3500, burn_in=400, seed=100 + d)

        assert resM.accept_rate > 0.75
        # Exact moment recovery for magnetic HMC
        emp_mean = np.mean(resM.samples, axis=0)
        emp_std = np.std(resM.samples, axis=0)
        assert np.max(np.abs(emp_mean) / scales) < 0.14, f"d={d} mean/scale err: {emp_mean / scales}"
        assert np.max(np.abs(emp_std - scales) / scales) < 0.12, f"d={d} std: {emp_std} vs {scales}"

        # Magnetic cyclotron precession breaks narrow-axis U-turn resonance and boosts narrow-axis ESS
        narrow_ess_0 = float(np.mean([compute_ess_1d(res0.samples[:, k]) for k in range(1, d, 2)]))
        narrow_ess_M = float(np.mean([compute_ess_1d(resM.samples[:, k]) for k in range(1, d, 2)]))
        assert narrow_ess_M > 2.0 * narrow_ess_0, (
            f"d={d}: expected magnetic narrow-axis ESS ({narrow_ess_M:.1f}) > 2x HMC ({narrow_ess_0:.1f})"
        )


def test_banana_2d_exact_moments_and_wall_chatter_reduction():
    """Verify exact moment recovery and curved-ridge wall-chatter reduction on Atlas 2D Banana."""
    cfg = MagneticHMCConfig(step_size=0.09, n_steps=28, integrator="split3")
    hmc_zero = LorentzMagneticHMC(
        log_prob_banana_2d, grad_log_prob_banana_2d, 2, MagneticField.block_givens(2, omega=0.0), cfg
    )
    hmc_mag = LorentzMagneticHMC(
        log_prob_banana_2d, grad_log_prob_banana_2d, 2, MagneticField.block_givens(2, omega=1.6), cfg
    )

    res0 = hmc_zero.sample(np.array([0.0, 0.0]), n_samples=5000, burn_in=500, seed=202)
    resM = hmc_mag.sample(np.array([0.0, 0.0]), n_samples=5000, burn_in=500, seed=202)

    assert resM.accept_rate > 0.75
    mean = np.mean(resM.samples, axis=0)
    var = np.var(resM.samples, axis=0)
    assert abs(mean[0]) < 0.16, f"Banana E[x] = {mean[0]}"
    assert abs(var[0] - 2.56) < 0.32, f"Banana Var[x] = {var[0]}"
    assert abs(mean[1] - 0.702) < 0.18, f"Banana E[y] = {mean[1]}"
    assert abs(var[1] - 2.7767) < 0.45, f"Banana Var[y] = {var[1]}"

    # Curved-ridge wall chatter reduced vs standard HMC (G=0)
    assert resM.mean_grad_sign_flips < res0.mean_grad_sign_flips, (
        f"Banana flips: magnetic={resM.mean_grad_sign_flips:.2f} vs HMC={res0.mean_grad_sign_flips:.2f}"
    )


def test_rodrigues_planes_reject_overlapping_and_degenerate_planes():
    """Regression: overlapping or degenerate Rodrigues planes must raise ValueError."""
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    e3 = np.array([0.0, 0.0, 1.0])

    # Overlapping planes (e1, e2) and (e2, e3) break generalized reversibility -> must reject
    with pytest.raises(ValueError, match="orthogonal"):
        MagneticField(dim=3, planes=[(e1, e2, 1.0), (e2, e3, 1.0)])

    # Non-orthogonal oblique planes in d=4 -> must reject
    u1, v1 = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])
    u2, v2 = np.array([0.0, 0.1, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="orthogonal"):
        MagneticField(dim=4, planes=[(u1, v1, 1.0), (u2, v2, 1.0)])

    # Degenerate zero vector or collinear vectors -> must reject
    with pytest.raises(ValueError, match="zero|degenerate"):
        MagneticField(dim=3, planes=[(np.zeros(3), e2, 1.0)])
    with pytest.raises(ValueError, match="collinear|degenerate"):
        MagneticField(dim=3, planes=[(e1, 2.5 * e1, 1.0)])

    # Mutually orthogonal planes in d=4 succeed and preserve exact generalized reversibility
    f_ok = MagneticField(
        dim=4,
        planes=[
            (np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0]), 1.3),
            (np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), 0.9),
        ],
    )
    p = np.array([0.5, -1.2, 0.8, 0.3])
    p_fwd = f_ok.rotate_p(p, eps=np.pi / 2, sign=+1.0)
    p_back = f_ok.rotate_p(p_fwd, eps=np.pi / 2, sign=-1.0)
    assert np.allclose(p_back, p, atol=1e-13)
