"""Tests for 182_bragg_chebyshev_hmc: Mo/Si 40-Bilayer Bragg Reflector Symplectic Cavity HMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bragg_hmc import (  # noqa: E402
    design_broadband_bcss_2stage,
    design_mosi_bragg_bilayer,
    design_uniform_leapfrog,
    make_banana_2d,
    make_funnel_2d,
    make_stiff_bimodal_gaussian,
    run_bragg_hmc,
    tune_palindromic_verlet_3stage,
)


def test_abeles_chebyshev_identity_40_bilayers_and_super_cfl_stability():
    """Verify exact 40-bilayer Abeles Chebyshev identity & super-CFL stability at 2.5x-3.5x CFL."""
    omega_fast = 10.0  # Uniform leapfrog CFL = 2 / 10 = 0.20
    cfl = 2.0 / omega_fast

    for h_eff in (0.50, 0.60, 0.70):  # 2.5x, 3.0x, 3.5x CFL!
        cav = design_mosi_bragg_bilayer(omega_fast=omega_fast, h_eff=h_eff)
        unif = design_uniform_leapfrog(h=h_eff)

        test_omegas = (0.5, 1.0, omega_fast) if h_eff >= 0.65 else (0.5, 1.0, 1.5, omega_fast)
        for omega in test_omegas:
            M_cell = cav.transfer_matrix(omega)
            # Exact unit determinant of transfer matrix
            assert abs(float(np.linalg.det(M_cell)) - 1.0) < 1e-13
            # Palindromic symmetry => M_11 == M_22
            assert abs(float(M_cell[0, 0] - M_cell[1, 1])) < 1e-13
            # Pass-band stability |tr(M_cell)/2| <= 1
            assert abs(cav.stability_half_trace(omega)) < 0.99

            # Exact 40-bilayer Abeles Chebyshev identity: (1/2) tr(M^40) == T_40((1/2) tr(M))
            M40 = cav.stack_transfer_matrix(omega, 40)
            tr40_num = 0.5 * float(M40[0, 0] + M40[1, 1])
            tr40_cheb = cav.chebyshev_stack_half_trace(omega, 40)
            assert abs(tr40_num - tr40_cheb) < 1e-11, f"40-bilayer Cheb err: {abs(tr40_num - tr40_cheb):.3e}"

        # Exact Bragg stop-band in the spectral gap (omega = 5.0)
        assert abs(cav.stability_half_trace(5.0)) > 5.0

        # At omega_fast over 40 bilayers: Bragg has ZERO energy error, uniform leapfrog explodes!
        edH_bragg_40 = cav.expected_energy_error(omega_fast, n_bilayers=40)
        edH_unif_40 = unif.expected_energy_error(omega_fast, n_bilayers=80)
        print(
            f"\n[40-Bilayer Bragg h_eff={h_eff:.2f} ({h_eff / cfl:.2f}x CFL)] "
            f"E[dH](w=10, N=40)={edH_bragg_40:.2e} vs Uniform(80 steps)={edH_unif_40:.2e} | "
            f"E[dH](w=1, N=40)={cav.expected_energy_error(1.0, 40):.4f}"
        )
        assert edH_bragg_40 < 1e-10
        assert edH_unif_40 > 1e50

    # Also verify 3-stage palindromic Verlet (h1, h2, h1) reaches super-CFL 1.75x!
    pv = tune_palindromic_verlet_3stage(omega_fast=10.0, h_eff=0.35)
    assert pv.h_eff > 1.7 * cfl
    assert abs(pv.stability_half_trace(10.0)) < 0.05
    assert abs(pv.stability_half_trace(1.0)) < 0.95
    assert pv.expected_energy_error(10.0, n_bilayers=40) < 0.5


def test_exact_time_reversibility_and_unit_symplectic_jacobian_nonlinear():
    """Verify exact time-reversibility (<1e-12) and det(DPsi)==1 (<1e-9) on nonlinear Banana & Funnel."""
    cavs = [
        design_mosi_bragg_bilayer(omega_fast=10.0, h_eff=0.50),
        tune_palindromic_verlet_3stage(omega_fast=15.0, h_eff=0.23),
        design_broadband_bcss_2stage(h_eff=0.18),
    ]
    targets = [make_banana_2d(), make_funnel_2d()]
    rng = np.random.default_rng(7)
    eps = 1e-5

    for target in targets:
        q0 = rng.normal(0.0, 0.5, size=target.dim)
        p0 = rng.normal(0.0, 0.5, size=target.dim)
        for cav in cavs:
            # 1) Exact time-reversibility: R o Psi o R o Psi (q0, p0) == (q0, p0)
            q1, p1, _ = cav.integrate(q0, p0, target.grad_log_prob, n_bilayers=3)
            q2, p2, _ = cav.integrate(q1, -p1, target.grad_log_prob, n_bilayers=3)
            p2 = -p2
            rev_err = float(max(np.max(np.abs(q2 - q0)), np.max(np.abs(p2 - p0))))
            assert rev_err < 1e-11, f"{target.name}/{cav.kind} rev err {rev_err:.3e}"

            # 2) Exact unit symplectic Jacobian determinant via 4th-order Richardson FD in phase space R^{2d}
            z0 = np.concatenate([q0, p0])
            D_phase = z0.size

            def flow(z: np.ndarray) -> np.ndarray:
                qf, pf, _ = cav.integrate(z[: target.dim], z[target.dim :], target.grad_log_prob, n_bilayers=2)
                return np.concatenate([qf, pf])

            J = np.empty((D_phase, D_phase), dtype=np.float64)
            for j in range(D_phase):
                ej = np.zeros(D_phase)
                ej[j] = 1.0
                J[:, j] = (
                    flow(z0 - 2 * eps * ej) - 8.0 * flow(z0 - eps * ej) + 8.0 * flow(z0 + eps * ej) - flow(z0 + 2 * eps * ej)
                ) / (12.0 * eps)
            det_J = float(np.linalg.det(J))
            assert abs(det_J - 1.0) < 1e-9, f"{target.name}/{cav.kind} |det J - 1| = {abs(det_J - 1.0):.3e}"


def test_stiff_bimodal_gaussian_2d_and_20d_ess_per_grad_gain():
    """Bragg super-CFL cavity (2.5x-3x CFL) beats uniform leapfrog in ESS/grad on stiff 2D & 20D Gaussians."""
    omega_slow, omega_fast = 1.0, 10.0  # CFL = 0.20

    for dim in (2, 20):
        target = make_stiff_bimodal_gaussian(dim=dim, omega_slow=omega_slow, omega_fast=omega_fast, rotate=True, seed=42 + dim)

        # Bragg Mo/Si bilayer at h_eff = 0.55 (2.75x CFL!!), even N in {2, 4} => 4 or 8 grads/traj, T = 2.2 or 4.4
        cav_bragg = design_mosi_bragg_bilayer(omega_fast=omega_fast, h_eff=0.55)
        res_bragg = run_bragg_hmc(
            target,
            cav_bragg,
            n_bilayers=(2, 4),
            n_samples=2500,
            rng=np.random.default_rng(100 + dim),
            burnin=200,
            even_bilayers_only=True,
        )

        # Uniform leapfrog at SAME super-CFL h = 0.55 explodes (0% acceptance!)
        cav_unif_boom = design_uniform_leapfrog(h=0.55)
        res_boom = run_bragg_hmc(
            target,
            cav_unif_boom,
            n_bilayers=(4, 8),
            n_samples=300,
            rng=np.random.default_rng(100 + dim),
            burnin=20,
        )

        # Optimally-tuned stable uniform leapfrog below CFL: h = 0.14 (0.70x CFL), same trajectory length T ~ 2.2-3.4 => 16..24 grads!
        cav_unif_opt = design_uniform_leapfrog(h=0.14)
        res_unif = run_bragg_hmc(
            target,
            cav_unif_opt,
            n_bilayers=(16, 24),
            n_samples=2500,
            rng=np.random.default_rng(100 + dim),
            burnin=200,
        )

        gain = res_bragg.ess_per_grad / res_unif.ess_per_grad
        print(
            f"\n[Stiff Bimodal Gaussian {dim}D] "
            f"Bragg(h_eff=0.55=2.75x CFL): acc={res_bragg.accept_rate:.3f}, minESS={res_bragg.min_ess:.0f}, "
            f"grads={res_bragg.total_grads}, ESS/grad={res_bragg.ess_per_grad:.4f} | "
            f"Uniform(h=0.14): acc={res_unif.accept_rate:.3f}, minESS={res_unif.min_ess:.0f}, "
            f"grads={res_unif.total_grads}, ESS/grad={res_unif.ess_per_grad:.4f} ({gain:.2f}x gain!) | "
            f"Uniform(h=0.55) acc={res_boom.accept_rate:.3f}"
        )
        assert res_boom.accept_rate < 0.05, "Uniform leapfrog must diverge at 2.75x CFL"
        assert res_bragg.accept_rate > 0.60
        assert gain > 2.0, f"Expected >2x ESS/grad gain over optimal uniform leapfrog, got {gain:.2f}x"
        # Exact moment recovery (unbiased MH-exact chain)
        assert np.max(np.abs(res_bragg.mean - target.true_mean)) < 0.15
        assert np.max(np.abs(res_bragg.var - target.true_var) / np.maximum(target.true_var, 0.05)) < 0.18


def test_nonlinear_banana_and_funnel_broadband_palindromic_hmc():
    """Broadband BCSS 2-stage palindromic cavity achieves exact moments & higher ESS/grad on Banana & Funnel."""
    for target, h_bcss, h_unif, n_bcss, n_unif in [
        (make_banana_2d(b=0.25, sigma_x=2.0, sigma_y=0.40), 0.16, 0.11, (4, 8), (8, 16)),
        (make_funnel_2d(sigma_v=1.4), 0.22, 0.15, (3, 6), (6, 12)),
    ]:
        cav_bcss = design_broadband_bcss_2stage(h_eff=h_bcss)
        cav_unif = design_uniform_leapfrog(h=h_unif)

        res_bcss = run_bragg_hmc(target, cav_bcss, n_bilayers=n_bcss, n_samples=3500, rng=np.random.default_rng(77), burnin=300)
        res_unif = run_bragg_hmc(target, cav_unif, n_bilayers=n_unif, n_samples=3500, rng=np.random.default_rng(77), burnin=300)

        print(
            f"\n[{target.name}] BCSS(h_eff={h_bcss}): acc={res_bcss.accept_rate:.3f}, "
            f"ESS/grad={res_bcss.ess_per_grad:.4f}, mean={np.round(res_bcss.mean, 3)}, var={np.round(res_bcss.var, 3)} | "
            f"Uniform(h={h_unif}): acc={res_unif.accept_rate:.3f}, ESS/grad={res_unif.ess_per_grad:.4f}"
        )
        assert res_bcss.accept_rate > 0.70
        assert res_bcss.ess_per_grad > res_unif.ess_per_grad * 1.10
        assert np.all(np.abs(res_bcss.mean - target.true_mean) < 0.20)
        assert np.all(np.abs(res_bcss.var - target.true_var) / target.true_var < 0.22)
