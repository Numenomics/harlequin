"""Tests for 182_bragg_chebyshev_hmc: Mo/Si 40-Bilayer Bragg Reflector Symplectic Cavity HMC."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bragg_hmc import (  # noqa: E402
    BraggSymplecticCavity,
    design_broadband_bcss_2stage,
    design_broadband_mn2_2stage,
    design_mosi_bragg_bilayer,
    design_palindromic_verlet_bragg,
    design_uniform_leapfrog,
    make_banana_2d,
    make_funnel_2d,
    make_stiff_bimodal_gaussian,
    run_bragg_hmc,
    sweep_uniform_leapfrog_baseline,
    tune_palindromic_verlet_3stage,
)


def test_palindromic_strict_guard_and_even_bilayers_rounding():
    """Verify rtol=0 palindromic guard rejects 9e-6 asymmetry and even_bilayers_only rounds odd lo up."""
    # 9e-6 relative asymmetry previously slipped past np.allclose default rtol=1e-5!
    with pytest.raises(ValueError, match="palindromic"):
        BraggSymplecticCavity(
            drifts=np.array([1.0, 0.5, 1.0 + 9e-6]),
            kicks=np.array([0.75, 0.75]),
        )
    with pytest.raises(ValueError, match="palindromic"):
        BraggSymplecticCavity(
            drifts=np.array([0.5, 0.5, 0.5]),
            kicks=np.array([1.0, 1.0 + 9e-6]),
        )
    with pytest.raises(ValueError, match="palindromic"):
        design_palindromic_verlet_bragg(np.array([1.0, 0.5, 1.0 + 9e-6]))

    # Closed-form Mo/Si guard enforces h_eff > sqrt(2 + sqrt(2)) / omega_fast ~= 1.8478 / omega_fast
    with pytest.raises(ValueError):
        design_mosi_bragg_bilayer(omega_fast=10.0, h_eff=0.184)
    # Valid just above 1.8478 / 10.0
    cav_ok = design_mosi_bragg_bilayer(omega_fast=10.0, h_eff=0.190)
    assert abs(cav_ok.stability_half_trace(10.0)) < 1e-12

    # even_bilayers_only with odd lo=(1, 4) must round lo up to 2 (so only {2, 4} are used -> 4 or 8 grads/step)
    tgt = make_stiff_bimodal_gaussian(dim=2, omega_slow=1.0, omega_fast=10.0, rotate=False)
    cav = design_mosi_bragg_bilayer(omega_fast=10.0, h_eff=0.50)
    res = run_bragg_hmc(
        tgt, cav, n_bilayers=(1, 4), n_samples=50, rng=np.random.default_rng(0), burnin=5, even_bilayers_only=True
    )
    # Every draw uses 2 or 4 bilayers (4 or 8 grads), never 1 or 3 (2 or 6 grads)
    assert res.total_grads % 4 == 0 and res.total_grads >= 50 * 4
    with pytest.raises(ValueError):
        run_bragg_hmc(tgt, cav, n_bilayers=(3, 3), n_samples=10, rng=np.random.default_rng(0), even_bilayers_only=True)


def test_abeles_chebyshev_identity_40_bilayers_and_super_cfl_stability():
    """Verify exact 40-bilayer Abeles Chebyshev identity & super-CFL stability at 2.5x-3.5x CFL."""
    omega_fast = 10.0  # Uniform leapfrog CFL = 2 / 10 = 0.20
    cfl = 2.0 / omega_fast

    for h_eff in (0.50, 0.60, 0.70):  # 2.5x, 3.0x, 3.5x CFL!
        cav = design_mosi_bragg_bilayer(omega_fast=omega_fast, h_eff=h_eff)
        unif = design_uniform_leapfrog(h=h_eff)

        # First pass-band edge is ~1/h_eff (so at h_eff=0.70, edge is ~1.43 < 1.5)
        test_omegas = (0.5, 1.0, omega_fast) if h_eff >= 0.65 else (0.5, 1.0, 1.5, omega_fast)
        for omega in test_omegas:
            M_cell = cav.transfer_matrix(omega)
            assert abs(float(np.linalg.det(M_cell)) - 1.0) < 1e-13
            assert abs(float(M_cell[0, 0] - M_cell[1, 1])) < 1e-13
            assert abs(cav.stability_half_trace(omega)) < 0.99

            M40 = cav.stack_transfer_matrix(omega, 40)
            tr40_num = 0.5 * float(M40[0, 0] + M40[1, 1])
            tr40_cheb = cav.chebyshev_stack_half_trace(omega, 40)
            assert abs(tr40_num - tr40_cheb) < 1e-11, f"40-bilayer Cheb err: {abs(tr40_num - tr40_cheb):.3e}"

        # Exact Bragg stop-band in the spectral gap (omega = 5.0)
        assert abs(cav.stability_half_trace(5.0)) > 5.0

        edH_bragg_40 = cav.expected_energy_error(omega_fast, n_bilayers=40)
        edH_unif_40 = unif.expected_energy_error(omega_fast, n_bilayers=80)
        print(
            f"\n[40-Bilayer Bragg h_eff={h_eff:.2f} ({h_eff / cfl:.2f}x CFL)] "
            f"E[dH](w=10, N=40)={edH_bragg_40:.2e} vs Uniform(80 steps)={edH_unif_40:.2e} | "
            f"E[dH](w=1, N=40)={cav.expected_energy_error(1.0, 40):.4f}"
        )
        assert edH_bragg_40 < 1e-10
        assert edH_unif_40 > 1e50

    # Also verify 3-stage palindromic Verlet (h1, h2, h1) tuned via brentq reaches super-CFL 1.75x
    pv = tune_palindromic_verlet_3stage(omega_fast=10.0, h_eff=0.35)
    assert pv.h_eff > 1.7 * cfl
    assert abs(pv.stability_half_trace(10.0)) < 1e-10
    assert abs(pv.stability_half_trace(1.0)) < 0.95
    assert pv.expected_energy_error(10.0, n_bilayers=40) < 1e-10


def test_exact_time_reversibility_and_unit_symplectic_jacobian_nonlinear():
    """Verify exact time-reversibility (<1e-11) and det(DPsi)==1 (<1e-9) on nonlinear Banana & Funnel."""
    cavs = [
        design_mosi_bragg_bilayer(omega_fast=10.0, h_eff=0.50),
        tune_palindromic_verlet_3stage(omega_fast=15.0, h_eff=0.23),
        design_broadband_mn2_2stage(h_eff=0.18),
        design_broadband_bcss_2stage(h_eff=0.18),
    ]
    targets = [make_banana_2d(), make_funnel_2d()]
    rng = np.random.default_rng(7)
    eps = 1e-5

    for target in targets:
        q0 = rng.normal(0.0, 0.5, size=target.dim)
        p0 = rng.normal(0.0, 0.5, size=target.dim)
        for cav in cavs:
            q1, p1, _ = cav.integrate(q0, p0, target.grad_log_prob, n_bilayers=3)
            q2, p2, _ = cav.integrate(q1, -p1, target.grad_log_prob, n_bilayers=3)
            p2 = -p2
            rev_err = float(max(np.max(np.abs(q2 - q0)), np.max(np.abs(p2 - p0))))
            assert rev_err < 1e-11, f"{target.name}/{cav.kind} rev err {rev_err:.3e}"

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


def test_stiff_bimodal_gaussian_2d_and_20d_fair_multiseed_comparison():
    """Bragg super-CFL cavity (2.5x CFL) beats fairly-swept uniform leapfrog across 6 seeds in 2D & 20D."""
    omega_slow, omega_fast = 1.0, 10.0  # CFL = 0.20

    # Verify the committed uniform sweep helper down to h=0.08 works cleanly on 2D
    tgt_2d_sweep = make_stiff_bimodal_gaussian(dim=2, omega_slow=omega_slow, omega_fast=omega_fast, rotate=True, seed=44)
    sw_check = sweep_uniform_leapfrog_baseline(
        tgt_2d_sweep, h_grid=(0.08, 0.10, 0.14), t_ranges=((1.4, 2.2),), n_samples=400, seeds=(0, 1), burnin=50
    )
    assert sw_check.mean_ess_per_grad > 0.03

    # Best swept uniform leapfrog baselines (grid down to h=0.08 across multi-seed sweeps):
    # 2D: h=0.14, N=(10, 16); 20D: h=0.10, N=(15, 25)
    configs = [
        (2, 0.14, (10, 16), 2.0),
        (20, 0.10, (15, 25), 1.20),
    ]
    for dim, unif_h, unif_n_range, min_gain in configs:
        target = make_stiff_bimodal_gaussian(dim=dim, omega_slow=omega_slow, omega_fast=omega_fast, rotate=True, seed=42 + dim)
        cav_bragg = design_mosi_bragg_bilayer(omega_fast=omega_fast, h_eff=0.50)  # 2.50x CFL
        cav_unif_tuned = design_uniform_leapfrog(h=unif_h)
        cav_unif_boom = design_uniform_leapfrog(h=0.50)  # same super-CFL h

        bragg_epgs, bragg_accs = [], []
        unif_epgs, unif_accs = [], []
        for s in range(6):
            rb = run_bragg_hmc(
                target, cav_bragg, n_bilayers=(2, 4), n_samples=2000,
                rng=np.random.default_rng(100 * dim + s), burnin=200, even_bilayers_only=True,
            )
            ru = run_bragg_hmc(
                target, cav_unif_tuned, n_bilayers=unif_n_range, n_samples=2000,
                rng=np.random.default_rng(100 * dim + s), burnin=200,
            )
            bragg_epgs.append(rb.ess_per_grad)
            bragg_accs.append(rb.accept_rate)
            unif_epgs.append(ru.ess_per_grad)
            unif_accs.append(ru.accept_rate)
            if s == 0:
                assert np.max(np.abs(rb.mean - target.true_mean)) < 0.15
                assert np.max(np.abs(rb.var - target.true_var) / np.maximum(target.true_var, 0.05)) < 0.18

        r_boom = run_bragg_hmc(target, cav_unif_boom, n_bilayers=(4, 8), n_samples=200, rng=np.random.default_rng(999), burnin=20)
        mean_b, sd_b = float(np.mean(bragg_epgs)), float(np.std(bragg_epgs))
        mean_u, sd_u = float(np.mean(unif_epgs)), float(np.std(unif_epgs))
        gain = mean_b / mean_u
        print(
            f"\n[Stiff Bimodal Gaussian {dim}D, 6 seeds] "
            f"Bragg(h_eff=0.50=2.50x CFL): acc={np.mean(bragg_accs):.3f}, ESS/grad={mean_b:.4f}+/-{sd_b:.4f} | "
            f"Swept Uniform(h={unif_h:.2f}, N={unif_n_range}): acc={np.mean(unif_accs):.3f}, "
            f"ESS/grad={mean_u:.4f}+/-{sd_u:.4f} ({gain:.2f}x gain) | Uniform(h=0.50) acc={r_boom.accept_rate:.3f}"
        )
        assert r_boom.accept_rate < 0.05
        assert float(np.mean(bragg_accs)) > 0.65
        assert gain > min_gain


def test_nonlinear_banana_and_funnel_matched_h_multiseed():
    """Honest matched-h_eff 4-seed comparison of Omelyan MN2, BCSS2, and Uniform on Banana & Funnel."""
    for target, h_eff, n_cells in [
        (make_banana_2d(b=0.25, sigma_x=2.0, sigma_y=0.40), 0.16, (4, 8)),
        (make_funnel_2d(sigma_v=1.4), 0.22, (3, 6)),
    ]:
        cavs = [
            ("MN2", design_broadband_mn2_2stage(h_eff), n_cells),
            ("BCSS2", design_broadband_bcss_2stage(h_eff), n_cells),
            ("Uniform", design_uniform_leapfrog(h_eff), (2 * n_cells[0], 2 * n_cells[1])),
        ]
        summary = {}
        for name, cav, nr in cavs:
            epgs, accs = [], []
            means, vars_ = [], []
            for s in range(4):
                r = run_bragg_hmc(target, cav, n_bilayers=nr, n_samples=2500, rng=np.random.default_rng(70 + s), burnin=300)
                epgs.append(r.ess_per_grad)
                accs.append(r.accept_rate)
                means.append(r.mean)
                vars_.append(r.var)
            summary[name] = (float(np.mean(epgs)), float(np.std(epgs)), float(np.mean(accs)))
            # Every palindromic integrator must recover unbiased moments across 4 seeds
            mean_avg = np.mean(means, axis=0)
            var_avg = np.mean(vars_, axis=0)
            assert np.all(np.abs(mean_avg - target.true_mean) < 0.20)
            assert np.all(np.abs(var_avg - target.true_var) / target.true_var < 0.22)

        print(
            f"\n[{target.name} matched h_eff={h_eff}, 4 seeds] "
            + " | ".join(f"{k}: acc={v[2]:.3f}, ESS/grad={v[0]:.4f}+/-{v[1]:.4f}" for k, v in summary.items())
        )
        # On broadband nonlinear geometries at matched h_eff, all three palindromic integrators
        # maintain high acceptance (>0.90) and exact unbiased moments (uniform matches MN2/BCSS2 here;
        # the super-CFL advantage is specific to stiff gapped/bimodal spectra).
        for name in ("MN2", "BCSS2", "Uniform"):
            assert summary[name][2] > 0.90
