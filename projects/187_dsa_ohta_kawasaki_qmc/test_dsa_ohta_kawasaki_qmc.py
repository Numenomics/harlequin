"""Falsification & benchmark tests for 187 · DSA Ohta–Kawasaki Hyperuniform QMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dsa_ohta_kawasaki_qmc import (  # noqa: E402
    compute_local_spacing_cv,
    compute_structure_factor_periodic_2d,
    evaluate_droplet_mixture_mis,
    make_atlas_banana,
    make_atlas_four_modes,
    make_atlas_funnel,
    make_gmm_6d,
    ohta_kawasaki_energy_and_grad,
    relax_ohta_kawasaki_droplets,
    relax_periodic_coulomb_box_2d,
    run_dsa_hyperuniform_mis,
    run_iid_is_baseline,
)


def test_ohta_kawasaki_energy_gradient_matches_finite_differences():
    """Verify exact analytical gradient of posterior-weighted Ohta–Kawasaki nonlocal free energy."""
    rng = np.random.default_rng(1)
    for target, kappa in ((make_atlas_banana(), 0.0), (make_atlas_four_modes(), 0.3), (make_gmm_6d(), 0.2)):
        k = 6
        C = rng.normal(scale=1.2, size=(k, target.dim))
        pins = rng.normal(scale=1.0, size=(2, target.dim))
        _, g_exact = ohta_kawasaki_energy_and_grad(
            C, target.log_prob, target.grad_log_prob, pins=pins, kappa=kappa
        )
        g_fd = np.zeros_like(C)
        h = 1e-6
        for i in range(k):
            for j in range(target.dim):
                Cp = C.copy()
                Cm = C.copy()
                Cp[i, j] += h
                Cm[i, j] -= h
                ep, _ = ohta_kawasaki_energy_and_grad(
                    Cp, target.log_prob, target.grad_log_prob, pins=pins, kappa=kappa
                )
                em, _ = ohta_kawasaki_energy_and_grad(
                    Cm, target.log_prob, target.grad_log_prob, pins=pins, kappa=kappa
                )
                g_fd[i, j] = (ep - em) / (2.0 * h)
        err = float(np.max(np.abs(g_exact - g_fd)))
        assert err < 1e-7, f"OK gradient FD mismatch {err:.2e} on {target.name}"


def test_class_i_hyperuniformity_structure_factor_vanishes_at_low_k():
    """Verify Ohta–Kawasaki (-Delta)^-1 relaxation achieves Class-I hyperuniformity:
    S(k -> 0) << 1 compared to i.i.d. Poisson points (S(k) ≈ 1.0)."""
    n_pts = 64
    ok_pts = relax_periodic_coulomb_box_2d(n_points=n_pts, box_size=1.0, max_iter=180, seed=42)
    k_ok, s_ok = compute_structure_factor_periodic_2d(ok_pts, box_size=1.0, k_max_int=7)

    # Compare against average of 20 i.i.d. uniform point clouds of the same size
    rng = np.random.default_rng(99)
    s_iid_runs = []
    for _ in range(20):
        u_pts = rng.uniform(0.0, 1.0, size=(n_pts, 2))
        _, s_u = compute_structure_factor_periodic_2d(u_pts, box_size=1.0, k_max_int=7)
        s_iid_runs.append(s_u)
    s_iid = np.mean(s_iid_runs, axis=0)

    cv_ok = compute_local_spacing_cv(ok_pts)
    cv_iid = compute_local_spacing_cv(rng.uniform(0.0, 1.0, size=(n_pts, 2)))
    print(
        f"\n[187 Hyperuniformity] lowest-k S_OK={s_ok[0]:.5f}, S_OK[:3]={np.round(s_ok[:3], 4).tolist()} "
        f"vs S_iid[:3]={np.round(s_iid[:3], 4).tolist()}, spacing CV OK={cv_ok:.3f} vs iid={cv_iid:.3f}"
    )
    # Class-I hyperuniformity: S(k) -> 0 sharply at low k (orders of magnitude below i.i.d. ~1.0!)
    assert s_ok[0] < 0.02
    assert float(np.mean(s_ok[:3])) < 0.05
    assert float(np.mean(s_iid[:3])) > 0.70
    assert cv_ok < 0.15 < 0.35 < cv_iid


def test_dsa_chemoepitaxy_sparse_pin_and_exact_mis_atlas_targets():
    """Seed ONLY 1 sparse chemoepitaxy pin on Four Modes (1 pin per 4 features!) and verify
    Ohta–Kawasaki droplets self-assemble across ALL 4 modes and achieve exact T2 MIS recovery
    on Four Modes, Banana, Funnel, and d=6 GMM."""
    # 1. Four Modes with a SINGLE sparse chemoepitaxy pin (1 pin per 4 modes!)
    fm = make_atlas_four_modes()
    single_pin = np.array([[-2.5, -2.2]], dtype=np.float64)
    res_fm = run_dsa_hyperuniform_mis(
        fm, n_droplets=32, samples_per_droplet=120, pins=single_pin, gamma_pin=0.25, seed=1
    )
    # Verify droplets self-assembled into ALL 4 modes despite only 1 pin!
    mode_centers = np.array([[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]])
    covered_modes = sum(
        1 for mc in mode_centers if float(np.min(np.linalg.norm(res_fm.droplets - mc, axis=1))) < 0.9
    )
    print(
        f"\n[187 DSA FourModes (1 pin)] covered={covered_modes}/4 modes, "
        f"logZ={res_fm.log_z:.4f} (true {fm.true_log_z:.4f}), "
        f"mean_err={np.max(np.abs(res_fm.mean - fm.true_mean)):.4f}, ESS={res_fm.ess:.0f}"
    )
    assert covered_modes == 4
    assert abs(res_fm.log_z - fm.true_log_z) < 0.03
    assert np.max(np.abs(res_fm.mean - fm.true_mean)) < 0.08
    assert np.max(np.abs(res_fm.var - fm.true_var)) < 0.25

    # 2. Banana, Funnel, and d=6 GMM
    for target, n_drop, m_per, tol_z in (
        (make_atlas_banana(), 32, 120, 0.04),
        (make_atlas_funnel(sigma_y=1.35), 32, 140, 0.05),
        (make_gmm_6d(), 30, 150, 0.12),
    ):
        res = run_dsa_hyperuniform_mis(
            target, n_droplets=n_drop, samples_per_droplet=m_per, pins=None, seed=2
        )
        logz_err = abs(res.log_z - target.true_log_z)
        mean_err = float(np.max(np.abs(res.mean - target.true_mean)))
        print(
            f"[187 DSA {target.name}] logZ={res.log_z:.4f} (true {target.true_log_z:.4f}, "
            f"err={logz_err:.4f}), max_mean_err={mean_err:.4f}, ESS={res.ess:.0f}"
        )
        assert logz_err < tol_z
        assert mean_err < 0.14


def test_quadrature_variance_reduction_vs_iid_and_naive_gmm_seeding():
    """Measure multi-seed quadrature RMSE(logZ) & RMSE(mean) reduction of Ohta–Kawasaki
    hyperuniform stratified MIS vs. i.i.d. IS AND naive random GMM seeding on Banana & Four Modes."""
    for target in (make_atlas_four_modes(), make_atlas_banana()):
        n_drop = 28
        m_per = 100
        # Pre-assemble hyperuniform Ohta–Kawasaki droplets once
        ok_droplets, _ = relax_ohta_kawasaki_droplets(target, n_droplets=n_drop, seed=7)
        # Naive GMM seeding: uniform random centers across bounds (no Ohta–Kawasaki relaxation)
        lo, hi = target.bounds

        n_trials = 14
        err_ok, err_naive, err_iid = [], [], []
        ess_ok, ess_naive, ess_iid = [], [], []

        for s in range(n_trials):
            r_ok = evaluate_droplet_mixture_mis(
                target, ok_droplets, samples_per_droplet=m_per, antithetic=True, seed=200 + s
            )
            rng_n = np.random.default_rng(500 + s)
            naive_centers = lo[None, :] + rng_n.uniform(0.15, 0.85, size=(n_drop, target.dim)) * (hi - lo)[None, :]
            r_naive = evaluate_droplet_mixture_mis(
                target, naive_centers, samples_per_droplet=m_per, antithetic=False, seed=200 + s
            )
            n_tot = len(r_ok.samples)
            lz_iid, _, e_iid = run_iid_is_baseline(target, n_samples=n_tot, seed=200 + s)

            err_ok.append(r_ok.log_z - target.true_log_z)
            err_naive.append(r_naive.log_z - target.true_log_z)
            err_iid.append(lz_iid - target.true_log_z)
            ess_ok.append(r_ok.ess)
            ess_naive.append(r_naive.ess)
            ess_iid.append(e_iid)

        rmse_ok = float(np.sqrt(np.mean(np.square(err_ok))))
        rmse_naive = float(np.sqrt(np.mean(np.square(err_naive))))
        rmse_iid = float(np.sqrt(np.mean(np.square(err_iid))))
        var_red_iid = (rmse_iid / max(rmse_ok, 1e-12)) ** 2
        var_red_naive = (rmse_naive / max(rmse_ok, 1e-12)) ** 2
        print(
            f"\n[187 VarRed {target.name}] RMSE(logZ): OK={rmse_ok:.4f} (ESS={np.mean(ess_ok):.0f}) "
            f"vs NaiveGMM={rmse_naive:.4f} (ESS={np.mean(ess_naive):.0f}, {var_red_naive:.1f}x var red) "
            f"vs iid-IS={rmse_iid:.4f} (ESS={np.mean(ess_iid):.0f}, {var_red_iid:.1f}x var red)"
        )
        assert rmse_ok < rmse_naive * 0.65
        assert rmse_ok < rmse_iid * 0.45
        assert np.mean(ess_ok) > 2.0 * np.mean(ess_iid)
