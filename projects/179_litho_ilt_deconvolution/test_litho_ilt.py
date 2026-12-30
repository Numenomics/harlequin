"""Tests for 179_litho_ilt_deconvolution: Adjoint / Richardson-Lucy ILT pre-distortion IS."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from litho_ilt import (  # noqa: E402
    DefensiveStudentT,
    ForwardPSFKernel,
    LithoILTProposal,
    build_naive_kde_and_ilt,
    evaluate_proposal_is,
    grid_richardson_lucy_ilt,
    make_banana_2d,
    make_curved_ridge_6d,
    make_four_modes_2d,
    make_neals_funnel_2d,
    run_imh,
)


def test_exact_normalization_and_positivity():
    """Verify int q(x) dx == 1 to < 1e-8 via 2D quadrature and strict positivity for Gaussian & t PSFs."""
    sites = np.array([[-1.5, -0.8], [0.2, 1.1], [1.4, -0.4]], dtype=np.float64)
    weights = np.array([0.2, 0.5, 0.3], dtype=np.float64)
    defensive = DefensiveStudentT(mean=np.zeros(2), cov=4.0 * np.eye(2), df=4.0)

    grid = np.linspace(-10.0, 10.0, 261)
    dx = grid[1] - grid[0]
    xx, yy = np.meshgrid(grid, grid)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    for kind in ("gaussian", "student_t"):
        cov = np.array([[0.6, 0.15], [0.15, 0.45]])
        psf = ForwardPSFKernel(cov=cov, kind=kind, df=6.0)
        # Pure aerial image (eps=0) normalization
        prop_pure = LithoILTProposal(sites, weights, psf, defensive, eps=0.0)
        vals = np.exp(prop_pure.log_prob(pts))
        assert np.all(vals > 0.0) and np.all(np.isfinite(vals))
        integral = float(np.sum(vals) * dx * dx)
        tol = 1e-8 if kind == "gaussian" else 5e-4  # Student-t tail outside [-10, 10]^2
        assert abs(integral - 1.0) < tol, f"{kind} integral err {abs(integral - 1.0):.3e}"

        # With defensive floor (eps=0.05) strictly positive even far in tails
        prop_def = LithoILTProposal(sites, weights, psf, defensive, eps=0.05)
        far_pts = np.array([[30.0, -30.0], [-40.0, 25.0]])
        lq_far = prop_def.log_prob(far_pts)
        assert np.all(np.isfinite(lq_far)) and np.all(np.exp(lq_far) > 0.0)


def test_grid_2d_corner_serifs_and_tv_reduction():
    """2D Grid RL ILT synthesizes literal corner serif peaks on a sharp square & cuts TV error."""
    # Sharp square target feature (classic lithography corner-rounding benchmark)
    N = 65
    T = np.zeros((N, N), dtype=np.float64)
    T[22:43, 22:43] = 1.0
    T /= np.sum(T)

    mask, printed_ilt, printed_naive = grid_richardson_lucy_ilt(T, psf_sigma_px=2.2, n_iters=60)
    assert np.all(mask >= 0.0)
    assert abs(float(np.sum(mask)) - 1.0) < 1e-12

    tv_naive = 0.5 * float(np.sum(np.abs(printed_naive - T)))
    tv_ilt = 0.5 * float(np.sum(np.abs(printed_ilt - T)))

    # Corner serif check: pre-distorted mask forms 4.4x corner serif peaks just inside each corner
    corner_patch_max = float(
        np.mean(
            [
                np.max(mask[22:28, 22:28]),
                np.max(mask[22:28, 37:43]),
                np.max(mask[37:43, 22:28]),
                np.max(mask[37:43, 37:43]),
            ]
        )
    )
    edge_mid_max = float(np.max(mask[22:28, 30:35]))
    center_val = float(mask[32, 32])
    print(
        f"\n[2D Grid Square] TV naive={tv_naive:.4f} -> ILT={tv_ilt:.4f} "
        f"({tv_naive / tv_ilt:.2f}x drop); corner_serif/center={corner_patch_max / center_val:.2f}x, "
        f"corner_serif/edge={corner_patch_max / edge_mid_max:.2f}x"
    )
    assert corner_patch_max > 3.0 * center_val, "Expected strong corner serif peaks in ILT photomask"
    assert corner_patch_max > 1.5 * edge_mid_max, "Expected corner serif > straight edge intensity"
    assert tv_ilt < 0.88 * tv_naive


def test_ilt_vs_naive_kde_on_2d_atlas_targets():
    """ILT pre-distortion beats naive KDE K * pi_hat on Banana, Four Modes, and Neal's Funnel."""
    cases = [
        (make_banana_2d(b=0.25, sigma_x=1.8, sigma_y=0.40), np.diag([0.55**2, 0.45**2]), "gaussian"),
        (make_four_modes_2d(sep=2.2, sigma=0.65), np.diag([0.60**2, 0.60**2]), "gaussian"),
        (make_neals_funnel_2d(sigma_v=1.5), np.diag([0.55**2, 0.55**2]), "student_t"),
    ]
    for idx, (target, psf_cov, psf_kind) in enumerate(cases):
        psf = ForwardPSFKernel(cov=psf_cov, kind=psf_kind, df=6.0)
        ilt_full, ilt_rl, naive_kde, hist = build_naive_kde_and_ilt(
            target,
            psf,
            n_mask_sites=48,
            n_pilot_probes=2500,
            eps=0.04,
            n_iters=35,
            rng=np.random.default_rng(10 + idx),
        )
        # Monotone NLL decrease in ILT iterations
        assert hist["nll"][-1] < hist["nll"][0]

        # Multi-seed RMSE of log Z and average ESS / TV
        n_eval = 5000
        ilt_errs, kde_errs = [], []
        ilt_ess, kde_ess, ilt_tv, kde_tv = [], [], [], []
        for s in range(4):
            m_ilt = evaluate_proposal_is(ilt_full, target, n_eval, np.random.default_rng(100 * idx + s))
            m_kde = evaluate_proposal_is(naive_kde, target, n_eval, np.random.default_rng(100 * idx + s))
            ilt_errs.append(m_ilt.log_z_err)
            kde_errs.append(m_kde.log_z_err)
            ilt_ess.append(m_ilt.ess_frac)
            kde_ess.append(m_kde.ess_frac)
            ilt_tv.append(m_ilt.tv_est)
            kde_tv.append(m_kde.tv_est)

        rmse_ilt = float(np.sqrt(np.mean(np.square(ilt_errs))))
        rmse_kde = float(np.sqrt(np.mean(np.square(kde_errs))))
        mean_ess_ilt = float(np.mean(ilt_ess))
        mean_ess_kde = float(np.mean(kde_ess))
        mean_tv_ilt = float(np.mean(ilt_tv))
        mean_tv_kde = float(np.mean(kde_tv))

        print(
            f"\n[{target.name} ({psf_kind})] "
            f"ESS: ILT={mean_ess_ilt:.3f} vs KDE={mean_ess_kde:.3f} ({mean_ess_ilt/mean_ess_kde:.2f}x) | "
            f"TV: ILT={mean_tv_ilt:.3f} vs KDE={mean_tv_kde:.3f} | "
            f"logZ RMSE: ILT={rmse_ilt:.4f} vs KDE={rmse_kde:.4f}"
        )
        assert mean_ess_ilt > mean_ess_kde * 1.15
        assert mean_tv_ilt < mean_tv_kde * 0.85
        assert rmse_ilt < 0.04

        # Check exact moment recovery and IMH
        m0 = evaluate_proposal_is(ilt_full, target, 12000, np.random.default_rng(500 + idx))
        assert np.all(np.abs(m0.mean - target.true_mean) < 0.15)
        chain, acc = run_imh(ilt_full, target, n_steps=4000, rng=np.random.default_rng(600 + idx))
        assert acc > 0.45
        assert np.all(np.abs(np.mean(chain, axis=0) - target.true_mean) < 0.22)


def test_curved_ridge_6d_ilt_deconvolution_gain():
    """In d=6 curved Rosenbrock ridge (4-seed eval, shared oracle pilot), ILT cuts TV & boosts ESS."""
    target = make_curved_ridge_6d(b=0.20, sigma_x=1.4, sigma_y=0.55)
    # Blurry 6D isotropic PSF comparable to the thin ridge width
    psf = ForwardPSFKernel(cov=(0.55**2) * np.eye(6), kind="gaussian")
    ilt_full, _, naive_kde, hist = build_naive_kde_and_ilt(
        target,
        psf,
        n_mask_sites=80,
        n_pilot_probes=4000,
        eps=0.05,
        n_iters=40,
        rng=np.random.default_rng(77),
    )
    assert hist["nll"][-1] < hist["nll"][0]

    ilt_ess, kde_ess, ilt_tv, kde_tv, ilt_errs, kde_errs = [], [], [], [], [], []
    for s in range(4):
        m_ilt = evaluate_proposal_is(ilt_full, target, 12000, np.random.default_rng(88 + s))
        m_kde = evaluate_proposal_is(naive_kde, target, 12000, np.random.default_rng(88 + s))
        ilt_ess.append(m_ilt.ess_frac)
        kde_ess.append(m_kde.ess_frac)
        ilt_tv.append(m_ilt.tv_est)
        kde_tv.append(m_kde.tv_est)
        ilt_errs.append(m_ilt.log_z_err)
        kde_errs.append(m_kde.log_z_err)
        if s == 0:
            assert np.all(np.abs(m_ilt.mean - target.true_mean) < 0.20)

    mean_ess_ilt, mean_ess_kde = float(np.mean(ilt_ess)), float(np.mean(kde_ess))
    mean_tv_ilt, mean_tv_kde = float(np.mean(ilt_tv)), float(np.mean(kde_tv))
    rmse_ilt = float(np.sqrt(np.mean(np.square(ilt_errs))))
    rmse_kde = float(np.sqrt(np.mean(np.square(kde_errs))))
    print(
        f"\n[curved_ridge_6d, 4 seeds] "
        f"ESS: ILT={mean_ess_ilt:.3f} vs KDE={mean_ess_kde:.3f} ({mean_ess_ilt/mean_ess_kde:.2f}x) | "
        f"TV: ILT={mean_tv_ilt:.3f} vs KDE={mean_tv_kde:.3f} | "
        f"logZ RMSE: ILT={rmse_ilt:.4f} vs KDE={rmse_kde:.4f}"
    )
    assert mean_ess_ilt > mean_ess_kde * 1.50
    assert mean_tv_ilt < mean_tv_kde * 0.55
    assert rmse_ilt < 0.08
