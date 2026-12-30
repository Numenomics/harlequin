"""Tests for 181_lpp_prepulse_pancake: Two-Stage LPP Diffeomorphic Pancaking + Exact HMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lpp_pancake import (  # noqa: E402
    PancakeDiffeomorphism,
    fit_prepulse_pancake,
    make_banana_2d,
    make_neals_funnel,
    make_student_t,
    run_hmc,
    run_lpp_pancake_hmc,
)


def test_exact_inverse_fd_jacobian_and_gradient_2d_and_10d():
    """Verify exact inverse (<1e-12), FD log|det DT| (<1e-10), and pullback gradient (<1e-8)."""
    rng = np.random.default_rng(0)
    h = 1e-4  # 4th-order Richardson FD step

    for dim in (2, 10):
        # Construct nontrivial full composed pancake (both radial_alpha > 0 AND scale_beta != 0 + full L_sub)
        A = rng.standard_normal((dim - 1, dim - 1)) * 0.35 + np.eye(dim - 1)
        L_sub = np.linalg.cholesky(A @ A.T + 0.2 * np.eye(dim - 1))
        pancake = PancakeDiffeomorphism(
            dim=dim,
            driver_idx=0,
            driver_mean=0.4,
            driver_scale=2.3,
            fiber_mean=rng.normal(0.0, 0.5, size=dim - 1),
            fiber_chol=L_sub,
            scale_beta=rng.uniform(-1.2, 1.2, size=dim - 1),
            radial_alpha=0.35,
        )

        # Test at several points including near-origin (r ~ 0 smoothness check!)
        test_zs = [
            np.zeros(dim),
            np.full(dim, 1e-6),
            rng.standard_normal(dim) * 1.3,
            rng.standard_normal(dim) * 2.1,
        ]
        target = make_neals_funnel(dim=dim, sigma_v=2.5)

        for z in test_zs:
            x, logdet = pancake.forward(z)
            # 1) Exact closed-form inverse round-trip
            z_rec = pancake.inverse(x)
            assert np.max(np.abs(z_rec - z)) < 1e-12, f"Inverse err {np.max(np.abs(z_rec - z)):.3e}"

            # 2) 4th-order FD Jacobian matrix vs analytic log|det DT(z)|
            J_fd = np.empty((dim, dim), dtype=np.float64)
            for j in range(dim):
                ej = np.zeros(dim)
                ej[j] = 1.0
                fm2 = pancake.forward(z - 2 * h * ej)[0]
                fm1 = pancake.forward(z - h * ej)[0]
                fp1 = pancake.forward(z + h * ej)[0]
                fp2 = pancake.forward(z + 2 * h * ej)[0]
                J_fd[:, j] = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
            _, logdet_fd = np.linalg.slogdet(J_fd)
            assert abs(logdet_fd - logdet) < 1e-10, f"d={dim} logdet err: {abs(logdet_fd - logdet):.3e}"

            # 3) Exact analytic pullback gradient vs 4th-order FD
            _, grad = pancake.pullback_log_prob_and_grad(z, target.log_prob_and_grad)
            grad_fd = np.empty(dim, dtype=np.float64)
            for j in range(dim):
                ej = np.zeros(dim)
                ej[j] = 1.0
                fm2 = pancake.pullback_log_prob_and_grad(z - 2 * h * ej, target.log_prob_and_grad)[0]
                fm1 = pancake.pullback_log_prob_and_grad(z - h * ej, target.log_prob_and_grad)[0]
                fp1 = pancake.pullback_log_prob_and_grad(z + h * ej, target.log_prob_and_grad)[0]
                fp2 = pancake.pullback_log_prob_and_grad(z + 2 * h * ej, target.log_prob_and_grad)[0]
                grad_fd[j] = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
            g_err = float(np.max(np.abs(grad - grad_fd)))
            assert g_err < 1e-8, f"d={dim} grad err: {g_err:.3e}"


def test_neals_funnel_2d_and_10d_pancake_vs_raw_hmc():
    """LPP pre-pulse pancaking eliminates divergences and massively boosts ESS on 2D & 10D Funnel."""
    for dim in (2, 10):
        funnel = make_neals_funnel(dim=dim, sigma_v=3.0)
        pilot_x = funnel.exact_sample(800, np.random.default_rng(10 + dim))

        res_lpp, pancake = run_lpp_pancake_hmc(
            funnel,
            pilot_x=pilot_x,
            n_samples=2000,
            n_warmup=400,
            step_size=0.35,
            n_leapfrog=6,
            rng=np.random.default_rng(20 + dim),
        )
        # Raw un-pancaked HMC with identical gradient budget
        res_raw = run_hmc(
            funnel.log_prob_and_grad,
            q0=np.zeros(dim),
            step_size=0.15,
            n_leapfrog=6,
            n_samples=2000,
            n_warmup=400,
            rng=np.random.default_rng(20 + dim),
            adapt_step=True,
        )

        v_mean_lpp, v_sd_lpp = float(res_lpp.mean[0]), float(np.sqrt(res_lpp.var[0]))
        v_mean_raw, v_sd_raw = float(res_raw.mean[0]), float(np.sqrt(res_raw.var[0]))
        print(
            f"\n[Funnel {dim}D] LPP Pancake (driver={pancake.driver_idx}, beta_med={np.median(pancake.scale_beta):.2f}, "
            f"alpha={pancake.radial_alpha:.3f}): v={v_mean_lpp:+.2f}+/-{v_sd_lpp:.2f} (truth 0+/-3), "
            f"minESS={res_lpp.min_ess:.0f}, acc={res_lpp.accept_rate:.3f}, div={res_lpp.divergence_rate:.4f} | "
            f"Raw HMC: v={v_mean_raw:+.2f}+/-{v_sd_raw:.2f}, minESS={res_raw.min_ess:.0f}, "
            f"acc={res_raw.accept_rate:.3f}, div={res_raw.divergence_rate:.4f}"
        )
        assert pancake.driver_idx == 0
        assert res_lpp.divergence_rate < 0.005
        assert res_lpp.accept_rate > 0.70
        # Exact marginal recovery of v ~ N(0, 3^2) (raw HMC severely biases v upward & misses throat!)
        assert abs(v_mean_lpp) < 0.35
        assert abs(v_sd_lpp - 3.0) < 0.35
        # Massive ESS gain over raw HMC (10x-75x!)
        assert res_lpp.ess_per_coord[0] > res_raw.ess_per_coord[0] * 4.0
        assert res_lpp.min_ess > 350.0


def test_heavy_tailed_student_t_2d_and_10d_radial_pancake():
    """Radial sinh pancake flattens heavy-tailed correlated Student-t (nu=2.0/2.5) in 2D & 10D."""
    for dim, nu in ((2, 2.0), (10, 2.5)):
        st = make_student_t(dim=dim, nu=nu, rho=0.5)
        pilot_x = st.exact_sample(1200, np.random.default_rng(50 + dim))

        res_lpp, pancake = run_lpp_pancake_hmc(
            st,
            pilot_x=pilot_x,
            n_samples=2500,
            n_warmup=400,
            step_size=0.35,
            n_leapfrog=6,
            rng=np.random.default_rng(60 + dim),
        )
        res_raw = run_hmc(
            st.log_prob_and_grad,
            q0=np.zeros(dim),
            step_size=0.25,
            n_leapfrog=6,
            n_samples=2500,
            n_warmup=400,
            rng=np.random.default_rng(60 + dim),
            adapt_step=True,
        )
        # Measure tail quantile accuracy (95th percentile of ||x||_2 vs exact reference)
        ref = st.exact_sample(20000, np.random.default_rng(99 + dim))
        q95_ref = float(np.quantile(np.linalg.norm(ref, axis=-1), 0.95))
        q95_lpp = float(np.quantile(np.linalg.norm(res_lpp.samples, axis=-1), 0.95))
        q95_raw = float(np.quantile(np.linalg.norm(res_raw.samples, axis=-1), 0.95))
        r_ess_lpp = float(
            np.mean(
                [
                    np.abs(q95_lpp - q95_ref) / q95_ref,
                ]
            )
        )
        print(
            f"\n[Student-t {dim}D nu={nu}] LPP (alpha={pancake.radial_alpha:.3f}): "
            f"minESS={res_lpp.min_ess:.0f}, acc={res_lpp.accept_rate:.3f}, div={res_lpp.divergence_rate:.4f}, "
            f"q95_r={q95_lpp:.2f} (ref {q95_ref:.2f}) | "
            f"Raw HMC: minESS={res_raw.min_ess:.0f}, acc={res_raw.accept_rate:.3f}, q95_r={q95_raw:.2f}"
        )
        assert pancake.radial_alpha > 0.05, "Expected Stage-1 pre-pulse to activate radial tail pancake"
        assert res_lpp.divergence_rate == 0.0
        assert res_lpp.min_ess > res_raw.min_ess * 1.35
        assert np.all(np.abs(res_lpp.mean - st.true_mean) < 0.25)
        assert r_ess_lpp < 0.18


def test_banana_2d_exactness():
    """Verify frozen LPP pancake HMC preserves exactness on curved 2D Banana."""
    ban = make_banana_2d(b=0.25, sigma_x=2.0, sigma_y=0.35)
    pilot_x = ban.exact_sample(800, np.random.default_rng(80))
    res, _ = run_lpp_pancake_hmc(
        ban,
        pilot_x=pilot_x,
        n_samples=3500,
        n_warmup=500,
        step_size=0.10,
        n_leapfrog=14,
        rng=np.random.default_rng(81),
        target_acc=0.92,
    )
    print(
        f"\n[Banana 2D] LPP HMC: mean={np.round(res.mean, 3)}, var={np.round(res.var, 3)} "
        f"(truth var={np.round(ban.true_var, 3)}), minESS={res.min_ess:.0f}, acc={res.accept_rate:.3f}, "
        f"div={res.divergence_rate:.4f}"
    )
    assert res.divergence_rate < 0.005
    assert np.all(np.abs(res.mean - ban.true_mean) < 0.25)
    assert np.all(np.abs(res.var - ban.true_var) / ban.true_var < 0.25)
