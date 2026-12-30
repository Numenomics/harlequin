"""Tests for 181_lpp_prepulse_pancake: Two-Stage LPP Diffeomorphic Pancaking + Exact HMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lpp_pancake import (  # noqa: E402
    PancakeDiffeomorphism,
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

        test_zs = [
            np.zeros(dim),
            np.full(dim, 1e-6),
            rng.standard_normal(dim) * 1.3,
            rng.standard_normal(dim) * 2.1,
        ]
        target = make_neals_funnel(dim=dim, sigma_v=2.5)

        for z in test_zs:
            x, logdet = pancake.forward(z)
            z_rec = pancake.inverse(x)
            assert np.max(np.abs(z_rec - z)) < 1e-12, f"Inverse err {np.max(np.abs(z_rec - z)):.3e}"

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


def test_neals_funnel_2d_and_10d_non_oracle_pancake_vs_raw_hmc():
    """Genuine non-oracle Stage-1 HMC pilot + frozen Stage-2 pancake beats Raw HMC on 2D & 10D Funnel.

    Zero calls to target.exact_sample: Stage 1 runs a short multi-chain HMC warmup pilot directly
    on target.log_prob_and_grad, and all Stage-1 gradients are charged into total_grads when
    computing ESS/grad against Raw HMC.
    """
    for dim in (2, 10):
        funnel = make_neals_funnel(dim=dim, sigma_v=3.0)

        # Genuine non-oracle Stage-1 pilot (pilot_x=None) + Stage-2 Main-Pulse HMC
        res_lpp, pancake = run_lpp_pancake_hmc(
            funnel,
            pilot_x=None,
            n_samples=2000,
            n_warmup=400,
            step_size=0.30,
            n_leapfrog=6,
            n_pilot=600,
            n_pilot_burnin=200,
            target_acc=0.85,
            rng=np.random.default_rng(20 + dim),
        )
        # Raw un-pancaked HMC given comparable total gradient budget (~3200 warmup+samples)
        res_raw = run_hmc(
            funnel.log_prob_and_grad,
            q0=np.zeros(dim),
            step_size=0.15,
            n_leapfrog=6,
            n_samples=2600,
            n_warmup=600,
            rng=np.random.default_rng(20 + dim),
            adapt_step=True,
        )

        v_mean_lpp, v_sd_lpp = float(res_lpp.mean[0]), float(np.sqrt(res_lpp.var[0]))
        v_mean_raw, v_sd_raw = float(res_raw.mean[0]), float(np.sqrt(res_raw.var[0]))
        lpp_epg = res_lpp.min_ess / res_lpp.total_grads
        raw_epg = res_raw.min_ess / res_raw.total_grads
        print(
            f"\n[Funnel {dim}D non-oracle] LPP (driver={pancake.driver_idx}, beta_med={np.median(pancake.scale_beta):.2f}, "
            f"alpha={pancake.radial_alpha:.3f}): v={v_mean_lpp:+.2f}+/-{v_sd_lpp:.2f} (truth 0+/-3), "
            f"minESS={res_lpp.min_ess:.0f}, grads={res_lpp.total_grads}, minESS/grad={lpp_epg:.4f}, "
            f"acc={res_lpp.accept_rate:.3f}, div={res_lpp.divergence_rate:.4f} | "
            f"Raw HMC: v={v_mean_raw:+.2f}+/-{v_sd_raw:.2f}, minESS={res_raw.min_ess:.0f}, "
            f"grads={res_raw.total_grads}, minESS/grad={raw_epg:.4f} ({lpp_epg / raw_epg:.1f}x), "
            f"acc={res_raw.accept_rate:.3f}, div={res_raw.divergence_rate:.4f}"
        )
        assert pancake.driver_idx == 0
        assert res_lpp.divergence_rate < 0.02
        assert res_lpp.accept_rate > 0.75
        # Exact marginal recovery of v ~ N(0, 3^2) without any oracle pilot
        assert abs(v_mean_lpp) < 0.50
        assert abs(v_sd_lpp - 3.0) < 0.45
        # Large total-budget-adjusted ESS/grad gain over Raw HMC
        assert lpp_epg > raw_epg * 5.0
        assert res_lpp.min_ess > 200.0

    # Multi-seed robustness check on 10D Funnel (4 fresh seeds, every seed must win > 5x with div < 2%)
    funnel_10 = make_neals_funnel(dim=10, sigma_v=3.0)
    gains_10, divs_10 = [], []
    for s in range(4):
        rl, pl = run_lpp_pancake_hmc(
            funnel_10, pilot_x=None, n_samples=1600, n_warmup=400, step_size=0.30,
            n_leapfrog=6, n_pilot=600, n_pilot_burnin=200, target_acc=0.85,
            rng=np.random.default_rng(100 + s),
        )
        rr = run_hmc(
            funnel_10.log_prob_and_grad, q0=np.zeros(10), step_size=0.15, n_leapfrog=6,
            n_samples=2200, n_warmup=600, rng=np.random.default_rng(100 + s), adapt_step=True,
        )
        assert pl.driver_idx == 0
        assert rl.divergence_rate < 0.02
        g = (rl.min_ess / rl.total_grads) / (rr.min_ess / rr.total_grads)
        gains_10.append(g)
        divs_10.append(rl.divergence_rate)
    print(
        f"\n[Funnel 10D 4-seed non-oracle robustness] gains={[round(x, 1) for x in gains_10]} "
        f"(median {np.median(gains_10):.1f}x, min {np.min(gains_10):.1f}x), max_div={max(divs_10):.4f}"
    )
    assert min(gains_10) > 5.0


def test_heavy_tailed_student_t_2d_and_10d_non_oracle_radial_pancake():
    """Non-oracle radial sinh pancake boosts log||x|| radial ESS/grad on heavy-tailed 2D & 10D Student-t."""
    for dim, nu in ((2, 2.0), (10, 2.5)):
        st = make_student_t(dim=dim, nu=nu, rho=0.5)

        res_lpp, pancake = run_lpp_pancake_hmc(
            st,
            pilot_x=None,
            n_samples=2500,
            n_warmup=400,
            step_size=0.35,
            n_leapfrog=6,
            n_pilot=800,
            n_pilot_burnin=200,
            rng=np.random.default_rng(60 + dim),
        )
        res_raw = run_hmc(
            st.log_prob_and_grad,
            q0=np.zeros(dim),
            step_size=0.25,
            n_leapfrog=6,
            n_samples=3300,
            n_warmup=600,
            rng=np.random.default_rng(60 + dim),
            adapt_step=True,
        )
        # Reference exact 95th percentile of ||x||_2 (used ONLY for test ground-truth evaluation!)
        ref = st.exact_sample(20000, np.random.default_rng(99 + dim))
        q95_ref = float(np.quantile(np.linalg.norm(ref, axis=-1), 0.95))
        q95_lpp = float(np.quantile(np.linalg.norm(res_lpp.samples, axis=-1), 0.95))
        q95_raw = float(np.quantile(np.linalg.norm(res_raw.samples, axis=-1), 0.95))

        # Use log||x|| radial ESS (finite variance even at nu=2 where Var(x_j) = inf!)
        lpp_r_epg = res_lpp.log_radius_ess / res_lpp.total_grads
        raw_r_epg = res_raw.log_radius_ess / res_raw.total_grads
        print(
            f"\n[Student-t {dim}D nu={nu} non-oracle] LPP (alpha={pancake.radial_alpha:.3f}): "
            f"logR_ESS={res_lpp.log_radius_ess:.0f} (logR_ESS/g={lpp_r_epg:.4f}), minESS={res_lpp.min_ess:.0f}, "
            f"grads={res_lpp.total_grads}, acc={res_lpp.accept_rate:.3f}, div={res_lpp.divergence_rate:.4f}, "
            f"q95_r={q95_lpp:.2f} (ref {q95_ref:.2f}) | "
            f"Raw HMC: logR_ESS={res_raw.log_radius_ess:.0f} (logR_ESS/g={raw_r_epg:.4f}, {lpp_r_epg / raw_r_epg:.2f}x), "
            f"minESS={res_raw.min_ess:.0f}, grads={res_raw.total_grads}, q95_r={q95_raw:.2f}"
        )
        assert pancake.radial_alpha > 0.05, "Expected Stage-1 non-oracle pilot to activate radial pancake"
        assert res_lpp.divergence_rate == 0.0
        assert lpp_r_epg > raw_r_epg * 1.4
        assert np.all(np.abs(res_lpp.mean - st.true_mean) < 0.30)
        assert abs(q95_lpp - q95_ref) / q95_ref < 0.20


def test_banana_2d_exactness():
    """Verify frozen non-oracle LPP pancake HMC preserves exactness on curved 2D Banana."""
    ban = make_banana_2d(b=0.20, sigma_x=1.8, sigma_y=0.45)
    res, _ = run_lpp_pancake_hmc(
        ban,
        pilot_x=None,
        n_samples=7000,
        n_warmup=500,
        step_size=0.08,
        n_leapfrog=16,
        n_pilot=1000,
        n_pilot_burnin=300,
        rng=np.random.default_rng(81),
        target_acc=0.95,
    )
    print(
        f"\n[Banana 2D non-oracle] LPP HMC: mean={np.round(res.mean, 3)}, var={np.round(res.var, 3)} "
        f"(truth var={np.round(ban.true_var, 3)}), minESS={res.min_ess:.0f}, logR_ESS={res.log_radius_ess:.0f}, "
        f"acc={res.accept_rate:.3f}, div={res.divergence_rate:.4f}"
    )
    assert res.divergence_rate < 0.01
    assert np.all(np.abs(res.mean - ban.true_mean) < 0.20)
    assert np.all(np.abs(res.var - ban.true_var) / ban.true_var < 0.20)
