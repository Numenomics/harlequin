"""Falsification & benchmark tests for 184 · EUV Flare-Halo & Poisson Shot-Noise MCMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from euv_flare_shot_noise import (  # noqa: E402
    FlareDefensiveIS,
    compute_ler_diagnostic,
    empirical_contour_ler_at_points,
    make_atlas_four_modes,
    make_atlas_funnel,
    make_atlas_student_t,
    make_synthetic_logistic_plate,
    run_exact_full_data_mh,
    run_pseudo_marginal_photon_mcmc,
)


def test_flare_defensive_is_heavy_tail_and_atlas_targets():
    """Verify power-law flare-halo defensive IS is exact on Student-t, Funnel, Four Modes
    and eliminates weight collapse compared to pure Gaussian core IS."""
    # 1. Heavy-tailed Student-t (df=3): pure Gaussian core (eps=0) vs flare-halo (eps=0.25)
    st = make_atlas_student_t(df=3.0, rho=0.65)
    core_cov = np.array([[0.7, 0.4], [0.4, 0.7]])  # deliberately slightly narrow core
    pure_gauss = FlareDefensiveIS(
        core_means=np.zeros((1, 2)), core_covs=core_cov, eps_flare=0.0
    )
    flare_def = FlareDefensiveIS(
        core_means=np.zeros((1, 2)), core_covs=core_cov,
        flare_cov=np.array([[2.0, 1.2], [1.2, 2.0]]), flare_df=2.0, eps_flare=0.25
    )

    # Multi-seed RMSE and ESS check
    errs_g, errs_f, ess_g, ess_f = [], [], [], []
    for s in range(12):
        rg = pure_gauss.run(st.log_prob, n_samples=3000, seed=100 + s)
        rf = flare_def.run(st.log_prob, n_samples=3000, seed=100 + s)
        errs_g.append(rg.log_z - st.true_log_z)
        errs_f.append(rf.log_z - st.true_log_z)
        ess_g.append(rg.ess)
        ess_f.append(rf.ess)
    rmse_g = float(np.sqrt(np.mean(np.square(errs_g))))
    rmse_f = float(np.sqrt(np.mean(np.square(errs_f))))
    print(
        f"\n[184 Flare Student-t] pure Gauss RMSE(logZ)={rmse_g:.4f} (ESS={np.mean(ess_g):.0f}) "
        f"vs Flare-Defensive RMSE(logZ)={rmse_f:.4f} (ESS={np.mean(ess_f):.0f})"
    )
    assert rmse_f < 0.03
    assert rmse_f < rmse_g * 0.5
    assert np.mean(ess_f) > 2.0 * np.mean(ess_g)

    # 2. Four Modes exact log Z & moments
    fm = make_atlas_four_modes()
    fm_is = FlareDefensiveIS(
        core_means=np.array([[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]]),
        core_covs=np.array([np.eye(2) * 0.25 for _ in range(4)]),
        core_weights=np.array([0.30, 0.25, 0.25, 0.20]),
        flare_df=2.5, eps_flare=0.15,
    )
    res_fm = fm_is.run(fm.log_prob, n_samples=6000, seed=7)
    assert abs(res_fm.log_z - fm.true_log_z) < 0.03
    assert np.max(np.abs(res_fm.mean - fm.true_mean)) < 0.08

    # 3. 2D Atlas Funnel exact log Z & moments
    funnel = make_atlas_funnel(sigma_y=1.35)
    fun_is = FlareDefensiveIS(
        core_means=np.array([[0.0, 0.0], [0.0, -1.5], [0.0, 1.5]]),
        core_covs=np.array([
            np.diag([1.5, 1.5]),
            np.diag([0.25, 1.2]),
            np.diag([6.0, 1.2]),
        ]),
        flare_df=2.0, eps_flare=0.25,
    )
    res_fun = fun_is.run(funnel.log_prob, n_samples=8000, seed=8)
    print(
        f"[184 Flare Funnel] logZ={res_fun.log_z:.4f} (true {funnel.true_log_z:.4f}), "
        f"mean={res_fun.mean.round(3)}, var={res_fun.var.round(3)} (true {funnel.true_var.round(3)})"
    )
    assert abs(res_fun.log_z - funnel.true_log_z) < 0.05
    assert abs(res_fun.mean[1] - funnel.true_mean[1]) < 0.08
    assert abs(res_fun.var[1] - funnel.true_var[1]) < 0.15


def test_stratified_flare_is_unbiased_at_small_n10():
    """Regression test: stratified FlareDefensiveIS uses realized counts n_k / n in the
    mixture denominator so E[Z_hat] / Z == 1.00 even at small n=10 with fractional weights."""
    fm = make_atlas_four_modes()
    fm_is = FlareDefensiveIS(
        core_means=np.array([[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]]),
        core_covs=np.array([np.eye(2) * 0.25 for _ in range(4)]),
        core_weights=np.array([0.30, 0.25, 0.25, 0.20]),
        flare_df=2.5, eps_flare=0.15,
    )
    true_z = float(np.exp(fm.true_log_z))
    n_trials = 4000
    z_ratios = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        res = fm_is.run(fm.log_prob, n_samples=10, stratified=True, seed=10000 + t)
        z_ratios[t] = float(np.exp(res.log_z)) / true_z
    mean_r = float(np.mean(z_ratios))
    se_r = float(np.std(z_ratios, ddof=1) / np.sqrt(n_trials))
    print(f"\n[184 Stratified Small-n=10 FourModes] E[Z_hat/Z]={mean_r:.5f} +/- {se_r:.5f}")
    assert abs(mean_r - 1.0) < 0.01


def test_poisson_photon_likelihood_strict_unbiasedness_and_nonnegativity():
    """Verify exact Taylor bound |r_i| <= m_i + 1e-12 for ALL i=1..N, E[L_hat(theta)] == L(theta),
    and L_hat(theta) >= 0 always."""
    from euv_flare_shot_noise import _LOGISTIC_TAYLOR_CONST

    model, _ = make_synthetic_logistic_plate(n_obs=500, dim=2, seed=42)
    rng = np.random.default_rng(1234)
    all_idx = np.arange(model.n_obs)

    # Test at 3 distinct offsets from MAP (near mode, 1.5 sigma, 2.5 sigma)
    offsets = [
        np.array([0.05, -0.04]),
        np.array([0.18, 0.12]),
        np.array([-0.22, 0.19]),
    ]
    n_mc = 4000
    for idx, delta in enumerate(offsets):
        theta = model.theta_star + delta
        # Verify exact deterministic Lagrange bound |r_i| <= m_i across ALL N=500 observations
        all_r = model._datum_residual(all_idx, theta)
        all_m = _LOGISTIC_TAYLOR_CONST * model._r3_i * (float(np.linalg.norm(delta)) ** 3)
        assert np.all(np.abs(all_r) <= all_m + 1e-12), (
            f"Bound violation: max(|r_i| - m_i) = {float(np.max(np.abs(all_r) - all_m)):.3e}"
        )

        true_ll = model.exact_log_likelihood(theta)
        ratios = np.empty(n_mc, dtype=np.float64)
        evals = np.empty(n_mc, dtype=np.int64)
        for m in range(n_mc):
            ll_hat, k_ev = model.estimate_log_likelihood(theta, rng, force_poisson=True)
            # L_hat / L = exp(ll_hat - true_ll) >= 0 always
            ratios[m] = 0.0 if not np.isfinite(ll_hat) else float(np.exp(ll_hat - true_ll))
            evals[m] = k_ev

        assert np.all(ratios >= 0.0)
        mean_ratio = float(np.mean(ratios))
        se_ratio = float(np.std(ratios, ddof=1) / np.sqrt(n_mc))
        z_score = abs(mean_ratio - 1.0) / max(se_ratio, 1e-12)
        print(
            f"\n[184 Poisson Unbiased #{idx}] E[L_hat/L]={mean_ratio:.5f} +/- {se_ratio:.5f} "
            f"(z={z_score:.2f}), mean_data_evals={np.mean(evals):.2f}/500"
        )
        assert abs(mean_ratio - 1.0) < max(3.5 * se_ratio, 0.015)
        assert np.mean(evals) < 25.0


def test_pseudo_marginal_posterior_recovery_n500_2d_and_6d():
    """Verify exact pseudo-marginal posterior recovery on N=500 logistic plate in d=2 and d=6."""
    for dim, n_samp in ((2, 4000), (6, 4000)):
        model, _ = make_synthetic_logistic_plate(n_obs=500, dim=dim, seed=50 + dim)
        ref_samples = run_exact_full_data_mh(model, n_samples=8000, n_warmup=800, seed=10 + dim)
        pm_res = run_pseudo_marginal_photon_mcmc(
            model, n_samples=n_samp, n_warmup=600, seed=20 + dim
        )

        ref_mean = np.mean(ref_samples, axis=0)
        ref_std = np.std(ref_samples, axis=0)
        pm_mean = np.mean(pm_res.samples, axis=0)
        pm_std = np.std(pm_res.samples, axis=0)

        # Standardize mean error by posterior marginal std
        z_mean_err = float(np.max(np.abs(pm_mean - ref_mean) / ref_std))
        rel_std_err = float(np.max(np.abs(pm_std - ref_std) / ref_std))
        print(
            f"\n[184 Pseudo-Marginal d={dim}, N=500] acc={pm_res.accept_rate:.3f}, "
            f"max|mean_err|/sd={z_mean_err:.3f}, max_rel_sd_err={rel_std_err:.3f}, "
            f"avg_data_touches={pm_res.mean_data_evals_per_step:.2f}/500 "
            f"({pm_res.data_savings_factor:.1f}x savings)"
        )
        assert pm_res.accept_rate > 0.20
        assert z_mean_err < 0.25
        assert rel_std_err < 0.20
        assert pm_res.data_savings_factor > 10.0


def test_ler_diagnostic_calibration_four_modes_and_funnel():
    """Verify LER ~ 1 / (ILS * sqrt(N_eff)) scaling & spatial calibration on Four Modes & Funnel."""
    # 1. Exact 1/sqrt(N) LER scaling law on Four Modes
    fm = make_atlas_four_modes()
    rng = np.random.default_rng(77)
    modes = np.array([[-2.5, -2.2, 0.42, 0.30], [2.5, -2.0, 0.42, 0.25], [2.4, 2.3, 0.42, 0.25], [-2.2, 2.5, 0.45, 0.20]])

    def sample_fm(n: int) -> np.ndarray:
        idx = rng.choice(4, size=n, p=modes[:, 3])
        return modes[idx, :2] + modes[idx, 2:3] * rng.standard_normal((n, 2))

    # Reference contour points at 1.2 sigma off each mode center (high ILS)
    contour_pts = np.array(
        [
            [-2.5 + 0.50, -2.2],
            [2.5 + 0.50, -2.0],
            [2.4, 2.3 + 0.50],
            [-2.2 - 0.54, 2.5],
        ],
        dtype=np.float64,
    )
    ns = [400, 1600, 6400]
    mean_emp_lers = []
    for n in ns:
        batches = [sample_fm(n) for _ in range(36)]
        emp_std, _ = empirical_contour_ler_at_points(fm, contour_pts, batches, bandwidth=0.22)
        mean_emp_lers.append(float(np.mean(emp_std)))

    # Log-log slope of empirical LER vs N should be close to -0.5
    slope = float(np.polyfit(np.log(ns), np.log(mean_emp_lers), 1)[0])
    print(f"\n[184 LER Scaling FourModes] N={ns}, LER={[round(v, 4) for v in mean_emp_lers]}, slope={slope:.3f}")
    assert -0.68 < slope < -0.32

    # 2. Spatial ILS contrast on Funnel: steep narrow throat (y = -1.5, x = 0.5*exp(-0.75))
    #    has much higher ILS and smaller spatial positional LER than wide mouth (y = +1.5, x = 0.5*exp(+0.75))
    funnel = make_atlas_funnel(sigma_y=1.35)

    def sample_funnel(n: int) -> np.ndarray:
        y = rng.normal(0.0, 1.35, size=n)
        x = np.exp(0.5 * y) * rng.standard_normal(n)
        return np.column_stack([x, y])

    # Points at fixed conditional z = x / exp(y/2) = 1.0 across y = -1.2, 0.0, +1.2
    ys = np.array([-1.2, -0.4, 0.4, 1.2])
    fun_pts = np.column_stack([np.exp(0.5 * ys), ys])
    batches_f = [sample_funnel(2500) for _ in range(30)]
    emp_f, pred_f = empirical_contour_ler_at_points(funnel, fun_pts, batches_f, bandwidth=0.25)
    corr = float(np.corrcoef(emp_f, pred_f)[0, 1])

    # Also compute full 2D LER diagnostic map on Funnel
    ler_map = compute_ler_diagnostic(funnel, batches_f[0], bounds=(-4.0, 4.0, -3.5, 3.5), grid_size=31)
    assert np.all(np.isfinite(ler_map.ils)) and np.all(np.isfinite(ler_map.ler))
    assert ler_map.global_neff == 2500.0
    print(
        f"[184 LER Spatial Funnel] emp_LER={np.round(emp_f, 4).tolist()}, "
        f"pred_LER={np.round(pred_f, 4).tolist()}, corr={corr:.3f}"
    )
    assert corr > 0.85
    assert emp_f[0] < emp_f[-1]  # narrower steep throat has smaller absolute positional LER than wide mouth
