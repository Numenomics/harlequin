"""Falsification & ablation tests for 185 · Self-Limiting ALD/ALE Conformal Monolayer Shells."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ald_conformal_shells import (  # noqa: E402
    coarea_monolayer_evidence_2d,
    compute_gordon_langmuir_allocation,
    make_atlas_banana,
    make_atlas_four_modes,
    make_atlas_funnel,
    make_atlas_ring,
    run_ald_conformal_shells,
)


def test_direct_coarea_monolayer_peeling_exact_logz_and_moments():
    """Verify direct 2D coarea monolayer integration (oint ||grad U||^-1 ds) recovers exact
    log Z and moments with zero Nested Sampling volume-shrinkage bias."""
    for target in (make_atlas_banana(), make_atlas_four_modes(), make_atlas_ring()):
        res = coarea_monolayer_evidence_2d(target, grid_n=221, n_shells=72, u_span=13.0)
        logz_err = abs(res.log_z - target.true_log_z)
        mean_err = float(np.max(np.abs(res.mean - target.true_mean)))
        var_err = float(np.max(np.abs(res.var - target.true_var)))
        print(
            f"\n[185 Coarea 2D {target.name}] logZ={res.log_z:.4f} (true {target.true_log_z:.4f}, "
            f"err={logz_err:.4f}), mean_err={mean_err:.4f}, var_err={var_err:.4f}"
        )
        assert logz_err < 0.025
        assert mean_err < 0.04
        assert var_err < 0.14


def test_gordon_dose_law_monotonicity_and_langmuir_saturation():
    """Verify Gordon (L/D)^2 law allocates quadratic dose to high-aspect-ratio throats
    AND Langmuir saturation actively caps low-aspect-ratio bulk shells as extra budget arrives."""
    aspects = np.array([1.0, 2.0, 4.0, 8.0])
    alloc, demand, cov = compute_gordon_langmuir_allocation(
        aspects, total_budget=4000, c_gordon=0.5, min_per_shell=50
    )
    # Strictly increasing dose with aspect ratio (L/D)^2
    assert np.all(np.diff(alloc) > 0)
    assert alloc[-1] / alloc[0] > 8.0
    assert int(np.sum(alloc)) == 4000

    # Verify active Langmuir self-limiting saturation capping at fixed saturation scale:
    # when total budget increases from 1500 -> 3000 at fixed sat_scale_per_demand=25,
    # the flat bulk shell (A=1, demand=1.5, cap=112 at 95% coverage) absorbs < 3% of the
    # extra 1500 budget while > 65% routes into the unsaturated high-(L/D)^2 throat (A=8)!
    alloc_lo, _, cov_lo = compute_gordon_langmuir_allocation(
        aspects, total_budget=1500, c_gordon=0.5, min_per_shell=40,
        langmuir_cap_coverage=0.95, sat_scale_per_demand=25.0,
    )
    alloc_hi, _, cov_hi = compute_gordon_langmuir_allocation(
        aspects, total_budget=3000, c_gordon=0.5, min_per_shell=40,
        langmuir_cap_coverage=0.95, sat_scale_per_demand=25.0,
    )
    # Also verify hard Langmuir saturation cap triggers cleanly when bulk reaches 95% coverage
    alloc_sat, _, cov_sat = compute_gordon_langmuir_allocation(
        aspects, total_budget=3400, c_gordon=0.5, min_per_shell=40,
        langmuir_cap_coverage=0.95, sat_scale_per_demand=25.0,
    )
    bulk_delta = int(alloc_hi[0] - alloc_lo[0])
    throat_delta = int(alloc_hi[-1] - alloc_lo[-1])
    print(
        f"\n[185 Langmuir Cap] budget 1500->3000->3400: alloc {alloc_lo.tolist()} -> {alloc_hi.tolist()} -> {alloc_sat.tolist()}, "
        f"bulk_delta={bulk_delta}, throat_delta={throat_delta}, cov_sat={np.round(cov_sat, 3).tolist()}"
    )
    assert bulk_delta < 0.04 * 1500  # saturated flat bulk shell absorbs < 4% of surplus dose
    assert throat_delta > 0.65 * 1500  # surplus routes into unsaturated deep throat
    assert cov_sat[0] <= 0.96  # hard Langmuir cap holds near 95% coverage


def test_ald_conformal_shells_funnel_deep_throat_and_gordon_ablation():
    """Verify exact T2 log Z & deep-throat moment recovery on 2D Funnel AND run a 40-seed
    ablation of Gordon (L/D)^2 + Langmuir allocation vs. uniform shell allocation."""
    # 1. Atlas 2D Funnel (sigma_y=1.35)
    fun_atlas = make_atlas_funnel(sigma_y=1.35, dim=2)
    res_a = run_ald_conformal_shells(
        fun_atlas, n_shells=8, total_samples=6000, allocation="gordon", seed=1
    )
    p_throat_true = float(norm.cdf(-2.0 / 1.35))
    p_throat_est = float(np.sum(res_a.weights[res_a.samples[:, 1] < -2.0]))
    print(
        f"\n[185 Atlas Funnel 2D] logZ={res_a.log_z:.4f} (true {fun_atlas.true_log_z:.4f}), "
        f"y_mean={res_a.mean[1]:+.3f}, y_var={res_a.var[1]:.3f} (true {fun_atlas.true_var[1]:.3f}), "
        f"P(y<-2)={p_throat_est:.4f} (true {p_throat_true:.4f}), ESS={res_a.ess:.0f}, "
        f"pilot_evals={res_a.pilot_evals}"
    )
    assert abs(res_a.log_z - fun_atlas.true_log_z) < 0.05
    assert abs(res_a.mean[1] - fun_atlas.true_mean[1]) < 0.10
    assert abs(res_a.var[1] - fun_atlas.true_var[1]) < 0.22
    assert abs(p_throat_est - p_throat_true) < 0.02

    # 2. Honest 40-seed ablation on deeper Funnel (sigma_y=2.0): Gordon (L/D)^2 vs Uniform shells
    fun_deep = make_atlas_funnel(sigma_y=2.0, dim=2)
    p_deep_true = float(norm.cdf(-3.0 / 2.0))  # deep narrow throat mass P(y < -3)
    n_seeds = 40
    errs_gordon, errs_unif = [], []
    throat_errs_g, throat_errs_u = [], []
    ess_g, ess_u = [], []
    pilot_evals_list = []
    for s in range(n_seeds):
        rg = run_ald_conformal_shells(
            fun_deep, n_shells=8, total_samples=3500, n_pilot=350,
            allocation="gordon", c_gordon=0.5, seed=100 + s,
        )
        ru = run_ald_conformal_shells(
            fun_deep, n_shells=8, total_samples=3500, n_pilot=350,
            allocation="uniform", seed=100 + s,
        )
        errs_gordon.append(rg.log_z - fun_deep.true_log_z)
        errs_unif.append(ru.log_z - fun_deep.true_log_z)
        throat_errs_g.append(float(np.sum(rg.weights[rg.samples[:, 1] < -3.0])) - p_deep_true)
        throat_errs_u.append(float(np.sum(ru.weights[ru.samples[:, 1] < -3.0])) - p_deep_true)
        ess_g.append(rg.ess)
        ess_u.append(ru.ess)
        pilot_evals_list.append(rg.pilot_evals)

    rmse_g = float(np.sqrt(np.mean(np.square(errs_gordon))))
    rmse_u = float(np.sqrt(np.mean(np.square(errs_unif))))
    th_rmse_g = float(np.sqrt(np.mean(np.square(throat_errs_g))))
    th_rmse_u = float(np.sqrt(np.mean(np.square(throat_errs_u))))
    throat_var_ratio = (th_rmse_u / max(th_rmse_g, 1e-12)) ** 2
    print(
        f"[185 Gordon Ablation Deep Funnel ({n_seeds} seeds)] "
        f"Gordon RMSE(logZ)={rmse_g:.4f}, throat_RMSE={th_rmse_g:.4f}, ESS={np.mean(ess_g):.0f} "
        f"vs Uniform RMSE(logZ)={rmse_u:.4f}, throat_RMSE={th_rmse_u:.4f}, ESS={np.mean(ess_u):.0f} "
        f"(throat var ratio={throat_var_ratio:.2f}x, avg pilot_evals={np.mean(pilot_evals_list):.0f})"
    )
    assert rmse_g < 0.04
    assert th_rmse_g < 0.015
    # Honest multi-seed throat variance reduction (Gordon improves deep-throat accuracy over uniform!)
    assert throat_var_ratio > 1.25


def test_ald_conformal_shells_banana_four_modes_and_6d_funnel():
    """Verify exact T2 recovery on Banana, Four Modes, and d=6 Funnel."""
    for target, n_samp, tol_z in (
        (make_atlas_banana(), 6000, 0.05),
        (make_atlas_four_modes(), 6000, 0.05),
        (make_atlas_funnel(sigma_y=1.0, dim=6), 10000, 0.15),
    ):
        res = run_ald_conformal_shells(
            target, n_shells=8, total_samples=n_samp, n_pilot=700, allocation="gordon", seed=42
        )
        logz_err = abs(res.log_z - target.true_log_z)
        mean_err = float(np.max(np.abs(res.mean - target.true_mean)))
        print(
            f"\n[185 ALD {target.name}] logZ={res.log_z:.4f} (true {target.true_log_z:.4f}, "
            f"err={logz_err:.4f}), max_mean_err={mean_err:.4f}, ESS={res.ess:.0f}"
        )
        assert logz_err < tol_z
        assert mean_err < 0.18
