"""Tests for 172 · MAD-Path: Metropolis-Adjusted Diffusion Path MCMC."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mad_path import (  # noqa: E402
    MADPathConfig,
    MADPathSampler,
    TweedieMCScoreOracle,
    banana_log_prob,
    banana_log_prob_batch,
    empirical_power_tempered_weights,
    make_asymmetric_four_modes,
    make_gmm_6d,
    ring_log_prob_batch,
)


def test_diffusion_preserves_mode_weights_where_power_tempering_fails():
    """Gaussian convolution preserves asymmetric-width mode weights; pi^beta collapses narrow modes."""
    gmm = make_asymmetric_four_modes()
    beta = 0.20

    # Analytic and Monte-Carlo empirical power-tempered weights at beta=0.20
    pw_analytic = gmm.power_tempered_mode_weights(beta)
    pw_emp = empirical_power_tempered_weights(gmm, beta=beta, n_mc=60_000, seed=7)
    assert np.allclose(pw_analytic, pw_emp, atol=0.015)

    # Narrow modes (indices 0 and 3, std=0.22) collapse under pi^beta
    narrow_share_power = pw_analytic[0] + pw_analytic[3]
    wide_share_power = pw_analytic[1] + pw_analytic[2]
    assert narrow_share_power < 0.08, f"Expected narrow collapse, got {narrow_share_power:.4f}"
    assert wide_share_power > 0.92

    # Diffusion path marginals preserve exact [0.25, 0.25, 0.25, 0.25] at every sigma
    for sigma in (0.1, 0.5, 2.0, 5.0):
        dw = gmm.diffusion_mode_weights(sigma)
        assert np.allclose(dw, gmm.weights, atol=1e-15)
        # Also check exact convolved score against finite differences of convolved_log_prob
        x = np.array([1.2, -0.7])
        eps = 1e-6
        fd = np.zeros(2)
        for j in range(2):
            e = np.zeros(2)
            e[j] = eps
            fd[j] = (
                gmm.convolved_log_prob(x + e, sigma)
                - gmm.convolved_log_prob(x - e, sigma)
            ) / (2.0 * eps)
        assert np.allclose(gmm.convolved_score(x, sigma), fd, atol=1e-6)


def test_path_mh_cancels_corrupted_score_bias():
    """T2 exactness: deliberately biased score oracle produces ZERO bias in target moments."""
    mu_true = np.array([1.5, -0.8])
    var_true = np.array([0.4, 1.8])

    def log_prob(x: np.ndarray) -> float:
        return float(-0.5 * np.sum((x - mu_true) ** 2 / var_true))

    # Deliberately wrong & biased score oracle (wrong scale + constant drift bias!)
    def corrupted_score(x: np.ndarray, sigma: float) -> np.ndarray:
        exact_s = -(x - mu_true) / (var_true + sigma**2)
        return 0.60 * exact_s + np.array([0.30, -0.25])

    sampler = MADPathSampler(
        log_prob=log_prob,
        score_fn=corrupted_score,
        dim=2,
        cfg=MADPathConfig(
            sigma_min=0.25,
            sigma_max=2.5,
            n_levels=6,
            p_regen=0.5,
            rw_scale_frac=0.7,
        ),
        ref_mean=mu_true,
    )
    # Pool 6 independent chains to tighten Monte Carlo SE on the deliberately bad oracle
    chunks = []
    accs = []
    for seed in range(6):
        r = sampler.sample(n_samples=3500, burn_in=400, x_init=mu_true, seed=seed)
        chunks.append(r.samples)
        accs.append(r.accept_rate)
    all_samples = np.vstack(chunks)
    mean_est = all_samples.mean(axis=0)
    var_est = all_samples.var(axis=0)
    mean_acc = float(np.mean(accs))

    print(
        f"\n[172 corrupted-score] acc={mean_acc:.3f} "
        f"mean={np.round(mean_est, 3)} (true {mu_true}) "
        f"var={np.round(var_est, 3)} (true {var_true})"
    )
    assert mean_acc > 0.20
    assert np.allclose(mean_est, mu_true, atol=0.10)
    assert np.allclose(var_est, var_true, atol=0.15)


def test_asymmetric_four_modes_analytic_and_tweedie():
    """Exact relative mode-weight recovery on 5x-asymmetric Four Modes."""
    gmm = make_asymmetric_four_modes()

    # 1. Analytic convolved score
    sampler_analytic = MADPathSampler(
        log_prob=gmm.log_prob,
        score_fn=gmm.convolved_score,
        dim=2,
        cfg=MADPathConfig(
            sigma_min=0.15,
            sigma_max=5.5,
            n_levels=14,
            p_regen=0.6,
            rw_scale_frac=0.7,
        ),
    )
    res_a = sampler_analytic.sample(
        n_samples=5000, burn_in=400, x_init=np.array([-3.5, -3.5]), seed=42
    )
    assign_a = gmm.mode_assignments(res_a.samples)
    emp_a = np.bincount(assign_a, minlength=4) / len(assign_a)
    tv_a = 0.5 * float(np.sum(np.abs(emp_a - gmm.weights)))
    switches_a = int(np.sum(assign_a[1:] != assign_a[:-1]))

    print(
        f"\n[172 FourModes analytic] weights={np.round(emp_a, 4)} TV={tv_a:.4f} "
        f"acc={res_a.accept_rate:.3f} regen_acc={res_a.regen_accept_rate:.3f} "
        f"switches={switches_a}"
    )
    assert tv_a < 0.045
    assert switches_a > 500
    assert res_a.regen_accept_rate > 0.25

    # 2. Black-box deterministic Tweedie MC score oracle
    tweedie = TweedieMCScoreOracle(gmm.log_prob_batch, dim=2, n_pairs=48, seed=172)
    sampler_mc = MADPathSampler(
        log_prob=gmm.log_prob,
        score_fn=tweedie,
        dim=2,
        cfg=MADPathConfig(
            sigma_min=0.18,
            sigma_max=5.5,
            n_levels=10,
            p_regen=0.55,
            rw_scale_frac=0.7,
        ),
    )
    res_mc = sampler_mc.sample(
        n_samples=4000, burn_in=350, x_init=np.array([3.5, -3.5]), seed=43
    )
    assign_mc = gmm.mode_assignments(res_mc.samples)
    emp_mc = np.bincount(assign_mc, minlength=4) / len(assign_mc)
    tv_mc = 0.5 * float(np.sum(np.abs(emp_mc - gmm.weights)))
    switches_mc = int(np.sum(assign_mc[1:] != assign_mc[:-1]))

    print(
        f"[172 FourModes Tweedie-MC] weights={np.round(emp_mc, 4)} TV={tv_mc:.4f} "
        f"acc={res_mc.accept_rate:.3f} switches={switches_mc}"
    )
    assert tv_mc < 0.06
    assert switches_mc > 250


def test_banana_and_ring_blackbox_tweedie():
    """Exact moment recovery on 2D Banana and 2D Ring using black-box Tweedie oracle."""
    # Banana: E[x0]=0, Var(x0)=1, E[x1]=0, Var(x1)=1.5
    tweedie_b = TweedieMCScoreOracle(banana_log_prob_batch, dim=2, n_pairs=48, seed=173)
    sampler_b = MADPathSampler(
        log_prob=banana_log_prob,
        score_fn=tweedie_b,
        dim=2,
        cfg=MADPathConfig(
            sigma_min=0.22,
            sigma_max=3.2,
            n_levels=10,
            p_regen=0.45,
            rw_scale_frac=0.75,
        ),
    )
    res_b = sampler_b.sample(n_samples=4500, burn_in=400, x_init=np.zeros(2), seed=19)
    mean_b = res_b.samples.mean(axis=0)
    var_b = res_b.samples.var(axis=0)
    print(
        f"\n[172 Banana] acc={res_b.accept_rate:.3f} "
        f"mean={np.round(mean_b, 3)} (true [0, 0]) "
        f"var={np.round(var_b, 3)} (true [1.0, 1.5])"
    )
    assert res_b.accept_rate > 0.25
    assert np.allclose(mean_b, [0.0, 0.0], atol=0.12)
    assert np.allclose(var_b, [1.0, 1.5], atol=0.20)

    # Ring: radius=3.0, width=0.35 -> E[r] approx 3.04, E[x]=0, uniform angle
    tweedie_r = TweedieMCScoreOracle(ring_log_prob_batch, dim=2, n_pairs=32, seed=174)
    sampler_r = MADPathSampler(
        log_prob=lambda x: float(ring_log_prob_batch(x[None, :])[0]),
        score_fn=tweedie_r,
        dim=2,
        cfg=MADPathConfig(
            sigma_min=0.20,
            sigma_max=4.0,
            n_levels=9,
            p_regen=0.5,
            rw_scale_frac=0.7,
        ),
    )
    res_r = sampler_r.sample(
        n_samples=3000, burn_in=300, x_init=np.array([3.0, 0.0]), seed=23
    )
    radii = np.linalg.norm(res_r.samples, axis=1)
    angles = np.arctan2(res_r.samples[:, 1], res_r.samples[:, 0])
    # Circular resultant length R_bar should be small for uniform angle
    r_bar = float(np.abs(np.mean(np.exp(1j * angles))))
    print(
        f"[172 Ring] acc={res_r.accept_rate:.3f} mean_r={radii.mean():.3f} "
        f"std_r={radii.std():.3f} mean_x={np.round(res_r.samples.mean(0), 3)} R_bar={r_bar:.3f}"
    )
    assert abs(radii.mean() - 3.04) < 0.08
    assert abs(radii.std() - 0.35) < 0.06
    assert r_bar < 0.12


def test_gmm_6d_sanity():
    """d = 6 sanity test: asymmetric-width 4-mode GMM in 6D."""
    gmm6 = make_gmm_6d()
    sampler6 = MADPathSampler(
        log_prob=gmm6.log_prob,
        score_fn=gmm6.convolved_score,
        dim=6,
        cfg=MADPathConfig(
            sigma_min=0.25,
            sigma_max=5.0,
            n_levels=16,
            p_regen=0.6,
            rw_scale_frac=0.6,
        ),
    )
    res6 = sampler6.sample(
        n_samples=4500, burn_in=400, x_init=gmm6.means[0], seed=106
    )
    assign = gmm6.mode_assignments(res6.samples)
    emp = np.bincount(assign, minlength=4) / len(assign)
    tv = 0.5 * float(np.sum(np.abs(emp - gmm6.weights)))
    # Check extra 4 dimensions have zero mean and expected marginal variance
    # Var(x_j) = sum_k w_k * std_k^2 for j >= 2
    true_var_extra = float(np.sum(gmm6.weights * gmm6.stds**2))
    emp_var_extra = float(np.mean(res6.samples[:, 2:].var(axis=0)))
    print(
        f"\n[172 GMM-6D] weights={np.round(emp, 4)} (true {gmm6.weights.tolist()}) "
        f"TV={tv:.4f} acc={res6.accept_rate:.3f} extra_var={emp_var_extra:.3f} (true {true_var_extra:.3f})"
    )
    assert tv < 0.055
    assert abs(emp_var_extra - true_var_extra) < 0.08
