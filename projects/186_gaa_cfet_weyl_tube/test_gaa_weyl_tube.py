"""Falsification & benchmark tests for 186 · GAA Surround-Gate / CFET Weyl Tube."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import kstest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gaa_weyl_tube import (  # noqa: E402
    BishopWeylTube,
    _slice_1d,
    make_atlas_banana,
    make_cfet_double_sheet_2d,
    make_curved_banana_nd,
    make_funnel_nd,
    run_cartesian_hmc_baseline,
    run_gaa_cfet_tube_mcmc,
    tune_cartesian_hmc_baseline,
)


def _fd_jacobian_det(tube: BishopWeylTube, t: float, z: np.ndarray, h: float = 1e-4) -> float:
    """4th-order central finite-difference Jacobian determinant (O(h^4) truncation, ~1e-12 roundoff)."""
    d = tube.dim
    J = np.empty((d, d), dtype=np.float64)
    # Column 0: dPhi / dt via 4th-order central difference
    J[:, 0] = (
        tube.forward_x(t - 2.0 * h, z)
        - 8.0 * tube.forward_x(t - h, z)
        + 8.0 * tube.forward_x(t + h, z)
        - tube.forward_x(t + 2.0 * h, z)
    ) / (12.0 * h)
    # Columns 1..d-1: dPhi / dz_j
    for j in range(d - 1):
        e = np.zeros(d - 1, dtype=np.float64)
        e[j] = h
        J[:, j + 1] = (tube.forward_x(t, z + e) - tube.forward_x(t, z - e)) / (2.0 * h)
    return abs(float(np.linalg.det(J)))


def test_weyl_tube_jacobian_matches_fd_to_1e_10_in_2d_and_8d():
    """Verify exact Weyl tube Jacobian v(t)*s(t)^{d-1}*|1 - <r, kappa(t)>| matches
    central finite differences to < 1e-10 in BOTH d=2 AND d=8 (with DOP853 Bishop frame!)."""
    # 1. 2D Banana parabolic spine
    b = 0.45
    tube_2d = BishopWeylTube(
        dim=2, t_min=-6.0, t_max=6.0,
        gamma_fn=lambda t: np.array([t, b * (t * t - 1.0)]),
        dgamma_fn=lambda t: np.array([1.0, 2.0 * b * t]),
        d2gamma_fn=lambda t: np.array([0.0, 2.0 * b]),
    )
    for t_val, z_val in [(-1.8, [0.35]), (0.0, [-0.4]), (2.3, [0.25])]:
        _, jac_exact = tube_2d.forward(t_val, np.array(z_val))
        jac_fd = _fd_jacobian_det(tube_2d, t_val, np.array(z_val))
        err = abs(jac_exact - jac_fd) / max(jac_exact, 1e-12)
        assert err < 1e-10, f"2D Weyl Jacobian rel err {err:.2e}"

    # 2. 8D genuinely curved 3D+/8D spine with smooth radial modulation s(t) = exp(0.15*t)
    d = 8
    amps = np.array([0.35 * ((-1.0) ** j) / (1.0 + 0.2 * j) for j in range(d - 2)])
    freqs = np.array([0.65 + 0.12 * j for j in range(d - 2)])

    def g8(t: float) -> np.ndarray:
        return np.concatenate([[t, 0.35 * (t * t - 2.25)], amps * np.sin(freqs * t)])

    def dg8(t: float) -> np.ndarray:
        return np.concatenate([[1.0, 0.70 * t], amps * freqs * np.cos(freqs * t)])

    def d2g8(t: float) -> np.ndarray:
        return np.concatenate([[0.0, 0.70], -amps * (freqs**2) * np.sin(freqs * t)])

    tube_8d = BishopWeylTube(
        dim=d, t_min=-5.0, t_max=5.0,
        gamma_fn=g8, dgamma_fn=dg8, d2gamma_fn=d2g8,
        radial_scale_fn=lambda t: float(np.exp(0.15 * t)),
    )
    rng = np.random.default_rng(7)
    max_rel_err = 0.0
    max_orth_err = 0.0
    for t_val in (-2.1, -0.5, 0.8, 2.4):
        _, T, N, _ = tube_8d.frame_and_curvature(t_val)
        Q = np.column_stack([T, N])
        max_orth_err = max(max_orth_err, float(np.max(np.abs(Q.T @ Q - np.eye(d)))))
        z = rng.normal(scale=0.12, size=d - 1)
        _, jac_exact = tube_8d.forward(t_val, z)
        jac_fd = _fd_jacobian_det(tube_8d, t_val, z)
        rel_err = abs(jac_exact - jac_fd) / max(jac_exact, 1e-12)
        max_rel_err = max(max_rel_err, rel_err)

    print(f"\n[186 Weyl 8D] max Bishop frame orth err={max_orth_err:.2e}, max FD Jacobian rel err={max_rel_err:.2e}")
    assert max_orth_err < 1e-11
    assert max_rel_err < 1e-10


def test_slice_1d_boundary_invariance_ks():
    """Regression test: _slice_1d preserves exact invariance on a density touching the lower
    bound lo=0.0 (TruncatedExp(1) on [0, 5]), passing Kolmogorov-Smirnov test p > 0.01."""
    rng = np.random.default_rng(12345)
    lo, hi = 0.0, 5.0
    z_norm = 1.0 - float(np.exp(-hi))

    def log_f(x: float) -> float:
        if x < lo or x > hi:
            return -np.inf
        return -x

    def cdf_true(x: np.ndarray) -> np.ndarray:
        return (1.0 - np.exp(-np.clip(x, lo, hi))) / z_norm

    # Thin by 4 steps to obtain nearly independent draws for exact KS p-value calibration
    x = 0.5
    for _ in range(400):
        x = _slice_1d(x, log_f, lo, hi, width=1.5, rng=rng)
    draws = np.empty(4000, dtype=np.float64)
    for i in range(4000):
        for _ in range(4):
            x = _slice_1d(x, log_f, lo, hi, width=1.5, rng=rng)
        draws[i] = x

    stat, pval = kstest(draws, cdf_true)
    true_mean = (1.0 - (1.0 + hi) * np.exp(-hi)) / z_norm
    print(
        f"\n[186 Slice Boundary KS] mean={np.mean(draws):.4f} (true {true_mean:.4f}), "
        f"KS stat={stat:.4f}, p={pval:.4f}"
    )
    assert pval > 0.01
    assert abs(float(np.mean(draws)) - true_mean) < 0.04


def test_gaa_tube_banana_2d_exact_recovery_and_acf_drop():
    """Verify exact Banana 2D recovery (spline knots on true ridge) vs fairly tuned
    longer-trajectory Cartesian HMC, reporting BOTH per-sample ESS and ESS per target eval."""
    target = make_atlas_banana()
    t_knots = np.linspace(-6.5, 6.5, 27)
    pts_knots = np.column_stack([t_knots, 0.45 * (t_knots**2 - 1.0)])
    tube = BishopWeylTube.from_spline_knots(t_knots, pts_knots)

    # Fairly tune Cartesian HMC across (step_size, n_steps) including longer trajectories
    best_eps, best_L = tune_cartesian_hmc_baseline(
        target, x_init=np.array([-2.0, 1.35]),
        step_sizes=[0.12, 0.16, 0.20, 0.24], n_steps_list=[10, 20, 30],
        n_samples=1000, n_warmup=250, seed=101,
    )

    res = run_gaa_cfet_tube_mcmc(
        target, [tube], x_init=np.array([-2.0, 1.35]),
        n_samples=3600, n_warmup=300, t_slice_width=3.5, z_step_scale=0.65,
        ambient_step_scale=0.35, n_z_steps=3, seed=1,
    )
    hmc_s, hmc_ess, hmc_acf, hmc_grads, hmc_acc = run_cartesian_hmc_baseline(
        target, x_init=np.array([-2.0, 1.35]),
        n_samples=3600, n_warmup=300, step_size=best_eps, n_steps=best_L, seed=1,
    )
    hmc_epg = float(np.min(hmc_ess)) / max(hmc_grads, 1)

    mean_err = np.abs(np.mean(res.samples, axis=0) - target.true_mean)
    var_err = np.abs(np.var(res.samples, axis=0) - target.true_var)
    print(
        f"\n[186 Banana 2D] tube_frac={res.tube_fraction:.3f}, mean_err={mean_err.round(3)}, "
        f"var_err={var_err.round(3)}, lag1_acf GAA={res.lag1_acf.round(3)} vs tuned_HMC({best_eps},L={best_L})={hmc_acf.round(3)}, "
        f"minESS GAA={np.min(res.ess_per_dim):.0f} vs HMC={np.min(hmc_ess):.0f}, "
        f"ESS/eval GAA={res.ess_per_eval:.4f} ({res.n_target_evals} lp) vs HMC={hmc_epg:.4f} ({hmc_grads} grad)"
    )
    assert np.all(mean_err < 0.12)
    assert var_err[0] < 0.25 and var_err[1] < 0.50
    assert float(np.abs(res.lag1_acf[0])) < 0.15 and float(np.abs(res.lag1_acf[1])) < 0.50
    assert res.ess_per_eval > hmc_epg * 1.5


def test_gaa_tube_funnel_2d_and_8d_and_curved_8d():
    """Verify exact recovery on 2D Funnel, 8D Funnel, and 8D curved nanosheet tube."""
    # 1. 2D Funnel with GAA gate-modulated radial sheath s(t) = exp(0.5 * t)
    fun2 = make_funnel_nd(dim=2, sigma_y=1.35)
    tube_f2 = BishopWeylTube(
        dim=2, t_min=-7.0, t_max=7.0,
        gamma_fn=lambda t: np.array([0.0, t]),
        dgamma_fn=lambda t: np.array([0.0, 1.0]),
        d2gamma_fn=lambda t: np.array([0.0, 0.0]),
        reach=15.0,
        radial_scale_fn=lambda t: float(np.exp(0.5 * t)),
    )
    res_f2 = run_gaa_cfet_tube_mcmc(
        fun2, [tube_f2], x_init=np.array([0.5, 0.5]),
        n_samples=2500, n_warmup=300, t_slice_width=3.0, z_step_scale=0.9,
        ambient_step_scale=0.4, seed=2,
    )
    print(
        f"\n[186 Funnel 2D] y_mean={np.mean(res_f2.samples[:,1]):+.3f}, "
        f"y_var={np.var(res_f2.samples[:,1]):.3f} (true {fun2.true_var[1]:.3f}), "
        f"lag1_acf={res_f2.lag1_acf.round(3)}, ESS={res_f2.ess_per_dim.round(0)}"
    )
    assert abs(np.mean(res_f2.samples[:, 1]) - fun2.true_mean[1]) < 0.12
    assert abs(np.var(res_f2.samples[:, 1]) - fun2.true_var[1]) < 0.22
    assert abs(res_f2.lag1_acf[1]) < 0.20

    # 2. 8D Funnel with GAA gate-modulated 360° sheath s(t) = exp(0.5 * t)
    fun8 = make_funnel_nd(dim=8, sigma_y=1.2)
    e_last = np.zeros(8)
    e_last[-1] = 1.0
    tube_f8 = BishopWeylTube(
        dim=8, t_min=-6.5, t_max=6.5,
        gamma_fn=lambda t: t * e_last,
        dgamma_fn=lambda t: e_last,
        d2gamma_fn=lambda t: np.zeros(8),
        reach=18.0,
        radial_scale_fn=lambda t: float(np.exp(0.5 * t)),
    )
    res_f8 = run_gaa_cfet_tube_mcmc(
        fun8, [tube_f8], x_init=np.zeros(8),
        n_samples=2500, n_warmup=300, t_slice_width=2.8, z_step_scale=0.55,
        ambient_step_scale=0.25, n_z_steps=3, seed=3,
    )
    print(
        f"[186 Funnel 8D] y_mean={np.mean(res_f8.samples[:,-1]):+.3f}, "
        f"y_var={np.var(res_f8.samples[:,-1]):.3f} (true {fun8.true_var[-1]:.3f}), "
        f"lag1_acf_y={res_f8.lag1_acf[-1]:.3f}, ESS_y={res_f8.ess_per_dim[-1]:.0f}"
    )
    assert abs(np.mean(res_f8.samples[:, -1]) - fun8.true_mean[-1]) < 0.14
    assert abs(np.var(res_f8.samples[:, -1]) - fun8.true_var[-1]) < 0.25
    assert abs(res_f8.lag1_acf[-1]) < 0.25

    # 3. 8D curved nanosheet tube vs Cartesian HMC
    c8 = make_curved_banana_nd(dim=8, sigma_t=1.5, sigma_r=0.25, bend=0.35)
    amps = np.array([0.35 * ((-1.0) ** j) / (1.0 + 0.2 * j) for j in range(6)])
    freqs = np.array([0.65 + 0.12 * j for j in range(6)])
    tube_c8 = BishopWeylTube(
        dim=8, t_min=-6.5, t_max=6.5,
        gamma_fn=lambda t: np.concatenate([[t, 0.35 * (t * t - 2.25)], amps * np.sin(freqs * t)]),
        dgamma_fn=lambda t: np.concatenate([[1.0, 0.70 * t], amps * freqs * np.cos(freqs * t)]),
        d2gamma_fn=lambda t: np.concatenate([[0.0, 0.70], -amps * (freqs**2) * np.sin(freqs * t)]),
    )
    x0 = np.concatenate([[1.0, 0.35 * (1.0 - 2.25)], amps * np.sin(freqs * 1.0)])
    res_c8 = run_gaa_cfet_tube_mcmc(
        c8, [tube_c8], x_init=x0,
        n_samples=2000, n_warmup=300, t_slice_width=3.5, z_step_scale=0.22,
        ambient_step_scale=0.15, n_z_steps=3, seed=4,
    )
    best_eps8, best_L8 = tune_cartesian_hmc_baseline(
        c8, x_init=x0,
        step_sizes=[0.10, 0.14, 0.18], n_steps_list=[10, 20, 30],
        n_samples=800, n_warmup=200, seed=102,
    )
    _, hmc_ess8, hmc_acf8, hmc_grads8, _ = run_cartesian_hmc_baseline(
        c8, x_init=x0, n_samples=2000, n_warmup=300, step_size=best_eps8, n_steps=best_L8, seed=4
    )
    hmc_epg8 = float(hmc_ess8[0]) / max(hmc_grads8, 1)
    gaa_epg8 = float(res_c8.ess_per_dim[0]) / max(res_c8.n_target_evals, 1)
    mean_err8 = float(np.max(np.abs(np.mean(res_c8.samples, axis=0) - c8.true_mean)))
    var_x0_err = abs(float(np.var(res_c8.samples[:, 0])) - c8.true_var[0])
    print(
        f"[186 Curved 8D] tube_frac={res_c8.tube_fraction:.3f}, max_mean_err={mean_err8:.3f}, "
        f"var_x0={np.var(res_c8.samples[:,0]):.3f} (true {c8.true_var[0]:.3f}), "
        f"acf_x0 GAA={res_c8.lag1_acf[0]:.3f} vs tuned_HMC({best_eps8},L={best_L8})={hmc_acf8[0]:.3f}, "
        f"ESS_x0 GAA={res_c8.ess_per_dim[0]:.0f} vs HMC={hmc_ess8[0]:.0f}, "
        f"ESS_x0/eval GAA={gaa_epg8:.4f} ({res_c8.n_target_evals} lp) vs HMC={hmc_epg8:.4f} ({hmc_grads8} grad)"
    )
    assert mean_err8 < 0.16 and var_x0_err < 0.35
    assert abs(res_c8.lag1_acf[0]) < 0.25
    assert gaa_epg8 > hmc_epg8 * 1.5


def test_cfet_cross_sheet_swap_exact_mode_balance():
    """Verify CFET involutive cross-sheet swaps recover exact 65/35 weights across disconnected curved sheets."""
    target = make_cfet_double_sheet_2d(sep=2.6, sx=1.4, sy=0.28, bend=0.35, w_top=0.65)
    t_top = BishopWeylTube(
        dim=2, t_min=-6.0, t_max=6.0,
        gamma_fn=lambda t: np.array([t, 1.3 + 0.35 * (t * t - 1.0)]),
        dgamma_fn=lambda t: np.array([1.0, 0.70 * t]),
        d2gamma_fn=lambda t: np.array([0.0, 0.70]),
        reach=1.1,
    )
    t_bot = BishopWeylTube(
        dim=2, t_min=-6.0, t_max=6.0,
        gamma_fn=lambda t: np.array([t, -1.3 - 0.35 * (t * t - 1.0)]),
        dgamma_fn=lambda t: np.array([1.0, -0.70 * t]),
        d2gamma_fn=lambda t: np.array([0.0, -0.70]),
        reach=1.1,
    )
    # Start strictly on the lighter bottom sheet; CFET cross-sheet swaps should recover exact 65% top share!
    res = run_gaa_cfet_tube_mcmc(
        target, [t_top, t_bot], x_init=np.array([0.0, -0.95]),
        n_samples=3000, n_warmup=300, t_slice_width=3.0, z_step_scale=0.30,
        ambient_step_scale=0.25, seed=5,
    )
    top_share = float(np.mean(res.samples[:, 1] > 0.0))
    mean_err = float(np.max(np.abs(np.mean(res.samples, axis=0) - target.true_mean)))
    print(
        f"\n[186 CFET Double Sheet] top_share={top_share:.3f} (true 0.650), "
        f"swap_acc={res.cfet_swap_accept_rate:.3f}, mean_err={mean_err:.3f}"
    )
    assert abs(top_share - 0.65) < 0.04
    assert res.cfet_swap_accept_rate > 0.30
    assert mean_err < 0.15
