"""Verification & falsification tests for Kelvin-Mobius Kaleidoscope (#167)."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from kelvin_mobius_kaleidoscope import (  # noqa: E402
    InversionSphere,
    KaleidoscopeConfig,
    KelvinKaleidoscopeSampler,
    build_dictionary_from_modes,
    grad_log_prob_banana_2d,
    kelvin_invert,
    kelvin_jacobian_matrix,
    log_prob_banana_2d,
    log_prob_four_modes_2d,
    log_prob_funnel_nd,
    make_osculating_spheres,
    make_throat_mouth_spheres,
)


def test_exact_involution_d2_and_d8():
    """Verify iota(iota(x)) == x to < 1e-12 in d=2 and d=8."""
    rng = np.random.default_rng(7)
    for d in (2, 8):
        max_err = 0.0
        for _ in range(50):
            c = rng.normal(0.0, 2.0, size=d)
            R = float(rng.uniform(0.5, 5.0))
            x = rng.normal(0.0, 2.0, size=d)
            y, log_j1, ok1 = kelvin_invert(x, c, R)
            assert ok1
            x_back, log_j2, ok2 = kelvin_invert(y, c, R)
            assert ok2
            max_err = max(max_err, float(np.linalg.norm(x_back - x)))
            assert abs(log_j1 + log_j2) < 1e-12
        assert max_err < 1e-12, f"d={d} involution error {max_err}"


def test_finite_difference_jacobian_d2_and_d8():
    """Verify numerical FD Jacobian determinant matches (R / ||x - c||)^(2d) in d=2, 8."""
    rng = np.random.default_rng(11)
    eps = 1e-6
    for d in (2, 8):
        for _ in range(10):
            c = rng.normal(0.0, 1.5, size=d)
            R = float(rng.uniform(0.8, 3.5))
            x = c + rng.normal(0.0, 1.2, size=d)
            if np.linalg.norm(x - c) < 0.3:
                x = c + np.ones(d) * 0.7

            _, log_det_closed, ok = kelvin_invert(x, c, R)
            assert ok
            J_exact = kelvin_jacobian_matrix(x, c, R)
            J_fd = np.zeros((d, d))
            for j in range(d):
                dx = np.zeros(d)
                dx[j] = eps
                xp, _, _ = kelvin_invert(x + dx, c, R)
                xm, _, _ = kelvin_invert(x - dx, c, R)
                J_fd[:, j] = (xp - xm) / (2.0 * eps)

            assert np.max(np.abs(J_fd - J_exact)) < 1e-7
            _, log_det_fd = np.linalg.slogdet(J_fd)
            expected_log_det = 2.0 * d * np.log(R / np.linalg.norm(x - c))
            assert abs(log_det_closed - expected_log_det) < 1e-12
            assert abs(log_det_fd - expected_log_det) < 1e-6, (
                f"d={d}: FD log|det|={log_det_fd} vs exact={expected_log_det}"
            )


def test_four_modes_intermode_jumps_and_exact_weights():
    """Verify high inter-mode jump acceptance and exact mode weights on Atlas Four Modes."""
    centers = np.array([[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]])
    scales = np.array([0.42, 0.42, 0.42, 0.45])
    true_w = np.array([0.30, 0.25, 0.25, 0.20])

    spheres = build_dictionary_from_modes(centers, scales, iso_gamma=6.0)
    cfg = KaleidoscopeConfig(p_invert=0.35, local_kernel="rwm", rwm_scale=0.35)
    sampler = KelvinKaleidoscopeSampler(log_prob_four_modes_2d, dim=2, spheres=spheres, config=cfg)

    # Start trapped inside mode 0; pure local RWM with scale 0.35 cannot cross the chasm
    res = sampler.sample(np.array([-2.5, -2.2]), n_samples=8000, burn_in=500, seed=101)
    assert res.invert_accept_rate > 0.15, f"Low inter-mode invert accept: {res.invert_accept_rate}"

    dists = np.linalg.norm(res.samples[:, None, :] - centers[None, :, :], axis=-1)
    assignments = np.argmin(dists, axis=1)
    emp_w = np.bincount(assignments, minlength=4) / len(res.samples)
    n_switches = int(np.sum(assignments[1:] != assignments[:-1]))

    assert n_switches > 200, f"Expected frequent mode switches, got {n_switches}"
    assert np.max(np.abs(emp_w - true_w)) < 0.04, f"Emp weights {emp_w} vs true {true_w}"


def test_funnel_2d_throat_mouth_teleportation_and_moments():
    """Verify throat<->mouth conformal scale-matched jumps and exact moments on Atlas 2D Funnel."""
    spheres = make_throat_mouth_spheres(
        dim=2,
        axis=1,
        pairs=[(-2.2, 1.4), (-1.5, 1.5), (-0.8, 1.8), (-2.8, 0.8)],
    )
    cfg = KaleidoscopeConfig(p_invert=0.40, local_kernel="rwm", rwm_scale=0.55)
    sampler = KelvinKaleidoscopeSampler(
        lambda q: log_prob_funnel_nd(q, sig_y=1.35), dim=2, spheres=spheres, config=cfg
    )
    res = sampler.sample(np.array([0.0, 0.0]), n_samples=8000, burn_in=600, seed=202)

    assert res.invert_accept_rate > 0.10, f"Throat-mouth invert accept too low: {res.invert_accept_rate}"
    y = res.samples[:, 1]
    assert abs(float(np.mean(y))) < 0.12, f"Funnel E[y] = {np.mean(y)}"
    assert abs(float(np.std(y)) - 1.35) < 0.12, f"Funnel std[y] = {np.std(y)}"
    # Verify deep throat visits (y < -2.5)
    assert np.mean(y < -2.5) > 0.015


def test_banana_2d_osculating_kaleidoscope():
    """Verify exact moment recovery on Atlas 2D Banana with osculating spheres + HMC."""
    # Osculating spheres centered along the axis of symmetry of the banana bend
    spheres = make_osculating_spheres(
        centers=np.array([[0.0, 3.2], [0.0, 2.2], [0.0, -3.5], [4.5, 0.5], [-4.5, 0.5]]),
        radii=np.array([3.0, 2.2, 4.0, 4.6, 4.6]),
    )
    cfg = KaleidoscopeConfig(p_invert=0.30, local_kernel="hmc", hmc_step_size=0.09, hmc_n_steps=32)
    sampler = KelvinKaleidoscopeSampler(
        log_prob_banana_2d,
        dim=2,
        spheres=spheres,
        grad_log_prob=grad_log_prob_banana_2d,
        config=cfg,
    )
    res = sampler.sample(np.array([0.0, 0.0]), n_samples=8000, burn_in=500, seed=303)

    assert res.invert_accept_rate > 0.20
    mean = np.mean(res.samples, axis=0)
    var = np.var(res.samples, axis=0)
    assert abs(mean[0]) < 0.15
    assert abs(var[0] - 2.56) < 0.30
    assert abs(mean[1] - 0.702) < 0.15
    assert abs(var[1] - 2.7767) < 0.45


def test_funnel_8d_high_dim_sanity():
    """Verify conformal throat-mouth inversions work and preserve exactness in d=8 Funnel."""
    dim = 8
    sig_y = 1.2
    spheres = make_throat_mouth_spheres(
        dim=dim,
        axis=dim - 1,
        pairs=[(-1.8, 1.2), (-1.2, 1.4), (-2.2, 0.6)],
    )
    cfg = KaleidoscopeConfig(p_invert=0.35, local_kernel="rwm", rwm_scale=0.35)
    sampler = KelvinKaleidoscopeSampler(
        lambda q: log_prob_funnel_nd(q, sig_y=sig_y), dim=dim, spheres=spheres, config=cfg
    )
    res = sampler.sample(np.zeros(dim), n_samples=10000, burn_in=1000, seed=404)

    assert res.n_invert_accepted > 20, "Should accept conformal throat-mouth jumps in 8D"
    y = res.samples[:, -1]
    assert abs(float(np.mean(y))) < 0.20, f"8D Funnel E[y] = {np.mean(y)}"
    assert abs(float(np.std(y)) - sig_y) < 0.20, f"8D Funnel std[y] = {np.std(y)}"
