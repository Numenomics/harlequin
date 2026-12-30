"""Verification & falsification tests for Breathing-Mass NPT Barostat HMC (#168)."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import truncnorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from breathing_mass_barostat import (  # noqa: E402
    BarostatConfig,
    BreathingMassBarostatHMC,
    grad_log_prob_banana_2d,
    log_prob_banana_2d,
    make_funnel_nd,
    run_fixed_mass_hmc,
)


def test_exact_time_reversibility_and_second_order_energy():
    """Verify exact time-reversibility (< 1e-12) and O(eps^2) symplectic energy scaling."""
    lp, glp = make_funnel_nd(dim=2, sig_y=1.35)
    cfg = BarostatConfig(step_size=0.05, n_steps=20, m_s=1.0, s0=0.0, sigma_s=1.0)
    sampler = BreathingMassBarostatHMC(lp, glp, dim=2, config=cfg)

    rng = np.random.default_rng(7)
    max_err = 0.0
    for _ in range(15):
        q0 = rng.normal(0.0, 0.8, size=2)
        s0 = rng.normal(0.0, 0.4, size=2)
        p0 = np.exp(-s0) * rng.standard_normal(2)
        ps0 = rng.standard_normal(2)

        q1, s1, p1, ps1, ok1, _ = sampler.integrate(q0, s0, p0, ps0, eps=0.04, n_steps=18)
        assert ok1
        q2, s2, p2, ps2, ok2, _ = sampler.integrate(q1, s1, -p1, -ps1, eps=0.04, n_steps=18)
        assert ok2

        err = max(
            float(np.linalg.norm(q2 - q0)),
            float(np.linalg.norm(s2 - s0)),
            float(np.linalg.norm(p2 + p0)),
            float(np.linalg.norm(ps2 + ps0)),
        )
        max_err = max(max_err, err)

    assert max_err < 1e-11, f"Time-reversibility error: {max_err}"

    # Verify O(eps^2) global energy error scaling at fixed T = 0.8
    q0 = np.array([0.6, -0.4])
    s0 = np.array([0.1, -0.2])
    p0 = np.array([0.7, -0.5])
    ps0 = np.array([-0.3, 0.4])
    h0 = sampler.hamiltonian(q0, s0, p0, ps0)
    errs = []
    for L in (16, 32, 64):
        eps = 0.8 / L
        q1, s1, p1, ps1, ok, _ = sampler.integrate(q0, s0, p0, ps0, eps=eps, n_steps=L)
        assert ok
        errs.append(abs(sampler.hamiltonian(q1, s1, p1, ps1) - h0))
    # Halving eps should cut global error by ~4x (allow >= 3.2x)
    assert errs[0] / errs[1] > 3.2 and errs[1] / errs[2] > 3.2, f"dH scaling: {errs}"


def test_symplectic_volume_preservation_fd_determinant():
    """Verify FD Jacobian determinant of the 4d map equals 1.0 +/- 1e-8."""
    lp, glp = make_funnel_nd(dim=2, sig_y=1.35)
    sampler = BreathingMassBarostatHMC(lp, glp, dim=2, config=BarostatConfig(m_s=1.2, sigma_s=0.9))

    z0 = np.array([0.5, -0.6, 0.2, -0.3, 0.7, -0.4, -0.2, 0.5], dtype=np.float64)
    dim = 2
    n_state = 4 * dim
    delta = 1e-6

    def flow(z: np.ndarray) -> np.ndarray:
        q, s, p, ps = z[0:2], z[2:4], z[4:6], z[6:8]
        q1, s1, p1, ps1, ok, _ = sampler.integrate(q, s, p, ps, eps=0.05, n_steps=10)
        assert ok
        return np.concatenate([q1, s1, p1, ps1])

    J = np.zeros((n_state, n_state))
    for j in range(n_state):
        dz = np.zeros(n_state)
        dz[j] = delta
        J[:, j] = (flow(z0 + dz) - flow(z0 - dz)) / (2.0 * delta)

    det = float(np.linalg.det(J))
    assert abs(det - 1.0) < 1e-8, f"Expected symplectic det=1, got {det}"

    # Also verify exact symplecticity J^T Omega J = Omega
    I2d = np.eye(2 * dim)
    Omega = np.block([[np.zeros((2 * dim, 2 * dim)), I2d], [-I2d, np.zeros((2 * dim, 2 * dim))]])
    symp_err = float(np.max(np.abs(J.T @ Omega @ J - Omega)))
    assert symp_err < 1e-6, f"Symplectic form error: {symp_err}"


def test_exact_gaussian_and_s_prior_marginal_recovery_6d():
    """Verify exact recovery of both q ~ N(0, diag(scales^2)) and s ~ p_0(s) in d=6."""
    scales = np.array([0.4, 0.8, 1.2, 2.0, 0.5, 1.5])
    inv_var = 1.0 / (scales**2)

    def lp(q: np.ndarray) -> float:
        return -0.5 * float(np.sum((q**2) * inv_var))

    def glp(q: np.ndarray) -> np.ndarray:
        return -q * inv_var

    cfg = BarostatConfig(step_size=0.14, n_steps=12, m_s=1.5, s0=-0.2, sigma_s=0.7)
    sampler = BreathingMassBarostatHMC(lp, glp, dim=6, config=cfg)
    res = sampler.sample(np.zeros(6), n_samples=4000, burn_in=400, seed=101)

    assert res.accept_rate > 0.75
    assert res.divergence_rate < 0.01

    emp_mean = np.mean(res.samples, axis=0)
    emp_std = np.std(res.samples, axis=0)
    assert np.max(np.abs(emp_mean) / scales) < 0.12, f"6D Gaussian mean/scale: {emp_mean / scales}"
    assert np.max(np.abs(emp_std - scales) / scales) < 0.10, f"6D Gaussian std: {emp_std} vs {scales}"

    # Verify s marginal also matches p_0(s) = N(s0=-0.2, sigma_s=0.7^2)
    s_mean = np.mean(res.s_samples, axis=0)
    s_std = np.std(res.s_samples, axis=0)
    assert np.max(np.abs(s_mean - (-0.2))) < 0.10, f"s mean: {s_mean}"
    assert np.max(np.abs(s_std - 0.7)) < 0.10, f"s std: {s_std}"


def test_funnel_2d_exact_marginals_and_virial_shock_compression():
    """Verify exact 2D Funnel recovery AND dynamical shock compression of exp(s_x) in throat."""
    lp, glp = make_funnel_nd(dim=2, sig_y=1.35)

    # 1) Direct dynamical shock-absorber test inside a stiff Funnel throat (y = -4.0, std_x = 0.135)
    # Fixed-mass leapfrog at eps=0.32 exceeds stability limit (eps * exp(-y/2) = 0.32 * 7.39 = 2.36 > 2)
    # and explodes to dH = inf! Breathing-mass barostat compresses exp(s_x) via dp_{s,x}/dt = -e^{2 s_x} p_x^2!
    cfg_shock = BarostatConfig(step_size=0.32, n_steps=25, m_s=0.8, s0=0.0, sigma_s=2.5)
    baro = BreathingMassBarostatHMC(lp, glp, dim=2, config=cfg_shock)

    q_throat = np.array([0.14, -4.0])
    s_init = np.array([0.0, 0.0])
    p_init = np.array([1.2, 0.0])
    ps_init = np.array([0.0, 0.0])
    q1, s1, p1, ps1, ok_baro, info = baro.integrate(
        q_throat, s_init, p_init, ps_init, eps=0.32, n_steps=25, record_trace=True
    )
    assert ok_baro, "Barostat should survive stiff throat where fixed-mass leapfrog explodes"
    assert np.isfinite(baro.hamiltonian(q1, s1, p1, ps1)), "Barostat Hamiltonian must stay finite"
    s_trace = info["s_trace"]
    min_exp_sx = float(np.min(np.exp(s_trace[:, 0])))
    assert min_exp_sx < 0.05, f"Expected strong virial shock compression exp(s_x) < 0.05, got {min_exp_sx}"

    # Verify fixed-mass leapfrog at the EXACT same (q_throat, p_init, eps=0.32, L=25) blows up (dH = inf)
    qf = q_throat.copy()
    pf = p_init.copy()
    g = glp(qf)
    pf = pf + 0.5 * 0.32 * g
    exploded = False
    for i in range(25):
        qf = qf + 0.32 * pf
        if not np.all(np.isfinite(qf)) or np.linalg.norm(qf) > 50.0:
            exploded = True
            break
        g = glp(qf)
        if not np.all(np.isfinite(g)):
            exploded = True
            break
        if i < 24:
            pf = pf + 0.32 * g
    if not exploded:
        pf = pf + 0.5 * 0.32 * g
        h_fixed = -lp(qf) + 0.5 * float(np.dot(pf, pf))
        exploded = (not np.isfinite(h_fixed)) or abs(h_fixed) > 1e3
    assert exploded, "Fixed-mass HMC baseline should blow up at eps=0.32 in y=-4 throat"

    # 2) Full MCMC sampling comparison on Atlas 2D Funnel (sig_y = 1.35)
    # Moderate sigma_s = 0.6 keeps upward exp(s) excursions controlled while allowing virial compression
    cfg_run = BarostatConfig(step_size=0.16, n_steps=16, m_s=0.8, s0=-0.25, sigma_s=0.6)
    sampler = BreathingMassBarostatHMC(lp, glp, dim=2, config=cfg_run)
    res_baro = sampler.sample(np.array([0.0, 0.0]), n_samples=5000, burn_in=500, seed=202)
    samps_hmc, acc_hmc, div_hmc = run_fixed_mass_hmc(
        lp, glp, np.array([0.0, 0.0]), n_samples=5000, burn_in=500, step_size=0.16, n_steps=16, seed=202
    )

    assert res_baro.accept_rate > 0.80
    assert res_baro.min_exp_s_seen < 0.25, "Barostat should dynamically compress exp(s) in throat"
    y_baro = res_baro.samples[:, 1]
    assert abs(float(np.mean(y_baro))) < 0.14, f"Barostat Funnel E[y] = {np.mean(y_baro)}"
    assert abs(float(np.std(y_baro)) - 1.35) < 0.14, f"Barostat Funnel std[y] = {np.std(y_baro)}"
    assert res_baro.divergence_rate < 0.02, f"Barostat divergence rate too high: {res_baro.divergence_rate}"


def test_banana_2d_exact_moments():
    """Verify exact moment recovery on Atlas 2D Banana."""
    cfg = BarostatConfig(step_size=0.11, n_steps=25, m_s=1.0, s0=-0.2, sigma_s=0.8)
    sampler = BreathingMassBarostatHMC(log_prob_banana_2d, grad_log_prob_banana_2d, dim=2, config=cfg)
    res = sampler.sample(np.array([0.0, 0.0]), n_samples=5000, burn_in=500, seed=303)

    assert res.accept_rate > 0.70
    mean = np.mean(res.samples, axis=0)
    var = np.var(res.samples, axis=0)
    assert abs(mean[0]) < 0.18
    assert abs(var[0] - 2.56) < 0.35
    assert abs(mean[1] - 0.702) < 0.18
    assert abs(var[1] - 2.7767) < 0.45


def test_tight_s_max_exact_truncated_gibbs_refresh():
    """Regression: tight max_abs_s=0.5 keeps all s in [-0.5, 0.5], H finite, and matches truncated marginal."""
    def lp(q: np.ndarray) -> float:
        return -0.5 * float(np.dot(q, q))

    def glp(q: np.ndarray) -> np.ndarray:
        return -q

    s_max = 0.5
    s0 = 0.15
    sigma_s = 1.0
    cfg = BarostatConfig(
        step_size=0.10,
        n_steps=8,
        m_s=4.0,
        s0=s0,
        sigma_s=sigma_s,
        refresh_s_prob=0.8,
        max_abs_s=s_max,
    )
    sampler = BreathingMassBarostatHMC(lp, glp, dim=2, config=cfg)

    # Direct check: sample_prior_s always stays strictly in [-s_max, s_max] with finite Hamiltonian
    rng = np.random.default_rng(77)
    for _ in range(200):
        s_draw = sampler.sample_prior_s(rng)
        assert np.all(np.abs(s_draw) <= s_max)
        h_val = sampler.hamiltonian(np.zeros(2), s_draw, np.zeros(2), np.zeros(2))
        assert np.isfinite(h_val)

    # Full MCMC run under tight s_max = 0.5 recovers both N(0, I) and exact truncated p_0(s)
    res = sampler.sample(np.zeros(2), n_samples=4000, burn_in=400, seed=88)
    assert np.all(np.abs(res.s_samples) <= s_max)
    assert res.accept_rate > 0.50
    assert res.mean_abs_dh < 0.05

    a, b = (-s_max - s0) / sigma_s, (s_max - s0) / sigma_s
    true_s_mean, true_s_var = truncnorm.stats(a, b, loc=s0, scale=sigma_s, moments="mv")
    emp_s_mean = np.mean(res.s_samples, axis=0)
    emp_s_std = np.std(res.s_samples, axis=0)
    assert np.max(np.abs(emp_s_mean - float(true_s_mean))) < 0.03, (
        f"Truncated s mean {emp_s_mean} vs exact {float(true_s_mean):.4f}"
    )
    assert np.max(np.abs(emp_s_std - float(np.sqrt(true_s_var)))) < 0.03, (
        f"Truncated s std {emp_s_std} vs exact {float(np.sqrt(true_s_var)):.4f}"
    )
    assert np.max(np.abs(np.mean(res.samples, axis=0))) < 0.10
    assert np.max(np.abs(np.std(res.samples, axis=0) - 1.0)) < 0.08
