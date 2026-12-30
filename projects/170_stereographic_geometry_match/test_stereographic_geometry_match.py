"""Verification & falsification tests for Stereographic Geometry-Matching Sampler (#170)."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.linalg import null_space

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from stereographic_geometry_match import (  # noqa: E402
    StereographicConfig,
    StereographicProjection,
    StereographicSampler,
    compute_ess_1d,
    log_prob_funnel_2d,
    make_student_t,
    run_flat_rwm,
)


def test_exact_inverse_and_conformal_jacobian_d2_and_d10():
    """Verify exact inverse Phi^{-1}(Phi(x)) = x and tangent-frame FD Jacobian in d=2 and d=10."""
    rng = np.random.default_rng(13)
    delta = 1e-6

    for d, gamma in ((2, 1.0), (2, 0.5), (10, 1.0), (10, 0.15)):
        A = rng.normal(0.0, 0.5, size=(d, d))
        Sigma = A @ A.T + np.eye(d)
        Sigma /= np.exp(np.linalg.slogdet(Sigma)[1] / d)
        chol = np.linalg.cholesky(Sigma)
        proj = StereographicProjection(
            mu=rng.normal(0.0, 1.5, size=d), radius=2.3, chol=chol, gamma=gamma
        )

        for _ in range(6):
            x = rng.normal(0.0, 3.0, size=d)
            z = proj.to_sphere(x)
            assert abs(float(np.linalg.norm(z)) - 1.0) < 1e-13
            x_back, log_det_exact, ok = proj.from_sphere(z)
            assert ok
            assert float(np.linalg.norm(x_back - x)) < 1e-10

            # Verify surface-measure Jacobian via orthonormal basis E of T_z S^d
            E = null_space(z[None, :])  # (d+1, d), orthonormal columns orthogonal to z
            J_fd = np.zeros((d, d))
            for j in range(d):
                u = E[:, j]
                zp = np.cos(delta) * z + np.sin(delta) * u
                zm = np.cos(delta) * z - np.sin(delta) * u
                xp, _, _ = proj.from_sphere(zp)
                xm, _, _ = proj.from_sphere(zm)
                J_fd[:, j] = (xp - xm) / (2.0 * delta)

            _, log_det_fd = np.linalg.slogdet(J_fd)
            assert abs(log_det_fd - log_det_exact) < 1e-5, (
                f"d={d}, gamma={gamma}: FD log|det|={log_det_fd} vs exact={log_det_exact}"
            )


def test_exact_uniformity_of_student_t_nu_equals_d():
    """On isotropic Student-t with nu = d and R = sqrt(d), pushed-forward pi_S(z) is constant!"""
    for d in (2, 10):
        lp, _ = make_student_t(dim=d, nu=float(d), rho=0.0)
        proj = StereographicProjection.identity(dim=d, radius=np.sqrt(d))
        rng = np.random.default_rng(d + 50)
        vals = []
        for _ in range(30):
            z = rng.standard_normal(d + 1)
            z /= np.linalg.norm(z)
            if 1.0 - z[-1] > 1e-4:
                vals.append(proj.log_pi_sphere(z, lp))
        assert np.ptp(vals) < 1e-11, f"d={d} log pi_S(z) should be constant, ptp={np.ptp(vals)}"


def test_cauchy_2d_and_student_t_2d_tail_mixing_and_quantiles():
    """Verify exact quantiles + dramatic tail-recovery win over flat RWM on 2D Cauchy (nu=1) & t_2."""
    for nu, rho in ((1.0, 0.5), (2.0, 0.72)):
        lp, exact_fn = make_student_t(dim=2, nu=nu, rho=rho, mu=np.array([1.5, -1.0]))
        ref = exact_fn(80000, seed=10)
        ref_r = np.linalg.norm(ref - np.array([1.5, -1.0]), axis=1)
        q50_true, q85_true = np.quantile(ref_r, [0.50, 0.85])

        cfg = StereographicConfig(step_size=0.9, air_epochs=5, air_base_steps=100, air_beta=1.4)
        sampler = StereographicSampler(lp, dim=2, config=cfg)
        res = sampler.sample(np.zeros(2), n_samples=6000, seed=20 + int(nu))

        assert res.accept_rate > 0.20
        r_s = np.linalg.norm(res.samples - np.array([1.5, -1.0]), axis=1)
        q50_emp, q85_emp = np.quantile(r_s, [0.50, 0.85])
        assert abs(q50_emp - q50_true) / q50_true < 0.12, f"nu={nu} q50 {q50_emp} vs {q50_true}"
        assert abs(q85_emp - q85_true) / q85_true < 0.18, f"nu={nu} q85 {q85_emp} vs {q85_true}"

    # Dramatic extreme-tail recovery test on 2D Cauchy: start at x_0 = [200, 200]
    # Flat RWM with bulk-tuned step size cannot return from the tail; sub-Cauchy Stereographic (gamma=0.5)
    # eliminates the North Pole singularity and jumps straight from infinity back into the bulk!
    lp_c, _ = make_student_t(dim=2, nu=1.0, rho=0.0)
    x_extreme = np.array([200.0, 200.0])
    samps_rwm, _ = run_flat_rwm(lp_c, x_extreme, n_samples=2000, burn_in=200, step_size=1.5, seed=99)
    cfg_tail = StereographicConfig(step_size=0.9, adapt_geometry=False)
    res_s = StereographicSampler(
        lp_c,
        dim=2,
        projection=StereographicProjection.identity(2, radius=1.5, gamma=0.5),
        config=cfg_tail,
    ).sample(x_extreme, n_samples=2000, seed=99)

    assert np.median(np.linalg.norm(samps_rwm, axis=1)) > 50.0, "Flat RWM should stall in far tail"
    assert np.median(np.linalg.norm(res_s.samples, axis=1)) < 3.0, "Stereographic should jump from infinity to bulk"


def test_cauchy_and_student_t_10d_dramatic_tail_win():
    """Verify dramatic tail-mixing win over flat RWM on 10D Cauchy (nu=1) and Student-t (nu=2)."""
    dim = 10
    for nu in (1.0, 2.0):
        lp, exact_fn = make_student_t(dim=dim, nu=nu, rho=0.4)
        ref = exact_fn(80000, seed=30 + int(nu))
        ref_log_r = np.log(np.linalg.norm(ref, axis=1))
        true_med_log_r = float(np.median(ref_log_r))
        true_q90_r = float(np.quantile(np.linalg.norm(ref, axis=1), 0.90))

        # AIR geometry-matched Stereographic sampler
        cfg = StereographicConfig(step_size=0.6, air_epochs=5, air_base_steps=140, air_beta=1.4)
        sampler = StereographicSampler(lp, dim=dim, config=cfg)
        res = sampler.sample(np.zeros(dim), n_samples=5000, seed=40 + int(nu))

        # Flat RWM baseline with tuned step size (same total post-warmup draws)
        rwm_samps, _ = run_flat_rwm(lp, np.ones(dim) * 0.2, n_samples=5000, burn_in=1500, step_size=1.2, seed=40 + int(nu))

        emp_log_r = np.log(np.maximum(np.linalg.norm(res.samples, axis=1), 1e-12))
        rwm_log_r = np.log(np.maximum(np.linalg.norm(rwm_samps, axis=1), 1e-12))

        assert abs(float(np.median(emp_log_r)) - true_med_log_r) < 0.15, (
            f"10D t(nu={nu}) med log r: {np.median(emp_log_r):.3f} vs {true_med_log_r:.3f}"
        )

        # Tail indicator mixing ESS: I(||x|| > q90) and log(||x||)
        ess_stereo = compute_ess_1d(emp_log_r)
        ess_rwm = compute_ess_1d(rwm_log_r)
        tail_rate_stereo = float(np.mean(np.linalg.norm(res.samples, axis=1) > true_q90_r))
        assert 0.05 < tail_rate_stereo < 0.18, f"10D t(nu={nu}) tail frac {tail_rate_stereo} vs 0.10"
        assert ess_stereo > 3.0 * ess_rwm, (
            f"10D t(nu={nu}): Stereographic ESS ({ess_stereo:.1f}) should beat flat RWM ({ess_rwm:.1f}) by >3x"
        )


def test_funnel_2d_exact_recovery():
    """Verify AIR Stereographic sampler recovers Atlas 2D Neal's Funnel marginals."""
    cfg = StereographicConfig(step_size=0.8, air_epochs=5, air_base_steps=120, air_beta=1.4)
    sampler = StereographicSampler(log_prob_funnel_2d, dim=2, config=cfg)
    res = sampler.sample(np.array([0.0, 0.0]), n_samples=6000, seed=77)

    assert res.accept_rate > 0.20
    y = res.samples[:, 1]
    assert abs(float(np.mean(y))) < 0.15, f"Funnel E[y] = {np.mean(y)}"
    assert abs(float(np.std(y)) - 1.35) < 0.15, f"Funnel std[y] = {np.std(y)}"
