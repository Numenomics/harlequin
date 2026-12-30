"""Tests for 173 · Weighted Dikin / Lee–Sidford Interior-Point Walk."""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from weighted_dikin import (  # noqa: E402
    DikinConfig,
    Polytope,
    WeightedDikinWalk,
    barrier_hessian,
    combined_metric,
    compute_lewis_weights,
    funnel_2d_log_prob,
    funnel_2d_neg_hess,
    make_box_polytope,
    make_simplex_polytope,
)


def test_lewis_weights_fixed_point_and_redundant_face_invariance():
    """Verify exact l_p-Lewis fixed point, sum(w) = d, and exact duplicate-face invariance."""
    rng = np.random.default_rng(173)
    box = make_box_polytope(np.zeros(4), np.ones(4))
    x = np.array([0.2, 0.7, 0.4, 0.85])

    for p in (2.0, 4.0, 8.0):
        A_x = box.A / box.slacks(x)[:, None]
        w = compute_lewis_weights(A_x, p=p)
        assert abs(np.sum(w) - 4.0) < 1e-10
        # Check exact fixed-point equation: w_i = w_i^{1-2/p} a_i^T (A^T W^{1-2/p} A)^{-1} a_i
        alpha = 1.0 - 2.0 / p
        M = A_x.T @ (A_x * (w**alpha)[:, None])
        M_inv = np.linalg.inv(M)
        rhs = (w**alpha) * np.sum((A_x @ M_inv) * A_x, axis=1)
        assert np.allclose(w, rhs, rtol=1e-9, atol=1e-10)

    # Duplicate the first face 50 times!
    # 1. At center x_c = [0.5]*4 (equal opposing slacks): Lewis metric is EXACTLY invariant!
    x_c = np.full(4, 0.5)
    A_dup = np.vstack([box.A, np.repeat(box.A[0:1], 50, axis=0)])
    b_dup = np.concatenate([box.b, np.repeat(box.b[0:1], 50)])
    box_dup = Polytope(A=A_dup, b=b_dup)

    H_lewis_c0, _ = barrier_hessian(box, x_c, mode="lewis", lewis_p=4.0)
    H_lewis_c1, _ = barrier_hessian(box_dup, x_c, mode="lewis", lewis_p=4.0)
    H_log_c0, _ = barrier_hessian(box, x_c, mode="log")
    H_log_c1, _ = barrier_hessian(box_dup, x_c, mode="log")
    lewis_c_rel = float(np.linalg.norm(H_lewis_c1 - H_lewis_c0) / np.linalg.norm(H_lewis_c0))
    log_c_rel = float(np.linalg.norm(H_log_c1 - H_log_c0) / np.linalg.norm(H_log_c0))

    # 2. Off-center x = [0.2, 0.7, 0.4, 0.85]: Lewis suppresses redundant copies by >15x vs log-barrier
    H_lewis_orig, _ = barrier_hessian(box, x, mode="lewis", lewis_p=4.0)
    H_lewis_dup, _ = barrier_hessian(box_dup, x, mode="lewis", lewis_p=4.0)
    H_log_orig, _ = barrier_hessian(box, x, mode="log")
    H_log_dup, _ = barrier_hessian(box_dup, x, mode="log")
    lewis_rel = float(np.linalg.norm(H_lewis_dup - H_lewis_orig) / np.linalg.norm(H_lewis_orig))
    log_rel = float(np.linalg.norm(H_log_dup - H_log_orig) / np.linalg.norm(H_log_orig))
    print(
        f"\n[173 duplicate-face x50] center: Lewis={lewis_c_rel:.2e} vs Log={log_c_rel:.2f}; "
        f"off-center: Lewis={lewis_rel:.3f} vs Log={log_rel:.2f}"
    )
    assert lewis_c_rel < 1e-10
    assert log_c_rel > 10.0
    assert lewis_rel < 0.10 and log_rel > 10.0 * lewis_rel


def test_exact_affine_invariance_2d_and_10d():
    """Stretched/sheared 1000:1 and 1e6:1 polytopes mix IDENTICALLY to isotropic polytope."""
    # 1. Exact per-step kernel invariance on 1e6:1 stretch + exact trajectory match on 1000:1 stretch
    p_iso = make_simplex_polytope(2)
    T_diag = np.diag([100.0, 0.1])  # 1000:1 aspect ratio
    c = np.array([2.5, -0.5])
    p_str = p_iso.affine_transform(T_diag, c)
    x0 = np.array([0.2, 0.3])

    for proposal in ("gaussian", "uniform"):
        cfg = DikinConfig(radius=0.75, proposal=proposal, barrier_mode="lewis", lewis_p=4.0)
        # 1a. Exact coupled trajectory identity over 100 steps (before chaotic Lyapunov
        # amplification of 1e-15 IEEE-754 rounding separates the nonlinear trajectories)
        r1 = WeightedDikinWalk(p_iso, cfg=cfg).sample(100, x0, burn_in=0, seed=5)
        r2 = WeightedDikinWalk(p_str, cfg=cfg).sample(
            100, T_diag @ x0 + c, burn_in=0, seed=5
        )
        mapped = r1.samples @ T_diag.T + c[None, :]
        rel_err = float(
            np.max(np.abs(mapped - r2.samples) / np.maximum(np.abs(mapped), 1.0))
        )
        # 1b. Long-run mixing invariance (identical acceptance rate over 1500 draws)
        r1_long = WeightedDikinWalk(p_iso, cfg=cfg).sample(1500, x0, burn_in=200, seed=5)
        r2_long = WeightedDikinWalk(p_str, cfg=cfg).sample(
            1500, T_diag @ x0 + c, burn_in=200, seed=5
        )
        print(
            f"\n[173 affine-2D 1000:1 {proposal}] 100-step max_rel_traj_err={rel_err:.2e}, "
            f"1500-step acc_iso={r1_long.accept_rate:.3f} vs acc_str={r2_long.accept_rate:.3f}"
        )
        assert rel_err < 1e-10
        assert abs(r1_long.accept_rate - r2_long.accept_rate) < 0.04
        assert r1_long.n_boundary_violations == 0 and r2_long.n_boundary_violations == 0

    # Also verify exact acceptance-ratio invariance at 1e6:1 stretch across 200 interior pairs
    T_1e6 = np.diag([1000.0, 0.001])
    c_1e6 = np.array([12.5, -3.7])
    p_1e6 = p_iso.affine_transform(T_1e6, c_1e6)
    rng_pair = np.random.default_rng(1739)
    max_quad_diff = 0.0
    for _ in range(200):
        u = rng_pair.dirichlet([1.0, 1.0, 1.0])[:2]
        v = rng_pair.dirichlet([1.0, 1.0, 1.0])[:2]
        H_u = combined_metric(p_iso, u)
        H_tu = combined_metric(p_1e6, T_1e6 @ u + c_1e6)
        du = v - u
        dtu = T_1e6 @ du
        q1 = float(du @ H_u @ du)
        q2 = float(dtu @ H_tu @ dtu)
        max_quad_diff = max(max_quad_diff, abs(q1 - q2) / max(q1, 1.0))
    print(f"[173 affine-2D 1e6:1 quadratic form invariance] max_rel_diff={max_quad_diff:.2e}")
    assert max_quad_diff < 1e-8

    # 2. Exact metric covariance under general dense rotated+stretched transform (d=10, cond=1e3)
    rng = np.random.default_rng(77)
    d = 10
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    S = np.geomspace(1e-1, 1e2, d)  # cond = 1000
    T_dense = Q @ np.diag(S)
    c10 = rng.standard_normal(d) * 5.0
    p10_iso = make_simplex_polytope(d)
    p10_str = p10_iso.affine_transform(T_dense, c10)
    x10 = np.full(d, 0.5 / d)
    y10 = T_dense @ x10 + c10

    # Verify H_tilde(y) = T^{-T} H(x) T^{-1} with a non-convex Hessian included!
    A_nc = rng.standard_normal((d, d))
    H_nc = 0.5 * (A_nc + A_nc.T)  # indefinite!
    T_inv = np.linalg.inv(T_dense)
    H_iso = combined_metric(p10_iso, x10, neg_log_prob_hess=lambda _: H_nc)
    H_str = combined_metric(
        p10_str, y10, neg_log_prob_hess=lambda _: T_inv.T @ H_nc @ T_inv
    )
    H_expected = T_inv.T @ H_iso @ T_inv
    cov_rel = float(np.linalg.norm(H_str - H_expected) / np.linalg.norm(H_expected))
    print(f"[173 affine-10D dense cond=1e3 metric] rel_err={cov_rel:.2e}")
    assert cov_rel < 1e-10


def test_uniform_moments_skinny_simplex_2d_and_10d():
    """Exact uniform marginals on anisotropic skinny simplex in d=2 (100:1) and d=10 (cond=1000)."""
    # 2D skinny simplex: scales = [100.0, 0.1]
    # True uniform on standard simplex: E[u_i] = 1/(d+1), Var(u_i) = d / ((d+1)^2 (d+2))
    scales2 = np.array([100.0, 0.1])
    p2 = make_simplex_polytope(2, scales=scales2)
    cfg2 = DikinConfig(radius=1.0, proposal="gaussian", barrier_mode="lewis", lewis_p=4.0)
    res2 = WeightedDikinWalk(p2, cfg=cfg2).sample(
        n_samples=6000, x_init=scales2 * 0.25, burn_in=400, thin=3, seed=12
    )
    u2 = res2.samples / scales2[None, :]
    true_mean2 = 1.0 / 3.0
    true_var2 = 2.0 / (9.0 * 4.0)  # 1/18 = 0.05556
    print(
        f"\n[173 simplex-2D 1000:1] acc={res2.accept_rate:.3f} "
        f"u_mean={np.round(u2.mean(0), 4)} (true {true_mean2:.4f}) "
        f"u_var={np.round(u2.var(0), 4)} (true {true_var2:.4f}) "
        f"violations={res2.n_boundary_violations}"
    )
    assert res2.n_boundary_violations == 0
    assert res2.accept_rate > 0.35
    assert np.allclose(u2.mean(0), true_mean2, atol=0.02)
    assert np.allclose(u2.var(0), true_var2, atol=0.01)

    # 10D skinny simplex: scales geomspace(1, 1000, 10)
    d = 10
    scales10 = np.geomspace(1.0, 1000.0, d)
    p10 = make_simplex_polytope(d, scales=scales10)
    cfg10 = DikinConfig(radius=0.8, proposal="gaussian", barrier_mode="lewis", lewis_p=4.0)
    res10 = WeightedDikinWalk(p10, cfg=cfg10).sample(
        n_samples=4000, x_init=scales10 * (0.5 / d), burn_in=600, thin=4, seed=13
    )
    u10 = res10.samples / scales10[None, :]
    true_mean10 = 1.0 / (d + 1)
    true_var10 = d / ((d + 1) ** 2 * (d + 2))
    max_mean_err = float(np.max(np.abs(u10.mean(0) - true_mean10)))
    max_var_err = float(np.max(np.abs(u10.var(0) - true_var10)))
    print(
        f"[173 simplex-10D cond=1000] acc={res10.accept_rate:.3f} "
        f"max_mean_err={max_mean_err:.4f} (true {true_mean10:.4f}) "
        f"max_var_err={max_var_err:.5f} (true {true_var10:.5f}) "
        f"violations={res10.n_boundary_violations}"
    )
    assert res10.n_boundary_violations == 0
    assert res10.accept_rate > 0.30
    assert max_mean_err < 0.018
    assert max_var_err < 0.003


def test_tilted_gaussian_in_skinny_box_d10():
    """Non-uniform log-concave target inside a 10D anisotropic box."""
    d = 10
    lo = np.zeros(d)
    hi = np.geomspace(0.2, 20.0, d)
    box = make_box_polytope(lo, hi)

    # Independent truncated Gaussian per coordinate with mean=0.35*hi, std=0.25*hi
    mu = 0.35 * hi
    sig = 0.25 * hi
    inv_var = 1.0 / (sig**2)
    H_f = np.diag(inv_var)

    def lp(x: np.ndarray) -> float:
        return float(-0.5 * np.sum(((x - mu) / sig) ** 2))

    # Exact truncated-normal mean/var in normalized [0, 1] coordinates (same for every coord!)
    # z ~ N(0.35, 0.25^2) truncated to [0, 1]
    from scipy.stats import truncnorm

    a_t, b_t = (0.0 - 0.35) / 0.25, (1.0 - 0.35) / 0.25
    true_u_mean = float(truncnorm.mean(a_t, b_t, loc=0.35, scale=0.25))
    true_u_var = float(truncnorm.var(a_t, b_t, loc=0.35, scale=0.25))

    cfg = DikinConfig(radius=1.05, proposal="gaussian", barrier_mode="lewis", lewis_p=4.0)
    res = WeightedDikinWalk(
        box, log_prob=lp, neg_log_prob_hess=lambda _: H_f, cfg=cfg
    ).sample(n_samples=3500, x_init=0.5 * hi, burn_in=500, thin=5, seed=21)

    u = res.samples / hi[None, :]
    rms_mean_err = float(np.sqrt(np.mean((u.mean(0) - true_u_mean) ** 2)))
    max_mean_err = float(np.max(np.abs(u.mean(0) - true_u_mean)))
    max_var_err = float(np.max(np.abs(u.var(0) - true_u_var)))
    print(
        f"\n[173 trunc-gauss-10D] acc={res.accept_rate:.3f} "
        f"rms_u_mean_err={rms_mean_err:.4f} max_u_mean_err={max_mean_err:.4f} (true {true_u_mean:.4f}) "
        f"max_u_var_err={max_var_err:.4f} (true {true_u_var:.4f}) "
        f"violations={res.n_boundary_violations}"
    )
    assert res.n_boundary_violations == 0
    assert res.accept_rate > 0.30
    assert rms_mean_err < 0.025
    assert max_mean_err < 0.045
    assert max_var_err < 0.015


def test_bounded_neals_funnel_slice_2d():
    """Exact moments on a bounded 2D Neal's Funnel slice with zero boundary violations."""
    sigma_v = 1.5
    v_lo, v_hi = -4.0, 4.0
    z_lim = 10.0
    box = make_box_polytope(np.array([v_lo, -z_lim]), np.array([v_hi, z_lim]))

    # Compute exact reference moments of bounded 2D funnel via 1D quadrature over v
    from scipy.special import erf

    def weight_v(v: float) -> float:
        # integral_{-z_lim}^{z_lim} exp(-z^2/(2 e^v)) / sqrt(2 pi e^v) dz = erf(z_lim / sqrt(2 e^v))
        prob_z = float(erf(z_lim / np.sqrt(2.0 * np.exp(v))))
        return float(np.exp(-0.5 * (v / sigma_v) ** 2) * prob_z)

    Z_ref, _ = integrate.quad(weight_v, v_lo, v_hi)
    Ev_ref, _ = integrate.quad(lambda v: v * weight_v(v) / Z_ref, v_lo, v_hi)
    Ev2_ref, _ = integrate.quad(lambda v: (v**2) * weight_v(v) / Z_ref, v_lo, v_hi)
    var_v_ref = Ev2_ref - Ev_ref**2

    cfg = DikinConfig(
        radius=0.8,
        proposal="gaussian",
        barrier_mode="lewis",
        lewis_p=4.0,
        barrier_weight=0.5,
    )
    walker = WeightedDikinWalk(
        box,
        log_prob=lambda x: funnel_2d_log_prob(x, sigma_v=sigma_v),
        neg_log_prob_hess=lambda x: funnel_2d_neg_hess(x, sigma_v=sigma_v),
        cfg=cfg,
    )
    res = walker.sample(
        n_samples=6000, x_init=np.array([0.0, 0.0]), burn_in=600, thin=4, seed=33
    )
    v_samples = res.samples[:, 0]
    z_samples = res.samples[:, 1]
    print(
        f"\n[173 bounded-Funnel-2D] acc={res.accept_rate:.3f} "
        f"E[v]={v_samples.mean():.3f} (ref {Ev_ref:.3f}) "
        f"Var(v)={v_samples.var():.3f} (ref {var_v_ref:.3f}) "
        f"E[z]={z_samples.mean():.3f} (ref 0.000) "
        f"min_v={v_samples.min():.2f} violations={res.n_boundary_violations}"
    )
    assert res.n_boundary_violations == 0
    assert res.accept_rate > 0.30
    assert abs(v_samples.mean() - Ev_ref) < 0.18
    assert abs(v_samples.var() - var_v_ref) < 0.30
    assert abs(z_samples.mean()) < 0.15
    assert v_samples.min() < -2.5  # Actually enters the narrow throat!
