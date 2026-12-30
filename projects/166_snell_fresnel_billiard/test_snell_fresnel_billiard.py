"""Verification & falsification tests for Snell-Fresnel Optical-Lens Billiard (#166)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from snell_fresnel_billiard import (  # noqa: E402
    BilliardConfig,
    SnellFresnelBilliardSampler,
    VoronoiOpticalField,
    build_adaptive_voronoi,
    log_prob_banana_2d,
    log_prob_four_modes_2d,
    log_prob_funnel_2d,
    log_prob_ring_2d,
)


def _exact_banana_samples(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.6, size=n)
    y = 0.45 * (x * x - 1.0) + rng.normal(0.0, 0.35, size=n)
    return np.column_stack([x, y])


def _exact_funnel_samples(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.35, size=n)
    x = np.exp(0.5 * y) * rng.normal(0.0, 1.0, size=n)
    return np.column_stack([x, y])


def _exact_four_modes_samples(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    modes = np.array(
        [
            [-2.5, -2.2, 0.42, 0.30],
            [2.5, -2.0, 0.42, 0.25],
            [2.4, 2.3, 0.42, 0.25],
            [-2.2, 2.5, 0.45, 0.20],
        ]
    )
    idx = rng.choice(4, size=n, p=modes[:, 3])
    centers = modes[idx, :2]
    scales = modes[idx, 2:3]
    return centers + scales * rng.standard_normal((n, 2))


def test_exact_time_reversibility_and_energy_conservation():
    """T-step forward + flip p + T-step back returns to (q0, -p0) within < 1e-10."""
    rng = np.random.default_rng(42)
    pilot = _exact_banana_samples(400, seed=1)
    field = build_adaptive_voronoi(log_prob_banana_2d, pilot, n_sites=60, seed=2)

    max_q_err = 0.0
    max_p_err = 0.0
    max_dh = 0.0
    total_bounces = 0

    for _ in range(40):
        q0 = rng.normal(0.0, 1.5, size=2)
        p0 = rng.standard_normal(2)
        T = float(rng.uniform(1.0, 3.5))
        qT, pT, _, st_fwd = field.trace_ray(q0, p0, T)
        assert not st_fwd.hit_max_bounces
        total_bounces += st_fwd.n_refractions + st_fwd.n_reflections
        max_dh = max(max_dh, abs(st_fwd.surrogate_dh))

        q_back, p_back, _, st_bwd = field.trace_ray(qT, -pT, T)
        assert not st_bwd.hit_max_bounces
        assert st_bwd.n_refractions == st_fwd.n_refractions
        assert st_bwd.n_reflections == st_fwd.n_reflections

        max_q_err = max(max_q_err, float(np.linalg.norm(q_back - q0)))
        max_p_err = max(max_p_err, float(np.linalg.norm(p_back - (-p0))))

    assert total_bounces > 100, "Rays should undergo many refractions/reflections"
    assert max_dh < 1e-12, f"Surrogate H_hat drift too large: {max_dh}"
    assert max_q_err < 1e-10, f"Position reversibility error: {max_q_err}"
    assert max_p_err < 1e-10, f"Momentum reversibility error: {max_p_err}"


def test_unit_jacobian_across_refraction_and_tir():
    """Finite-difference Jacobian determinant of multi-bounce Snell-Fresnel map is 1.0."""
    # Construct a clean 2D optical prism field with multiple refractions and TIR walls
    sites = np.array(
        [
            [-1.5, 0.0],
            [0.0, 0.0],
            [1.5, 0.0],
            [0.0, 2.0],
            [0.0, -2.0],
            [3.0, 0.0],
            [-3.0, 0.0],
        ]
    )
    values = np.array([0.5, 0.0, 0.8, 12.0, 12.0, 15.0, 15.0])
    field = VoronoiOpticalField(sites=sites, values=values)

    # Test cases hitting both refractions and TIR
    test_states = [
        (np.array([-1.2, 0.2]), np.array([1.7, 0.9]), 2.2),
        (np.array([0.1, -0.3]), np.array([1.4, -1.6]), 2.5),
        (np.array([-0.4, 0.4]), np.array([-1.5, 1.3]), 2.0),
    ]
    eps = 1e-6
    for q0, p0, T in test_states:
        _, _, _, base_stats = field.trace_ray(q0, p0, T)
        assert base_stats.n_refractions >= 1 and base_stats.n_reflections >= 1

        z0 = np.concatenate([q0, p0])
        J = np.zeros((4, 4))
        for j in range(4):
            dz = np.zeros(4)
            dz[j] = eps
            qp, pp, _, _ = field.trace_ray(z0[:2] + dz[:2], z0[2:] + dz[2:], T)
            qm, pm, _, _ = field.trace_ray(z0[:2] - dz[:2], z0[2:] - dz[2:], T)
            J[:, j] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * eps)

        det = float(np.linalg.det(J))
        assert abs(abs(det) - 1.0) < 1e-7, f"Expected |det J|=1, got {det}"


def test_moment_recovery_banana_2d():
    """Exact target moment recovery on Atlas 2D Banana (1 target eval per ray)."""
    pilot = _exact_banana_samples(2500, seed=10)
    field = build_adaptive_voronoi(
        log_prob_banana_2d, pilot, n_sites=220, guard_radius_mult=3.5, seed=11
    )
    cfg = BilliardConfig(t_min=1.0, t_max=3.0)
    sampler = SnellFresnelBilliardSampler(log_prob_banana_2d, dim=2, field=field, config=cfg)
    # Pool 4 independent chains to cut Monte Carlo variance of heavy-kurtosis Banana Var[y]
    results = [
        sampler.sample(np.array([0.0, 0.0]), n_samples=4000, burn_in=500, seed=sd)
        for sd in (10, 11, 12, 13)
    ]
    samples = np.vstack([r.samples for r in results])

    assert results[0].n_target_evals == 4501  # Strictly 1 eval per ray + initial eval
    assert np.mean([r.accept_rate for r in results]) > 0.50
    assert results[0].mean_refractions + results[0].mean_reflections > 4.0

    # Exact Banana moments: E[x]=0, Var[x]=2.56, E[y]=0.702, Var[y]=2.7767
    # and exact curved-ridge residual u = y - 0.45*(x^2 - 1) ~ N(0, 0.35^2)
    mean = np.mean(samples, axis=0)
    var = np.var(samples, axis=0)
    u_res = samples[:, 1] - 0.45 * (samples[:, 0] ** 2 - 1.0)
    assert abs(mean[0] - 0.0) < 0.25, f"Banana E[x] = {mean[0]}"
    assert abs(var[0] - 2.56) < 0.45, f"Banana Var[x] = {var[0]}"
    assert abs(mean[1] - 0.702) < 0.25, f"Banana E[y] = {mean[1]}"
    assert abs(var[1] - 2.7767) < 0.70, f"Banana Var[y] = {var[1]}"
    assert abs(float(np.mean(u_res))) < 0.03, f"Banana E[u] = {np.mean(u_res)}"
    assert abs(float(np.std(u_res)) - 0.35) < 0.03, f"Banana std[u] = {np.std(u_res)}"


def test_moment_recovery_funnel_2d():
    """Exact target moment recovery on Atlas 2D Neal's Funnel."""
    pilot = _exact_funnel_samples(1000, seed=20)
    field = build_adaptive_voronoi(log_prob_funnel_2d, pilot, n_sites=160, seed=21)
    cfg = BilliardConfig(t_min=0.6, t_max=1.8)
    sampler = SnellFresnelBilliardSampler(log_prob_funnel_2d, dim=2, field=field, config=cfg)
    res = sampler.sample(np.array([0.0, 0.0]), n_samples=4500, burn_in=500, seed=22)

    assert res.accept_rate > 0.45
    # Exact y ~ N(0, 1.35^2) -> E[y]=0, std[y]=1.35, E[x]=0
    mean = np.mean(res.samples, axis=0)
    std_y = float(np.std(res.samples[:, 1]))
    assert abs(mean[0]) < 0.25, f"Funnel E[x] = {mean[0]}"
    assert abs(mean[1]) < 0.18, f"Funnel E[y] = {mean[1]}"
    assert abs(std_y - 1.35) < 0.18, f"Funnel std[y] = {std_y}"


def test_moment_recovery_four_modes_2d():
    """Exact target moment & mode weight recovery on Atlas 2D Four Modes via optical tunneling."""
    pilot = _exact_four_modes_samples(1000, seed=30)
    field = build_adaptive_voronoi(log_prob_four_modes_2d, pilot, n_sites=140, seed=31)
    cfg = BilliardConfig(t_min=2.0, t_max=5.5, tunnel_prob=0.50, tunnel_beta=0.0)
    sampler = SnellFresnelBilliardSampler(log_prob_four_modes_2d, dim=2, field=field, config=cfg)
    centers = np.array([[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]])
    true_w = np.array([0.30, 0.25, 0.25, 0.20])
    results = [
        sampler.sample(centers[i], n_samples=5000, burn_in=600, seed=32 + i)
        for i in range(4)
    ]
    samples = np.vstack([r.samples for r in results])

    assert np.mean([r.accept_rate for r in results]) > 0.30
    dists = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=-1)
    assignments = np.argmin(dists, axis=1)
    emp_w = np.bincount(assignments, minlength=4) / len(samples)
    # Verify genuine inter-mode tunneling transitions occurred across all 4 chains
    n_switches = sum(
        int(np.sum(np.argmin(np.linalg.norm(r.samples[:, None, :] - centers[None, :, :], axis=-1), axis=1)[1:]
                   != np.argmin(np.linalg.norm(r.samples[:, None, :] - centers[None, :, :], axis=-1), axis=1)[:-1]))
        for r in results
    )
    assert n_switches > 100, f"Expected frequent mode switches via optical tunneling, got {n_switches}"
    assert np.max(np.abs(emp_w - true_w)) < 0.08, f"Emp weights {emp_w} vs {true_w}"


def test_ring_2d_and_high_dim_6d_sanity():
    """Exactness sanity check on Atlas 2D Ring and a 6D anisotropic Gaussian."""
    # 2D Ring: r ~ N(2.5, 0.30^2) (approx, with radial r factor -> E[r] slightly > 2.5)
    rng = np.random.default_rng(40)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=600)
    rad = 2.5 + rng.normal(0.0, 0.30, size=600)
    pilot_ring = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    field_ring = build_adaptive_voronoi(log_prob_ring_2d, pilot_ring, n_sites=120, seed=41)
    sampler_ring = SnellFresnelBilliardSampler(
        log_prob_ring_2d, dim=2, field=field_ring, config=BilliardConfig(t_min=0.8, t_max=2.0)
    )
    res_ring = sampler_ring.sample(np.array([2.5, 0.0]), n_samples=3000, burn_in=300, seed=42)
    radii = np.linalg.norm(res_ring.samples, axis=1)
    assert abs(float(np.mean(radii)) - 2.536) < 0.08
    assert abs(float(np.mean(res_ring.samples[:, 0]))) < 0.25

    # 6D Gaussian sanity check (d >= 6)
    scales = np.array([1.0, 1.2, 0.8, 1.5, 0.7, 1.1])
    inv_var = 1.0 / (scales**2)

    def lp_6d(q: np.ndarray) -> float:
        return -0.5 * float(np.sum((q**2) * inv_var))

    pilot_6d = rng.normal(0.0, scales, size=(1200, 6))
    field_6d = build_adaptive_voronoi(lp_6d, pilot_6d, n_sites=240, seed=51)
    sampler_6d = SnellFresnelBilliardSampler(
        lp_6d, dim=6, field=field_6d, config=BilliardConfig(t_min=0.5, t_max=1.3)
    )
    res_6d = sampler_6d.sample(np.zeros(6), n_samples=4000, burn_in=400, seed=52)
    assert res_6d.accept_rate > 0.25
    emp_std = np.std(res_6d.samples, axis=0)
    assert np.max(np.abs(np.mean(res_6d.samples, axis=0))) < 0.25
    assert np.max(np.abs(emp_std - scales) / scales) < 0.20, f"6D std {emp_std} vs {scales}"


def test_tiny_site_separation_mandatory_tir_and_duplicate_rejection():
    """Regression: unit-normal facet velocity catches TIR even when site separation is 2e-15."""
    # Exact reproducer: sites = [[-1e-15], [1e-15]], potentials = [0.0, 1.0],
    # q0 = [-0.25], p0 = [1.0], T = 0.5 -> must reflect at x=0 and return to qT = [-0.25], pT = [-1.0], cell = 0!
    field = VoronoiOpticalField(
        sites=np.array([[-1e-15], [1e-15]], dtype=np.float64),
        values=np.array([0.0, 1.0], dtype=np.float64),
    )
    qT, pT, cell_T, stats = field.trace_ray(
        np.array([-0.25], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        duration=0.5,
    )
    assert stats.n_reflections == 1 and stats.n_refractions == 0
    assert cell_T == 0
    assert cell_T == field.cell_of(qT)
    assert np.allclose(qT, np.array([-0.25]), atol=1e-12)
    assert np.allclose(pT, np.array([-1.0]), atol=1e-12)
    assert abs(stats.surrogate_dh) < 1e-14

    # Zero-distance duplicate sites must be rejected explicitly
    with pytest.raises(ValueError, match="distinct"):
        VoronoiOpticalField(
            sites=np.array([[0.0, 0.0], [0.0, 0.0]]),
            values=np.array([0.0, 1.0]),
        )
