"""Verification & falsification tests for Lifted ECMC & Wolff Cluster Reflection (#171)."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lifted_ecmc_wolff_cluster import (  # noqa: E402
    ECMCConfig,
    LiftedECMC,
    build_coupled_gaussian_chain,
    build_coupled_phi4_chain,
    build_four_modes_2d_ecmc,
    build_ring_2d_ecmc,
    hyperplane_reflection_step,
)


def test_ring_2d_lifted_ecmc_and_hyperplane_reflection():
    """Exact marginal recovery on Atlas 2D Ring (rejection-free ECMC + alpha===1 hyperplane reflection)."""
    factors = build_ring_2d_ecmc(radius=2.5, sigma=0.30)
    ecmc = LiftedECMC(dim=2, factors=factors, config=ECMCConfig(sample_interval=1.4, refresh_interval=3.0))
    res = ecmc.sample(np.array([2.5, 0.0]), n_samples=4000, burn_in_samples=300, seed=11)

    assert res.accept_rate == 1.0
    assert res.n_handoffs > 500, "Ring ECMC should actively hand off velocity baton between x and y"

    # Numerical reference for E[r] and std[r] on 2D Ring pi(r) propto r * exp(-0.5*((r-2.5)/0.30)^2)
    r_grid = np.linspace(0.5, 4.5, 4001)
    w = r_grid * np.exp(-0.5 * ((r_grid - 2.5) / 0.30) ** 2)
    w /= np.sum(w)
    true_mean_r = float(np.sum(w * r_grid))
    true_std_r = float(np.sqrt(np.sum(w * (r_grid - true_mean_r) ** 2)))

    radii = np.linalg.norm(res.samples, axis=1)
    assert abs(float(np.mean(radii)) - true_mean_r) < 0.03, f"Ring E[r] {np.mean(radii)} vs {true_mean_r}"
    assert abs(float(np.std(radii)) - true_std_r) < 0.03, f"Ring std[r] {np.std(radii)} vs {true_std_r}"
    assert abs(float(np.mean(res.samples[:, 0]))) < 0.20
    assert abs(float(np.mean(res.samples[:, 1]))) < 0.20

    # Verify hyperplane reflection across random lines through origin has alpha === 1.0
    rng = np.random.default_rng(12)
    log_prob_ring = lambda q: -0.5 * ((float(np.hypot(q[0], q[1])) - 2.5) / 0.30) ** 2
    x = np.array([2.5, 0.1])
    acc_count = 0
    for _ in range(200):
        n = rng.standard_normal(2)
        x, acc = hyperplane_reflection_step(x, log_prob_ring, n, np.zeros(2), rng)
        acc_count += int(acc)
    assert acc_count == 200, "Origin hyperplane reflection on Ring must be 100% rejection-free"


def test_four_modes_symmetric_rejection_free_and_atlas_unequal_weights():
    """Verify embedded-cluster hyperplane reflections leap across zero-density chasms on Four Modes."""
    # 1) Symmetric Four Modes at (+/-2.5, +/-2.5): hyperplane reflections across x=0 and y=0 have alpha === 1!
    sym_modes = np.array(
        [
            [-2.5, -2.5, 0.40, 0.25],
            [2.5, -2.5, 0.40, 0.25],
            [2.5, 2.5, 0.40, 0.25],
            [-2.5, 2.5, 0.40, 0.25],
        ]
    )
    factors_sym, lp_sym = build_four_modes_2d_ecmc(sym_modes)
    ecmc_sym = LiftedECMC(dim=2, factors=factors_sym, config=ECMCConfig(sample_interval=0.8, refresh_interval=2.0))

    rng = np.random.default_rng(21)
    x = np.array([-2.5, -2.5])
    samples_sym = np.empty((2500, 2))
    ref_acc = 0
    normals = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, -1.0])]
    for i in range(2500):
        # Short rejection-free ECMC trajectory inside mode
        x = ecmc_sym.sample(x, n_samples=1, burn_in_samples=0, seed=int(rng.integers(1 << 30))).samples[0]
        # Exact symmetry hyperplane reflection across zero-density chasm
        n = normals[int(rng.integers(0, len(normals)))]
        x, acc = hyperplane_reflection_step(x, lp_sym, n, np.zeros(2), rng)
        ref_acc += int(acc)
        samples_sym[i] = x

    assert ref_acc == 2500, f"Symmetric Four Modes hyperplane flip must have alpha===1, got {ref_acc}/2500"
    dists = np.linalg.norm(samples_sym[:, None, :] - sym_modes[None, :, :2], axis=-1)
    emp_w_sym = np.bincount(np.argmin(dists, axis=1), minlength=4) / len(samples_sym)
    assert np.max(np.abs(emp_w_sym - 0.25)) < 0.04, f"Sym Four Modes weights: {emp_w_sym}"

    # 2) Atlas unequal-weight Four Modes [0.30, 0.25, 0.25, 0.20]
    atlas_modes = np.array(
        [
            [-2.5, -2.2, 0.42, 0.30],
            [2.5, -2.0, 0.42, 0.25],
            [2.4, 2.3, 0.42, 0.25],
            [-2.2, 2.5, 0.45, 0.20],
        ]
    )
    factors_a, lp_a = build_four_modes_2d_ecmc(atlas_modes)
    ecmc_a = LiftedECMC(dim=2, factors=factors_a, config=ECMCConfig(sample_interval=0.8, refresh_interval=2.0))
    x = np.array([-2.5, -2.2])
    samples_a = np.empty((3500, 2))
    anchor = np.mean(atlas_modes[:, :2], axis=0)
    for i in range(3500):
        x = ecmc_a.sample(x, n_samples=1, burn_in_samples=0, seed=int(rng.integers(1 << 30))).samples[0]
        n = normals[int(rng.integers(0, len(normals)))]
        x, _ = hyperplane_reflection_step(x, lp_a, n, anchor, rng)
        samples_a[i] = x

    dists_a = np.linalg.norm(samples_a[:, None, :] - atlas_modes[None, :, :2], axis=-1)
    emp_w_a = np.bincount(np.argmin(dists_a, axis=1), minlength=4) / len(samples_a)
    true_w_a = atlas_modes[:, 3]
    assert np.max(np.abs(emp_w_a - true_w_a)) < 0.045, f"Atlas Four Modes weights {emp_w_a} vs {true_w_a}"


def test_coupled_10d_gaussian_chain_ecmc_and_wolff():
    """Verify exact analytical covariance recovery on a coupled 10D Gaussian chain for BOTH ECMC and Wolff."""
    dim = 10
    factors, wolff, exact_cov = build_coupled_gaussian_chain(dim=dim, mass_sq=0.5, coupling=1.5)
    exact_std = np.sqrt(np.diag(exact_cov))

    # 1) Pure rejection-free Lifted ECMC (analytical event times + pure baton handoffs!)
    ecmc = LiftedECMC(dim=dim, factors=factors, config=ECMCConfig(sample_interval=3.0, refresh_interval=8.0))
    res_ecmc = ecmc.sample(np.zeros(dim), n_samples=5000, burn_in_samples=500, seed=31)
    assert res_ecmc.accept_rate == 1.0
    assert res_ecmc.n_handoffs > res_ecmc.n_reflections, "Coupled chain should hand off baton more than reflect"

    emp_cov_ecmc = np.cov(res_ecmc.samples, rowvar=False)
    emp_std_ecmc = np.sqrt(np.diag(emp_cov_ecmc))
    assert np.max(np.abs(np.mean(res_ecmc.samples, axis=0))) < 0.12
    assert np.max(np.abs(emp_std_ecmc - exact_std) / exact_std) < 0.09
    # Check nearest-neighbor correlation matches exact covariance!
    nn_true = np.array([exact_cov[i, i + 1] for i in range(dim - 1)])
    nn_emp = np.array([emp_cov_ecmc[i, i + 1] for i in range(dim - 1)])
    assert np.max(np.abs(nn_emp - nn_true)) < 0.12

    # 2) Hybrid ECMC + Wolff FK cluster flips (alpha === 1.0!)
    rng = np.random.default_rng(32)
    x = np.zeros(dim)
    samples_w = np.empty((3500, dim))
    n_acc = 0
    cluster_sizes = []
    for i in range(3500):
        x = ecmc.sample(x, n_samples=1, burn_in_samples=0, seed=int(rng.integers(1 << 30))).samples[0]
        x, acc, csize = wolff.wolff_step(x, rng, pivot=0.0)
        n_acc += int(acc)
        cluster_sizes.append(csize)
        samples_w[i] = x

    assert n_acc == 3500, f"Symmetric Gaussian chain Wolff must be rejection-free (alpha===1), got {n_acc}/3500"
    assert float(np.mean(cluster_sizes)) > 1.5, "Wolff should form multi-site coupled clusters"
    emp_cov_w = np.cov(samples_w, rowvar=False)
    assert np.max(np.abs(np.mean(samples_w, axis=0))) < 0.10
    assert np.max(np.abs(np.diag(emp_cov_w) - np.diag(exact_cov))) < 0.16


def test_coupled_10d_nongaussian_phi4_chain_cluster_tunneling():
    """Verify Wolff FK flips coupled 10D non-Gaussian phi^4 double-well chain with alpha===1."""
    dim = 10
    factors, wolff = build_coupled_phi4_chain(dim=dim, well_a=1.4, quartic_c=0.8, coupling=1.2)
    ecmc = LiftedECMC(dim=dim, factors=factors, config=ECMCConfig(sample_interval=2.0, refresh_interval=6.0))

    # Start deep in the +1.4 magnetized basin; Wolff FK flips the entire coupled chain to -1.4 with alpha===1!
    rng = np.random.default_rng(41)
    x = np.full(dim, 1.4, dtype=np.float64)
    samples = np.empty((2500, dim))
    n_acc = 0
    cluster_sizes = []
    for i in range(2500):
        x = ecmc.sample(x, n_samples=1, burn_in_samples=0, seed=int(rng.integers(1 << 30))).samples[0]
        x, acc, csize = wolff.wolff_step(x, rng, pivot=0.0)
        n_acc += int(acc)
        cluster_sizes.append(csize)
        samples[i] = x

    assert n_acc == 2500, f"Symmetric phi^4 chain Wolff must be 100% rejection-free, got {n_acc}/2500"
    assert float(np.mean(cluster_sizes)) > 3.5, f"Expected multi-site ferromagnetic clusters, got {np.mean(cluster_sizes)}"

    # Magnetization m = mean(x_i) should switch cleanly between +well and -well, so E[m] ~ 0
    mag = np.mean(samples, axis=1)
    sign_flips = int(np.sum(np.sign(mag[1:]) != np.sign(mag[:-1])))
    assert sign_flips > 300, f"Expected rapid global basin tunneling, got {sign_flips} sign flips"
    assert abs(float(np.mean(mag))) < 0.14, f"Symmetry broken: E[m] = {np.mean(mag)}"
    # Confirm system is genuinely bimodal/magnetized (not collapsed at 0)
    assert float(np.mean(np.abs(mag))) > 0.60, f"Expected magnetized basins |m| > 0.6, got {np.mean(np.abs(mag))}"
