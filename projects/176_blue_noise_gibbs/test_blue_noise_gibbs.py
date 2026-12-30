"""Tests for 176 · Blue Noise as a Lattice Gibbs Ensemble (Backward-Truncated Parallel Sampler)."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from blue_noise_gibbs import (  # noqa: E402
    backward_lightcone_tile_sample,
    banana_log_prob_batch,
    build_density_adaptive_lattice_2d,
    build_repulsive_lattice_2d,
    build_repulsive_lattice_nd,
    four_modes_log_prob_batch,
    generate_event_tape,
    jittered_is_estimate,
    pair_correlation_2d,
    ring_log_prob_batch,
    run_global_from_tape,
    sample_gibbs_chain,
    structure_factor_2d,
)


def test_hyperuniform_structure_factor_and_pair_correlation_dip():
    """Verify strong low-k structure-factor dip S(k) -> 0 and short-r g(r) -> 0 vs Poisson."""
    model = build_repulsive_lattice_2d(
        32, 32, np.zeros(2), np.ones(2), beta=4.5, radius_cells=2.4, periodic=True
    )
    model.h[:] = 2.0
    configs, _ = sample_gibbs_chain(
        model, n_draws=24, burn_in_sweeps=30, thin_sweeps=5, seed=1760
    )
    rng = np.random.default_rng(1761)
    centers = model.cell_centers()

    s_bn_all, s_po_all = [], []
    g_bn_all, g_po_all = [], []
    for eta in configs:
        occ = np.where(eta == 1)[0]
        pts_bn = (centers[occ] + (rng.random((len(occ), 2)) - 0.5) * model.cell_size) % 1.0
        pts_po = rng.random((len(occ), 2))

        _, s_bn = structure_factor_2d(pts_bn, 1.0, k_max=10)
        _, s_po = structure_factor_2d(pts_po, 1.0, k_max=10)
        s_bn_all.append(s_bn)
        s_po_all.append(s_po)

        _, g_bn = pair_correlation_2d(pts_bn, 1.0, r_max=0.18, n_bins=12)
        _, g_po = pair_correlation_2d(pts_po, 1.0, r_max=0.18, n_bins=12)
        g_bn_all.append(g_bn)
        g_po_all.append(g_po)

    mean_s_bn = np.mean(s_bn_all, axis=0)
    mean_s_po = np.mean(s_po_all, axis=0)
    mean_g_bn = np.mean(g_bn_all, axis=0)
    mean_g_po = np.mean(g_po_all, axis=0)

    low_k_bn = float(np.mean(mean_s_bn[:3]))
    low_k_po = float(np.mean(mean_s_po[:3]))
    short_r_bn = float(np.mean(mean_g_bn[:3]))
    short_r_po = float(np.mean(mean_g_po[:3]))

    print(
        f"\n[176 Hyperuniformity] low-k S(k): BlueNoise={low_k_bn:.3f} vs Poisson={low_k_po:.3f}; "
        f"short-r g(r): BlueNoise={short_r_bn:.3f} vs Poisson={short_r_po:.3f}"
    )
    assert low_k_bn < 0.30
    assert low_k_bn < 0.35 * low_k_po
    assert short_r_bn < 0.30
    assert short_r_po > 0.70


def test_backward_lightcone_parallel_tile_independence():
    """Verify parallel tile backward-truncated updates match global full-lattice updates!"""
    # Dobrushin regime (alpha < 1): causal backward light-cones decay exponentially!
    nx, ny = 24, 24
    model = build_repulsive_lattice_2d(
        nx, ny, np.zeros(2), np.ones(2), beta=0.45, radius_cells=1.5, periodic=False
    )
    model.h[:] = -0.3
    alpha = model.dobrushin_constant()
    assert alpha < 1.0, f"Expected Dobrushin contraction alpha < 1, got {alpha}"

    rng = np.random.default_rng(1762)
    eta_init = np.zeros(model.n_sites, dtype=np.int8)
    tape = generate_event_tape(model.n_sites, n_sweeps=8, rng=rng)
    eta_global = run_global_from_tape(model, tape, eta_init)

    # Partition 24x24 grid into 4 disjoint 12x12 spatial tiles; test collar widths W=2 and W=6
    tiles = [
        (0, 12, 0, 12),
        (0, 12, 12, 24),
        (12, 24, 0, 12),
        (12, 24, 12, 24),
    ]

    for collar_w, min_match in [(2, 0.96), (6, 0.995)]:
        eta_parallel = np.empty_like(eta_global)
        total_events = 0
        total_trunc = 0
        for r0, r1, c0, c1 in tiles:
            tile_sites = np.array(
                [i * ny + j for i in range(r0, r1) for j in range(c0, c1)],
                dtype=np.int32,
            )
            collar_mask = np.zeros(model.n_sites, dtype=bool)
            for i in range(max(0, r0 - collar_w), min(nx, r1 + collar_w)):
                for j in range(max(0, c0 - collar_w), min(ny, c1 + collar_w)):
                    collar_mask[i * ny + j] = True

            tile_eta, n_ev, n_tr = backward_lightcone_tile_sample(
                model, tape, tile_sites, collar_mask, eta_init
            )
            eta_parallel[tile_sites] = tile_eta
            total_events += n_ev
            total_trunc += n_tr

        match_rate = float(np.mean(eta_parallel == eta_global))
        print(
            f"\n[176 Parallel Tiles W={collar_w}] Dobrushin={alpha:.3f} "
            f"match_rate={match_rate:.4f} (truncations={total_trunc}, "
            f"avg_tile_events={total_events / 4:.0f}/{len(tape.sites)})"
        )
        assert match_rate >= min_match
        if total_trunc == 0:
            # Mathematical theorem: zero boundary truncations => BIT-FOR-BIT EXACT match!
            assert np.array_equal(eta_parallel, eta_global)


def test_low_variance_is_integration_four_modes_banana_ring():
    """Verify exact T2 IS moments AND variance reduction vs matched-N i.i.d. Poisson on 2D Atlas targets."""
    rng_eval = np.random.default_rng(1763)

    # Helper: run independent calibration for p_i, then compare variance over R=24 draws
    def eval_target(
        name: str,
        log_prob_batch,
        lo: np.ndarray,
        hi: np.ndarray,
        test_fn,
        true_val: float,
        tol: float,
    ) -> tuple[float, float, float]:
        model = build_density_adaptive_lattice_2d(
            log_prob_batch,
            nx=28,
            ny=28,
            lo=lo,
            hi=hi,
            target_mean_occ=0.22,
            beta=2.6,
            radius_cells=2.1,
            floor_occ=0.02,
        )
        # Independent calibration chain for exact Rao-Blackwellized marginal inclusion probs p_i
        _, rb_probs = sample_gibbs_chain(
            model, n_draws=40, burn_in_sweeps=25, thin_sweeps=4, seed=901
        )
        # Production draws from an independent seed
        configs, _ = sample_gibbs_chain(
            model, n_draws=28, burn_in_sweeps=25, thin_sweeps=5, seed=902
        )

        # Matched-N independent Bernoulli/Poisson draws with identical marginal probabilities rb_probs!
        est_bn = []
        est_iid = []
        for eta in configs:
            pts_bn, w_bn, _ = jittered_is_estimate(
                model, eta, rb_probs, log_prob_batch, rng_eval
            )
            est_bn.append(float(np.sum(w_bn * test_fn(pts_bn))))

            eta_iid = (rng_eval.random(model.n_sites) < rb_probs).astype(np.int8)
            pts_iid, w_iid, _ = jittered_is_estimate(
                model, eta_iid, rb_probs, log_prob_batch, rng_eval
            )
            est_iid.append(float(np.sum(w_iid * test_fn(pts_iid))))

        mean_bn = float(np.mean(est_bn))
        var_bn = float(np.var(est_bn, ddof=1))
        var_iid = float(np.var(est_iid, ddof=1))
        var_ratio = var_iid / max(var_bn, 1e-12)
        print(
            f"\n[176 {name}] T2_est={mean_bn:.4f} (true {true_val:.4f}), "
            f"var_BN={var_bn:.5f} vs var_IID={var_iid:.5f} (variance reduction {var_ratio:.2f}x)"
        )
        assert abs(mean_bn - true_val) < tol
        return mean_bn, var_bn, var_ratio

    # 1. Four Modes: estimate P(x0 > 0) = 0.50 and E[x0^2] = 2.2^2 + 0.65^2 = 5.2625
    _, _, vr_4m = eval_target(
        "FourModes E[x0^2]",
        four_modes_log_prob_batch,
        lo=np.array([-5.0, -5.0]),
        hi=np.array([5.0, 5.0]),
        test_fn=lambda X: X[:, 0] ** 2,
        true_val=2.2**2 + 0.65**2,
        tol=0.18,
    )

    # 2. Banana (a=1.0, b=0.75, c=0.45): E[x1^2] = 0.75^2 + 2 * 0.45^2 = 0.9675
    _, _, vr_ban = eval_target(
        "Banana E[x1^2]",
        banana_log_prob_batch,
        lo=np.array([-4.5, -3.5]),
        hi=np.array([4.5, 6.0]),
        test_fn=lambda X: X[:, 1] ** 2,
        true_val=0.75**2 + 2.0 * (0.45**2),
        tol=0.10,
    )

    # 3. Ring (radius=2.4, width=0.40): E[r] approx 2.465
    _, _, vr_ring = eval_target(
        "Ring E[r]",
        ring_log_prob_batch,
        lo=np.array([-4.5, -4.5]),
        hi=np.array([4.5, 4.5]),
        test_fn=lambda X: np.linalg.norm(X, axis=1),
        true_val=2.465,
        tol=0.06,
    )

    # Blue noise should outperform matched-N i.i.d. Bernoulli on average!
    assert np.mean([vr_4m, vr_ban, vr_ring]) > 1.3


def test_blue_noise_gibbs_6d_sanity():
    """d = 6 sanity check: 3^6 = 729 lattice cells with nearest-neighbor repulsion + T2 IS."""
    d = 6
    shape = (3,) * d  # 729 cells
    lo = np.full(d, -3.0)
    hi = np.full(d, 3.0)

    def lp_6d(X: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum((X / 0.9) ** 2, axis=1)

    model = build_repulsive_lattice_nd(shape, lo, hi, beta=0.65)
    centers = model.cell_centers()
    lp_c = lp_6d(centers)
    p_norm = np.exp(lp_c - np.max(lp_c))
    p_des = np.clip(0.08 + 0.50 * p_norm, 0.08, 0.65)
    nbr_p = np.where(model.nbr_idx >= 0, p_des[np.maximum(model.nbr_idx, 0)], 0.0)
    model.h = np.log(p_des / (1.0 - p_des)) + np.sum(model.nbr_J * nbr_p, axis=1)

    _, rb_probs = sample_gibbs_chain(
        model, n_draws=30, burn_in_sweeps=20, thin_sweeps=3, seed=601
    )
    configs, _ = sample_gibbs_chain(
        model, n_draws=25, burn_in_sweeps=20, thin_sweeps=4, seed=602
    )

    rng = np.random.default_rng(603)
    var_ests_bn, var_ests_iid = [], []
    for eta in configs:
        pts, w, _ = jittered_is_estimate(model, eta, rb_probs, lp_6d, rng)
        var_ests_bn.append(float(np.sum(w * np.mean(pts**2, axis=1))))

        eta_iid = (rng.random(model.n_sites) < rb_probs).astype(np.int8)
        pts_i, w_i, _ = jittered_is_estimate(model, eta_iid, rb_probs, lp_6d, rng)
        var_ests_iid.append(float(np.sum(w_i * np.mean(pts_i**2, axis=1))))

    # Truncated N(0, 0.9^2) on [-3, 3] has variance ~ 0.803
    mean_est = float(np.mean(var_ests_bn))
    vr = float(np.var(var_ests_iid, ddof=1) / max(np.var(var_ests_bn, ddof=1), 1e-12))
    print(
        f"\n[176 Gauss-6D] T2 E[x^2]={mean_est:.4f} (true ~0.803), "
        f"variance reduction vs IID={vr:.2f}x"
    )
    assert abs(mean_est - 0.803) < 0.08
    assert vr > 1.0
