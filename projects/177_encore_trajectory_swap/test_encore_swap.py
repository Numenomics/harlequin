"""Tests for 177 · ENCORE: Trajectory-Space Non-Equilibrium Replica Exchange + DEO Swaps."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from encore_swap import (  # noqa: E402
    BridgeTarget,
    ENCOREConfig,
    ENCORESampler,
    make_banana_target,
    make_four_modes_target,
    make_neals_funnel_target,
)


def test_exact_truncation_equivalence_to_time_reversal_detailed_balance():
    """Verify exact detailed balance of ENCORE extend/truncate swap on a discrete state space!

    On a finite state space S = {0, 1, 2, 3}, we explicitly compute the exact
    extended path-space stationary law Pi_0(x_0) * Pi_1(y_0, y_1) and the full
    transition matrix T of the ENCORE extend/truncate swap kernel, verifying
    exact detailed balance: Pi(state) * T(state -> state') == Pi(state') * T(state' -> state)
    to machine precision (< 1e-14)!
    """
    S = 4
    pi0 = np.array([0.40, 0.30, 0.20, 0.10])
    pi1 = np.array([0.10, 0.15, 0.35, 0.40])
    # Single-step annealed bridge: gamma_0 = 0 -> gamma_1 = 0.5 -> gamma_2 = 1.0
    # Use a 1-micro-step bridge u_0 = x_0, u_1 ~ K_1(. | x_0) where K_1 is pi1-reversible!
    # Construct an explicit pi1-reversible Metropolis transition matrix K_1(j | i):
    Q_prop = np.full((S, S), 1.0 / S)
    K1 = np.zeros((S, S))
    for i in range(S):
        for j in range(S):
            if i != j:
                K1[i, j] = Q_prop[i, j] * min(1.0, pi1[j] / pi1[i])
        K1[i, i] = 1.0 - np.sum(K1[i])
    # Verify K1 is strictly pi1-reversible: pi1[i] K1[i, j] == pi1[j] K1[j, i]
    assert np.allclose(pi1[:, None] * K1, pi1[None, :] * K1.T, atol=1e-15)

    # Extended path-space target:
    # Replica 0 state: x0 with law Pi_0(x0) = pi0[x0]
    # Replica 1 state: (y0, y1) with law Pi_1(y0, y1) = pi1[y1] * K1[y1, y0] (exact time-reversal!)
    # Notice marginal of y1 is sum_{y0} pi1[y1] * K1[y1, y0] = pi1[y1] EXACTLY!
    Pi_joint = np.zeros((S, S, S))  # (x0, y0, y1)
    for x0 in range(S):
        for y0 in range(S):
            for y1 in range(S):
                Pi_joint[x0, y0, y1] = pi0[x0] * pi1[y1] * K1[y1, y0]
    assert abs(np.sum(Pi_joint) - 1.0) < 1e-15
    assert np.allclose(np.sum(Pi_joint, axis=(0, 1)), pi1, atol=1e-15)

    # ENCORE swap kernel from (x0, (y0, y1)):
    #   Extend x0 -> (x0, x1) with x1 ~ K1[x0, .], work dw_x = log(pi1[x0] / pi0[x0])
    #   Truncate (y0, y1) -> y0, stored work dw_y = log(pi1[y0] / pi0[y0])
    #   Accept with alpha = min(1, exp(dw_x - dw_y)) -> new state (y0, (x0, x1))!
    max_db_err = 0.0
    for x0 in range(S):
        for y0 in range(S):
            for y1 in range(S):
                for x1 in range(S):
                    # Forward transition (x0, y0, y1) -> (y0, x0, x1)
                    alpha_fwd = min(1.0, (pi1[x0] / pi0[x0]) / (pi1[y0] / pi0[y0]))
                    p_fwd = K1[x0, x1] * alpha_fwd
                    # Reverse transition (y0, x0, x1) -> (x0, y0, y1)
                    alpha_rev = min(1.0, (pi1[y0] / pi0[y0]) / (pi1[x0] / pi0[x0]))
                    p_rev = K1[y0, y1] * alpha_rev

                    lhs = Pi_joint[x0, y0, y1] * p_fwd
                    rhs = Pi_joint[y0, x0, x1] * p_rev
                    max_db_err = max(max_db_err, abs(lhs - rhs))

    print(f"\n[177 exact DB proof] max |Pi(s) T(s->s') - Pi(s') T(s'->s)| = {max_db_err:.2e}")
    assert max_db_err < 1e-15


def test_four_modes_exact_invariance_and_deo_vs_reo_speedup():
    """Verify zero bias on asymmetric Four Modes AND ballistic DEO round-trip speedup vs REO!"""
    target = make_four_modes_target()
    centers = np.array([[-3.2, -3.2], [-3.2, 3.2], [3.2, -3.2], [3.2, 3.2]])
    true_w = np.array([0.15, 0.35, 0.30, 0.20])

    # Run with L=10 levels so O(1/L) vs O(1/L^2) round-trip speedup is unmistakable!
    cfg_reo = ENCOREConfig(
        n_levels=10, bridge_steps=6, ref_scale=3.2, step_scale_cold=0.55,
        step_scale_hot=1.8, schedule="reo", beta_power=1.5
    )
    cfg_deo = ENCOREConfig(
        n_levels=10, bridge_steps=6, ref_scale=3.2, step_scale_cold=0.55,
        step_scale_hot=1.8, schedule="deo", beta_power=1.5
    )

    res_reo = ENCORESampler(target, cfg_reo).sample(n_sweeps=3000, burn_in=300, seed=1770)
    res_deo = ENCORESampler(target, cfg_deo).sample(n_sweeps=3000, burn_in=300, seed=1771)

    def mode_tv(X: np.ndarray) -> tuple[np.ndarray, float]:
        assign = np.argmin(
            np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2), axis=1
        )
        emp = np.bincount(assign, minlength=4) / len(assign)
        return emp, 0.5 * float(np.sum(np.abs(emp - true_w)))

    w_reo, tv_reo = mode_tv(res_reo.samples)
    w_deo, tv_deo = mode_tv(res_deo.samples)
    speedup = res_deo.round_trip_rate / max(res_reo.round_trip_rate, 1e-12)

    print(
        f"\n[177 FourModes L=10]\n"
        f"  REO: weights={np.round(w_reo, 4)} TV={tv_reo:.4f} swap_acc={res_reo.mean_swap_accept:.3f} "
        f"round_trips={res_reo.round_trips} ({res_reo.round_trip_rate:.4f}/sweep)\n"
        f"  DEO: weights={np.round(w_deo, 4)} TV={tv_deo:.4f} swap_acc={res_deo.mean_swap_accept:.3f} "
        f"round_trips={res_deo.round_trips} ({res_deo.round_trip_rate:.4f}/sweep)\n"
        f"  DEO vs REO round-trip speedup: {speedup:.2f}x"
    )
    assert tv_deo < 0.045
    assert tv_reo < 0.08
    assert res_deo.mean_swap_accept > 0.65
    assert speedup > 2.0


def test_neals_funnel_2d_and_banana_exact_moments():
    """Exact target invariance on 2D Neal's Funnel and 2D Banana."""
    # 1. 2D Neal's Funnel (sigma_v = 1.8): E[v] = 0, Var(v) = 3.24, E[z] = 0
    funnel = make_neals_funnel_target(dim=2, sigma_v=1.8)
    cfg_f = ENCOREConfig(
        n_levels=8, bridge_steps=7, ref_scale=2.5, step_scale_cold=0.5,
        step_scale_hot=1.8, schedule="deo", beta_power=1.6
    )
    res_f = ENCORESampler(funnel, cfg_f).sample(n_sweeps=3500, burn_in=400, seed=1772)
    v = res_f.samples[:, 0]
    z = res_f.samples[:, 1]
    print(
        f"\n[177 Funnel-2D DEO] swap_acc={res_f.mean_swap_accept:.3f} "
        f"round_trips={res_f.round_trips} "
        f"E[v]={v.mean():+.3f} (true 0.0) Var(v)={v.var():.3f} (true 3.24) "
        f"E[z]={z.mean():+.3f} min_v={v.min():.2f}"
    )
    assert abs(v.mean()) < 0.20
    assert abs(v.var() - 3.24) < 0.45
    assert abs(z.mean()) < 0.20
    assert v.min() < -3.0

    # 2. 2D Banana (a=1.0, b=0.7, c=0.5): E=[0, 0], Var=[1.0, 0.49 + 0.50 = 0.99]
    banana = make_banana_target(a=1.0, b=0.7, c=0.5)
    cfg_b = ENCOREConfig(
        n_levels=8, bridge_steps=6, ref_scale=2.2, step_scale_cold=0.55,
        step_scale_hot=1.6, schedule="deo", beta_power=1.5
    )
    res_b = ENCORESampler(banana, cfg_b).sample(n_sweeps=3000, burn_in=300, seed=1773)
    mean_b = res_b.samples.mean(axis=0)
    var_b = res_b.samples.var(axis=0)
    print(
        f"[177 Banana-2D DEO] swap_acc={res_b.mean_swap_accept:.3f} "
        f"round_trips={res_b.round_trips} "
        f"mean={np.round(mean_b, 3)} (true [0, 0]) var={np.round(var_b, 3)} (true [1.0, 0.99])"
    )
    assert np.allclose(mean_b, [0.0, 0.0], atol=0.12)
    assert np.allclose(var_b, [1.0, 0.99], atol=0.18)


def test_encore_6d_funnel_and_deo_speedup():
    """d = 6 sanity test: 6D Neal's Funnel (sigma_v=1.5) exact moments + DEO round-trip speedup."""
    funnel6 = make_neals_funnel_target(dim=6, sigma_v=1.5)
    cfg_deo6 = ENCOREConfig(
        n_levels=12, bridge_steps=8, ref_scale=2.2, step_scale_cold=0.35,
        step_scale_hot=1.3, schedule="deo", beta_power=1.8
    )
    cfg_reo6 = ENCOREConfig(
        n_levels=12, bridge_steps=8, ref_scale=2.2, step_scale_cold=0.35,
        step_scale_hot=1.3, schedule="reo", beta_power=1.8
    )
    res_deo = ENCORESampler(funnel6, cfg_deo6).sample(n_sweeps=2500, burn_in=350, seed=1776)
    res_reo = ENCORESampler(funnel6, cfg_reo6).sample(n_sweeps=2500, burn_in=350, seed=1777)

    v = res_deo.samples[:, 0]
    speedup = res_deo.round_trip_rate / max(res_reo.round_trip_rate, 1e-12)
    print(
        f"\n[177 Funnel-6D L=12] DEO swap_acc={res_deo.mean_swap_accept:.3f} "
        f"E[v]={v.mean():+.3f} (true 0.0) Var(v)={v.var():.3f} (true 2.25) "
        f"RT_DEO={res_deo.round_trips} vs RT_REO={res_reo.round_trips} (speedup={speedup:.2f}x)"
    )
    assert abs(v.mean()) < 0.25
    assert abs(v.var() - 2.25) < 0.45
    assert res_deo.round_trips > res_reo.round_trips
    assert speedup > 1.8
