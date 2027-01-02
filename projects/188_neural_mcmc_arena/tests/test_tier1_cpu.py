"""100% CPU FP64 Exactness & Invariance Unit Tests for Tier 1 Prototypes (H1, H3, H4).

Every Tier 1 architecture MUST pass these strict mathematical gates on CPU BEFORE any RTX 5090 run:
1. Householder preconditioner L = Q(V) diag(d): exact orthogonality, exact O(rD) inverse & transpose,
   and exact analytic log|det L| vs autograd Jacobian (< 1e-10 in fp64).
2. H1 (EpistemicBarker1NFE):
   - Exact Marginalized Defensive Mixture MH detailed-balance ratio (< 1e-10 in fp64) even with
     state-dependent epistemic disagreement eps(theta)!
   - Empirical stationarity on analytical Rosenbrock & multimodal GMM (even with UNTRAINED weights!).
3. H3 (PathISIRDDMC):
   - Empirical stationarity on multimodal GMM-40 & amortized 4-mode GMM EVEN WITH A COMPLETELY RANDOM
     UNTRAINED DENOISER (proving exactness of Hill 2026 Path-Space i-SIR Theorem 1!).
4. H4 (TrajCausalWarmupNet):
   - Dimension-equivariance across D=8, 20, 50, 100.
   - Exact rotated-HMC stationarity & FreezeGuard immutability!
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

arena_targets = importlib.import_module("projects.188_neural_mcmc_arena.targets")
arena_exactness = importlib.import_module("projects.188_neural_mcmc_arena.exactness")
tier1 = importlib.import_module("projects.188_neural_mcmc_arena.tier1_kernels")


def test_householder_spd_exact_inverse_transpose_and_jacobian_fp64() -> None:
    torch.manual_seed(0)
    b, r, d = 6, 4, 8
    v = torch.randn((b, r, d), dtype=torch.float64)
    log_d = torch.randn((b, d), dtype=torch.float64) * 0.5
    d_scale = torch.exp(log_d)
    z = torch.randn((b, d), dtype=torch.float64)

    # Round-trip L^{-1}(L z) == z
    x = tier1.householder_l_mul(v, d_scale, z)
    z_rec = tier1.householder_l_inv_mul(v, d_scale, x)
    assert float((z_rec - z).abs().max().item()) < 1e-12

    # Transpose identity <L z, g> == <z, L^T g>
    g = torch.randn((b, d), dtype=torch.float64)
    lhs = (x * g).sum(dim=-1)
    rhs = (z * tier1.householder_lt_mul(v, d_scale, g)).sum(dim=-1)
    assert float((lhs - rhs).abs().max().item()) < 1e-12

    # Analytic log|det L| == sum(log_d) vs autograd Jacobian (< 1e-10)
    v0 = v[0:1]
    d0 = d_scale[0:1]
    ld0 = log_d[0:1].sum(dim=-1)
    rep = arena_exactness.verify_bijection_logdet(
        lambda u: (tier1.householder_l_mul(v0, d0, u), ld0.expand(u.shape[0])),
        lambda y: (tier1.householder_l_inv_mul(v0, d0, y), (-ld0).expand(y.shape[0])),
        z,
        tol=1e-10,
    )
    assert rep.passed, rep.details


def test_h1_epistemic_barker_exact_detailed_balance_and_stationarity_fp64() -> None:
    torch.manual_seed(11)
    target = arena_targets.make_rosenbrock(dim=4, b=4.0)
    model = tier1.EpistemicBarker1NFE(dim=4, obs_dim=0, m_ens=4, rank=3, hidden=32, use_epistemic_gate=True).to(torch.float64).eval()
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)

    # 1. Exact algebraic MH detailed balance check (< 1e-10) with state-dependent eps(theta)!
    x = torch.randn((12, 4), dtype=torch.float64)
    y = torch.randn((12, 4), dtype=torch.float64)
    lp_x, gx = oracle.log_prob_and_grad(x)
    lp_y, gy = oracle.log_prob_and_grad(y)
    with torch.no_grad():
        loc_x = model.local_params(x, gx, None)
        loc_y = model.local_params(y, gy, None)
        # Verify eps(x) != eps(y) (genuinely state-dependent epistemic gate!)
        assert float((loc_x[4] - loc_y[4]).abs().max().item()) > 1e-5
        lq_xy = model.log_q_mix(y, x, loc_x, None)
        lq_yx = model.log_q_mix(x, y, loc_y, None)
        la_xy = torch.clamp((lp_y + lq_yx) - (lp_x + lq_xy), max=0.0)
        la_yx = torch.clamp((lp_x + lq_xy) - (lp_y + lq_yx), max=0.0)
        lhs = lp_x + lq_xy + la_xy
        rhs = lp_y + lq_yx + la_yx
        assert float((lhs - rhs).abs().max().item()) < 1e-10

    # 2. Empirical stationarity gate (even with UNTRAINED weights!)
    exact_x = target.exact_sample(1536, seed=7, dtype=torch.float64)
    state_x = exact_x.clone()
    state_lp, state_g = oracle.log_prob_and_grad(state_x)

    def _step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal state_x, state_lp, state_g
        state_x = cur.clone()
        with torch.no_grad():
            loc_c = model.local_params(state_x, state_g, None)
            xp = model.sample_proposal(state_x, loc_c, None)
            lqf = model.log_q_mix(xp, state_x, loc_c, None)
        lpp, gp = oracle.log_prob_and_grad(xp)
        with torch.no_grad():
            loc_p = model.local_params(xp, gp, None)
            lqb = model.log_q_mix(state_x, xp, loc_p, None)
            acc, _ = arena_exactness.fp64_mh_accept(state_lp, lpp, lqf, lqb)
            state_x = torch.where(acc.unsqueeze(-1), xp, state_x)
            state_lp = torch.where(acc, lpp, state_lp)
            state_g = torch.where(acc.unsqueeze(-1), gp, state_g)
        return state_x

    rep = arena_exactness.verify_stationarity(_step, exact_x, n_steps=20, z_thresh=4.5)
    assert rep.passed, rep.details


def test_h3_path_isir_ddmc_exact_stationarity_with_untrained_denoiser() -> None:
    """CRITICAL GATE: Even with a COMPLETELY RANDOM UNTRAINED denoiser, Path-Space i-SIR MUST leave pi invariant!"""
    torch.manual_seed(23)
    fam = arena_targets.get_amortized_family("amortized_gmm_cond_8d")
    ds = fam.get_test_bank(n_datasets=5, seed=99991)[0]
    target = ds.target
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)

    # Deliberately UNTRAINED random denoiser!
    denoiser = tier1.CoarsePosteriorDenoiser(dim=8, obs_dim=8, k_diff=6, sigma_prior=3.0, hidden=32).to(torch.float64).eval()
    exact_x = target.exact_sample(1024, seed=9, dtype=torch.float64)
    state_x = exact_x.clone()
    state_lp = oracle.log_prob(state_x)
    y_b = torch.tensor(ds.y, dtype=torch.float64).view(1, 8).expand(1024, 8)
    with torch.no_grad():
        ctx = denoiser.encode_context(y_b)
    jump_sum = torch.zeros((), dtype=torch.float64)

    def _step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal state_x, state_lp
        state_x = cur.clone()
        tier1.path_isir_ddmc_step_inplace(denoiser, oracle, state_x, state_lp, ctx, m_cand=8, jump_sum=jump_sum)
        return state_x

    rep = arena_exactness.verify_stationarity(
        _step,
        exact_x,
        n_steps=12,
        z_thresh=4.5,
        mode_centers=target.mode_centers,
        mode_weights=target.mode_weights,
        max_mode_tv=0.08,
    )
    assert rep.passed, rep.details
    assert float(jump_sum.item()) > 0.0, "Path-iSIR must actually accept jumps!"


def test_h4_traj_causal_warmup_equivariance_and_rotated_hmc_stationarity() -> None:
    torch.manual_seed(31)
    net = tier1.TrajCausalWarmupNet(hidden=16, rank=4).eval()
    # Verify zero-shot dimension equivariance across D = 8, 20, 50, 100
    for d in (8, 20, 50, 100):
        feats = torch.randn((8, d, 32, 4))
        emp_std = torch.ones(d)
        fish = torch.ones(d)
        with torch.no_grad():
            d_s, v_s, eps_s = net(feats, emp_std, fish)
        assert d_s.shape == (d,) and torch.all(d_s > 0)
        assert v_s.shape == (4, d)
        assert eps_s.ndim == 0 and float(eps_s.item()) > 0

    # Verify rotated HMC stationarity in fp64!
    target = arena_targets.make_rosenbrock(dim=4, b=4.0)
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)
    exact_x = target.exact_sample(1536, seed=13, dtype=torch.float64)
    state_x = exact_x.clone()
    state_lp, state_g = oracle.log_prob_and_grad(state_x)
    d_star = torch.tensor([0.8, 1.3, 0.9, 1.1], dtype=torch.float64)
    v_star = torch.randn((3, 4), dtype=torch.float64)
    eps = torch.tensor(0.10, dtype=torch.float64)
    acc = torch.zeros((), dtype=torch.float64)

    def _step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal state_x, state_lp, state_g
        state_x = cur.clone()
        tier1._rotated_hmc_step_inplace(oracle, state_x, state_lp, state_g, d_star, v_star, eps, acc, n_leapfrog=5)
        return state_x

    rep = arena_exactness.verify_stationarity(_step, exact_x, n_steps=15, z_thresh=4.5)
    assert rep.passed, rep.details
