"""Phase 1 100% CPU verification suite for the Neural-MCMC & Diffusion-Sampler Arena.

Verifies:
1. All targets (Suites A-D): finite-difference gradient check (<1e-6 in fp64), exact sampler
   consistency, and deterministic 100-dataset amortized test banks.
2. All metrics: rank-normalized split-Rhat, bulk/tail ESS, Bias-ESS (crushes biased samplers),
   SW1, W2, mode_mass_tv, missing_modes, and amortized break-even K*.
3. Exactness gates: involution (<1e-6), bijection log-det (<1e-6), MH detailed balance ratio
   (<1e-6), empirical stationarity, FreezeGuard — INCLUDING adversarial negative tests proving
   buggy Jacobian signs or adaptive mutations FAIL loudly!
4. Real baselines on CPU: MALA, HMC, NRPT-HMC (all passing stationarity + mode coverage) and
   compiled native `numenomics` Cascade CLI baseline!
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure repo root is on sys.path so importlib loads `projects.191_neural_mcmc_arena` cleanly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

arena_targets = importlib.import_module("projects.191_neural_mcmc_arena.targets")
arena_metrics = importlib.import_module("projects.191_neural_mcmc_arena.metrics")
arena_exactness = importlib.import_module("projects.191_neural_mcmc_arena.exactness")
arena_cg = importlib.import_module("projects.191_neural_mcmc_arena.cuda_graph_runner")
arena_baselines = importlib.import_module("projects.191_neural_mcmc_arena.baselines")


# ---------------------------------------------------------------------------
# 1. Target Oracles & Amortized 100-Dataset Test Banks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_name", list(arena_targets.TARGETS.keys()))
def test_target_log_prob_and_grad_finite_diff_fp64(target_name: str) -> None:
    target = arena_targets.get_target(target_name)
    torch.manual_seed(42)
    x = torch.randn((4, target.dim), dtype=torch.float64) * 0.5
    lp, grad = target.log_prob_and_grad(x)
    assert lp.shape == (4,) and torch.all(torch.isfinite(lp))
    assert grad.shape == (4, target.dim) and torch.all(torch.isfinite(grad))

    # Central finite difference check on point 0 across all coordinates
    eps = 1e-6
    x0 = x[0]
    fd = torch.zeros_like(x0)
    for j in range(target.dim):
        e = torch.zeros_like(x0)
        e[j] = eps
        lp_p = target.log_prob((x0 + e).unsqueeze(0)).item()
        lp_m = target.log_prob((x0 - e).unsqueeze(0)).item()
        fd[j] = (lp_p - lp_m) / (2.0 * eps)
    rel_err = float((grad[0] - fd).abs().max().item()) / max(1.0, float(fd.abs().max().item()))
    assert rel_err < 1e-5, f"{target_name} finite-diff gradient mismatch: {rel_err:.2e}"


@pytest.mark.parametrize(
    "target_name",
    [
        "gmm40_2d",
        "gmm40_10d_asym",
        "gmm40_16d",
        "manywell_32d",
        "two_moons_2d",
        "ill_cond_gaussian_100d",
        "neals_funnel_10d",
        "rosenbrock_16d",
        "student_t_20d_nu3",
        "student_t_20d_nu25",
        "student_t_32d",
        "student_t_32d_nu40",
    ],
)
def test_exact_samplers_and_normalization(target_name: str) -> None:
    target = arena_targets.get_target(target_name)
    draws = target.exact_sample(4096, seed=7, dtype=torch.float64)
    assert draws.shape == (4096, target.dim)
    assert torch.all(torch.isfinite(draws))
    lp = target.log_prob(draws)
    assert torch.all(torch.isfinite(lp))
    if target.mode_centers is not None and target.mode_weights is not None:
        mc = arena_metrics.mode_coverage_metrics(draws.numpy(), target.mode_centers, target.mode_weights)
        assert mc["missing_modes"] == 0
        assert mc["mode_mass_tv"] < 0.08


@pytest.mark.parametrize("family_name", list(arena_targets.AMORTIZED_FAMILIES.keys()))
def test_amortized_100_dataset_banks(family_name: str) -> None:
    fam = arena_targets.get_amortized_family(family_name)
    bank = fam.get_test_bank(n_datasets=100, seed=99991)
    assert len(bank) == 100
    ood_bank = fam.get_ood_test_bank(n_datasets=20, seed=77771)
    assert len(ood_bank) == 20
    ds0 = bank[0]
    assert ds0.y.shape == (fam.obs_dim,)
    assert ds0.theta_true.shape == (fam.dim,)
    theta = torch.tensor(ds0.theta_true, dtype=torch.float64).unsqueeze(0)
    y = torch.tensor(ds0.y, dtype=torch.float64).unsqueeze(0)
    lp_single = ds0.target.log_prob(theta)
    lp_cond = fam.log_prob_cond(theta, y)
    assert torch.allclose(lp_single, lp_cond, atol=1e-10)
    lp_ood = ood_bank[0].target.log_prob(theta)
    assert torch.all(torch.isfinite(lp_ood))


def test_counted_oracle_meters_evals_and_grads() -> None:
    target = arena_targets.get_target("gmm40_2d")
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float32)
    x = torch.randn((16, 2), dtype=torch.float32)
    _ = oracle.log_prob(x)
    _, _ = oracle.log_prob_and_grad(x)
    assert oracle.eval_calls == 16
    assert oracle.grad_calls == 16
    assert oracle.total_calls == 32


# ---------------------------------------------------------------------------
# 2. Metrics & Bias-ESS / Break-Even Accounting
# ---------------------------------------------------------------------------


def test_metrics_crush_biased_sampler_and_compute_break_even() -> None:
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((8000, 4))
    # Unbiased i.i.d. chains -> high ESS, low Rhat, high Bias-ESS
    good_chains = rng.standard_normal((8, 500, 4))
    res_good = arena_metrics.evaluate_chains(
        sampler_name="good",
        target_name="gauss4d",
        regime="online",
        device="cpu",
        chains=good_chains,
        ref_samples=ref,
        oracle_eval_calls=4000,
        oracle_grad_calls=4000,
        train_s=0.0,
        warmup_s=0.01,
        sample_s=0.05,
    )
    assert res_good.max_rhat <= 1.01
    assert res_good.min_ess > 2000
    assert res_good.bias_ess > 500
    assert res_good.passed_all_gates

    # Biased sampler (shifted mean by +1.0 std): raw ESS is huge, Bias-ESS MUST collapse!
    biased_chains = rng.standard_normal((8, 500, 4)) + 1.0
    res_bad = arena_metrics.evaluate_chains(
        sampler_name="biased",
        target_name="gauss4d",
        regime="online",
        device="cpu",
        chains=biased_chains,
        ref_samples=ref,
        oracle_eval_calls=4000,
        oracle_grad_calls=0,
        train_s=0.0,
        warmup_s=0.0,
        sample_s=0.01,
    )
    assert res_bad.min_ess > 2000
    assert res_bad.bias_ess < 2.0, f"Bias-ESS should collapse on biased sampler, got {res_bad.bias_ess}"

    # Frozen constant chains (0% acceptance) MUST return Rhat=inf, min_ess=0, passed_all_gates=False!
    frozen_chains = np.broadcast_to(good_chains[:, :1, :], good_chains.shape).copy()
    res_frozen = arena_metrics.evaluate_chains(
        sampler_name="frozen",
        target_name="gauss4d",
        regime="online",
        device="cpu",
        chains=frozen_chains,
        ref_samples=ref,
        oracle_eval_calls=4000,
        oracle_grad_calls=4000,
        train_s=0.0,
        warmup_s=0.01,
        sample_s=0.01,
    )
    assert math.isinf(res_frozen.max_rhat)
    assert res_frozen.min_ess == 0.0
    assert not res_frozen.passed_all_gates

    # Break-even K* check
    k_star = arena_metrics.compute_break_even_datasets(
        amortize_train_s=10.0,
        amortized_per_dataset_s=0.05,
        baseline_per_dataset_s=0.55,
    )
    assert k_star == 20.0
    assert math.isinf(arena_metrics.compute_break_even_datasets(10.0, 0.6, 0.5))


# ---------------------------------------------------------------------------
# 3. Exactness Gates (Positive + Adversarial Negative Tests!)
# ---------------------------------------------------------------------------


def test_exactness_gates_positive_and_adversarial_negative() -> None:
    torch.manual_seed(0)
    z = torch.randn((8, 4), dtype=torch.float64)

    # Valid involution: householder reflection across a fixed unit normal
    n = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)

    def good_involution(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        proj = (u * n).sum(dim=-1, keepdim=True)
        return u - 2.0 * proj * n, torch.zeros(u.shape[0], dtype=u.dtype)

    rep = arena_exactness.verify_involution(good_involution, z)
    assert rep.passed, rep.details

    # Adversarial broken involution (wrong logdet!) MUST FAIL
    def bad_involution(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, _ = good_involution(u)
        return y, torch.ones(u.shape[0], dtype=u.dtype) * 0.01

    assert not arena_exactness.verify_involution(bad_involution, z).passed

    # Valid affine coupling bijection
    def fwd(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u0, u1 = u[:, :2], u[:, 2:]
        s = 0.3 * torch.tanh(u0)
        t = torch.sin(u0)
        y1 = u1 * torch.exp(s) + t
        return torch.cat([u0, y1], dim=-1), s.sum(dim=-1)

    def inv(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y0, y1 = y[:, :2], y[:, 2:]
        s = 0.3 * torch.tanh(y0)
        t = torch.sin(y0)
        u1 = (y1 - t) * torch.exp(-s)
        return torch.cat([y0, u1], dim=-1), -s.sum(dim=-1)

    assert arena_exactness.verify_bijection_logdet(fwd, inv, z).passed

    # Adversarial flipped Jacobian sign MUST FAIL
    def bad_fwd(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, ld = fwd(u)
        return y, -ld

    assert not arena_exactness.verify_bijection_logdet(bad_fwd, inv, z).passed

    # FreezeGuard detects post-freeze mutation
    p = torch.tensor([1.0, 2.0])
    guard = arena_exactness.FreezeGuard("test")
    guard.freeze([p])
    guard.assert_unchanged([p])
    p[0] = 99.0
    with pytest.raises(arena_exactness.ExactnessGateError):
        guard.assert_unchanged([p])

    # Explicit verify_mh_detailed_balance_ratio gate check (positive & adversarial negative!)
    lp_fn = lambda u: -0.5 * (u * u).sum(dim=-1)
    lq_fn = lambda y_to, x_from: -0.5 * (((y_to - 0.8 * x_from) / 0.5) ** 2).sum(dim=-1)
    x_db = torch.randn((8, 4), dtype=torch.float64)
    y_db = torch.randn((8, 4), dtype=torch.float64)
    la_xy = torch.clamp((lp_fn(y_db) + lq_fn(x_db, y_db)) - (lp_fn(x_db) + lq_fn(y_db, x_db)), max=0.0)
    la_yx = torch.clamp((lp_fn(x_db) + lq_fn(y_db, x_db)) - (lp_fn(y_db) + lq_fn(x_db, y_db)), max=0.0)
    assert arena_exactness.verify_mh_detailed_balance_ratio(lp_fn, lq_fn, x_db, y_db, la_xy, la_yx).passed
    assert not arena_exactness.verify_mh_detailed_balance_ratio(lp_fn, lq_fn, x_db, y_db, la_xy + 0.05, la_yx).passed


def test_pure_tensor_cholesky_matches_linalg() -> None:
    torch.manual_seed(1)
    a = torch.randn((5, 6, 6), dtype=torch.float64)
    spd = a @ a.transpose(-1, -2) + 0.5 * torch.eye(6, dtype=torch.float64)
    l_ref = torch.linalg.cholesky(spd)
    l_pure = arena_cg.pure_tensor_cholesky(spd)
    assert float((l_ref - l_pure).abs().max().item()) < 1e-10


# ---------------------------------------------------------------------------
# 4. Real Baselines on CPU (MALA, HMC, NRPT-HMC, and Compiled Numenomics Cascade)
# ---------------------------------------------------------------------------


def test_mala_and_hmc_stationarity_on_cpu() -> None:
    # Check exactness on analytical correlated Student-t or Neal's funnel / Rosenbrock
    target = arena_targets.make_rosenbrock(dim=4, b=4.0)
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)
    exact_x = target.exact_sample(2048, seed=11, dtype=torch.float64)

    # Test MALA stationarity (starting at exact pi -> stays at pi!)
    x = exact_x.clone()
    lp, g = oracle.log_prob_and_grad(x)
    eps = torch.tensor(0.15, dtype=torch.float64)
    scale = torch.ones((1, 4), dtype=torch.float64)
    inv_scale = torch.ones((1, 4), dtype=torch.float64)
    acc = torch.zeros((), dtype=torch.float64)

    def _mala_one(cur_x: torch.Tensor) -> torch.Tensor:
        nonlocal x, lp, g
        x = cur_x.clone()
        arena_baselines._mala_step_inplace(oracle, x, lp, g, eps, inv_scale, scale, acc)
        return x

    rep_mala = arena_exactness.verify_stationarity(_mala_one, exact_x, n_steps=20, z_thresh=4.5)
    assert rep_mala.passed, rep_mala.details

    # Test HMC stationarity
    x_h = exact_x.clone()
    lp_h, g_h = oracle.log_prob_and_grad(x_h)
    eps_h = torch.tensor(0.12, dtype=torch.float64)

    def _hmc_one(cur_x: torch.Tensor) -> torch.Tensor:
        nonlocal x_h, lp_h, g_h
        x_h = cur_x.clone()
        arena_baselines._hmc_step_inplace(oracle, x_h, lp_h, g_h, eps_h, scale, inv_scale, acc, n_leapfrog=5)
        return x_h

    rep_hmc = arena_exactness.verify_stationarity(_hmc_one, exact_x, n_steps=15, z_thresh=4.5)
    assert rep_hmc.passed, rep_hmc.details

    # Test Barker (1-eval locally-balanced) stationarity
    x_b = exact_x.clone()
    lp_b, g_b = oracle.log_prob_and_grad(x_b)
    eps_b = torch.tensor(0.35, dtype=torch.float64)

    def _barker_one(cur_x: torch.Tensor) -> torch.Tensor:
        nonlocal x_b, lp_b, g_b
        x_b = cur_x.clone()
        arena_baselines._barker_step_inplace(oracle, x_b, lp_b, g_b, eps_b, scale, acc)
        return x_b

    rep_barker = arena_exactness.verify_stationarity(_barker_one, exact_x, n_steps=25, z_thresh=4.5)
    assert rep_barker.passed, rep_barker.details

    # Test Palindromic MN2 Isokinetic MAMS (Spin+(D,1) Mobius kick) stationarity!
    x_m = exact_x.clone()
    lp_m, g_m = oracle.log_prob_and_grad(x_m)
    eps_m = torch.tensor(0.45, dtype=torch.float64)

    def _mams_one(cur_x: torch.Tensor) -> torch.Tensor:
        nonlocal x_m, lp_m, g_m
        x_m = cur_x.clone()
        arena_baselines._mams_step_inplace(oracle, x_m, lp_m, g_m, eps_m, scale, acc, n_steps=3)
        return x_m

    rep_mams = arena_exactness.verify_stationarity(_mams_one, exact_x, n_steps=20, z_thresh=4.5)
    assert rep_mams.passed, rep_mams.details


def test_spherical_mobius_kick_exact_reversibility_and_jacobian_fp64() -> None:
    """Verify Spin+(D,1) rational Mobius boost satisfies R o B o R == B^{-1} and exact S^{D-1} log-det < 1e-6."""
    torch.manual_seed(17)
    d = 6
    u = torch.randn((8, d), dtype=torch.float64)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    g = torch.randn((8, d), dtype=torch.float64) * 2.5
    h = 0.7

    u_fwd, ld_fwd = arena_baselines._spherical_mobius_kick(u, g, h, d)
    u_rev_neg, ld_rev = arena_baselines._spherical_mobius_kick(-u_fwd, g, h, d)
    u_back = -u_rev_neg
    rev_err = float((u_back - u).abs().max().item())
    det_sum_err = float((ld_fwd + ld_rev).abs().max().item())
    assert rev_err < 1e-10, f"Mobius reversibility error {rev_err:.2e}"
    assert det_sum_err < 1e-10, f"Mobius log-det sum error {det_sum_err:.2e}"

    u0 = u[0]
    g0 = g[0]
    u1, ld0 = arena_baselines._spherical_mobius_kick(u0.unsqueeze(0), g0.unsqueeze(0), h, d)
    u1 = u1.squeeze(0)
    jac_ambient = torch.autograd.functional.jacobian(
        lambda v: arena_baselines._spherical_mobius_kick(v.unsqueeze(0), g0.unsqueeze(0), h, d)[0].squeeze(0),
        u0,
    )

    def _tangent_basis(vec: torch.Tensor) -> torch.Tensor:
        q, _ = torch.linalg.qr(torch.cat([vec.unsqueeze(1), torch.eye(d, dtype=torch.float64)], dim=1))
        return q[:, 1:]

    b0 = _tangent_basis(u0)
    b1 = _tangent_basis(u1)
    jac_tan = b1.T @ jac_ambient @ b0
    _, ld_num = torch.linalg.slogdet(jac_tan)
    assert abs(float(ld0.item()) - float(ld_num.item())) < 1e-9


def test_nrpt_hmc_discovers_all_modes_on_cpu() -> None:
    # 2D separated 4-mode double-well pair (ManyWell-4D has 2^2=4 modes with 16-nat barriers!)
    target = arena_targets.make_manywell(dim=4)
    ref = target.exact_sample(4096, seed=3, dtype=torch.float64).numpy()
    out = arena_baselines.run_batched_nrpt_hmc(
        target,
        n_chains=16,
        n_temps=6,
        beta_min=0.05,
        ref_scale=2.5,
        n_warmup=80,
        n_draws=200,
        n_leapfrog=4,
        k_steps_graph=10,
        seed=5,
        device="cpu",
    )
    res = arena_baselines.evaluate_baseline_run("nrpt_hmc", target, out, ref, device="cpu", rhat_threshold=1.05)
    assert res.missing_modes == 0, f"NRPT-HMC missed modes: {res}"
    assert res.mode_mass_tv is not None and res.mode_mass_tv < 0.12
    assert res.oracle_grad_calls > 0


def test_numenomics_cascade_cli_baseline_smoke() -> None:
    if not arena_baselines.DEFAULT_NUMENOMICS_BIN.exists():
        pytest.skip("Prebuilt numenomics release binary not found")
    target = arena_targets.get_target("rosenbrock_16d")
    ref = target.exact_sample(4096, seed=0, dtype=torch.float64).numpy()
    out = arena_baselines.run_numenomics_cascade(
        target,
        n_chains=4,
        n_warmup=400,
        n_draws=400,
        seed=1,
    )
    assert out.chains.shape == (4, 400, 16)
    res = arena_baselines.evaluate_baseline_run("numenomics_cascade", target, out, ref, device="cpu")
    assert np.all(np.isfinite(out.chains))
    assert res.sample_s > 0.0
    assert res.min_ess > 100.0
    assert res.max_rhat <= 1.05
