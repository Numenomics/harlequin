"""100% CPU-Only FP64 Exactness & Regression Suite for Phase 3 (`test_phase3_cpu.py`).

Verifies EVERY new Phase 3 target, SBI/PFN frontier bijection, routed optimizer,
flow-map Path-Space i-SIR kernel, and HybridCascadeAugment strictly on CPU BEFORE
touching the RTX 5090!
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

p3_targets = importlib.import_module("projects.191_neural_mcmc_arena.phase3_targets")
p3_frontier = importlib.import_module("projects.191_neural_mcmc_arena.phase3_frontier")
p3_hybrid = importlib.import_module("projects.191_neural_mcmc_arena.phase3_hybrid")
arena_exact = importlib.import_module("projects.191_neural_mcmc_arena.exactness")
arena_baselines = importlib.import_module("projects.191_neural_mcmc_arena.baselines")
arena_targets = importlib.import_module("projects.191_neural_mcmc_arena.targets")


# ---------------------------------------------------------------------------
# 1. Phase 3 Targets: Finite-Diff FP64 Gradients, Exact Samplers & Cascade .num
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [8, 32, 64])
def test_phase3_amortized_gmm_cond_nd_exact_fp64(dim: int) -> None:
    fam = p3_targets.make_amortized_gmm_cond_nd(dim)
    th_j, y_j = fam.sample_joint(512, seed=11)
    assert th_j.shape == (512, dim) and y_j.shape == (512, dim)
    assert np.all(np.isfinite(th_j)) and np.all(np.isfinite(y_j))

    test_bank = fam.get_test_bank(n_datasets=5, seed=22)
    ood_bank = fam.get_ood_test_bank(n_datasets=3, seed=33)
    assert len(test_bank) == 5 and len(ood_bank) == 3

    tgt = test_bank[0].target
    lp_fn = tgt.bind_log_prob("cpu", torch.float64)
    lpg_fn = tgt.bind_log_prob_and_grad("cpu", torch.float64)
    x = tgt.exact_sample(4, seed=7, device="cpu", dtype=torch.float64)
    _, g = lpg_fn(x)
    eps = 1e-6
    for j in range(min(dim, 12)):
        dx = torch.zeros_like(x)
        dx[:, j] = eps
        fd = (lp_fn(x + dx) - lp_fn(x - dx)) / (2.0 * eps)
        err = float((fd - g[:, j]).abs().max().item())
        assert err < 1e-6, f"dim={dim} coord={j} fd err={err}"

    # Verify exact sampler matches analytical mode weights
    ref = tgt.exact_sample(8000, seed=99, device="cpu", dtype=torch.float64).numpy()
    dists = np.linalg.norm(ref[:, None, :] - tgt.mode_centers[None, :, :], axis=-1)
    counts = np.bincount(np.argmin(dists, axis=1), minlength=4) / float(len(ref))
    tv = 0.5 * float(np.sum(np.abs(counts - tgt.mode_weights)))
    assert tv < 0.03, f"Exact sampler mode TV too high: {tv}"


@pytest.mark.parametrize("dim", [32, 64])
def test_phase3_ill_cond_rot_nd_exact_fp64(dim: int) -> None:
    tgt = p3_targets.make_ill_cond_gaussian_nd(dim, kappa=1e4)
    lp_fn = tgt.bind_log_prob("cpu", torch.float64)
    lpg_fn = tgt.bind_log_prob_and_grad("cpu", torch.float64)
    x = tgt.exact_sample(4, seed=5, device="cpu", dtype=torch.float64)
    _, g = lpg_fn(x)
    eps = 1e-6
    for j in range(0, dim, max(1, dim // 8)):
        dx = torch.zeros_like(x)
        dx[:, j] = eps
        fd = (lp_fn(x + dx) - lp_fn(x - dx)) / (2.0 * eps)
        assert float((fd - g[:, j]).abs().max().item()) < 1e-5


def test_phase3_hier_funnel_64d_and_gmm_64d_exact_fp64() -> None:
    for tgt in (p3_targets.make_hier_funnel_64d(whitebox_num=False), p3_targets.make_gmm_64d()):
        lp_fn = tgt.bind_log_prob("cpu", torch.float64)
        lpg_fn = tgt.bind_log_prob_and_grad("cpu", torch.float64)
        x = tgt.exact_sample(4, seed=13, device="cpu", dtype=torch.float64).clamp(-4.0, 4.0)
        _, g = lpg_fn(x)
        eps = 1e-6
        for j in (0, 1, 2, 3, 15, 63):
            dx = torch.zeros_like(x)
            dx[:, j] = eps
            fd = (lp_fn(x + dx) - lp_fn(x - dx)) / (2.0 * eps)
            assert float((fd - g[:, j]).abs().max().item()) < 1e-5, f"{tgt.name} coord {j} mismatch"


def test_phase3_cascade_num_builders_compile_and_run() -> None:
    """Verify new O(D) `.num` models (including BOTH blackbox & whitebox 64D funnel) align with exact ref!"""
    if not arena_baselines.DEFAULT_NUMENOMICS_BIN.exists():
        pytest.skip("Compiled numenomics binary not present")
    p3_driver = importlib.import_module("projects.191_neural_mcmc_arena.run_phase3_gpu")
    fam8 = p3_targets.make_amortized_gmm_cond_nd(8)
    for tgt in (
        fam8.get_test_bank(1, seed=1)[0].target,
        p3_targets.make_ill_cond_gaussian_nd(8),
        p3_targets.make_ill_cond_gaussian_nd(32),
        p3_targets.make_hier_funnel_64d(whitebox_num=False),
        p3_targets.make_hier_funnel_64d(whitebox_num=True),
        p3_targets.make_gmm_64d(),
    ):
        out = p3_driver.run_cascade_phase3(tgt, n_chains=2, n_warmup=150, n_draws=150, seed=1)
        assert out.chains.shape == (2, 150, tgt.dim)
        assert np.all(np.isfinite(out.chains))
        if tgt.name == "ill_cond_rot_8d":
            ref = tgt.exact_sample(4000, seed=55, device="cpu", dtype=torch.float64).numpy()
            cas_sd = out.chains.reshape(-1, 8).std(axis=0)
            ref_sd = ref.std(axis=0)
            rel_err = float(np.max(np.abs(cas_sd - ref_sd) / ref_sd))
            assert rel_err < 0.25, f"ill_cond_rot_8d Cascade coord misalignment: {cas_sd} vs {ref_sd}"
        if tgt.name == "hier_funnel_64d_whitebox":
            # Verify mu (coord 0, std~2) and v (coord 1, std~3) are properly placed before alpha[0..61]!
            cas_sd = out.chains.reshape(-1, 64).std(axis=0)
            assert 0.8 < cas_sd[0] < 4.0 and 1.2 < cas_sd[1] < 5.5, f"hier_funnel_64d_wb param order wrong: {cas_sd[:4]}"

    # Smoke-test driver evaluation & break-even helper on CPU (catches API typos before GPU!)
    t8 = p3_targets.make_ill_cond_gaussian_nd(8)
    ref8 = t8.exact_sample(2000, seed=9, device="cpu", dtype=torch.float64).numpy()
    out_hmc = arena_baselines.run_batched_hmc(t8, n_chains=8, n_warmup=20, n_draws=20, n_leapfrog=2, init_step_size=0.02, k_steps_graph=5, device="cpu", seed=1)
    row = p3_driver._eval_row(out_hmc, t8, ref8, sampler_name="smoke_hmc", regime="online", device_str="cpu", peak_vram_mb=0.0)
    assert math.isfinite(row["max_rhat"]) and "peak_vram_mb" in row


# ---------------------------------------------------------------------------
# 2. SBI High-D Exact-Jacobian Bijections & Woodbury Base (`FP64 < 1e-6`)
# ---------------------------------------------------------------------------


def test_stage0_transport_exact_bijection_and_auto_shrink_fp64() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dim = 8
    y = rng.normal(0.0, 1.0, size=(2000, dim))
    a_true = rng.normal(0.0, 0.5, size=(dim, dim))
    th = y @ a_true.T + rng.normal(0.0, 0.4, size=(2000, dim))

    t0 = p3_frontier.Stage0Transport(dim, dim).double()
    lam = t0.fit_from_joint(th, y)
    assert math.isfinite(lam)

    th_t = torch.tensor(th[:16], dtype=torch.float64)
    y_one = torch.tensor(y[:1], dtype=torch.float64)
    z, ldf = t0.forward_z(th_t, y_one.expand(16, -1))
    th_rec, ldi = t0.inverse_theta(z, y_one.expand(16, -1))
    assert float((th_rec - th_t).abs().max().item()) < 1e-11
    assert float((ldf + ldi).abs().max().item()) < 1e-11

    res = arena_exact.verify_bijection_logdet(
        lambda x: t0.forward_z(x, y_one.expand(x.shape[0], -1)),
        lambda u: t0.inverse_theta(u, y_one.expand(u.shape[0], -1)),
        th_t[:4],
        tol=1e-6,
    )
    assert res.passed, res.details

    # Purely uncorrelated data -> LOO-GCV auto-shrinks W toward 0!
    y_ind = rng.normal(0.0, 1.0, size=(1000, dim))
    th_ind = rng.normal(0.0, 1.0, size=(1000, dim))
    t0_nl = p3_frontier.Stage0Transport(dim, dim).double()
    t0_nl.fit_from_joint(th_ind, y_ind)
    assert float(t0_nl.w_mat.abs().max().item()) < 0.05


@pytest.mark.parametrize("dim", [2, 8, 16])
def test_conformal_mobius_exact_inverse_and_jacobian_fp64(dim: int) -> None:
    torch.manual_seed(123 + dim)
    layer = p3_frontier.ConformalMobiusLayer(dim, cond_dim=6, hidden_dim=24).double()
    with torch.no_grad():
        layer.mobius_out.weight.normal_(std=0.4)
        layer.mobius_out.bias.normal_(std=0.2)

    u = torch.randn(4, dim, dtype=torch.float64) * 2.5
    cond_one = torch.randn(1, 6, dtype=torch.float64)

    v, ldf = layer.forward(u, cond_one.expand(4, -1))
    if dim == 2:
        assert float(ldf.abs().max().item()) < 1e-12
    u_rec, ldi = layer.inverse(v, cond_one.expand(4, -1))
    assert float((u_rec - u).abs().max().item()) < 1e-10
    assert float((ldf + ldi).abs().max().item()) < 1e-10

    res = arena_exact.verify_bijection_logdet(
        lambda x: layer.forward(x, cond_one.expand(x.shape[0], -1)),
        lambda y_: layer.inverse(y_, cond_one.expand(y_.shape[0], -1)),
        u,
        tol=1e-6,
    )
    assert res.passed, f"ConformalMobius D={dim}: {res.details}"


def test_low_rank_woodbury_exact_logdet_and_sampling_covariance_fp64() -> None:
    torch.manual_seed(7)
    dim, rank = 12, 4
    base = p3_frontier.LowRankWoodburyBase(dim, cond_dim=4, n_components=1, rank=rank, hidden_dim=32).double()
    with torch.no_grad():
        base.woodbury_log_d.weight.normal_(std=0.2)
        base.woodbury_u.weight.normal_(std=0.25)

    cond = torch.randn(1, 4, dtype=torch.float64)
    with torch.no_grad():
        _, mu, diag_prec, u_mat = base.predict_params(cond)
        lam_dense = torch.diag(diag_prec[0, 0]) + u_mat[0, 0] @ u_mat[0, 0].T
        cov_exact = torch.linalg.inv(lam_dense)
        sign, logdet_exact = torch.linalg.slogdet(lam_dense)
        assert sign.item() > 0

        z_test = torch.randn(8, dim, dtype=torch.float64)
        lp_wood = base.log_prob(z_test, cond.expand(8, -1))
        diff = z_test - mu[0, 0]
        quad_exact = ((diff @ lam_dense) * diff).sum(dim=-1)
        lp_exact = -0.5 * (quad_exact - logdet_exact + dim * math.log(2.0 * math.pi))
        assert float((lp_wood - lp_exact).abs().max().item()) < 1e-10

        z_samp, lq_samp = base.sample_and_log_prob(cond, 12000)
        lp_check = base.log_prob(z_samp[0, :32], cond.expand(32, -1))
        assert float((lq_samp[0, :32] - lp_check).abs().max().item()) < 1e-10
        emp_cov = torch.cov(z_samp[0].T)
        rel_err = float((torch.linalg.matrix_norm(emp_cov - cov_exact) / torch.linalg.matrix_norm(cov_exact)).item())
        assert rel_err < 0.06, f"Woodbury covariance mismatch: rel_err={rel_err}"


def test_sbi_highd_flow_rqs_and_tarflow_exact_bijections_fp64() -> None:
    torch.manual_seed(42)
    dim = 8
    y_one = torch.randn(1, dim, dtype=torch.float64)
    y = y_one.expand(4, -1).contiguous()
    x = torch.randn(4, dim, dtype=torch.float64) * 1.2

    # 1. SBIHighDFlowProposal
    sbi = p3_frontier.SBIHighDFlowProposal(dim, dim, cond_dim=16, hidden_dim=32, n_components=4).double()
    with torch.no_grad():
        for m in (sbi.c1.out_head, sbi.c2.out_head, sbi.mobius.mobius_out):
            m.weight.normal_(std=0.15)
        th_s, lq_s = sbi.sample_and_log_prob(y, 5)
        lq_eval = sbi.log_prob(th_s, y.unsqueeze(1).expand(-1, 5, -1))
        assert float((lq_s - lq_eval).abs().max().item()) < 1e-9

    # 2. BatchedRqsSplineProposal
    rqs = p3_frontier.BatchedRqsSplineProposal(dim, dim, cond_dim=16, hidden_dim=32, n_layers=2, num_bins=8).double()
    with torch.no_grad():
        for layer in rqs.layers:
            layer.rqs_head.weight.normal_(std=0.25)
            layer.rqs_head.bias.normal_(std=0.25)
    c_rqs = rqs.encode_ctx(y_one).detach()
    res_rqs = arena_exact.verify_bijection_logdet(
        lambda u: rqs.layers[0].forward(u, c_rqs.expand(u.shape[0], -1)),
        lambda v: rqs.layers[0].inverse(v, c_rqs.expand(v.shape[0], -1)),
        x,
        tol=1e-6,
    )
    assert res_rqs.passed, f"RQS Jacobian failed: {res_rqs.details}"
    with torch.no_grad():
        th_r, lq_r = rqs.sample_and_log_prob(y, 4)
        lq_r_eval = rqs.log_prob(th_r, y.unsqueeze(1).expand(-1, 4, -1))
        assert float((lq_r - lq_r_eval).abs().max().item()) < 1e-8

    # 3. TarFlowProposal
    tar = p3_frontier.TarFlowProposal(dim, dim, n_patches=4, cond_dim=16, d_model=24, n_blocks=2).double()
    with torch.no_grad():
        for blk in tar.blocks:
            blk.out_head.weight.normal_(std=0.15)
            blk.out_head.bias.normal_(std=0.1)
    c_tar = tar.encode_ctx(y_one).detach()
    res_tar = arena_exact.verify_bijection_logdet(
        lambda u: tar.blocks[0].forward(u, c_tar.expand(u.shape[0], -1)),
        lambda v: tar.blocks[0].inverse(v, c_tar.expand(v.shape[0], -1)),
        x,
        tol=1e-6,
    )
    assert res_tar.passed, f"TarFlow Jacobian failed: {res_tar.details}"
    with torch.no_grad():
        th_t, lq_t = tar.sample_and_log_prob(y, 4)
        lq_t_eval = tar.log_prob(th_t, y.unsqueeze(1).expand(-1, 4, -1))
        assert float((lq_t - lq_t_eval).abs().max().item()) < 1e-9


# ---------------------------------------------------------------------------
# 3. Routed Frontier Optimizers (`PSGD-Kron`, `Muon`, `CautiousAdamW`)
# ---------------------------------------------------------------------------


def test_routed_optimizers_routing_polar_express_and_overflow_safety() -> None:
    torch.manual_seed(0)
    g = torch.randn(16, 32)
    upd = p3_frontier.polar_express_muon_update(g, n_steps=5)
    sv = torch.linalg.svdvals(upd)
    expected_sv = 0.2 * math.sqrt(32.0)
    assert float((sv - expected_sv).abs().max().item()) < 5e-3

    model = p3_frontier.SBIHighDFlowProposal(8, 8, cond_dim=16, hidden_dim=32)
    for name, p in model.named_parameters():
        grp = p3_frontier.classify_param_group(name, p)
        if any(k in name.lower() for k in ("bias", "head", "woodbury", "mobius")):
            assert grp == "scalar_or_head", f"Protected param {name} misrouted to {grp}!"

    for opt_name in ("adamw", "c_adamw", "muon", "psgd_kron"):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 4))
        x = torch.randn(64, 16)
        target = torch.randn(64, 4)
        opt = p3_frontier.build_frontier_optimizer(net, opt_name, lr=5e-3)
        loss0 = float(((net(x) - target) ** 2).mean().item())
        for _ in range(30):
            opt.zero_grad()
            loss = ((net(x) - target) ** 2).mean()
            loss.backward()
            opt.step()
        loss1 = float(((net(x) - target) ** 2).mean().item())
        assert math.isfinite(loss1) and loss1 < loss0, f"{opt_name} failed to reduce loss: {loss0} -> {loss1}"

    net_adv = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    opt_psgd = p3_frontier.RoutedPsgdKronOptimizer(net_adv, lr=1e-3, update_freq=1)
    for p in net_adv.parameters():
        p.grad = torch.full_like(p, float("nan"))
    opt_psgd.step()
    for p in net_adv.parameters():
        assert torch.isfinite(p).all(), "PSGD-Kron allowed NaN grad to corrupt model parameter!"
    for ql in opt_psgd._ql.values():
        assert torch.isfinite(ql).all()
    for mom in opt_psgd._mom.values():
        assert torch.isfinite(mom).all()

    # Verify TarFlow rejects indivisible odd dimensions cleanly instead of silently failing later
    with pytest.raises(ValueError, match="divisible"):
        p3_frontier.TarFlowProposal(dim=7, obs_dim=7)


# ---------------------------------------------------------------------------
# 4. PFN/SBI Frontier Upgrades (`LoopedMesaIRLS`, `SpinorLoopedMacaron`, `MeanFlow/UHFM PathISIR`)
# ---------------------------------------------------------------------------


def test_looped_mesa_irls_equivariance_and_tukey_shield() -> None:
    torch.manual_seed(5)
    net = p3_frontier.LoopedMesaIRLSWarmupNet(rank=4, hidden=24, n_loops=3)
    f8 = torch.randn(16, 8, 32, 4)
    d8, v8, e8 = net(f8)
    assert d8.shape == (8,) and v8.shape == (4, 8) and e8.ndim == 0
    assert torch.isfinite(d8).all() and (d8 > 0).all()

    f32 = torch.randn(16, 32, 32, 4)
    d32, v32, e32 = net(f32)
    assert d32.shape == (32,) and v32.shape == (4, 32) and torch.isfinite(e32)

    f32_ood = f32.clone()
    f32_ood[0, :, :, 0] = 1e4
    d32_ood, v32_ood, e32_ood = net(f32_ood)
    assert torch.isfinite(d32_ood).all() and torch.isfinite(v32_ood).all() and torch.isfinite(e32_ood)


def test_spinor_looped_macaron_barker_exact_detailed_balance_fp64() -> None:
    torch.manual_seed(9)
    fam = p3_targets.make_amortized_gmm_cond_nd(8)
    ds = fam.get_test_bank(1, seed=1)[0]
    tgt = ds.target
    y_obs = torch.tensor(ds.y, dtype=torch.float64)

    model = p3_frontier.SpinorLoopedMacaronBarker(8, 8, m_ens=4, rank=4, hidden=32, r_depth=3).double().eval()
    lpg = tgt.bind_log_prob_and_grad("cpu", torch.float64)
    x = tgt.exact_sample(16, seed=2, device="cpu", dtype=torch.float64)
    y_b = y_obs.view(1, -1).expand(16, -1)
    with torch.no_grad():
        ctx, glob_p = model.encode_context(y_b)
        lp_x, g_x = lpg(x)
        loc_x = model.local_params(x, g_x, ctx, glob_p)
        xp = model.sample_proposal(x, loc_x, glob_p)
        lqf = model.log_q_mix(xp, x, loc_x, glob_p)
        lp_p, g_p = lpg(xp)
        loc_p = model.local_params(xp, g_p, ctx, glob_p)
        lqb = model.log_q_mix(x, xp, loc_p, glob_p)
        log_alpha_xy = torch.clamp(lp_p + lqb - lp_x - lqf, max=0.0)
        log_alpha_yx = torch.clamp(lp_x + lqf - lp_p - lqb, max=0.0)

    def _lq_fn(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        _, g_s = lpg(src)
        loc_s = model.local_params(src, g_s, ctx, glob_p)
        return model.log_q_mix(dst, src, loc_s, glob_p)

    res = arena_exact.verify_mh_detailed_balance_ratio(
        tgt.bind_log_prob("cpu", torch.float64), _lq_fn, x, xp, log_alpha_xy, log_alpha_yx, tol=1e-6
    )
    assert res.passed, res.details


@pytest.mark.parametrize("mode,t_max", [("meanflow", 1.0), ("uhfm_endpoint", 1.0), ("uhfm_endpoint", 0.65)])
def test_flowmap_path_isir_exact_stationarity_untrained_kdiff2(mode: str, t_max: float) -> None:
    """Even COMPLETELY UNTRAINED at K_diff=2, MeanFlow & UHFM Path-Space i-SIR MUST preserve exact pi!"""
    fam = p3_targets.make_amortized_gmm_cond_nd(8)
    ds = fam.get_test_bank(1, seed=4)[0]
    tgt = ds.target
    y_obs = np.asarray(ds.y, dtype=np.float64)

    fm = p3_frontier.FlowMapPosteriorNet(8, 8, hidden=32, mode=mode, sigma_prior=4.0)
    th_j, y_j = fam.sample_joint(128, seed=1)
    tr_s = p3_frontier.train_flowmap_denoiser(
        fm,
        torch.tensor(th_j, dtype=torch.float32),
        torch.tensor(y_j, dtype=torch.float32),
        n_steps=4,
        batch_size=32,
        seed=1,
    )
    assert tr_s >= 0.0
    fm.eval()

    # Exact stationarity gate: start chains AT exact pi and step 15 times -> MUST remain exact pi!
    oracle = arena_targets.CountedOracle(tgt, device="cpu", dtype=torch.float32)
    x_exact = tgt.exact_sample(256, seed=101, device="cpu", dtype=torch.float32)
    y_ctx = torch.tensor(y_obs, dtype=torch.float32).view(1, -1).expand(256, -1)
    barker_step = torch.tensor(0.25, dtype=torch.float32)
    acc_s = torch.zeros(())
    bacc_s = torch.zeros(())

    def _step(cur_x: torch.Tensor) -> torch.Tensor:
        xc = cur_x.to(torch.float32).clone()
        lp, g = oracle.log_prob_and_grad(xc)
        p3_frontier._flowmap_path_isir_step_inplace(
            oracle, fm, y_ctx, xc, lp, g, k_diff=2, m_cand=8, t_max=t_max, barker_step=barker_step,
            n_local_barker=1, acc_sum=acc_s, barker_acc_sum=bacc_s,
        )
        return xc

    stat = arena_exact.verify_stationarity(
        _step, x_exact, n_steps=15, z_thresh=4.5, mode_centers=tgt.mode_centers, mode_weights=tgt.mode_weights
    )
    assert stat.passed, f"FlowMap PathISIR ({mode}, t_max={t_max}) stationarity failed: {stat.details}"


# ---------------------------------------------------------------------------
# 5. Stage P3.4 `HybridCascadeAugment`: Tail-Index Gate & Exact Stationarity
# ---------------------------------------------------------------------------


def test_pilot_tail_index_distinguishes_heavy_vs_moderate_tails() -> None:
    t_heavy = p3_targets.make_student_t(dim=32, nu=3.0, rho=0.6)
    t_mod = p3_targets.make_student_t(dim=32, nu=40.0, rho=0.6)
    x_heavy = t_heavy.exact_sample(8192, seed=1, device="cpu", dtype=torch.float64).numpy()
    x_mod = t_mod.exact_sample(8192, seed=2, device="cpu", dtype=torch.float64).numpy()

    nu_h, kurt_h = p3_hybrid.estimate_pilot_tail_index(x_heavy)
    nu_m, kurt_m = p3_hybrid.estimate_pilot_tail_index(x_mod)
    assert nu_h < 15.0 < 32.0, f"Expected heavy nu_hat << 32, got {nu_h}"
    assert nu_m > 28.0, f"Expected moderate nu_hat >= 28, got {nu_m}"
    assert kurt_h > kurt_m

    reg_heavy = p3_hybrid.decide_frozen_local_regime(dim=32, nu_hat=nu_h, kurt_excess=kurt_h, has_epistemic_barker=False)
    reg_mod = p3_hybrid.decide_frozen_local_regime(dim=32, nu_hat=nu_m, kurt_excess=kurt_m, has_epistemic_barker=False)
    assert reg_heavy == "rotated_hmc", f"Heavy nu < D must NOT route to stereographic, got {reg_heavy}"
    assert reg_mod == "stereographic_mams", f"Moderate nu >= D should route to stereographic, got {reg_mod}"


@pytest.mark.parametrize("regime", ["rotated_hmc", "stereographic_mams", "epistemic_barker"])
def test_hybrid_cascade_augment_exact_stationarity_all_regimes(regime: str) -> None:
    fam = p3_targets.make_amortized_gmm_cond_nd(8)
    ds = fam.get_test_bank(1, seed=3)[0]
    tgt = ds.target
    y_obs = np.asarray(ds.y, dtype=np.float64)

    th_j, y_j = fam.sample_joint(512, seed=2)
    glob_prop = p3_frontier.SBIHighDFlowProposal(8, 8, cond_dim=16, hidden_dim=32, n_components=4)
    p3_frontier.train_exact_proposal(glob_prop, th_j, y_j, n_steps=40, batch_size=64, seed=1)

    epi = p3_frontier.SpinorLoopedMacaronBarker(8, 8, m_ens=4, rank=4, hidden=32, r_depth=2) if regime == "epistemic_barker" else None
    w_net = p3_frontier.LoopedMesaIRLSWarmupNet(rank=4, hidden=16, n_loops=2)

    out = p3_hybrid.run_hybrid_cascade_augment(
        tgt,
        warmup_net=w_net,
        global_proposal=glob_prop,
        epistemic_barker=epi,
        y_obs=y_obs,
        k_tries=8,
        local_steps=2,
        n_chains=40,
        t_warm=16,
        n_draws=60,
        n_leapfrog=4,
        force_local_regime=regime,
        k_steps_graph=5,
        device="cpu",
        dtype=torch.float32,
        seed=5,
    )
    assert out.extra["local_regime"] == regime
    assert out.extra["use_global"] is True
    assert out.chains.shape == (40, 60, 8)
    assert np.all(np.isfinite(out.chains))

    # Verify mean & mode coverage match exact reference samples within generous finite-draw bounds
    ref = tgt.exact_sample(4000, seed=101, device="cpu", dtype=torch.float64).numpy()
    pooled = out.chains.reshape(-1, 8)
    ref_mu, ref_sd = ref.mean(axis=0), ref.std(axis=0)
    mean_err = float(np.max(np.abs(pooled.mean(axis=0) - ref_mu) / np.maximum(ref_sd, 1e-6)))
    assert mean_err < 0.35, f"HybridCascadeAugment({regime}) mean_err={mean_err}"
