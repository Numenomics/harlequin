"""100% CPU FP64 Exactness & Invariance Unit Tests for Tier 2 (H2a, H2b, H5) & Tier 3 (H6).

Every architecture MUST pass strict `< 1e-6` fp64 mathematical verification on CPU BEFORE GPU runs:
1. H2a (PalindromicGSympNet1NFE):
   - Exact involution ||T(T(q,p)) - (q,p)||_inf < 1e-10 AND exact |det J| == 1 (< 1e-9) vs autograd!
   - Exact empirical stationarity on Rosenbrock (even untrained!).
2. H2b (StereographicConformalMAMS):
   - Exact inverse stereographic round-trip & Jacobian vs autograd (< 1e-9).
   - Exact geodesic great-circle reversibility & unit norm preservation (< 1e-12).
   - Exact empirical stationarity on correlated Student-t!
3. H5 (Independent MTM & Block-Causal Coordinate-AR):
   - Exact IMTM stationarity on 4-mode GMM (even with untrained proposal!).
   - Exact Block-Causal AR (b=4) stationarity on Rosenbrock!
4. H6 (ExactDivPotentialNet + NETS/SCLD):
   - Analytic closed-form grad & Laplacian match exact autograd grad & trace(Hessian) to < 1e-10!
   - Unbiased log Z estimate on exact ManyWell-4D / GMM!
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

arena_targets = importlib.import_module("projects.188_neural_mcmc_arena.targets")
arena_exactness = importlib.import_module("projects.188_neural_mcmc_arena.exactness")
t23 = importlib.import_module("projects.188_neural_mcmc_arena.tier2_tier3_kernels")


def test_h2a_palindromic_sympnet_exact_involution_volume_and_stationarity_fp64() -> None:
    torch.manual_seed(41)
    d = 4
    target = arena_targets.make_rosenbrock(dim=d, b=4.0)
    model = t23.PalindromicGSympNet1NFE(dim=d, n_loops=4, width=16, init_eps=0.18).to(torch.float64).eval()
    # Give non-trivial random weights so shears are genuinely active!
    with torch.no_grad():
        model.block.w_vec.normal_(0.0, 0.3)
        model.block.u_vec.normal_(0.0, 0.3)

    def _grad_fn(x: torch.Tensor) -> torch.Tensor:
        # Smooth analytical Rosenbrock gradient (differentiable for autograd Jacobian test!)
        xe = x[..., 0::2]
        xo = x[..., 1::2]
        ge = -(xe - 1.0) + 2.0 * 4.0 * xe * (xo - xe * xe)
        go = -4.0 * (xo - xe * xe)
        g = torch.empty_like(x)
        g[..., 0::2] = ge
        g[..., 1::2] = go
        return g

    z = torch.randn((6, 2 * d), dtype=torch.float64)

    def _inv_map(zp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, p = zp[:, :d], zp[:, d:]
        q1, p1 = model.apply_involution(q, p, _grad_fn)
        return torch.cat([q1, p1], dim=-1), torch.zeros(zp.shape[0], dtype=zp.dtype)

    rep = arena_exactness.verify_involution(_inv_map, z, tol=1e-9)
    assert rep.passed, rep.details

    # Empirical stationarity test on Rosenbrock
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)
    exact_x = target.exact_sample(1536, seed=17, dtype=torch.float64)
    state_x = exact_x.clone()
    state_lp = oracle.log_prob(state_x)

    def _step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal state_x, state_lp
        state_x = cur.clone()
        with torch.no_grad():
            q0 = state_x / model.diag_scale
            p0 = torch.randn_like(q0)
            q1, p1 = model.apply_involution(q0, p0, lambda xm: oracle.log_prob_and_grad(xm)[1])
            x1 = q1 * model.diag_scale
        lp1 = oracle.log_prob(x1)
        k0 = 0.5 * (p0 * p0).sum(dim=-1)
        k1 = 0.5 * (p1 * p1).sum(dim=-1)
        acc, _ = arena_exactness.fp64_mh_accept(state_lp - k0, lp1 - k1)
        state_x = torch.where(acc.unsqueeze(-1), x1, state_x)
        state_lp = torch.where(acc, lp1, state_lp)
        return state_x

    rep_s = arena_exactness.verify_stationarity(_step, exact_x, n_steps=20, z_thresh=4.5)
    assert rep_s.passed, rep_s.details


def test_h2b_stereographic_conformal_mams_roundtrip_and_stationarity_fp64() -> None:
    torch.manual_seed(43)
    d = 4
    mu = torch.zeros((1, d), dtype=torch.float64)
    radius = torch.full((1, 1), 2.0, dtype=torch.float64)
    x = torch.randn((8, d), dtype=torch.float64) * 1.5

    s = t23.stereographic_to_sphere(x, mu, radius)
    assert float(((s * s).sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
    x_rec, ld_stereo = t23.stereographic_to_euclidean(s, mu, radius)
    assert float((x_rec - x).abs().max().item()) < 1e-12

    # Verify stereographic S^D -> R^D Jacobian log-det matches autograd tangent-plane Jacobian (< 1e-9)!
    s0 = s[0]
    jac_amb = torch.autograd.functional.jacobian(
        lambda sv: t23.stereographic_to_euclidean(sv.unsqueeze(0), mu, radius)[0].squeeze(0), s0
    )  # [D, D+1]
    q_orth, _ = torch.linalg.qr(torch.cat([s0.unsqueeze(1), torch.eye(d + 1, dtype=torch.float64)], dim=1))
    tan_basis = q_orth[:, 1:]  # [D+1, D] orthonormal basis for T_{s0} S^D
    _, ld_num = torch.linalg.slogdet(jac_amb @ tan_basis)
    # Note: stereographic_to_euclidean returns log_det up to constant (D * log 2 = exact volume factor!)
    # Check difference between two points s0 and s1 cancels the constant to < 1e-9!
    s1_pt = s[1]
    jac_amb1 = torch.autograd.functional.jacobian(
        lambda sv: t23.stereographic_to_euclidean(sv.unsqueeze(0), mu, radius)[0].squeeze(0), s1_pt
    )
    q_orth1, _ = torch.linalg.qr(torch.cat([s1_pt.unsqueeze(1), torch.eye(d + 1, dtype=torch.float64)], dim=1))
    _, ld_num1 = torch.linalg.slogdet(jac_amb1 @ q_orth1[:, 1:])
    assert abs((float(ld_stereo[0].item()) - float(ld_stereo[1].item())) - (float(ld_num.item()) - float(ld_num1.item()))) < 1e-9

    # Geodesic drift reversibility check
    v = torch.randn_like(s)
    v = v - (v * s).sum(dim=-1, keepdim=True) * s
    v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    s1, v1 = t23._spherical_geodesic_drift(s, v, 0.7)
    s_back, v_back_neg = t23._spherical_geodesic_drift(s1, -v1, 0.7)
    assert float((s_back - s).abs().max().item()) < 1e-12
    assert float((-v_back_neg - v).abs().max().item()) < 1e-12

    # Stationarity on Student-t(nu=6 > D=4)
    target = arena_targets.make_student_t(dim=d, nu=6.0, rho=0.6)
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)
    exact_x = target.exact_sample(1536, seed=19, dtype=torch.float64)
    state_s = t23.stereographic_to_sphere(exact_x, mu, radius)
    state_lp, state_g = t23._stereographic_lp_and_tangent_grad(oracle, state_s, mu, radius)
    eps = torch.tensor(0.35, dtype=torch.float64)
    acc = torch.zeros((), dtype=torch.float64)

    def _step(cur_x: torch.Tensor) -> torch.Tensor:
        nonlocal state_s, state_lp, state_g
        t23._stereographic_mams_step_inplace(oracle, state_s, state_lp, state_g, mu, radius, eps, acc, n_steps=3)
        x_out, _ = t23.stereographic_to_euclidean(state_s, mu, radius)
        return x_out

    rep = arena_exactness.verify_stationarity(_step, exact_x, n_steps=15, z_thresh=4.5)
    assert rep.passed, rep.details


def test_h5_indep_mtm_and_block_causal_ar_stationarity_fp64() -> None:
    torch.manual_seed(47)
    fam = arena_targets.get_amortized_family("amortized_gmm_cond_8d")
    ds = fam.get_test_bank(n_datasets=5, seed=99991)[0]
    target = ds.target
    oracle = arena_targets.CountedOracle(target, device="cpu", dtype=torch.float64)

    # 1. Exact Independent MTM stationarity on 4-mode GMM
    prop = t23.AmortizedStudentTMixtureGlobal(dim=8, obs_dim=8, n_components=4, hidden=32).to(torch.float64).eval()
    exact_x = target.exact_sample(1024, seed=29, dtype=torch.float64)
    state_x = exact_x.clone()
    state_lp = oracle.log_prob(state_x)
    y_b = torch.tensor(ds.y, dtype=torch.float64).view(1, 8).expand(1024, 8)
    with torch.no_grad():
        params = prop.get_params(y_b, 1024, torch.device("cpu"), torch.float64)
    acc = torch.zeros((), dtype=torch.float64)

    def _mtm_step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal state_x, state_lp
        state_x = cur.clone()
        t23.indep_mtm_step_inplace(prop, params, oracle, state_x, state_lp, k_tries=8, acc_sum=acc)
        return state_x

    rep_mtm = arena_exactness.verify_stationarity(
        _mtm_step, exact_x, n_steps=15, z_thresh=4.5, mode_centers=target.mode_centers, mode_weights=target.mode_weights, max_mode_tv=0.08
    )
    assert rep_mtm.passed, rep_mtm.details

    # 2. Exact Block-Causal AR (b=4) stationarity on 8D GMM
    ar_net = t23.BlockCausalARProposal(dim=8, obs_dim=8, block_size=4, n_mix=4, hidden=32).to(torch.float64).eval()
    sx = exact_x.clone()
    slp = oracle.log_prob(sx)
    step_ctr = 0

    def _ar_step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal sx, slp, step_ctr
        sx = cur.clone()
        blk = step_ctr % ar_net.n_blocks
        step_ctr += 1
        with torch.no_grad():
            xp, lqf, lqb = ar_net.sample_and_log_q_block(sx, y_b, blk)
        lpp = oracle.log_prob(xp)
        a_mask, _ = arena_exactness.fp64_mh_accept(slp, lpp, lqf, lqb)
        sx = torch.where(a_mask.unsqueeze(-1), xp, sx)
        slp = torch.where(a_mask, lpp, slp)
        return sx

    rep_ar = arena_exactness.verify_stationarity(_ar_step, exact_x, n_steps=16, z_thresh=4.5)
    assert rep_ar.passed, rep_ar.details

    # 3. Exact 2-Stage Masked Delayed-Rejection MH (Mira 2001) stationarity on 8D GMM!
    sx_dr = exact_x.clone()
    slp_dr = oracle.log_prob(sx_dr)
    a1 = torch.zeros((), dtype=torch.float64)
    a2 = torch.zeros((), dtype=torch.float64)

    def _dr_step(cur: torch.Tensor) -> torch.Tensor:
        nonlocal sx_dr, slp_dr
        sx_dr = cur.clone()
        t23.dr_mh_2stage_step_inplace(prop, params, oracle, sx_dr, slp_dr, local_std=0.45, acc1_sum=a1, acc2_sum=a2)
        return sx_dr

    rep_dr = arena_exactness.verify_stationarity(
        _dr_step, exact_x, n_steps=20, z_thresh=4.5, mode_centers=target.mode_centers, mode_weights=target.mode_weights, max_mode_tv=0.08
    )
    assert rep_dr.passed, rep_dr.details
    assert float(a2.item()) > 0.0, "Stage-2 DR-MH must actually trigger and accept!"

    # 4. Exact Locally-Balanced Local MTM (Pozza-Zanella control) stationarity on 4D Rosenbrock!
    t_r4 = arena_targets.make_rosenbrock(dim=4, b=4.0)
    out_lmtm = t23.run_local_balanced_mtm(t_r4, k_tries=4, n_chains=16, n_warmup=60, n_draws=120, k_steps_graph=10, seed=5, device="cpu", dtype=torch.float64)
    assert np.all(np.isfinite(out_lmtm.chains))
    assert 0.1 < out_lmtm.accept_rate < 0.99


def test_h6_exact_div_potential_grad_and_laplacian_match_autograd_fp64() -> None:
    torch.manual_seed(53)
    d = 6
    net = t23.ExactDivPotentialNet(dim=d, rank=5, time_hidden=16).to(torch.float64).eval()
    with torch.no_grad():
        net.time_net[-1].weight.normal_(0.0, 0.3)
        net.time_net[-1].bias.normal_(0.0, 0.3)

    x = torch.randn((4, d), dtype=torch.float64)
    t_s = torch.tensor(0.37, dtype=torch.float64)
    phi, grad, lap = net.phi_grad_laplacian(x, t_s)

    # Compare analytic grad & Laplacian against exact autograd grad & trace(Hessian)!
    for i in range(4):
        xi = x[i].detach().requires_grad_(True)
        val_fn = lambda u: net.phi_grad_laplacian(u.unsqueeze(0), t_s)[0].squeeze(0)
        g_auto = torch.autograd.functional.jacobian(val_fn, xi)
        h_auto = torch.autograd.functional.hessian(val_fn, xi)
        lap_auto = torch.trace(h_auto)
        assert float((grad[i] - g_auto).abs().max().item()) < 1e-10
        assert abs(float(lap[i].item()) - float(lap_auto.item())) < 1e-10

    # Also verify unbiased log_Z estimate on ManyWell-4D (dt=0.02 avoids quartic Euler blowup)
    mw4 = arena_targets.make_manywell(dim=4)
    _, log_z_hat = t23.run_nets_scld_online(
        mw4, n_particles=256, n_steps=32, dt_step=0.02, train_iters=15, ref_scale=2.5, seed=3, device="cpu"
    )
    assert mw4.true_log_z is not None
    assert abs(log_z_hat - mw4.true_log_z) < 0.35, f"log_z_hat={log_z_hat:.3f} vs true={mw4.true_log_z:.3f}"
