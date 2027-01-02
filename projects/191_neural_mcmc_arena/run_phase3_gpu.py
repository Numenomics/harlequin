"""Phase 3 GPU Benchmark Driver: Dimension Scaling (D=8..512), Geometry Matrix, Frontier AI & Hybrid Cascade.

Strictly VMBus-safe (`configure_strict_ieee_fp32`, multi-step CUDA Graphs, zero `.item()` inside
loops, peak VRAM <= 8192 MiB recorded on every row). Always run under `flock /tmp/rtx5090.lock`.

Usage:
    flock /tmp/rtx5090.lock env PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" \
      python -u projects/191_neural_mcmc_arena/run_phase3_gpu.py --stage p3_scaling --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

arena_targets = importlib.import_module("projects.191_neural_mcmc_arena.targets")
arena_metrics = importlib.import_module("projects.191_neural_mcmc_arena.metrics")
arena_cg = importlib.import_module("projects.191_neural_mcmc_arena.cuda_graph_runner")
arena_base = importlib.import_module("projects.191_neural_mcmc_arena.baselines")
tier1 = importlib.import_module("projects.191_neural_mcmc_arena.tier1_kernels")
t23 = importlib.import_module("projects.191_neural_mcmc_arena.tier2_tier3_kernels")
p3_targets = importlib.import_module("projects.191_neural_mcmc_arena.phase3_targets")
p3_frontier = importlib.import_module("projects.191_neural_mcmc_arena.phase3_frontier")
p3_hybrid = importlib.import_module("projects.191_neural_mcmc_arena.phase3_hybrid")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _reset_vram(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def _peak_vram_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        vram = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
        assert vram <= 8192.0, f"VRAM budget exceeded: {vram:.1f} MiB > 8192 MiB!"
        return vram
    return 0.0


def _ref_samples(target: Any, n_ref: int = 8000, seed: int = 55555) -> np.ndarray:
    if target._exact_sample_fn is not None:
        return target.exact_sample(n_ref, seed=seed, device="cpu", dtype=torch.float64).numpy()
    # Fallback: converged Cascade on `.num` models (e.g. gp_latent_spatial_64d)
    if target.num_model_builder is not None and arena_base.DEFAULT_NUMENOMICS_BIN.exists():
        out = arena_base.run_numenomics_cascade(target, n_chains=4, n_warmup=600, n_draws=1000, seed=999)
        return out.chains.reshape(-1, target.dim)
    raise ValueError(f"No exact/reference sampler for {target.name}")


def run_cascade_phase3(
    target: Any,
    *,
    n_chains: int = 4,
    n_warmup: int = 300,
    n_draws: int = 300,
    seed: int = 1,
    timeout_s: float = 90.0,
) -> Any:
    """Invoke compiled Rust Cascade and ensure exact parameter alignment with PyTorch `ref`!

    Note: `baselines.run_numenomics_cascade` already interleaves `ze[i], zo[i]` -> `[z_0, z_1, ...]`.
    For `hier_funnel_64d_whitebox`, numenomics orders params alphabetically as `[alpha[0..61], mu, v]`,
    so we permute columns `[-2, -1, 0..61]` -> `[mu, v, alpha[0..61]]` to match `exact_sample`!
    """
    out = arena_base.run_numenomics_cascade(
        target, n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws, seed=seed, timeout_s=timeout_s
    )
    if target.name == "hier_funnel_64d_whitebox":
        d = target.dim
        perm = [d - 2, d - 1] + list(range(d - 2))
        out.chains = out.chains[:, :, perm].copy()
    return out


def _eval_row(
    out: Any,
    target: Any,
    ref: np.ndarray,
    *,
    sampler_name: str,
    regime: str,
    device_str: str,
    peak_vram_mb: float,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    res = arena_metrics.evaluate_chains(
        chains=out.chains,
        ref_samples=ref,
        target_name=target.name,
        sampler_name=sampler_name,
        regime=regime,
        device=device_str,
        oracle_eval_calls=out.oracle_eval_calls,
        oracle_grad_calls=out.oracle_grad_calls,
        train_s=out.train_s,
        warmup_s=out.warmup_s,
        sample_s=out.sample_s,
        mode_centers=target.mode_centers,
        mode_weights=target.mode_weights,
        passed_exactness_unit=True,
        extra={**(out.extra or {}), **(extra_meta or {}), "peak_vram_mb": round(peak_vram_mb, 2)},
    )
    d = asdict(res)
    d["peak_vram_mb"] = round(peak_vram_mb, 2)
    return d


def _print_row(r: dict[str, Any]) -> None:
    mtv = r.get("mode_mass_tv")
    mm = r.get("missing_modes")
    m_str = f"m={mm}/tv={mtv:.3f}" if mtv is not None else "    -     "
    t400 = r["amortized_infer_time_to_400_ess_ms"] if r["regime"] == "amortized" else r["online_time_to_400_ess_ms"]
    vram = r.get("peak_vram_mb", 0.0)
    print(
        f"{r['sampler_name']:28s} {r['target_name']:28s} "
        f"Rh={r['max_rhat']:6.3f} mESS={r['min_ess']:7.1f} bESS={r['bias_ess']:7.1f} "
        f"SW1={r['sw1']:5.3f} Ev={r['evals_per_min_ess']:8.1f} "
        f"tr={r['train_s']:5.2f}s t400={t400:8.1f}ms {m_str:11s} "
        f"VRAM={vram:5.0f}M {'PASS' if r['passed_all_gates'] else 'FAIL'}"
    )


def _seed_all(seed: int) -> None:
    """Deterministically seed Python/NumPy/PyTorch CPU+CUDA before model construction or training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitize_json(obj: Any) -> Any:
    """Replace non-standard NaN/Inf floats with None for strict RFC-8259 JSON compliance."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _save_json(filename: str, payload: dict[str, Any]) -> Path:
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")
    return out_path


def _train_h1_with_opt(
    model: tier1.EpistemicBarker1NFE,
    th_t: torch.Tensor,
    y_t: torch.Tensor,
    grad_fn,
    *,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 3e-3,
    opt_name: str = "adamw",
    seed: int = 0,
) -> float:
    """Train H1 (`EpistemicBarker1NFE` or `SpinorLoopedMacaronBarker`) with any routed frontier optimizer."""
    torch.manual_seed(seed)
    dev = th_t.device
    model.to(dev)
    opt = p3_frontier.build_frontier_optimizer(model, opt_name, lr=lr, weight_decay=1e-4)
    n_total = th_t.shape[0]
    log_min, log_max = math.log(0.1), math.log(0.5)
    nu = 5.0
    c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    t0 = time.perf_counter()

    for _ in range(steps):
        opt.zero_grad()
        idx = torch.randint(0, n_total, (batch_size,), device=dev)
        th = th_t[idx]
        y_b = y_t[idx]
        ctx, glob_p = model.encode_context(y_b)
        sig = torch.exp(torch.empty((batch_size, 1), device=dev, dtype=th.dtype).uniform_(log_min, log_max))
        th_tilde = th + sig * torch.randn_like(th)
        with torch.no_grad():
            _, g_tilde = grad_fn(th_tilde, y_b)
            g_tilde = torch.where(torch.isfinite(g_tilde), g_tilde, torch.zeros_like(g_tilde))
        d_s, log_d, v_h, s_v, _ = model.local_params(th_tilde, g_tilde, ctx, glob_p)
        delta = (th - th_tilde).unsqueeze(0).expand(model.m_ens, -1, -1)
        u = tier1.householder_l_inv_mul(v_h, d_s, delta)
        lp_loc = (tier1.LOG_2 - 0.5 * (u * u) - 0.5 * tier1.LOG_2PI - torch.nn.functional.softplus(-s_v * u) - log_d).sum(
            dim=-1
        )
        boot_w = -torch.log(torch.rand((model.m_ens, batch_size), device=dev, dtype=th.dtype).clamp_min(1e-7))
        boot_w = boot_w / boot_w.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        loss = -(boot_w * lp_loc).mean()
        if glob_p is not None:
            log_w, locs, scales = glob_p
            z = (th.unsqueeze(0).unsqueeze(2) - locs) / scales.clamp_min(1e-5)
            comp_lp = (c_t - torch.log(scales.clamp_min(1e-5)) - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)).sum(
                dim=-1
            )
            lq_glob = torch.logsumexp(log_w + comp_lp, dim=-1)
            loss = loss - (boot_w * lq_glob).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    with torch.no_grad():
        sub = min(1024, n_total)
        th_s, y_s = th_t[:sub], y_t[:sub]
        ctx_s, glob_s = model.encode_context(y_s)
        _, g_s = grad_fn(th_s, y_s)
        g_s = torch.where(torch.isfinite(g_s), g_s, torch.zeros_like(g_s))
        _, log_d_s, _, s_v_s, _ = model.local_params(th_s, g_s, ctx_s, glob_s)
        if model.m_ens > 1:
            u_id = log_d_s.var(dim=0, unbiased=False).mean(dim=-1) + 0.25 * s_v_s.var(dim=0, unbiased=False).mean(
                dim=-1
            )
            if glob_s is not None:
                u_id = u_id + 0.25 * glob_s[1].var(dim=0, unbiased=False).mean(dim=(-2, -1))
            q95 = torch.quantile(u_id, 0.95)
            model.epi_tau.fill_(float(q95.item()) * 1.4 + 0.05)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter() - t0


def _make_grad_fn(fam: Any):
    def _gfn(th: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            x = th.detach().requires_grad_(True)
            lp = fam.log_prob_cond(x, yb)
            (g,) = torch.autograd.grad(lp.sum(), x, create_graph=False)
        return lp.detach(), g.detach()

    return _gfn


def _meta_train_h4_models(dev: torch.device, *, steps: int = 160, seed: int = 11):
    """Meta-train BOTH Phase 2 `TrajCausalWarmupNet` and Phase 3 `LoopedMesaIRLSWarmupNet` ONCE on D=8..24!"""
    _seed_all(seed)
    h4 = tier1.TrajCausalWarmupNet(rank=4, hidden=32)
    h4_tr = h4.meta_train_fisher(steps=steps, lr=3e-3, device=dev, seed=seed)

    _seed_all(seed)
    h4_mesa = p3_frontier.LoopedMesaIRLSWarmupNet(rank=4, hidden=32, n_loops=3)
    h4_mesa_tr = h4_mesa.meta_train_fisher(steps=steps, lr=3e-3, opt_name="adamw", device=dev, seed=seed)
    return (h4, h4_tr), (h4_mesa, h4_mesa_tr)


# ===========================================================================
# Stage P3.1: Systematic Dimension-Scaling Curves (`D = 8..512`)
# ===========================================================================


def run_stage_p3_scaling(dev: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 110)
    print("=== STAGE P3.1: DIMENSION-SCALING CURVES (D = 8, 32, 64, 128, 256, 512) ===")
    print("=" * 110)
    rows: list[dict[str, Any]] = []
    (h4_net, h4_tr), (h4_mesa_net, h4_mesa_tr) = _meta_train_h4_models(dev, steps=160, seed=11)
    print(f"[H4 meta-train] TrajCausal={h4_tr:.2f}s | LoopedMesaIRLS={h4_mesa_tr:.2f}s (D=8..24)")

    # --- Ladder A: Amortized Multimodal + Block-Correlated Scaling (D = 8..512) ---
    for dim in p3_targets.SCALING_DIMS:
        print(f"\n--- Ladder A: amortized_gmm_cond_{dim}d ---")
        fam = p3_targets.make_amortized_gmm_cond_nd(dim)
        ds0 = fam.get_test_bank(n_datasets=3, seed=99991)[0]
        tgt = ds0.target
        y_obs = np.asarray(ds0.y, dtype=np.float64)
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        n_chains = 64 if dim <= 256 else 32
        n_draws = 240 if dim <= 128 else 160
        k_graph = 10 if dim <= 128 else 8

        # 1. Compiled Rust Cascade (CPU)
        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            try:
                out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=300, n_draws=300, seed=1, timeout_s=90.0)
                r = _eval_row(out_c, tgt, ref, sampler_name="numenomics_cascade", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"ladder": "A", "dim": dim})
                rows.append(r)
                _print_row(r)
            except Exception as exc:
                print(f"[WARN] Cascade failed on D={dim}: {exc}")

        # 2. GPU NRPT-HMC (Online)
        _reset_vram(dev)
        out_nrpt = arena_base.run_batched_nrpt_hmc(
            tgt, n_chains=min(32, n_chains), n_temps=8, n_warmup=60, n_draws=n_draws, n_leapfrog=5,
            k_steps_graph=k_graph, device=dev, seed=2,
        )
        r_nrpt = _eval_row(out_nrpt, tgt, ref, sampler_name="gpu_nrpt_hmc", regime="online", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        rows.append(r_nrpt)
        _print_row(r_nrpt)

        # Shared disjoint training set for amortized models at this dimension
        n_train = 8192 if dim <= 128 else 6144
        th_tr_np, y_tr_np = fam.sample_joint(n_train, seed=1000 + dim)
        th_tr = torch.tensor(th_tr_np, device=dev, dtype=torch.float32)
        y_tr = torch.tensor(y_tr_np, device=dev, dtype=torch.float32)
        y_t = torch.tensor(y_obs, device=dev, dtype=torch.float32)

        # 3. Phase 2 H5a: Diagonal Student-t Indep-MTM (K=16)
        _reset_vram(dev)
        _seed_all(300 + dim)
        h5_diag = t23.AmortizedStudentTMixtureGlobal(dim, dim, n_components=4, hidden=128).to(dev)
        tr_diag = h5_diag.train_mle(th_tr, y_tr, steps=450, batch_size=256, lr=3e-3, seed=3)
        out_h5d = t23.run_indep_mtm_cycle(
            h5_diag, tgt, y_obs=y_t, k_tries=16, local_steps=2, n_chains=n_chains, n_burnin=20,
            n_draws=n_draws, k_steps_graph=k_graph, train_s=tr_diag, device=dev, seed=3,
        )
        r = _eval_row(out_h5d, tgt, ref, sampler_name="h5a_diag_student_t", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        r["extra"]["break_even_k_vs_nrpt"] = arena_metrics.compute_break_even_datasets(
            tr_diag, r["amortized_infer_time_to_400_ess_ms"] / 1000.0, r_nrpt["online_time_to_400_ess_ms"] / 1000.0
        )
        rows.append(r)
        _print_row(r)

        # 4. Phase 3 H5a: SBI-HighD-Flow (`T_0 + DualCoupling + ConformalMobius + LowRankWoodbury`)
        _reset_vram(dev)
        _seed_all(400 + dim)
        h5_sbi = p3_frontier.SBIHighDFlowProposal(dim, dim, cond_dim=64, hidden_dim=128, n_components=4)
        tr_sbi, nll_sbi = p3_frontier.train_exact_proposal(
            h5_sbi, th_tr_np, y_tr_np, n_steps=450, batch_size=256, lr=2e-3, opt_name="adamw", device=dev, seed=4
        )
        out_h5s = p3_frontier.run_exact_proposal_indep_mtm(
            h5_sbi, tgt, y_obs, k_tries=16, local_steps=2, n_chains=n_chains, n_burnin=20,
            n_draws=n_draws, k_steps_graph=k_graph, train_s=tr_sbi, device=dev, seed=4,
        )
        r = _eval_row(out_h5s, tgt, ref, sampler_name="h5a_sbi_highd_flow", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim, "val_nll": round(nll_sbi, 3)})
        r["extra"]["break_even_k_vs_nrpt"] = arena_metrics.compute_break_even_datasets(
            tr_sbi, r["amortized_infer_time_to_400_ess_ms"] / 1000.0, r_nrpt["online_time_to_400_ess_ms"] / 1000.0
        )
        rows.append(r)
        _print_row(r)

        # 5. H3: UHFM FlowMap Path-Space i-SIR (`t_max=1.0` full bridge + `t_max=0.65` partial bridge!)
        _reset_vram(dev)
        _seed_all(500 + dim)
        fm = p3_frontier.FlowMapPosteriorNet(dim, dim, hidden=128, mode="uhfm_endpoint", sigma_prior=3.5).to(dev)
        tr_fm = p3_frontier.train_flowmap_denoiser(fm, th_tr, y_tr, n_steps=500, batch_size=256, lr=2e-3, seed=5)
        out_h3_full = p3_frontier.run_flowmap_path_isir_sampler(
            tgt, fm, y_obs, train_s=tr_fm, n_chains=n_chains, n_warmup=20, n_draws=n_draws,
            k_diff=4, m_cand=16, t_max=1.0, n_local_barker=2, k_steps_graph=k_graph, device=dev, seed=5,
        )
        r = _eval_row(out_h3_full, tgt, ref, sampler_name="h3_uhfm_path_isir_full", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        rows.append(r)
        _print_row(r)

        if dim >= 64:
            _reset_vram(dev)
            out_h3_part = p3_frontier.run_flowmap_path_isir_sampler(
                tgt, fm, y_obs, train_s=tr_fm, n_chains=n_chains, n_warmup=20, n_draws=n_draws,
                k_diff=4, m_cand=16, t_max=0.65, n_local_barker=2, k_steps_graph=k_graph, device=dev, seed=6,
            )
            r = _eval_row(out_h3_part, tgt, ref, sampler_name="h3_uhfm_path_isir_partial", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
            rows.append(r)
            _print_row(r)

        # 6. H1: Epistemic-Barker M=4 (keep hidden compact at D=512 so VRAM <= 8 GB)
        _reset_vram(dev)
        _seed_all(600 + dim)
        h1_hid = 96 if dim <= 128 else 64
        h1_rank = 4 if dim <= 256 else 2
        h1 = tier1.EpistemicBarker1NFE(dim, dim, m_ens=4, rank=h1_rank, n_global_modes=4, hidden=h1_hid).to(dev)
        tr_h1 = _train_h1_with_opt(h1, th_tr, y_tr, _make_grad_fn(fam), steps=260, batch_size=128, lr=3e-3, opt_name="adamw", seed=7)
        out_h1 = tier1.run_epistemic_barker_1nfe(
            h1, tgt, y_obs=y_t, n_chains=n_chains, n_burnin=30, n_draws=n_draws,
            k_steps_graph=k_graph, train_s=tr_h1, device=dev, seed=7,
        )
        r = _eval_row(out_h1, tgt, ref, sampler_name="h1_epistemic_barker_m4", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        rows.append(r)
        _print_row(r)

        # 7. H4: Zero-Shot Warmup -> Frozen Rotated HMC (zero training at dim!)
        _reset_vram(dev)
        out_h4 = tier1.run_traj_causal_warmup_hmc(
            h4_net, tgt, n_chains=n_chains, t_warm=32, n_draws=n_draws, n_leapfrog=8,
            k_steps_graph=k_graph, train_s=h4_tr, device=dev, seed=8,
        )
        r = _eval_row(out_h4, tgt, ref, sampler_name="h4_traj_causal_warm32", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        rows.append(r)
        _print_row(r)

        # 8. H2b: Stereographic Conformal MAMS
        _reset_vram(dev)
        out_h2b = t23.run_stereographic_conformal_mams(
            tgt, n_chains=n_chains, n_warmup=80, n_draws=n_draws, n_steps=4,
            k_steps_graph=k_graph, device=dev, seed=9,
        )
        r = _eval_row(out_h2b, tgt, ref, sampler_name="h2b_stereographic_mams", regime="online", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "A", "dim": dim})
        rows.append(r)
        _print_row(r)

    # --- Ladder B: High-D Non-Axis-Aligned Ill-Conditioned Anisotropy (D = 32..512, kappa=1e4) ---
    for dim in p3_targets.ANISO_SCALING_DIMS:
        print(f"\n--- Ladder B: ill_cond_rot_{dim}d (kappa=1e4) ---")
        tgt = p3_targets.make_ill_cond_gaussian_nd(dim, kappa=1e4)
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        n_chains = 64 if dim <= 256 else 32
        n_draws = 240 if dim <= 128 else 160
        k_graph = 10 if dim <= 128 else 8

        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            try:
                out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=300, n_draws=300, seed=1, timeout_s=90.0)
                r = _eval_row(out_c, tgt, ref, sampler_name="numenomics_cascade", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"ladder": "B", "dim": dim})
                rows.append(r)
                _print_row(r)
            except Exception as exc:
                print(f"[WARN] Cascade failed on ill_cond_rot_{dim}d: {exc}")

        _reset_vram(dev)
        out_hmc = arena_base.run_batched_hmc(
            tgt, n_chains=n_chains, n_warmup=180, n_draws=n_draws, n_leapfrog=8, init_step_size=0.04,
            k_steps_graph=k_graph, device=dev, seed=2,
        )
        r = _eval_row(out_hmc, tgt, ref, sampler_name="gpu_hmc_warm180", regime="online", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "B", "dim": dim})
        rows.append(r)
        _print_row(r)

        _reset_vram(dev)
        out_mams = arena_base.run_batched_mams(
            tgt, n_chains=n_chains, n_warmup=120, n_draws=n_draws, n_steps=4, init_step_size=0.08,
            k_steps_graph=k_graph, device=dev, seed=3,
        )
        r = _eval_row(out_mams, tgt, ref, sampler_name="gpu_mams", regime="online", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "B", "dim": dim})
        rows.append(r)
        _print_row(r)

        _reset_vram(dev)
        out_h4 = tier1.run_traj_causal_warmup_hmc(
            h4_net, tgt, n_chains=n_chains, t_warm=32, n_draws=n_draws, n_leapfrog=8,
            k_steps_graph=k_graph, train_s=h4_tr, device=dev, seed=4,
        )
        r = _eval_row(out_h4, tgt, ref, sampler_name="h4_traj_causal_warm32", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "B", "dim": dim})
        rows.append(r)
        _print_row(r)

        _reset_vram(dev)
        out_h4m = tier1.run_traj_causal_warmup_hmc(
            h4_mesa_net, tgt, n_chains=n_chains, t_warm=32, n_draws=n_draws, n_leapfrog=8,
            k_steps_graph=k_graph, train_s=h4_mesa_tr, device=dev, seed=5,
        )
        r = _eval_row(out_h4m, tgt, ref, sampler_name="h4_looped_mesa_warm32", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ladder": "B", "dim": dim})
        rows.append(r)
        _print_row(r)

    payload = {"stage": "p3_scaling", "h4_meta_train_s": h4_tr, "h4_mesa_meta_train_s": h4_mesa_tr, "rows": rows}
    _save_json("phase3_scaling.json", payload)
    return payload


# ===========================================================================
# Stage P3.2: Standardized 5-Pathology Failure-Mode Matrix
# ===========================================================================


def run_stage_p3_geometry(dev: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 110)
    print("=== STAGE P3.2: STANDARDIZED 5-PATHOLOGY FAILURE-MODE MATRIX ===")
    print("=" * 110)
    rows: list[dict[str, Any]] = []
    (h4_net, h4_tr), (h4_mesa_net, h4_mesa_tr) = _meta_train_h4_models(dev, steps=160, seed=21)

    # 1. Funnels: neals_funnel_20d, hier_funnel_64d (blackbox & whitebox Cascade!), amortized_hier_funnel_10d
    print("\n--- Pathology 1: Funnels ---")
    for tgt_name, tgt in [
        ("neals_funnel_20d", arena_targets.TARGETS["neals_funnel_20d"]),
        ("hier_funnel_64d", p3_targets.make_hier_funnel_64d(whitebox_num=False)),
    ]:
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=400, n_draws=400, seed=1)
            r = _eval_row(out_c, tgt, ref, sampler_name="cascade_blackbox", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"pathology": "funnel"})
            rows.append(r)
            _print_row(r)
            if tgt_name == "hier_funnel_64d":
                tgt_wb = p3_targets.make_hier_funnel_64d(whitebox_num=True)
                out_wb = run_cascade_phase3(tgt_wb, n_chains=4, n_warmup=400, n_draws=400, seed=1)
                r = _eval_row(out_wb, tgt_wb, ref, sampler_name="cascade_whitebox", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"pathology": "funnel"})
                rows.append(r)
                _print_row(r)

        for s_name, fn in [
            ("gpu_hmc", lambda t=tgt: arena_base.run_batched_hmc(t, n_chains=64, n_warmup=150, n_draws=240, n_leapfrog=8, init_step_size=0.08, k_steps_graph=10, device=dev, seed=2)),
            ("gpu_nrpt_hmc", lambda t=tgt: arena_base.run_batched_nrpt_hmc(t, n_chains=32, n_temps=8, n_warmup=60, n_draws=240, n_leapfrog=5, k_steps_graph=10, device=dev, seed=3)),
            ("h4_traj_causal_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_net, t, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=h4_tr, device=dev, seed=4)),
            ("h4_looped_mesa_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_mesa_net, t, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=h4_mesa_tr, device=dev, seed=5)),
            ("h2b_stereographic_mams", lambda t=tgt: t23.run_stereographic_conformal_mams(t, n_chains=64, n_warmup=100, n_draws=240, n_steps=4, k_steps_graph=10, device=dev, seed=6)),
        ]:
            _reset_vram(dev)
            out = fn()
            reg = "amortized" if s_name.startswith("h4_") else "online"
            r = _eval_row(out, tgt, ref, sampler_name=s_name, regime=reg, device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "funnel"})
            rows.append(r)
            _print_row(r)

    # Amortized hierarchical funnel 10D
    fam_hf = arena_targets.AMORTIZED_FAMILIES["amortized_hier_funnel_10d"]
    ds_hf = fam_hf.get_test_bank(3, seed=99991)[0]
    tgt_hf = ds_hf.target
    y_hf = np.asarray(ds_hf.y, dtype=np.float64)
    # Reference for amortized_hier_funnel_10d via converged GPU HMC (longer small-step chain)
    out_ref_hf = arena_base.run_batched_hmc(tgt_hf, n_chains=64, n_warmup=400, n_draws=400, n_leapfrog=12, init_step_size=0.05, k_steps_graph=10, device=dev, seed=999)
    ref_hf = out_ref_hf.chains.reshape(-1, tgt_hf.dim)
    th_hf_np, y_hf_np = fam_hf.sample_joint(8192, seed=1201)
    th_hf_t = torch.tensor(th_hf_np, device=dev, dtype=torch.float32)
    y_hf_t = torch.tensor(y_hf_np, device=dev, dtype=torch.float32)

    _reset_vram(dev)
    out_hmc_hf = arena_base.run_batched_hmc(tgt_hf, n_chains=64, n_warmup=150, n_draws=240, n_leapfrog=8, init_step_size=0.06, k_steps_graph=10, device=dev, seed=2)
    rows.append(_eval_row(out_hmc_hf, tgt_hf, ref_hf, sampler_name="gpu_hmc", regime="online", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "funnel_amortized"}))
    _print_row(rows[-1])

    _reset_vram(dev)
    _seed_all(1203)
    sbi_hf = p3_frontier.SBIHighDFlowProposal(tgt_hf.dim, fam_hf.obs_dim, cond_dim=48, hidden_dim=96, n_components=2)
    tr_sbi_hf, _ = p3_frontier.train_exact_proposal(sbi_hf, th_hf_np, y_hf_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=3)
    out_sbi_hf = p3_frontier.run_exact_proposal_indep_mtm(sbi_hf, tgt_hf, y_hf, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_sbi_hf, device=dev, seed=3)
    rows.append(_eval_row(out_sbi_hf, tgt_hf, ref_hf, sampler_name="h5a_sbi_highd_flow", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "funnel_amortized"}))
    _print_row(rows[-1])

    _reset_vram(dev)
    _seed_all(1204)
    fm_hf = p3_frontier.FlowMapPosteriorNet(tgt_hf.dim, fam_hf.obs_dim, hidden=96, mode="uhfm_endpoint", sigma_prior=4.0).to(dev)
    tr_fm_hf = p3_frontier.train_flowmap_denoiser(fm_hf, th_hf_t, y_hf_t, n_steps=500, batch_size=256, lr=2e-3, seed=4)
    out_h3_hf = p3_frontier.run_flowmap_path_isir_sampler(tgt_hf, fm_hf, y_hf, train_s=tr_fm_hf, n_chains=64, n_warmup=20, n_draws=240, k_diff=4, m_cand=16, n_local_barker=2, k_steps_graph=10, device=dev, seed=4)
    rows.append(_eval_row(out_h3_hf, tgt_hf, ref_hf, sampler_name="h3_uhfm_path_isir", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "funnel_amortized"}))
    _print_row(rows[-1])

    _reset_vram(dev)
    _seed_all(1205)
    h1_hf = tier1.EpistemicBarker1NFE(tgt_hf.dim, fam_hf.obs_dim, m_ens=4, rank=4, n_global_modes=2, hidden=96).to(dev)
    tr_h1_hf = _train_h1_with_opt(h1_hf, th_hf_t, y_hf_t, _make_grad_fn(fam_hf), steps=260, batch_size=128, lr=3e-3, seed=5)
    out_h1_hf = tier1.run_epistemic_barker_1nfe(h1_hf, tgt_hf, y_obs=torch.tensor(y_hf, device=dev, dtype=torch.float32), n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=10, train_s=tr_h1_hf, device=dev, seed=5)
    rows.append(_eval_row(out_h1_hf, tgt_hf, ref_hf, sampler_name="h1_epistemic_barker_m4", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "funnel_amortized"}))
    _print_row(rows[-1])

    # 2. High-D Ill-Conditioned Anisotropy (kappa=1e4: ill_cond_rot_32d, ill_cond_gaussian_100d, ill_cond_rot_256d)
    print("\n--- Pathology 2: High-D Anisotropy (ill_cond_rot_32d, ill_cond_gaussian_100d, ill_cond_rot_256d) ---")
    for tgt in (
        p3_targets.make_ill_cond_gaussian_nd(32, kappa=1e4),
        arena_targets.TARGETS["ill_cond_gaussian_100d"],
        p3_targets.make_ill_cond_gaussian_nd(256, kappa=1e4),
    ):
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=300, n_draws=300, seed=1)
            rows.append(_eval_row(out_c, tgt, ref, sampler_name="numenomics_cascade", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"pathology": "anisotropy"}))
            _print_row(rows[-1])
        for s_name, fn in [
            ("gpu_hmc_warm180", lambda t=tgt: arena_base.run_batched_hmc(t, n_chains=64, n_warmup=180, n_draws=240, n_leapfrog=8, init_step_size=0.04, k_steps_graph=10, device=dev, seed=2)),
            ("gpu_mams", lambda t=tgt: arena_base.run_batched_mams(t, n_chains=64, n_warmup=120, n_draws=240, n_steps=4, init_step_size=0.08, k_steps_graph=10, device=dev, seed=3)),
            ("h4_traj_causal_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_net, t, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=h4_tr, device=dev, seed=4)),
            ("h4_looped_mesa_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_mesa_net, t, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=h4_mesa_tr, device=dev, seed=5)),
            ("h2b_stereographic_mams", lambda t=tgt: t23.run_stereographic_conformal_mams(t, n_chains=64, n_warmup=100, n_draws=240, n_steps=4, k_steps_graph=10, device=dev, seed=6)),
        ]:
            _reset_vram(dev)
            out = fn()
            reg = "amortized" if s_name.startswith("h4_") else "online"
            rows.append(_eval_row(out, tgt, ref, sampler_name=s_name, regime=reg, device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "anisotropy"}))
            _print_row(rows[-1])

    # 3. High-Barrier Multimodal (including new 64D 8-mode GMM!)
    print("\n--- Pathology 3: High-Barrier Multimodal (gmm40_10d_asym, manywell_32d, gmm_64d) ---")
    for tgt in (
        arena_targets.TARGETS["gmm40_10d_asym"],
        arena_targets.TARGETS["manywell_32d"],
        p3_targets.make_gmm_64d(),
    ):
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=300, n_draws=300, seed=1)
            rows.append(_eval_row(out_c, tgt, ref, sampler_name="numenomics_cascade", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"pathology": "multimodal"}))
            _print_row(rows[-1])
        for s_name, fn in [
            ("gpu_hmc", lambda t=tgt: arena_base.run_batched_hmc(t, n_chains=64, n_warmup=150, n_draws=240, n_leapfrog=8, k_steps_graph=10, device=dev, seed=2)),
            ("gpu_nrpt_hmc", lambda t=tgt: arena_base.run_batched_nrpt_hmc(t, n_chains=32, n_temps=10, n_warmup=80, n_draws=240, n_leapfrog=6, k_steps_graph=10, device=dev, seed=3)),
            ("h4_traj_causal_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_net, t, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=h4_tr, device=dev, seed=4)),
            ("h2b_stereographic_mams", lambda t=tgt: t23.run_stereographic_conformal_mams(t, n_chains=64, n_warmup=100, n_draws=240, n_steps=4, k_steps_graph=10, device=dev, seed=5)),
        ]:
            _reset_vram(dev)
            out = fn()
            reg = "amortized" if s_name.startswith("h4_") else "online"
            rows.append(_eval_row(out, tgt, ref, sampler_name=s_name, regime=reg, device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "multimodal"}))
            _print_row(rows[-1])

    # 3. Heavy-Tail Boundary Sweep (student_t_32d at nu in {3, 16, 32, 40})
    print("\n--- Pathology 4: Heavy-Tail Boundary Sweep (student_t_32d, nu in {3, 16, 32, 40}) ---")
    for nu in p3_targets.STUDENT_T_32D_NUS:
        tgt = arena_targets.make_student_t(dim=32, nu=nu, rho=0.6)
        ref = _ref_samples(tgt, n_ref=8000, seed=55555)
        if arena_base.DEFAULT_NUMENOMICS_BIN.exists():
            out_c = run_cascade_phase3(tgt, n_chains=4, n_warmup=300, n_draws=300, seed=1)
            rows.append(_eval_row(out_c, tgt, ref, sampler_name="numenomics_cascade", regime="online", device_str="cpu", peak_vram_mb=0.0, extra_meta={"pathology": "heavy_tail", "nu": nu, "nu_over_d": nu / 32.0}))
            _print_row(rows[-1])
        for s_name, fn in [
            ("gpu_mams_euclidean", lambda t=tgt: arena_base.run_batched_mams(t, n_chains=64, n_warmup=120, n_draws=300, n_steps=4, init_step_size=0.35, k_steps_graph=10, device=dev, seed=2)),
            ("h2b_stereographic_mams", lambda t=tgt: t23.run_stereographic_conformal_mams(t, n_chains=64, n_warmup=120, n_draws=300, n_steps=4, init_step_size=0.5, k_steps_graph=10, device=dev, seed=3)),
            ("h4_traj_causal_warm32", lambda t=tgt: tier1.run_traj_causal_warmup_hmc(h4_net, t, n_chains=64, t_warm=32, n_draws=300, n_leapfrog=8, k_steps_graph=10, train_s=h4_tr, device=dev, seed=4)),
        ]:
            _reset_vram(dev)
            out = fn()
            reg = "amortized" if s_name.startswith("h4_") else "online"
            rows.append(_eval_row(out, tgt, ref, sampler_name=s_name, regime=reg, device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "heavy_tail", "nu": nu, "nu_over_d": nu / 32.0}))
            _print_row(rows[-1])

    # 4. OOD Prior Shift (5 OOD datasets on amortized_gmm_cond_32d)
    print("\n--- Pathology 5: OOD Prior Shift (5 OOD datasets on amortized_gmm_cond_32d) ---")
    fam32 = p3_targets.make_amortized_gmm_cond_nd(32)
    th32_np, y32_np = fam32.sample_joint(8192, seed=1332)
    th32_t = torch.tensor(th32_np, device=dev, dtype=torch.float32)
    y32_t = torch.tensor(y32_np, device=dev, dtype=torch.float32)

    _seed_all(13321)
    h1_m4 = tier1.EpistemicBarker1NFE(32, 32, m_ens=4, rank=4, n_global_modes=4, hidden=96, use_epistemic_gate=True).to(dev)
    tr_m4 = _train_h1_with_opt(h1_m4, th32_t, y32_t, _make_grad_fn(fam32), steps=280, batch_size=128, lr=3e-3, seed=1)
    _seed_all(13321)
    h1_m1 = tier1.EpistemicBarker1NFE(32, 32, m_ens=1, rank=4, n_global_modes=4, hidden=96, use_epistemic_gate=False).to(dev)
    tr_m1 = _train_h1_with_opt(h1_m1, th32_t, y32_t, _make_grad_fn(fam32), steps=280, batch_size=128, lr=3e-3, seed=1)
    _seed_all(13322)
    h5_sbi32 = p3_frontier.SBIHighDFlowProposal(32, 32, cond_dim=64, hidden_dim=128, n_components=4)
    tr_sbi32, _ = p3_frontier.train_exact_proposal(h5_sbi32, th32_np, y32_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=2)
    _seed_all(13323)
    fm32 = p3_frontier.FlowMapPosteriorNet(32, 32, hidden=128, mode="uhfm_endpoint", sigma_prior=3.5).to(dev)
    tr_fm32 = p3_frontier.train_flowmap_denoiser(fm32, th32_t, y32_t, n_steps=500, batch_size=256, lr=2e-3, seed=3)

    ood_bank = fam32.get_ood_test_bank(n_datasets=5, seed=77771)
    ood_agg: dict[str, list[dict[str, Any]]] = {"h1_m4_gated": [], "h1_m1_ungated": [], "h5a_sbi_highd_flow": [], "h3_uhfm_path_isir": []}
    for ds in ood_bank:
        ref_o = _ref_samples(ds.target, n_ref=5000, seed=55555 + ds.index)
        y_o_t = torch.tensor(ds.y, device=dev, dtype=torch.float32)
        for s_name, out in [
            ("h1_m4_gated", tier1.run_epistemic_barker_1nfe(h1_m4, ds.target, y_obs=y_o_t, n_chains=64, n_burnin=30, n_draws=200, k_steps_graph=10, train_s=tr_m4, device=dev, seed=ds.index)),
            ("h1_m1_ungated", tier1.run_epistemic_barker_1nfe(h1_m1, ds.target, y_obs=y_o_t, n_chains=64, n_burnin=30, n_draws=200, k_steps_graph=10, train_s=tr_m1, device=dev, seed=ds.index)),
            ("h5a_sbi_highd_flow", p3_frontier.run_exact_proposal_indep_mtm(h5_sbi32, ds.target, ds.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=200, k_steps_graph=10, train_s=tr_sbi32, device=dev, seed=ds.index)),
            ("h3_uhfm_path_isir", p3_frontier.run_flowmap_path_isir_sampler(ds.target, fm32, ds.y, train_s=tr_fm32, n_chains=64, n_warmup=20, n_draws=200, k_diff=4, m_cand=16, t_max=0.85, n_local_barker=2, k_steps_graph=10, device=dev, seed=ds.index)),
        ]:
            r = _eval_row(out, ds.target, ref_o, sampler_name=s_name, regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"pathology": "ood_32d"})
            ood_agg[s_name].append(r)

    ood_summary: dict[str, Any] = {}
    for s_name, lst in ood_agg.items():
        ood_summary[s_name] = {
            "n_ds": len(lst),
            "median_bias_ess": float(np.median([x["bias_ess"] for x in lst])),
            "median_min_ess": float(np.median([x["min_ess"] for x in lst])),
            "median_rhat": float(np.median([x["max_rhat"] for x in lst])),
            "median_evals_per_ess": float(np.median([x["evals_per_min_ess"] for x in lst])),
            "median_infer_t400_ms": float(np.median([x["amortized_infer_time_to_400_ess_ms"] for x in lst])),
            "total_missing_modes": int(sum(x["missing_modes"] or 0 for x in lst)),
            "mean_epistemic_eps": float(np.mean([x["extra"].get("mean_epistemic_eps", 0.0) for x in lst])),
        }
        print(f"  [OOD 32D summary] {s_name:22s}: {json.dumps(ood_summary[s_name])}")

    payload = {"stage": "p3_geometry", "rows": rows, "ood_32d_summary": ood_summary, "ood_32d_rows": ood_agg}
    _save_json("phase3_geometry.json", payload)
    return payload


# ===========================================================================
# Stage P3.3: Frontier AI Cross-Pollination Ablations (Optimizers & Architectures)
# ===========================================================================


def run_stage_p3_frontier_ai(dev: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 110)
    print("=== STAGE P3.3: FRONTIER AI CROSS-POLLINATION (OPTIMIZERS & ARCHITECTURES) ===")
    print("=" * 110)
    opt_rows: list[dict[str, Any]] = []
    arch_rows: list[dict[str, Any]] = []

    fam32 = p3_targets.make_amortized_gmm_cond_nd(32)
    ds32 = fam32.get_test_bank(3, seed=99991)[0]
    ref32 = _ref_samples(ds32.target, n_ref=6000, seed=55555)
    th32_np, y32_np = fam32.sample_joint(8192, seed=2032)
    th32_t = torch.tensor(th32_np, device=dev, dtype=torch.float32)
    y32_t = torch.tensor(y32_np, device=dev, dtype=torch.float32)
    y32_obs_t = torch.tensor(ds32.y, device=dev, dtype=torch.float32)

    fam128 = p3_targets.make_amortized_gmm_cond_nd(128)
    ds128 = fam128.get_test_bank(3, seed=99991)[0]
    ref128 = _ref_samples(ds128.target, n_ref=6000, seed=55555)
    th128_np, y128_np = fam128.sample_joint(8192, seed=2128)

    # --- Part A: Optimizer Shootout (`adamw`, `c_adamw`, `muon`, `psgd_kron` — IDENTICAL init_seed across all 4!) ---
    print("\n--- Part A: Optimizer Shootout (AdamW vs C-AdamW vs Muon vs PSGD-Kron, Matched Init!) ---")
    for opt_name in ("adamw", "c_adamw", "muon", "psgd_kron"):
        # A1: H5a SBI-HighD-Flow on gmm_cond_32d (matched initial weights via _seed_all(4100))
        _reset_vram(dev)
        _seed_all(4100)
        m = p3_frontier.SBIHighDFlowProposal(32, 32, cond_dim=64, hidden_dim=128, n_components=4)
        tr_s, nll = p3_frontier.train_exact_proposal(m, th32_np, y32_np, n_steps=450, batch_size=256, lr=2e-3, opt_name=opt_name, device=dev, seed=10)
        out = p3_frontier.run_exact_proposal_indep_mtm(m, ds32.target, ds32.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_s, device=dev, seed=10)
        r = _eval_row(out, ds32.target, ref32, sampler_name=f"opt_{opt_name}_h5a_32d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"opt": opt_name, "family": "h5a_32d", "train_nll": round(float(getattr(m, "_last_train_nll", float("nan"))), 3), "val_nll": round(nll, 3), "init_seed": 4100})
        opt_rows.append(r)
        _print_row(r)

        # A2: H5a SBI-HighD-Flow on gmm_cond_128d (matched initial weights via _seed_all(4101))
        _reset_vram(dev)
        _seed_all(4101)
        m128 = p3_frontier.SBIHighDFlowProposal(128, 128, cond_dim=64, hidden_dim=128, n_components=4)
        tr128, nll128 = p3_frontier.train_exact_proposal(m128, th128_np, y128_np, n_steps=450, batch_size=256, lr=2e-3, opt_name=opt_name, device=dev, seed=11)
        out128 = p3_frontier.run_exact_proposal_indep_mtm(m128, ds128.target, ds128.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr128, device=dev, seed=11)
        r = _eval_row(out128, ds128.target, ref128, sampler_name=f"opt_{opt_name}_h5a_128d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"opt": opt_name, "family": "h5a_128d", "train_nll": round(float(getattr(m128, "_last_train_nll", float("nan"))), 3), "val_nll": round(nll128, 3), "init_seed": 4101})
        opt_rows.append(r)
        _print_row(r)

        # A3: H3 UHFM-PathISIR on gmm_cond_32d (matched initial weights via _seed_all(4102))
        _reset_vram(dev)
        _seed_all(4102)
        fm = p3_frontier.FlowMapPosteriorNet(32, 32, hidden=128, mode="uhfm_endpoint", sigma_prior=3.5).to(dev)
        tr_fm = p3_frontier.train_flowmap_denoiser(fm, th32_t, y32_t, n_steps=450, batch_size=256, lr=2e-3, opt_name=opt_name, seed=12)
        out_fm = p3_frontier.run_flowmap_path_isir_sampler(ds32.target, fm, ds32.y, train_s=tr_fm, n_chains=64, n_warmup=20, n_draws=240, k_diff=4, m_cand=16, n_local_barker=2, k_steps_graph=10, device=dev, seed=12)
        r = _eval_row(out_fm, ds32.target, ref32, sampler_name=f"opt_{opt_name}_h3_32d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"opt": opt_name, "family": "h3_32d", "init_seed": 4102})
        opt_rows.append(r)
        _print_row(r)

        # A4: H4 LoopedMesaIRLS on ill_cond_gaussian_100d (matched initial weights via _seed_all(4103))
        _reset_vram(dev)
        _seed_all(4103)
        tgt100 = arena_targets.TARGETS["ill_cond_gaussian_100d"]
        ref100 = _ref_samples(tgt100, n_ref=6000, seed=55555)
        h4m = p3_frontier.LoopedMesaIRLSWarmupNet(rank=4, hidden=32, n_loops=3)
        tr_h4m = h4m.meta_train_fisher(steps=140, lr=3e-3, opt_name=opt_name, device=dev, seed=13)
        out_h4m = tier1.run_traj_causal_warmup_hmc(h4m, tgt100, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=tr_h4m, device=dev, seed=13)
        r = _eval_row(out_h4m, tgt100, ref100, sampler_name=f"opt_{opt_name}_h4_100d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"opt": opt_name, "family": "h4_100d", "init_seed": 4103})
        opt_rows.append(r)
        _print_row(r)

    # --- Part B: Architecture Shootout ---
    print("\n--- Part B1: H5a Proposal Heads (DiagStudentT vs SBI-HighD vs RQS vs TarFlow) ---")
    fam8 = p3_targets.make_amortized_gmm_cond_nd(8)
    ds8 = fam8.get_test_bank(3, seed=99991)[0]
    ref8 = _ref_samples(ds8.target, n_ref=6000, seed=55555)
    th8_np, y8_np = fam8.sample_joint(8192, seed=2008)
    th8_t = torch.tensor(th8_np, device=dev, dtype=torch.float32)
    y8_t = torch.tensor(y8_np, device=dev, dtype=torch.float32)

    for dim, ds_c, ref_c, th_np, y_np in [
        (8, ds8, ref8, th8_np, y8_np),
        (32, ds32, ref32, th32_np, y32_np),
        (128, ds128, ref128, th128_np, y128_np),
    ]:
        # DiagStudentT
        _reset_vram(dev)
        _seed_all(4200 + dim)
        hd = t23.AmortizedStudentTMixtureGlobal(dim, dim, n_components=4, hidden=128).to(dev)
        tr_d = hd.train_mle(torch.tensor(th_np, device=dev, dtype=torch.float32), torch.tensor(y_np, device=dev, dtype=torch.float32), steps=450, batch_size=256, lr=3e-3, seed=20)
        out_d = t23.run_indep_mtm_cycle(hd, ds_c.target, y_obs=torch.tensor(ds_c.y, device=dev, dtype=torch.float32), k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_d, device=dev, seed=20)
        arch_rows.append(_eval_row(out_d, ds_c.target, ref_c, sampler_name=f"arch_h5a_diag_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h5a_arch", "dim": dim}))
        _print_row(arch_rows[-1])

        # SBI-HighD-Flow
        _reset_vram(dev)
        _seed_all(4300 + dim)
        hs = p3_frontier.SBIHighDFlowProposal(dim, dim, cond_dim=64, hidden_dim=128, n_components=4)
        tr_s, nll_s = p3_frontier.train_exact_proposal(hs, th_np, y_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=21)
        out_s = p3_frontier.run_exact_proposal_indep_mtm(hs, ds_c.target, ds_c.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_s, device=dev, seed=21)
        arch_rows.append(_eval_row(out_s, ds_c.target, ref_c, sampler_name=f"arch_h5a_sbi_highd_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h5a_arch", "dim": dim, "val_nll": round(nll_s, 3)}))
        _print_row(arch_rows[-1])

        # RQS Spline (D=8)
        if dim == 8:
            _reset_vram(dev)
            _seed_all(4400 + dim)
            hr = p3_frontier.BatchedRqsSplineProposal(dim, dim, cond_dim=48, hidden_dim=96, n_layers=4, num_bins=8)
            tr_r, nll_r = p3_frontier.train_exact_proposal(hr, th_np, y_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=22)
            out_r = p3_frontier.run_exact_proposal_indep_mtm(hr, ds_c.target, ds_c.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_r, device=dev, seed=22)
            arch_rows.append(_eval_row(out_r, ds_c.target, ref_c, sampler_name=f"arch_h5a_rqs_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h5a_arch", "dim": dim, "val_nll": round(nll_r, 3)}))
            _print_row(arch_rows[-1])

        # TarFlow (D=8, 32)
        if dim in (8, 32):
            _reset_vram(dev)
            _seed_all(4500 + dim)
            ht = p3_frontier.TarFlowProposal(dim, dim, n_patches=4, cond_dim=64, d_model=64, n_blocks=2)
            tr_t, nll_t = p3_frontier.train_exact_proposal(ht, th_np, y_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=23)
            out_t = p3_frontier.run_exact_proposal_indep_mtm(ht, ds_c.target, ds_c.y, k_tries=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_t, device=dev, seed=23)
            arch_rows.append(_eval_row(out_t, ds_c.target, ref_c, sampler_name=f"arch_h5a_tarflow_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h5a_arch", "dim": dim, "val_nll": round(nll_t, 3)}))
            _print_row(arch_rows[-1])

    print("\n--- Part B2: H1 Local Head (MLP vs SpinorLoopedMacaron on gmm_cond_32d ID & OOD) ---")
    _seed_all(4600)
    h1_mlp = tier1.EpistemicBarker1NFE(32, 32, m_ens=4, rank=4, n_global_modes=4, hidden=96).to(dev)
    tr_mlp = _train_h1_with_opt(h1_mlp, th32_t, y32_t, _make_grad_fn(fam32), steps=280, batch_size=128, lr=3e-3, seed=30)
    _seed_all(4600)
    h1_mac = p3_frontier.SpinorLoopedMacaronBarker(32, 32, m_ens=4, rank=4, n_global_modes=4, hidden=96, r_depth=3).to(dev)
    tr_mac = _train_h1_with_opt(h1_mac, th32_t, y32_t, _make_grad_fn(fam32), steps=280, batch_size=128, lr=3e-3, seed=30)

    # Use n_datasets=5 consistently with p3_geometry so OOD ds000 is IDENTICAL across stages!
    ood32 = fam32.get_ood_test_bank(5, seed=77771)[0]
    ref_ood32 = _ref_samples(ood32.target, n_ref=5000, seed=55555)
    for tag, ds_e, ref_e in [("id", ds32, ref32), ("ood", ood32, ref_ood32)]:
        y_et = torch.tensor(ds_e.y, device=dev, dtype=torch.float32)
        for s_name, mod, tr_s in [("arch_h1_mlp", h1_mlp, tr_mlp), ("arch_h1_spinor_macaron", h1_mac, tr_mac)]:
            _reset_vram(dev)
            out_e = tier1.run_epistemic_barker_1nfe(mod, ds_e.target, y_obs=y_et, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=10, train_s=tr_s, device=dev, seed=31)
            arch_rows.append(_eval_row(out_e, ds_e.target, ref_e, sampler_name=f"{s_name}_{tag}", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h1_arch", "split": tag}))
            _print_row(arch_rows[-1])

    print("\n--- Part B3: H3 Denoiser (DDPM-OU K=8 vs Exact-JVP MeanFlow vs UHFM EndpointX at K=2, 4) ---")
    for dim, ds_c, ref_c, th_t, y_t in [(8, ds8, ref8, th8_t, y8_t), (32, ds32, ref32, th32_t, y32_t)]:
        # Phase 2 DDPM-OU (K=8)
        _reset_vram(dev)
        _seed_all(4700 + dim)
        ddpm = tier1.CoarsePosteriorDenoiser(dim, dim, hidden=128, k_diff=8, sigma_prior=3.5).to(dev)
        tr_ddpm = ddpm.train_denoiser(th_t, y_t, steps=500, batch_size=256, lr=2e-3, seed=40)
        out_ddpm = tier1.run_path_isir_ddmc(ddpm, ds_c.target, y_obs=torch.tensor(ds_c.y, device=dev, dtype=torch.float32), m_cand=16, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=tr_ddpm, device=dev, seed=40)
        arch_rows.append(_eval_row(out_ddpm, ds_c.target, ref_c, sampler_name=f"arch_h3_ddpm_k8_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h3_arch", "dim": dim, "k_diff": 8}))
        _print_row(arch_rows[-1])

        for mode in ("meanflow", "uhfm_endpoint"):
            _reset_vram(dev)
            _seed_all(4800 + dim)
            fm = p3_frontier.FlowMapPosteriorNet(dim, dim, hidden=128, mode=mode, sigma_prior=3.5).to(dev)
            tr_fm = p3_frontier.train_flowmap_denoiser(fm, th_t, y_t, n_steps=500, batch_size=256, lr=2e-3, seed=41)
            for k_diff in (2, 4):
                _reset_vram(dev)
                out_fm = p3_frontier.run_flowmap_path_isir_sampler(ds_c.target, fm, ds_c.y, train_s=tr_fm, n_chains=64, n_warmup=20, n_draws=240, k_diff=k_diff, m_cand=16, n_local_barker=2, k_steps_graph=10, device=dev, seed=42)
                arch_rows.append(_eval_row(out_fm, ds_c.target, ref_c, sampler_name=f"arch_h3_{mode}_k{k_diff}_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h3_arch", "dim": dim, "mode": mode, "k_diff": k_diff}))
                _print_row(arch_rows[-1])

    print("\n--- Part B4: H4 Warmup (TrajCausal vs LoopedMesaIRLS on ill_cond_100d & gp_latent_64d) ---")
    (h4_base, tr_h4_b), (h4_mesa, tr_h4_m) = _meta_train_h4_models(dev, steps=160, seed=50)
    for tgt_name in ("ill_cond_gaussian_100d", "gp_latent_spatial_64d"):
        tgt = arena_targets.TARGETS[tgt_name]
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        for s_name, wnet, tr_s in [("arch_h4_traj_causal", h4_base, tr_h4_b), ("arch_h4_looped_mesa", h4_mesa, tr_h4_m)]:
            _reset_vram(dev)
            out_w = tier1.run_traj_causal_warmup_hmc(wnet, tgt, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8, k_steps_graph=10, train_s=tr_s, device=dev, seed=51)
            arch_rows.append(_eval_row(out_w, tgt, ref, sampler_name=s_name, regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"ablation": "h4_arch"}))
            _print_row(arch_rows[-1])

    payload = {"stage": "p3_frontier_ai", "optimizer_rows": opt_rows, "architecture_rows": arch_rows}
    _save_json("phase3_frontier_ai.json", payload)
    return payload


# ===========================================================================
# Stage P3.4: Augment vs. Replace (`HybridCascadeAugment` vs All Specialists)
# ===========================================================================


def run_stage_p3_hybrid(dev: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 110)
    print("=== STAGE P3.4: AUGMENT VS. REPLACE (HybridCascadeAugment VS SPECIALISTS) ===")
    print("=" * 110)
    rows: list[dict[str, Any]] = []
    (_, _), (h4_mesa, h4_mesa_tr) = _meta_train_h4_models(dev, steps=160, seed=60)

    # 1. Online targets across pathologies (Auto-routing between Rotated-HMC & Stereographic-MAMS via frozen nu_hat!)
    online_suite = [
        ("ill_cond_rot_128d", p3_targets.make_ill_cond_gaussian_nd(128, kappa=1e4)),
        ("gp_latent_spatial_64d", arena_targets.TARGETS["gp_latent_spatial_64d"]),
        ("student_t_32d_nu3", arena_targets.make_student_t(dim=32, nu=3.0, rho=0.6)),
        ("student_t_32d_nu40", arena_targets.make_student_t(dim=32, nu=40.0, rho=0.6)),
        ("hier_funnel_64d", p3_targets.make_hier_funnel_64d(whitebox_num=False)),
        ("gmm_64d", p3_targets.make_gmm_64d()),
    ]
    for _, tgt in online_suite:
        ref = _ref_samples(tgt, n_ref=6000, seed=55555)
        _reset_vram(dev)
        out_hyb = p3_hybrid.run_hybrid_cascade_augment(
            tgt, warmup_net=h4_mesa, n_chains=64, t_warm=32, n_draws=240, n_leapfrog=8,
            allow_stereographic=True, k_steps_graph=10, train_s=h4_mesa_tr, device=dev, seed=61,
        )
        r = _eval_row(out_hyb, tgt, ref, sampler_name="hybrid_cascade_auto", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"suite": "online_auto"})
        rows.append(r)
        print(f"  [auto-routed -> {r['extra']['local_regime']} | nu_hat={r['extra']['pilot_nu_hat']:.1f}, kurt={r['extra']['pilot_kurt_excess']:.3f}]")
        _print_row(r)

    # 2. Amortized multimodal scaling (D = 8, 32, 128, 256) + OOD 32D: Hybrid (`Mesa + SBIHighD + MacaronBarker`) vs Specialists!
    for dim in (8, 32, 128, 256):
        fam = p3_targets.make_amortized_gmm_cond_nd(dim)
        ds = fam.get_test_bank(3, seed=99991)[0]
        ref = _ref_samples(ds.target, n_ref=6000, seed=55555)
        th_np, y_np = fam.sample_joint(8192 if dim <= 128 else 6144, seed=3000 + dim)
        th_t = torch.tensor(th_np, device=dev, dtype=torch.float32)
        y_t = torch.tensor(y_np, device=dev, dtype=torch.float32)

        _seed_all(5100 + dim)
        sbi = p3_frontier.SBIHighDFlowProposal(dim, dim, cond_dim=64, hidden_dim=128, n_components=4)
        tr_sbi, _ = p3_frontier.train_exact_proposal(sbi, th_np, y_np, n_steps=450, batch_size=256, lr=2e-3, device=dev, seed=62)

        # Hybrid A: Global SBI-HighD IMTM + Frozen H4-Mesa Rotated HMC (zero stationary NN local overhead!)
        _reset_vram(dev)
        out_ha = p3_hybrid.run_hybrid_cascade_augment(
            ds.target, warmup_net=h4_mesa, global_proposal=sbi, y_obs=ds.y, k_tries=16,
            n_chains=64, t_warm=32, n_draws=240 if dim <= 128 else 160, n_leapfrog=4,
            allow_stereographic=False, k_steps_graph=10 if dim <= 128 else 8,
            train_s=tr_sbi + h4_mesa_tr, device=dev, seed=63,
        )
        rows.append(_eval_row(out_ha, ds.target, ref, sampler_name=f"hybrid_sbi_mesa_hmc_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"suite": "amortized_hybrid", "dim": dim}))
        _print_row(rows[-1])

        # Hybrid B (D <= 128): Global SBI-HighD IMTM + Epistemic Spinor-Macaron Barker (OOD-protected!)
        if dim <= 128:
            _seed_all(5200 + dim)
            mac = p3_frontier.SpinorLoopedMacaronBarker(dim, dim, m_ens=4, rank=4, n_global_modes=4, hidden=96, r_depth=3).to(dev)
            tr_mac = _train_h1_with_opt(mac, th_t, y_t, _make_grad_fn(fam), steps=260, batch_size=128, lr=3e-3, seed=64)
            _reset_vram(dev)
            out_hb = p3_hybrid.run_hybrid_cascade_augment(
                ds.target, warmup_net=h4_mesa, global_proposal=sbi, epistemic_barker=mac, y_obs=ds.y,
                k_tries=16, local_steps=2, n_chains=64, t_warm=32, n_draws=240, k_steps_graph=10,
                train_s=tr_sbi + tr_mac, device=dev, seed=65,
            )
            rows.append(_eval_row(out_hb, ds.target, ref, sampler_name=f"hybrid_sbi_macaron_id_{dim}d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"suite": "amortized_hybrid", "dim": dim}))
            _print_row(rows[-1])

            if dim == 32:
                # Use n_datasets=5 consistently with p3_geometry so OOD ds000 is IDENTICAL across stages!
                ood = fam.get_ood_test_bank(5, seed=77771)[0]
                ref_ood = _ref_samples(ood.target, n_ref=5000, seed=55555)
                _reset_vram(dev)
                out_ood = p3_hybrid.run_hybrid_cascade_augment(
                    ood.target, warmup_net=h4_mesa, global_proposal=sbi, epistemic_barker=mac, y_obs=ood.y,
                    k_tries=16, local_steps=2, n_chains=64, t_warm=32, n_draws=240, k_steps_graph=10,
                    train_s=tr_sbi + tr_mac, device=dev, seed=66,
                )
                rows.append(_eval_row(out_ood, ood.target, ref_ood, sampler_name="hybrid_sbi_macaron_ood_32d", regime="amortized", device_str=str(dev), peak_vram_mb=_peak_vram_mb(dev), extra_meta={"suite": "ood_hybrid", "dim": 32}))
                _print_row(rows[-1])

    payload = {"stage": "p3_hybrid", "rows": rows}
    _save_json("phase3_hybrid.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Neural-MCMC GPU Benchmark Driver")
    parser.add_argument(
        "--stage",
        choices=["p3_scaling", "p3_geometry", "p3_frontier_ai", "p3_hybrid", "all"],
        required=True,
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _seed_all(2027)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        arena_cg.configure_strict_ieee_fp32()
        print(f"[GPU] {torch.cuda.get_device_name(dev)} | Strict IEEE FP32 enabled (TF32=False)")

    stages = [args.stage] if args.stage != "all" else ["p3_scaling", "p3_geometry", "p3_frontier_ai", "p3_hybrid"]
    for st in stages:
        if st == "p3_scaling":
            run_stage_p3_scaling(dev)
        elif st == "p3_geometry":
            run_stage_p3_geometry(dev)
        elif st == "p3_frontier_ai":
            run_stage_p3_frontier_ai(dev)
        elif st == "p3_hybrid":
            run_stage_p3_hybrid(dev)


if __name__ == "__main__":
    main()
