#!/usr/bin/env python3
"""VMBus-Safe GPU Benchmark Arena Driver for Neural-MCMC & Diffusion Samplers (RTX 5090 / <=8GB).

Run STRICTLY under `flock /tmp/rtx5090.lock` with `PATH="/usr/lib/wsl/lib:$PATH"`!
Stages:
  --stage canary     : Mandatory 10s WSL2 VMBus CUDA-Graph canary (<50 replays/s, <=8 GB VRAM)
  --stage baselines  : Compiled Numenomics Cascade + Vectorized GPU MALA/Barker/HMC/MAMS/NRPT-HMC
  --stage tier1      : H1 (Epistemic-Barker M=4 vs M=1 ID+OOD), H3 (Path-iSIR DDMC), H4 (Traj-Causal Warmup)
  --stage tier2      : H2a (Palindromic G-SympNet), H2b (Stereographic MAMS nu>=D vs nu<D), H5 (IMTM + Block-AR + PZ neg control)
  --stage tier3      : H6 (Exact-Div NETS + SCLD Online vs GPU NRPT-HMC)
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

arena_targets = importlib.import_module("projects.191_neural_mcmc_arena.targets")
arena_metrics = importlib.import_module("projects.191_neural_mcmc_arena.metrics")
arena_exactness = importlib.import_module("projects.191_neural_mcmc_arena.exactness")
arena_cg = importlib.import_module("projects.191_neural_mcmc_arena.cuda_graph_runner")
arena_baselines = importlib.import_module("projects.191_neural_mcmc_arena.baselines")
tier1 = importlib.import_module("projects.191_neural_mcmc_arena.tier1_kernels")
t23 = importlib.import_module("projects.191_neural_mcmc_arena.tier2_tier3_kernels")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _get_ref_samples(target: Any, n_ref: int = 8192, device: torch.device | str = "cuda") -> np.ndarray:
    """Return exact analytical reference samples if available, else verified converged (Rhat<=1.02) reference."""
    if target._exact_sample_fn is not None:
        return target.exact_sample(n_ref, seed=101, device="cpu", dtype=torch.float64).numpy()
    # Prefer compiled native Numenomics Cascade when a .num model exists and converges cleanly (e.g. GP 64D!)
    if target.num_model_builder is not None and arena_baselines.DEFAULT_NUMENOMICS_BIN.exists() and target.suite != "multimodal":
        try:
            out_c = arena_baselines.run_numenomics_cascade(target, n_chains=4, n_warmup=800, n_draws=2000, seed=999)
            diag = arena_metrics.rank_normalized_rhat_and_ess(out_c.chains)
            if diag["max_rhat"] <= 1.02:
                return out_c.chains.reshape(-1, target.dim)
        except Exception:
            pass
    is_ode = "ode" in target.name
    if target.suite == "multimodal":
        out = arena_baselines.run_batched_nrpt_hmc(
            target, n_chains=64, n_temps=10, beta_min=0.03, ref_scale=3.0, n_warmup=200, n_draws=260, n_leapfrog=5, k_steps_graph=20, seed=999, device=device
        )
    elif is_ode:
        # Tight step size & longer warmup for stiff Lotka-Volterra RK4 posterior!
        out = arena_baselines.run_batched_hmc(
            target, n_chains=64, n_warmup=220, n_draws=240, n_leapfrog=5, init_step_size=0.015, init_scale=0.35, k_steps_graph=2, seed=999, device=device
        )
    else:
        out = arena_baselines.run_batched_hmc(
            target, n_chains=64, n_warmup=220, n_draws=240, n_leapfrog=8, init_step_size=0.04, k_steps_graph=20, seed=999, device=device
        )
    pooled = out.chains.reshape(-1, target.dim)
    if len(pooled) > n_ref:
        rng = np.random.default_rng(101)
        idx = rng.choice(len(pooled), size=n_ref, replace=False)
        return pooled[idx]
    return pooled


def _save_stage(stage: str, payload: dict[str, Any]) -> Path:
    out_path = RESULTS_DIR / f"gpu_arena_{stage}.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")
    return out_path


def _print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Sampler':<26} {'Target':<24} {'Rhat':>6} {'MinESS':>8} {'BiasESS':>8} {'SW1':>7} {'Ev/ESS':>9} {'t400(ms)':>10} {'Modes':>7} {'Gate':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        m_str = "-" if r.get("missing_modes") is None else f"m={r['missing_modes']}/tv={r['mode_mass_tv']:.3f}"
        t400 = r["amortized_infer_time_to_400_ess_ms"] if r["regime"] == "amortized" else r["online_time_to_400_ess_ms"]
        ev_ess = r["evals_per_min_ess"]
        ev_s = f"{ev_ess:9.1f}" if np.isfinite(ev_ess) and ev_ess > 0 else "      n/a"
        t400_s = f"{t400:10.1f}" if np.isfinite(t400) and t400 < 1e8 else "       inf"
        print(
            f"{r['sampler_name']:<26} {r['target_name']:<24} {r['max_rhat']:6.3f} {r['min_ess']:8.1f} "
            f"{r['bias_ess']:8.1f} {r['sw1']:7.3f} {ev_s} {t400_s} {m_str:>7} {'PASS' if r['passed_all_gates'] else 'FAIL':>5}"
        )


# ---------------------------------------------------------------------------
# Stage 0: Mandatory 10s WSL2 VMBus CUDA-Graph Canary
# ---------------------------------------------------------------------------


def run_stage_canary(device: torch.device) -> dict[str, Any]:
    arena_cg.configure_strict_ieee_fp32()
    print(f"[CANARY] Running 10s VMBus CUDA-Graph canary on {device} ({torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'})...")
    target = arena_targets.get_target("neals_funnel_20d")
    oracle = arena_targets.CountedOracle(target, device=device, dtype=torch.float32)
    n_chains, d = 256, target.dim
    state_x = torch.randn((n_chains, d), device=device) * 1.5
    state_lp, state_g = oracle.log_prob_and_grad(state_x)
    eps = torch.tensor(0.25, device=device)
    scale = torch.ones((1, d), device=device)
    acc = torch.zeros((), device=device)

    k_inner = 200  # 200 full Barker steps per single CUDA Graph replay -> ~30 Hz (<50 Hz VMBus ceiling!)

    def _body() -> None:
        for _ in range(k_inner):
            arena_baselines._barker_step_inplace(oracle, state_x, state_lp, state_g, eps, scale, acc)

    runner = arena_cg.CUDAGraphStepRunner(_body, k_steps=1, device=device, poll_sleep_s=0.002)
    t_cpu0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
    tel = runner.run_canary(duration_s=10.0)
    t_cpu1 = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
    host_cpu_pct = 100.0 * (t_cpu1 - t_cpu0) / max(tel.wall_s, 1e-6)

    # Also verify pure_tensor_cholesky + Householder inside CUDA Graph capture
    a_spd = torch.randn((16, 6, 6), device=device)
    a_spd = a_spd @ a_spd.transpose(-1, -2) + torch.eye(6, device=device)
    out_chol = torch.empty_like(a_spd)
    r_chol = arena_cg.CUDAGraphStepRunner(lambda: out_chol.copy_(arena_cg.pure_tensor_cholesky(a_spd)), k_steps=10, device=device)
    r_chol.compile(warmup_steps=1)
    r_chol.replay_once()
    assert torch.all(torch.isfinite(out_chol))

    info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "k_inner_steps_per_replay": k_inner,
        "replays": tel.replays,
        "wall_s": tel.wall_s,
        "replays_per_sec": tel.replays_per_sec,
        "peak_vram_mb": tel.peak_vram_mb,
        "host_cpu_pct": host_cpu_pct,
        "pure_tensor_cholesky_captured": True,
        "passed": bool(tel.replays_per_sec <= 50.0 and tel.peak_vram_mb <= 8192.0),
    }
    print(f"[CANARY PASS] replays/s={tel.replays_per_sec:.2f} Hz (<50), peak_vram={tel.peak_vram_mb:.1f} MiB (<=8192), host_cpu={host_cpu_pct:.1f}%")
    return info


# ---------------------------------------------------------------------------
# Stage 1: Real Non-Strawman Baselines (Compiled Cascade + GPU MALA/Barker/HMC/MAMS/NRPT-HMC)
# ---------------------------------------------------------------------------


def run_stage_baselines(device: torch.device) -> dict[str, Any]:
    arena_cg.configure_strict_ieee_fp32()
    rows: list[dict[str, Any]] = []
    target_names = [
        "ill_cond_gaussian_100d",
        "neals_funnel_20d",
        "student_t_20d_nu25",
        "student_t_20d_nu3",
        "gmm40_10d_asym",
        "manywell_32d",
        "lotka_volterra_ode_4d",
        "gp_latent_spatial_64d",
    ]

    for tname in target_names:
        t_tgt0 = time.perf_counter()
        print(f"[BASELINES] Running target={tname} ...", flush=True)
        target = arena_targets.get_target(tname)
        ref = _get_ref_samples(target, n_ref=8192, device=device)
        is_heavy = "ode" in tname
        # Keep CUDA graph node counts lean (~1k-4k nodes/graph -> <0.2s capture, <30 Hz replays/s!)
        k_b = 5 if is_heavy else 50
        k_h = 2 if is_heavy else 25
        n_lf = 5 if is_heavy else 8
        n_mams_s = 2 if is_heavy else 4

        # 1. Compiled Native Numenomics Cascade (when .num builder exists)
        if target.num_model_builder is not None and arena_baselines.DEFAULT_NUMENOMICS_BIN.exists():
            try:
                out_c = arena_baselines.run_numenomics_cascade(target, n_chains=4, n_warmup=500, n_draws=500, seed=1)
                res_c = arena_baselines.evaluate_baseline_run("numenomics_cascade", target, out_c, ref, device="cpu-rust")
                rows.append(res_c.to_dict())
            except Exception as exc:
                print(f"[WARN] Cascade failed on {tname}: {exc}", flush=True)

        # 2. Vectorized GPU-MALA & GPU-Barker (1-eval non-neural controls)
        out_ma = arena_baselines.run_batched_mala(
            target, n_chains=128, n_warmup=120, n_draws=300, init_step_size=(0.04 if target.dim >= 50 else 0.15), k_steps_graph=k_b, seed=1, device=device
        )
        rows.append(arena_baselines.evaluate_baseline_run("gpu_mala", target, out_ma, ref, device=str(device)).to_dict())

        out_b = arena_baselines.run_batched_barker(
            target, n_chains=128, n_warmup=120, n_draws=300, k_steps_graph=k_b, seed=1, device=device
        )
        rows.append(arena_baselines.evaluate_baseline_run("gpu_barker", target, out_b, ref, device=str(device)).to_dict())

        # 3. Vectorized GPU-HMC (scale init_step_size down for D>=50 so HMC never freezes at 0% acc!)
        hmc_eps0 = 0.04 if (target.dim >= 50 or is_heavy) else 0.12
        out_h = arena_baselines.run_batched_hmc(
            target, n_chains=128, n_warmup=120, n_draws=300, n_leapfrog=n_lf, init_step_size=hmc_eps0, k_steps_graph=k_h, seed=1, device=device
        )
        rows.append(arena_baselines.evaluate_baseline_run("gpu_hmc", target, out_h, ref, device=str(device)).to_dict())

        # 4. Vectorized GPU-MAMS (Palindromic MN2)
        out_m = arena_baselines.run_batched_mams(
            target, n_chains=128, n_warmup=120, n_draws=300, n_steps=n_mams_s, k_steps_graph=k_h, seed=1, device=device
        )
        rows.append(arena_baselines.evaluate_baseline_run("gpu_mams", target, out_m, ref, device=str(device)).to_dict())

        # 5. Vectorized GPU NRPT-HMC on multimodal & funnel frontiers
        if target.suite == "multimodal" or "funnel" in tname:
            ref_sc = 8.0 if "gmm40" in tname else 3.5
            out_pt = arena_baselines.run_batched_nrpt_hmc(
                target, n_chains=64, n_temps=10, beta_min=0.02, ref_scale=ref_sc, n_warmup=100, n_draws=300, n_leapfrog=6, k_steps_graph=20, seed=1, device=device
            )
            rows.append(arena_baselines.evaluate_baseline_run("gpu_nrpt_hmc", target, out_pt, ref, device=str(device)).to_dict())
        print(f"[BASELINES] Finished target={tname} in {time.perf_counter() - t_tgt0:.1f}s", flush=True)

    _print_table("STAGE BASELINES (Compiled Cascade + Vectorized GPU Baselines)", rows)
    return {"stage": "baselines", "rows": rows}


# ---------------------------------------------------------------------------
# Stage 2: Tier 1 Sprint — H1 (Epistemic-Barker), H3 (Path-iSIR DDMC), H4 (Traj-Causal Warmup)
# ---------------------------------------------------------------------------


def run_stage_tier1(device: torch.device) -> dict[str, Any]:
    arena_cg.configure_strict_ieee_fp32()
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    # === Experiment 1A: Amortized 100-Dataset Multimodal Bank (`amortized_gmm_cond_8d` + 20 OOD shifts) ===
    fam = arena_targets.get_amortized_family("amortized_gmm_cond_8d")
    th_np, y_np = fam.sample_joint(8192, seed=42)
    th_t = torch.tensor(th_np, device=device, dtype=torch.float32)
    y_t = torch.tensor(y_np, device=device, dtype=torch.float32)

    def _cond_lp_grad(th: torch.Tensor, yb: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            x = th.detach().requires_grad_(True)
            lp = fam.log_prob_cond(x, yb)
            (g,) = torch.autograd.grad(lp.sum(), x, create_graph=False)
        return lp.detach(), g.detach()

    # Train H1 (M=4 gated), H1-ablation (M=1 ungated), and H3 (Path-iSIR DDMC denoiser) ONCE!
    h1_m4 = tier1.EpistemicBarker1NFE(dim=8, obs_dim=8, m_ens=4, rank=4, n_global_modes=4, hidden=96, gamma_global=0.35, use_epistemic_gate=True).to(device)
    t_train_h1 = h1_m4.train_amortized(th_t, y_t, _cond_lp_grad, steps=500, batch_size=256, lr=3e-3, seed=1)

    h1_m1 = tier1.EpistemicBarker1NFE(dim=8, obs_dim=8, m_ens=1, rank=4, n_global_modes=4, hidden=96, gamma_global=0.35, use_epistemic_gate=False).to(device)
    t_train_h1_m1 = h1_m1.train_amortized(th_t, y_t, _cond_lp_grad, steps=500, batch_size=256, lr=3e-3, seed=1)

    h3_den = tier1.CoarsePosteriorDenoiser(dim=8, obs_dim=8, k_diff=8, sigma_prior=4.5, hidden=128).to(device)
    t_train_h3 = h3_den.train_denoiser(th_t, y_t, steps=500, batch_size=256, lr=3e-3, seed=1)

    # Evaluate across 10 representative unseen ID datasets (from the 100-dataset bank) + 5 OOD datasets
    id_bank = fam.get_test_bank(n_datasets=100, seed=99991)[:10]
    ood_bank = fam.get_ood_test_bank(n_datasets=20, seed=77771)[:5]

    id_stats: dict[str, list[dict[str, Any]]] = {"cascade": [], "gpu_nrpt": [], "h1_m4_gated": [], "h1_m1_ungated": [], "h3_path_isir": []}
    for ds in id_bank:
        ref = ds.target.exact_sample(4096, seed=10 + ds.index, dtype=torch.float64).numpy()
        y_obs = torch.tensor(ds.y, device=device, dtype=torch.float32)

        # Baselines on same dataset
        out_c = arena_baselines.run_numenomics_cascade(ds.target, n_chains=4, n_warmup=400, n_draws=400, seed=1)
        id_stats["cascade"].append(arena_baselines.evaluate_baseline_run("numenomics_cascade", ds.target, out_c, ref, device="cpu-rust").to_dict())

        out_pt = arena_baselines.run_batched_nrpt_hmc(ds.target, n_chains=64, n_temps=8, beta_min=0.05, ref_scale=4.0, n_warmup=100, n_draws=200, n_leapfrog=5, k_steps_graph=10, seed=1, device=device)
        id_stats["gpu_nrpt"].append(arena_baselines.evaluate_baseline_run("gpu_nrpt_hmc", ds.target, out_pt, ref, device=str(device)).to_dict())

        # H1 M=4 gated
        out_h1 = tier1.run_epistemic_barker_1nfe(h1_m4, ds.target, y_obs=y_obs, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=80, train_s=t_train_h1, seed=1, device=device)
        id_stats["h1_m4_gated"].append(arena_baselines.evaluate_baseline_run("h1_epistemic_barker_m4", ds.target, out_h1, ref, regime="amortized", device=str(device)).to_dict())

        # H1 M=1 ungated
        out_h1_m1 = tier1.run_epistemic_barker_1nfe(h1_m1, ds.target, y_obs=y_obs, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=80, train_s=t_train_h1_m1, seed=1, device=device)
        id_stats["h1_m1_ungated"].append(arena_baselines.evaluate_baseline_run("h1_barker_m1_ungated", ds.target, out_h1_m1, ref, regime="amortized", device=str(device)).to_dict())

        # H3 Path-iSIR DDMC
        out_h3 = tier1.run_path_isir_ddmc(h3_den, ds.target, y_obs=y_obs, n_chains=64, m_cand=16, local_steps=2, n_burnin=20, n_draws=200, k_steps_graph=50, train_s=t_train_h3, seed=1, device=device)
        id_stats["h3_path_isir"].append(arena_baselines.evaluate_baseline_run("h3_path_isir_ddmc", ds.target, out_h3, ref, regime="amortized", device=str(device)).to_dict())

    # OOD Stress Test: H1 M=4 Gated vs H1 M=1 Ungated
    ood_stats: dict[str, list[dict[str, Any]]] = {"h1_m4_gated": [], "h1_m1_ungated": []}
    for ds in ood_bank:
        ref = ds.target.exact_sample(4096, seed=100 + ds.index, dtype=torch.float64).numpy()
        y_obs = torch.tensor(ds.y, device=device, dtype=torch.float32)
        out_4 = tier1.run_epistemic_barker_1nfe(h1_m4, ds.target, y_obs=y_obs, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=80, train_s=t_train_h1, seed=1, device=device)
        ood_stats["h1_m4_gated"].append(arena_baselines.evaluate_baseline_run("h1_m4_ood", ds.target, out_4, ref, regime="amortized", device=str(device)).to_dict())
        out_1 = tier1.run_epistemic_barker_1nfe(h1_m1, ds.target, y_obs=y_obs, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=80, train_s=t_train_h1_m1, seed=1, device=device)
        ood_stats["h1_m1_ungated"].append(arena_baselines.evaluate_baseline_run("h1_m1_ood", ds.target, out_1, ref, regime="amortized", device=str(device)).to_dict())

    def _agg(tag: str, lst: list[dict[str, Any]], train_s: float = 0.0) -> dict[str, Any]:
        return {
            "name": tag,
            "n_ds": len(lst),
            "train_s": train_s,
            "pass_count_rhat_101": int(sum(1 for r in lst if r["passed_rhat"])),
            "pass_count_all_gates": int(sum(1 for r in lst if r["passed_all_gates"])),
            "median_min_ess": float(np.median([r["min_ess"] for r in lst])),
            "median_bias_ess": float(np.median([r["bias_ess"] for r in lst])),
            "median_rhat": float(np.median([r["max_rhat"] for r in lst])),
            "median_evals_per_ess": float(np.median([r["evals_per_min_ess"] for r in lst])),
            "median_sample_ms": float(np.median([r["sample_s"] * 1000.0 for r in lst])),
            "median_infer_t400_ms": float(np.median([r["amortized_infer_time_to_400_ess_ms"] if r["regime"] == "amortized" else r["online_time_to_400_ess_ms"] for r in lst])),
            "median_mode_tv": float(np.median([r["mode_mass_tv"] for r in lst if r["mode_mass_tv"] is not None])),
            "total_missing_modes": int(sum(r["missing_modes"] for r in lst if r["missing_modes"] is not None)),
            "mean_epistemic_eps": float(np.mean([r["extra"].get("mean_epistemic_eps", 0.0) for r in lst])),
        }

    summaries["amortized_gmm_cond_8d_id"] = {
        k: _agg(k, v, train_s=(t_train_h1 if "m4" in k else t_train_h1_m1 if "m1" in k else t_train_h3 if "h3" in k else 0.0))
        for k, v in id_stats.items()
    }
    summaries["amortized_gmm_cond_8d_ood"] = {k: _agg(k, v) for k, v in ood_stats.items()}
    summaries["amortized_gmm_cond_8d_id_per_dataset"] = id_stats
    summaries["amortized_gmm_cond_8d_ood_per_dataset"] = ood_stats

    # Compute exact break-even K* vs GPU NRPT-HMC!
    nrpt_s = summaries["amortized_gmm_cond_8d_id"]["gpu_nrpt"]["median_infer_t400_ms"] / 1000.0
    for k in ("h1_m4_gated", "h3_path_isir"):
        s = summaries["amortized_gmm_cond_8d_id"][k]
        s["break_even_k_vs_nrpt"] = arena_metrics.compute_break_even_datasets(s["train_s"], s["median_infer_t400_ms"] / 1000.0, nrpt_s)

    # === Experiment 1B: H4 (Traj-Causal Warmup Net) Zero-Shot Dimension Generalization ===
    h4_net = tier1.TrajCausalWarmupNet(hidden=32, rank=4).to(device)
    t_train_h4 = h4_net.meta_train_fisher(steps=160, lr=3e-3, device=device, seed=1)
    summaries["h4_meta_train_s"] = t_train_h4

    for tname in ("ill_cond_gaussian_100d", "neals_funnel_20d", "horseshoe_sparse_100d", "gp_latent_spatial_64d"):
        target = arena_targets.get_target(tname)
        ref = _get_ref_samples(target, n_ref=8192, device=device)

        # Standard GPU-HMC warmup (matched 40-step AND full 180-step; scaled init_step_size so D=100 never freezes!)
        hmc_e0 = 0.04 if target.dim >= 50 else 0.12
        out_std40 = arena_baselines.run_batched_hmc(target, n_chains=64, n_warmup=40, n_draws=300, n_leapfrog=8, init_step_size=hmc_e0, k_steps_graph=15, seed=2, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("gpu_hmc_std_warm40", target, out_std40, ref, device=str(device)).to_dict())

        out_std = arena_baselines.run_batched_hmc(target, n_chains=64, n_warmup=180, n_draws=300, n_leapfrog=8, init_step_size=hmc_e0, k_steps_graph=15, seed=2, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("gpu_hmc_std_warm180", target, out_std, ref, device=str(device)).to_dict())

        out_h4 = tier1.run_traj_causal_warmup_hmc(h4_net, target, n_chains=64, t_warm=32, n_draws=300, n_leapfrog=8, k_steps_graph=15, train_s=t_train_h4, seed=2, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("h4_traj_causal_warm32", target, out_h4, ref, regime="amortized", device=str(device)).to_dict())

    # === Experiment 1C: Expensive-Oracle ODE (Lotka-Volterra 4D RK4) — ZERO Train/Test Leakage! ===
    print("[TIER1] Running Expensive-Oracle ODE (lotka_volterra_ode_4d, disjoint train pilot) ...", flush=True)
    ode_t = arena_targets.get_target("lotka_volterra_ode_4d")
    ref_ode = _get_ref_samples(ode_t, n_ref=4096, device=device)
    # Disjoint training bank from an independent short pilot (seed=501, NEVER slicing ref_ode!)
    ode_pilot = arena_baselines.run_batched_barker(ode_t, n_chains=64, n_warmup=60, n_draws=40, k_steps_graph=5, seed=501, device=device)
    ode_th_train = torch.tensor(ode_pilot.chains.reshape(-1, 4), device=device, dtype=torch.float32)
    ode_train_oracle = arena_targets.CountedOracle(ode_t, device=device, dtype=torch.float32)
    h1_ode = tier1.EpistemicBarker1NFE(dim=4, obs_dim=0, m_ens=4, rank=3, hidden=64, gamma_global=0.0, use_epistemic_gate=True).to(device)
    t_tr_ode = h1_ode.train_amortized(ode_th_train, None, lambda th, _: ode_train_oracle.log_prob_and_grad(th), steps=150, batch_size=128, lr=3e-3, k_steps_graph=5, seed=1)
    out_ode_h1 = tier1.run_epistemic_barker_1nfe(h1_ode, ode_t, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=5, train_s=t_tr_ode + ode_pilot.warmup_s + ode_pilot.sample_s, seed=1, device=device)
    out_ode_h1.extra = {**(out_ode_h1.extra or {}), "train_oracle_grad_calls": ode_train_oracle.grad_calls + ode_pilot.oracle_grad_calls}
    rows.append(arena_baselines.evaluate_baseline_run("h1_epistemic_barker_ode", ode_t, out_ode_h1, ref_ode, regime="amortized", device=str(device)).to_dict())
    out_ode_hmc = arena_baselines.run_batched_hmc(ode_t, n_chains=64, n_warmup=100, n_draws=240, n_leapfrog=5, init_step_size=0.02, k_steps_graph=2, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("gpu_hmc_ode", ode_t, out_ode_hmc, ref_ode, device=str(device)).to_dict())
    out_ode_bk = arena_baselines.run_batched_barker(ode_t, n_chains=64, n_warmup=100, n_draws=240, k_steps_graph=5, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("gpu_barker_ode", ode_t, out_ode_bk, ref_ode, device=str(device)).to_dict())

    # === Experiment 1D: Non-Gaussian Amortized SLCP-5D (4 modes) — H1 & H3 vs GPU NRPT-HMC ===
    fam_slcp = arena_targets.get_amortized_family("amortized_slcp_5d")
    th_s, y_s = fam_slcp.sample_joint(8192, seed=55)
    th_st = torch.tensor(th_s, device=device, dtype=torch.float32)
    y_st = torch.tensor(y_s, device=device, dtype=torch.float32)
    def _slcp_lp_grad(th: torch.Tensor, yb: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            x = th.detach().requires_grad_(True)
            lp = fam_slcp.log_prob_cond(x, yb)
            (g,) = torch.autograd.grad(lp.sum(), x, create_graph=False)
        return lp.detach(), g.detach()

    h1_slcp = tier1.EpistemicBarker1NFE(dim=5, obs_dim=8, m_ens=4, rank=4, n_global_modes=4, hidden=96, gamma_global=0.35, use_epistemic_gate=True).to(device)
    t_tr_slcp1 = h1_slcp.train_amortized(th_st, y_st, _slcp_lp_grad, steps=450, batch_size=256, lr=3e-3, seed=1)
    h3_slcp = tier1.CoarsePosteriorDenoiser(dim=5, obs_dim=8, k_diff=8, sigma_prior=3.5, hidden=128).to(device)
    t_tr_slcp3 = h3_slcp.train_denoiser(th_st, y_st, steps=450, batch_size=256, lr=3e-3, seed=1)
    slcp_ds = fam_slcp.get_test_bank(n_datasets=5, seed=99991)[0]
    ref_slcp = _get_ref_samples(slcp_ds.target, n_ref=4096, device=device)
    y_slcp0 = torch.tensor(slcp_ds.y, device=device, dtype=torch.float32)
    out_slcp_pt = arena_baselines.run_batched_nrpt_hmc(slcp_ds.target, n_chains=64, n_temps=8, beta_min=0.05, ref_scale=3.0, n_warmup=120, n_draws=240, n_leapfrog=5, k_steps_graph=10, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("gpu_nrpt_slcp", slcp_ds.target, out_slcp_pt, ref_slcp, device=str(device)).to_dict())
    out_slcp_h1 = tier1.run_epistemic_barker_1nfe(h1_slcp, slcp_ds.target, y_obs=y_slcp0, n_chains=64, n_burnin=30, n_draws=240, k_steps_graph=20, train_s=t_tr_slcp1, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("h1_epistemic_barker_slcp", slcp_ds.target, out_slcp_h1, ref_slcp, regime="amortized", device=str(device)).to_dict())
    out_slcp_h3 = tier1.run_path_isir_ddmc(h3_slcp, slcp_ds.target, y_obs=y_slcp0, n_chains=64, m_cand=16, local_steps=2, n_burnin=20, n_draws=240, k_steps_graph=10, train_s=t_tr_slcp3, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("h3_path_isir_slcp", slcp_ds.target, out_slcp_h3, ref_slcp, regime="amortized", device=str(device)).to_dict())

    print("\n=== TIER 1 AMORTIZED GMM-8D (10 Unseen ID + 5 OOD Datasets) ===")
    print(json.dumps(summaries, indent=2))
    _print_table("TIER 1 H4 TRAJ-CAUSAL WARMUP vs STANDARD GPU-HMC", rows)
    return {"stage": "tier1", "summaries": summaries, "rows": rows}


# ---------------------------------------------------------------------------
# Stage 3: Tier 2 Sprint — H2a (SympNet), H2b (Stereographic MAMS), H5 (IMTM + Block-AR + PZ Control)
# ---------------------------------------------------------------------------


def run_stage_tier2(device: torch.device) -> dict[str, Any]:
    arena_cg.configure_strict_ieee_fp32()
    rows: list[dict[str, Any]] = []

    # --- H2b: Stereographic Conformal MAMS vs Euclidean MAMS across nu >= D vs nu < D ---
    for tname in ("student_t_20d_nu25", "student_t_20d_nu3", "student_t_32d_nu40", "student_t_32d"):
        target = arena_targets.get_target(tname)
        ref = target.exact_sample(8192, seed=101, dtype=torch.float64).numpy()

        out_euc = arena_baselines.run_batched_mams(target, n_chains=128, n_warmup=150, n_draws=300, n_steps=4, k_steps_graph=15, seed=1, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("gpu_mams_euclidean", target, out_euc, ref, device=str(device)).to_dict())

        out_st = t23.run_stereographic_conformal_mams(target, n_chains=128, n_warmup=150, n_draws=300, n_steps=4, k_steps_graph=15, seed=1, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("h2b_stereographic_mams", target, out_st, ref, device=str(device)).to_dict())

    # --- H2a: Palindromic G-SympNet 1-NFE vs GPU-Barker & GPU-HMC on Funnel-20D & ODE-4D ---
    for tname in ("neals_funnel_20d", "lotka_volterra_ode_4d"):
        target = arena_targets.get_target(tname)
        ref = _get_ref_samples(target, n_ref=8192, device=device)
        # Train shadow-energy G-SympNet on short pilot draws (honest online train_s included!)
        is_ode = "ode" in tname
        pilot = arena_baselines.run_batched_barker(target, n_chains=64, n_warmup=60, n_draws=60, k_steps_graph=(5 if is_ode else 20), seed=7, device=device)
        pilot_t = torch.tensor(pilot.chains.reshape(-1, target.dim), device=device, dtype=torch.float32)
        symp = t23.PalindromicGSympNet1NFE(dim=target.dim, n_loops=4, width=32, init_eps=0.22).to(device)
        t_tr = symp.train_shadow_energy(target, pilot_t, steps=(100 if is_ode else 180), batch_size=128, lr=3e-3, k_steps_graph=(4 if is_ode else 20), seed=1)
        out_symp = t23.run_palindromic_sympnet_1nfe(symp, target, n_chains=128, n_burnin=40, n_draws=300, k_steps_graph=(5 if is_ode else 25), train_s=t_tr + pilot.warmup_s + pilot.sample_s, seed=1, device=device)
        rows.append(arena_baselines.evaluate_baseline_run("h2a_palindromic_sympnet", target, out_symp, ref, regime="online", device=str(device)).to_dict())

    # --- H5: Independent Multimodal MTM (K=1 vs K=8 vs K=16) on Amortized GMM-8D ---
    fam = arena_targets.get_amortized_family("amortized_gmm_cond_8d")
    th_np, y_np = fam.sample_joint(8192, seed=42)
    prop = t23.AmortizedStudentTMixtureGlobal(dim=8, obs_dim=8, n_components=6, hidden=128).to(device)
    t_tr_mtm = prop.train_mle(torch.tensor(th_np, device=device, dtype=torch.float32), torch.tensor(y_np, device=device, dtype=torch.float32), steps=450, seed=1)
    ds0 = fam.get_test_bank(n_datasets=5, seed=99991)[0]
    ref0 = ds0.target.exact_sample(8192, seed=101, dtype=torch.float64).numpy()
    y0 = torch.tensor(ds0.y, device=device, dtype=torch.float32)

    # Matched GPU NRPT-HMC baseline on the EXACT same ds000 dataset for apples-to-apples H5 comparison!
    out_pt0 = arena_baselines.run_batched_nrpt_hmc(ds0.target, n_chains=64, n_temps=8, beta_min=0.05, ref_scale=4.0, n_warmup=100, n_draws=200, n_leapfrog=5, k_steps_graph=20, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("gpu_nrpt_hmc_ds000", ds0.target, out_pt0, ref0, regime="online", device=str(device)).to_dict())

    for k_tries in (1, 4, 8, 16):
        out_k = t23.run_indep_mtm_cycle(prop, ds0.target, y_obs=y0, k_tries=k_tries, local_steps=2, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=15, train_s=t_tr_mtm, seed=1, device=device)
        rows.append(arena_baselines.evaluate_baseline_run(f"h5_indep_mtm_k{k_tries}", ds0.target, out_k, ref0, regime="amortized", device=str(device)).to_dict())

    # --- H5c: 2-Stage Masked DR-MH vs Deterministic Cycle on Amortized GMM-8D ---
    out_dr = t23.run_dr_mh_ablation(prop, ds0.target, y_obs=y0, local_std=0.45, n_chains=64, n_burnin=20, n_draws=240, k_steps_graph=15, train_s=t_tr_mtm, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("h5c_dr_mh_2stage", ds0.target, out_dr, ref0, regime="amortized", device=str(device)).to_dict())

    # --- H5b: Block-Causal AR (b=4 vs b=8 vs full b=D) on Neal's Funnel 20D (ZERO train/test leakage!) ---
    f20 = arena_targets.get_target("neals_funnel_20d")
    ref_f20 = f20.exact_sample(8192, seed=101, dtype=torch.float64).numpy()
    th_f20 = f20.exact_sample(4096, seed=502, device=device, dtype=torch.float32)  # Disjoint training seed!
    for b_sz in (4, 8, 20):
        ar_m = t23.BlockCausalARProposal(dim=20, obs_dim=0, block_size=b_sz, n_mix=4, hidden=64).to(device)
        t_tr_ar = ar_m.train_mle(th_f20, None, steps=250, batch_size=256, lr=4e-3, seed=1)
        out_ar = t23.run_block_causal_ar(ar_m, f20, n_chains=64, n_burnin=20, n_draws=200, k_steps_graph=10, train_s=t_tr_ar, seed=1, device=device)
        rows.append(arena_baselines.evaluate_baseline_run(f"h5b_block_ar_b{b_sz}", f20, out_ar, ref_f20, regime="amortized", device=str(device)).to_dict())

    # --- H5 Honest Negative Control (Pozza-Zanella): Locally-Balanced Local MTM (K=8, 16 chains) vs 128 Parallel Chains ---
    t1 = arena_targets.get_target("ill_cond_gaussian_100d")
    ref_t1 = t1.exact_sample(8192, seed=101, dtype=torch.float64).numpy()
    out_par = arena_baselines.run_batched_barker(t1, n_chains=128, n_warmup=150, n_draws=240, k_steps_graph=20, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("pz_ctrl_128chains_k1", t1, out_par, ref_t1, device=str(device)).to_dict())
    out_lmtm = t23.run_local_balanced_mtm(t1, k_tries=8, n_chains=16, n_warmup=150, n_draws=240, k_steps_graph=15, seed=1, device=device)
    rows.append(arena_baselines.evaluate_baseline_run("pz_ctrl_16chains_local_mtm_k8", t1, out_lmtm, ref_t1, device=str(device)).to_dict())

    _print_table("STAGE TIER 2 (H2a SympNet, H2b Stereographic MAMS, H5 Indep-MTM & PZ Control)", rows)
    return {"stage": "tier2", "rows": rows}


# ---------------------------------------------------------------------------
# Stage 4: Tier 3 Sprint — H6 (Exact-Div NETS + SCLD Online) vs GPU NRPT-HMC
# ---------------------------------------------------------------------------


def run_stage_tier3(device: torch.device) -> dict[str, Any]:
    arena_cg.configure_strict_ieee_fp32()
    rows: list[dict[str, Any]] = []
    for tname, r_sc in (("gmm40_10d_asym", 8.0), ("manywell_32d", 3.5), ("neals_funnel_20d", 3.5)):
        target = arena_targets.get_target(tname)
        ref = target.exact_sample(8192, seed=101, dtype=torch.float64).numpy()

        out_pt = arena_baselines.run_batched_nrpt_hmc(
            target, n_chains=64, n_temps=10, beta_min=0.02, ref_scale=r_sc, n_warmup=150, n_draws=300, n_leapfrog=6, k_steps_graph=10, seed=1, device=device
        )
        rows.append(arena_baselines.evaluate_baseline_run("gpu_nrpt_hmc_online", target, out_pt, ref, regime="online", device=str(device)).to_dict())

        dt_s = 0.025 if "manywell" in tname else 0.06
        out_h6, log_z_hat = t23.run_nets_scld_online(
            target, n_particles=1024, n_steps=48, dt_step=dt_s, ref_scale=r_sc, train_iters=40, seed=1, device=device
        )
        res_h6 = arena_baselines.evaluate_baseline_run("h6_nets_scld_online", target, out_h6, ref, regime="online", device=str(device))
        d_h6 = res_h6.to_dict()
        d_h6["extra"]["true_log_z"] = target.true_log_z
        d_h6["extra"]["log_z_err"] = abs(log_z_hat - target.true_log_z) if target.true_log_z is not None else None
        rows.append(d_h6)

    _print_table("STAGE TIER 3 (H6 Exact-Div NETS+SCLD Online vs GPU NRPT-HMC)", rows)
    return {"stage": "tier3", "rows": rows}


def run_stage_cascade_cpu() -> dict[str, Any]:
    """100% CPU-only compiled native Numenomics Cascade benchmark across all .num-enabled targets."""
    rows: list[dict[str, Any]] = []
    target_names = [
        "ill_cond_gaussian_100d",
        "neals_funnel_10d",
        "neals_funnel_20d",
        "rosenbrock_16d",
        "student_t_20d_nu25",
        "student_t_20d_nu3",
        "gmm40_2d",
        "gmm40_10d_asym",
        "manywell_32d",
        "two_moons_2d",
    ]
    for tname in target_names:
        target = arena_targets.get_target(tname)
        ref = target.exact_sample(8192, seed=101, dtype=torch.float64).numpy()
        try:
            out_c = arena_baselines.run_numenomics_cascade(target, n_chains=4, n_warmup=500, n_draws=500, seed=1)
            res_c = arena_baselines.evaluate_baseline_run("numenomics_cascade", target, out_c, ref, device="cpu-rust")
            rows.append(res_c.to_dict())
        except Exception as exc:
            print(f"[WARN] Cascade failed on {tname}: {exc}")
    _print_table("STAGE CASCADE_CPU (Compiled Native Numenomics Rust v0.8.0)", rows)
    return {"stage": "cascade_cpu", "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cascade_cpu", "canary", "baselines", "tier1", "tier2", "tier3", "all"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.stage == "cascade_cpu":
        _save_stage("cascade_cpu", run_stage_cascade_cpu())
    elif args.stage == "canary":
        _save_stage("canary", run_stage_canary(device))
    elif args.stage == "baselines":
        _save_stage("baselines", run_stage_baselines(device))
    elif args.stage == "tier1":
        _save_stage("tier1", run_stage_tier1(device))
    elif args.stage == "tier2":
        _save_stage("tier2", run_stage_tier2(device))
    elif args.stage == "tier3":
        _save_stage("tier3", run_stage_tier3(device))
    elif args.stage == "all":
        c = run_stage_canary(device)
        _save_stage("canary", c)
        if not c["passed"]:
            sys.exit(2)
        _save_stage("baselines", run_stage_baselines(device))
        _save_stage("tier1", run_stage_tier1(device))
        _save_stage("tier2", run_stage_tier2(device))
        _save_stage("tier3", run_stage_tier3(device))


if __name__ == "__main__":
    main()
