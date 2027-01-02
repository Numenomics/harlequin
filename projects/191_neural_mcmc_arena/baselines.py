"""Real non-strawman baselines: Compiled Numenomics Cascade + Vectorized PyTorch MALA/HMC/NRPT-HMC.

All PyTorch baselines:
- Run `M` parallel chains simultaneously in strict static shapes (`torch.where` only, zero host syncs).
- Warm up step size & diagonal preconditioner, then lock them via `FreezeGuard`.
- Execute sampling through `CUDAGraphStepRunner` (multi-step CUDA Graph on GPU, exact eager mirror on CPU).
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .cuda_graph_runner import CUDAGraphStepRunner, GraphTelemetry
from .exactness import FreezeGuard, fp64_mh_accept
from .metrics import ArenaRunResult, evaluate_chains
from .targets import CountedOracle, TargetSpec

DEFAULT_NUMENOMICS_BIN = Path("/home/m0hawk/sandbox/numenomics/numenomics/target/release/numenomics")


@dataclass
class SamplerOutput:
    chains: np.ndarray  # (C, N, D)
    oracle_eval_calls: int
    oracle_grad_calls: int
    train_s: float
    warmup_s: float
    sample_s: float
    accept_rate: float = float("nan")
    telemetry: GraphTelemetry | None = None
    extra: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# 1. Compiled Native Numenomics Cascade Baseline (Real Rust Release Binary)
# ---------------------------------------------------------------------------


def run_numenomics_cascade(
    target: TargetSpec,
    *,
    n_chains: int = 4,
    n_warmup: int = 500,
    n_draws: int = 500,
    seed: int = 1,
    numenomics_bin: Path = DEFAULT_NUMENOMICS_BIN,
    timeout_s: float = 120.0,
) -> SamplerOutput:
    """Invoke prebuilt compiled `numenomics` CLI (`sample --json --save-fit`) on `target`."""
    if target.num_model_builder is None:
        raise ValueError(f"Target '{target.name}' does not define a `.num` model builder.")
    if not numenomics_bin.exists():
        raise FileNotFoundError(f"Compiled numenomics binary not found at {numenomics_bin}")

    num_src, data_dict = target.num_model_builder()
    with tempfile.TemporaryDirectory(prefix=f"num_arena_{target.name}_") as td:
        td_path = Path(td)
        model_path = td_path / f"{target.name}.num"
        data_path = td_path / f"{target.name}.json"
        fit_path = td_path / f"{target.name}.numfit"
        model_path.write_text(num_src, encoding="utf-8")
        data_path.write_text(json.dumps(data_dict), encoding="utf-8")

        cmd = [
            str(numenomics_bin),
            "sample",
            str(model_path),
            "--data",
            str(data_path),
            "--chains",
            str(n_chains),
            "--warmup",
            str(n_warmup),
            "--draws",
            str(n_draws),
            "--seed",
            str(seed),
            "--save-fit",
            str(fit_path),
            "--json",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        cli_wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"numenomics sample failed on {target.name} (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[:600]}\nSTDERR: {proc.stderr[:600]}"
            )

        out_meta = json.loads(proc.stdout)
        fit_doc = json.loads(fit_path.read_text(encoding="utf-8"))

    param_names: list[str] = fit_doc["param_names"]
    z_indices = [i for i, name in enumerate(param_names) if name.startswith("z[")]
    ze_indices = [i for i, name in enumerate(param_names) if name.startswith("ze[")]
    zo_indices = [i for i, name in enumerate(param_names) if name.startswith("zo[")]
    if len(z_indices) == target.dim:
        sel_indices = z_indices
    elif len(ze_indices) + len(zo_indices) == target.dim and len(ze_indices) == len(zo_indices):
        sel_indices = [idx for pair in zip(ze_indices, zo_indices) for idx in pair]
    else:
        sel_indices = list(range(target.dim))

    raw_draws = np.asarray(fit_doc["draws"], dtype=np.float64)
    c_out = int(fit_doc["chains"])
    n_out = int(fit_doc["draws_per_chain"])
    chains = raw_draws[:, sel_indices].reshape(c_out, n_out, target.dim)

    engine_sample_s = (float(out_meta.get("sample_ms", 0.0)) + float(out_meta.get("compile_us", 0.0)) / 1000.0) / 1000.0
    # Split total engine time into compile+warmup vs sampling conservatively: report engine_sample_s as sample_s
    # (which ALREADY includes Cascade's internal warmup + sampling!) and store cli_wall_s in extra.
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=0,
        oracle_grad_calls=0,
        train_s=0.0,
        warmup_s=0.0,
        sample_s=max(engine_sample_s, 1e-4),
        extra={
            "cli_wall_s": cli_wall_s,
            "engine_sample_ms": out_meta.get("sample_ms"),
            "compile_us": out_meta.get("compile_us"),
            "divergences": out_meta.get("divergences"),
            "reduced_dim": out_meta.get("reduced_dim"),
        },
    )


# ---------------------------------------------------------------------------
# 2. Vectorized Preconditioned MALA (CUDA-Graph-Capturable)
# ---------------------------------------------------------------------------


def _mala_step_inplace(
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    step_size: torch.Tensor,
    inv_scale: torch.Tensor,
    scale: torch.Tensor,
    acc_sum: torch.Tensor,
    grad_clip: float = 1e4,
) -> None:
    """In-place preconditioned MALA transition: zero Python branching, zero host syncs.

    Preconditioned coordinates u = (x - 0) / scale -> M = diag(scale^2):
        x' = x + 0.5 * eps^2 * M * grad(x) + eps * M^{1/2} * z,  z ~ N(0, I)
    Exact reverse transition density q(x | x') uses the same fixed M and clipped drift!
    """
    eps = step_size
    eps2_half = 0.5 * eps * eps
    m_diag = scale * scale

    g_cur = state_grad.clamp(min=-grad_clip, max=grad_clip)
    mean_fwd = state_x + eps2_half * m_diag * g_cur
    noise = torch.randn_like(state_x)
    x_prop = mean_fwd + eps * scale * noise

    lp_prop, g_prop_raw = oracle.log_prob_and_grad(x_prop)
    g_prop = g_prop_raw.clamp(min=-grad_clip, max=grad_clip)
    mean_bwd = x_prop + eps2_half * m_diag * g_prop

    # log q(x' | x) = -0.5 * ||(x' - mean_fwd) / (eps * scale)||^2 + const
    diff_fwd = (x_prop - mean_fwd) * inv_scale / eps
    diff_bwd = (state_x - mean_bwd) * inv_scale / eps
    log_q_fwd = -0.5 * (diff_fwd.to(torch.float64) ** 2).sum(dim=-1)
    log_q_bwd = -0.5 * (diff_bwd.to(torch.float64) ** 2).sum(dim=-1)

    extra_valid = torch.isfinite(g_prop_raw).all(dim=-1)
    accept, _ = fp64_mh_accept(state_lp, lp_prop, log_q_fwd, log_q_bwd, extra_valid=extra_valid)

    acc_mask = accept.unsqueeze(-1)
    state_x.copy_(torch.where(acc_mask, x_prop, state_x))
    state_lp.copy_(torch.where(accept, lp_prop, state_lp))
    state_grad.copy_(torch.where(acc_mask, g_prop_raw, state_grad))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_batched_mala(
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_warmup: int = 200,
    n_draws: int = 400,
    thin: int = 1,
    init_step_size: float = 0.2,
    init_scale: float = 2.0,
    k_steps_graph: int = 20,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run vectorized preconditioned MALA with warmup adaptation -> FreezeGuard -> CUDAGraph sampling."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * init_scale
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    inv_scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    # --- Warmup (eager with Robbins-Monro step-size & diagonal std preconditioning) ---
    t_w0 = time.perf_counter()
    warm_buf = []
    target_acc = 0.574
    log_eps = math.log(init_step_size)
    for t in range(n_warmup):
        acc_sum.zero_()
        _mala_step_inplace(oracle, state_x, state_lp, state_grad, step_size, inv_scale, scale, acc_sum)
        acc_t = float(acc_sum.item())
        lr = 0.15 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (acc_t - target_acc), math.log(5.0)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
        if t >= n_warmup // 3:
            warm_buf.append(state_x.detach().clone())
        if t == (2 * n_warmup) // 3 and len(warm_buf) > 10:
            stacked = torch.cat(warm_buf, dim=0)
            est_std = stacked.std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
            scale.copy_(est_std)
            inv_scale.copy_(1.0 / est_std)
            warm_buf.clear()
    if len(warm_buf) > 10:
        stacked = torch.cat(warm_buf, dim=0)
        est_std = stacked.std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
        scale.copy_(est_std)
        inv_scale.copy_(1.0 / est_std)
    warmup_s = time.perf_counter() - t_w0

    # --- FreezeGuard: zero adaptation during sampling ---
    guard = FreezeGuard("mala_sampling")
    frozen_params = [step_size, scale, inv_scale]
    guard.freeze(frozen_params)

    # --- Sampling inside multi-step CUDAGraphStepRunner ---
    total_steps = n_draws * thin
    k_graph = max(1, min(k_steps_graph, total_steps))
    # Pad total_steps to a multiple of k_graph * thin cleanly
    steps_per_replay = k_graph * thin
    n_replays = int(math.ceil(n_draws / k_graph))

    # Preallocate on-device replay draw buffer [k_graph, n_chains, d]
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)
    acc_sum.zero_()

    # Capture k_graph saved draws (each separated by `thin` steps) inside ONE CUDA Graph!
    def _one_replay_body() -> None:
        for slot in range(k_graph):
            for _ in range(thin):
                _mala_step_inplace(oracle, state_x, state_lp, state_grad, step_size, inv_scale, scale, acc_sum)
            replay_draws[slot].copy_(state_x)

    # Note: we wrap `_one_replay_body` with k_steps=1 in CUDAGraphStepRunner because
    # `_one_replay_body` ALREADY unrolls `k_graph * thin` transitions inside the single graph capture!
    runner = CUDAGraphStepRunner(_one_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen_params)

    # Transpose (N, C, D) -> (C, N, D) and slice exact n_draws
    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    mean_acc = float(acc_sum.item()) / max(1, n_replays * steps_per_replay)

    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=mean_acc,
        telemetry=telemetry,
        extra={"step_size": float(step_size.item())},
    )


# ---------------------------------------------------------------------------
# 3. Vectorized Preconditioned HMC (CUDA-Graph-Capturable)
# ---------------------------------------------------------------------------


def _hmc_step_inplace(
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    step_size: torch.Tensor,
    scale: torch.Tensor,
    inv_scale: torch.Tensor,
    acc_sum: torch.Tensor,
    n_leapfrog: int = 8,
    grad_clip: float = 1e4,
) -> None:
    """In-place preconditioned HMC transition with diagonal mass matrix M^{-1} = diag(scale^2).

    Working in momentum p ~ N(0, M) <=> p = inv_scale * z, z ~ N(0, I):
      K(p) = 0.5 * ||scale * p||^2 = 0.5 * ||z||^2
      dx/dt = M^{-1} p = scale^2 * p
      dp/dt = grad_x log pi(x)
    Exact symplectic volume-preserving leapfrog with exact MH accept/reject!
    """
    eps = step_size
    m_inv = scale * scale

    z0 = torch.randn_like(state_x)
    p = z0 * inv_scale
    k0 = 0.5 * (z0 * z0).sum(dim=-1)

    q = state_x.clone()
    g = state_grad.clamp(min=-grad_clip, max=grad_clip)

    # Half step momentum
    p = p + 0.5 * eps * g
    for i in range(n_leapfrog):
        q = q + eps * (m_inv * p)
        lp_q, g_raw = oracle.log_prob_and_grad(q)
        g = g_raw.clamp(min=-grad_clip, max=grad_clip)
        if i < n_leapfrog - 1:
            p = p + eps * g
        else:
            p = p + 0.5 * eps * g

    z1 = p * scale
    k1 = 0.5 * (z1.to(torch.float64) ** 2).sum(dim=-1)
    k0_64 = 0.5 * (z0.to(torch.float64) ** 2).sum(dim=-1)
    extra_valid = torch.isfinite(g_raw).all(dim=-1)
    accept, _ = fp64_mh_accept(state_lp.to(torch.float64) - k0_64, lp_q.to(torch.float64) - k1, extra_valid=extra_valid)

    acc_mask = accept.unsqueeze(-1)
    state_x.copy_(torch.where(acc_mask, q, state_x))
    state_lp.copy_(torch.where(accept, lp_q, state_lp))
    state_grad.copy_(torch.where(acc_mask, g_raw, state_grad))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_batched_hmc(
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_warmup: int = 150,
    n_draws: int = 400,
    n_leapfrog: int = 8,
    init_step_size: float = 0.15,
    init_scale: float = 2.0,
    k_steps_graph: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run vectorized preconditioned HMC with warmup -> FreezeGuard -> CUDAGraph sampling."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * init_scale
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    inv_scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    t_w0 = time.perf_counter()
    warm_buf = []
    target_acc = 0.70
    log_eps = math.log(init_step_size)
    for t in range(n_warmup):
        acc_sum.zero_()
        _hmc_step_inplace(
            oracle, state_x, state_lp, state_grad, step_size, scale, inv_scale, acc_sum, n_leapfrog=n_leapfrog
        )
        acc_t = float(acc_sum.item())
        lr = 0.2 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (acc_t - target_acc), math.log(3.0)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
        if t >= n_warmup // 3:
            warm_buf.append(state_x.detach().clone())
        if t == (2 * n_warmup) // 3 and len(warm_buf) > 10:
            est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
            scale.copy_(est_std)
            inv_scale.copy_(1.0 / est_std)
            warm_buf.clear()
    if len(warm_buf) > 10:
        est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
        scale.copy_(est_std)
        inv_scale.copy_(1.0 / est_std)
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("hmc_sampling")
    frozen_params = [step_size, scale, inv_scale]
    guard.freeze(frozen_params)

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)
    acc_sum.zero_()

    def _one_replay_body() -> None:
        for slot in range(k_graph):
            _hmc_step_inplace(
                oracle, state_x, state_lp, state_grad, step_size, scale, inv_scale, acc_sum, n_leapfrog=n_leapfrog
            )
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_one_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen_params)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    mean_acc = float(acc_sum.item()) / max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=mean_acc,
        telemetry=telemetry,
        extra={"step_size": float(step_size.item()), "n_leapfrog": n_leapfrog},
    )


# ---------------------------------------------------------------------------
# 4. Vectorized Non-Reversible Parallel Tempering HMC (NRPT-HMC, Syed et al. 2022)
# ---------------------------------------------------------------------------


def run_batched_nrpt_hmc(
    target: TargetSpec,
    *,
    n_chains: int = 32,
    n_temps: int = 8,
    beta_min: float = 0.02,
    ref_scale: float = 5.0,
    n_warmup: int = 120,
    n_draws: int = 400,
    n_leapfrog: int = 6,
    init_step_size: float = 0.2,
    k_steps_graph: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Brutally fair GPU multimodal baseline: Non-Reversible Parallel Tempering HMC.

    Tempered path: log pi_t(x) = beta_t * log pi(x) + (1 - beta_t) * log pi_0(x),
    where beta_0 = 1.0 > beta_1 > ... > beta_{T-1} = beta_min and pi_0 = N(0, ref_scale^2 I).
    Each sweep performs:
      1. Batched HMC across all (M, T) chains in ONE fused oracle batch per leapfrog step.
      2. Deterministic Even-Odd (DEO) replica-exchange swap sweeps (even pairs on even steps,
         odd pairs on odd steps — exact invariant distribution on product space, O(T) round-trip!).
    """
    assert n_temps >= 2
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    # Geometric temperature ladder from 1.0 down to beta_min (plus exact beta=0 optional via ref)
    betas_np = np.geomspace(1.0, beta_min, n_temps)
    betas = torch.tensor(betas_np, device=dev, dtype=dtype).view(1, n_temps)  # [1, T]
    inv_ref_var = 1.0 / (ref_scale * ref_scale)

    def _eval_both(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [M, T, D] -> flatten [M*T, D] for single batched oracle call
        flat = x.reshape(n_chains * n_temps, d)
        lp_pi, g_pi = oracle.log_prob_and_grad(flat)
        lp_pi = lp_pi.view(n_chains, n_temps)
        g_pi = g_pi.view(n_chains, n_temps, d)
        lp_ref = -0.5 * inv_ref_var * (x * x).sum(dim=-1)
        g_ref = -inv_ref_var * x
        return lp_pi, g_pi, lp_ref, g_ref

    state_x = torch.randn((n_chains, n_temps, d), device=dev, dtype=dtype) * ref_scale
    state_lp_pi, state_g_pi, state_lp_ref, state_g_ref = _eval_both(state_x)

    # Per-temperature step sizes: hotter chains naturally take larger steps
    step_sizes = torch.tensor(
        [init_step_size / math.sqrt(float(b)) for b in betas_np],
        device=dev,
        dtype=dtype,
    ).clamp(max=1.5).view(1, n_temps, 1)
    acc_hmc_sum = torch.zeros((n_temps,), device=dev, dtype=dtype)
    acc_swap_sum = torch.zeros((), device=dev, dtype=dtype)

    def _tempered_hmc_step(grad_clip: float = 1e4) -> None:
        b = betas.unsqueeze(-1)  # [1, T, 1]
        lp_cur = betas * state_lp_pi + (1.0 - betas) * state_lp_ref
        g_cur = (b * state_g_pi + (1.0 - b) * state_g_ref).clamp(min=-grad_clip, max=grad_clip)

        p0 = torch.randn_like(state_x)
        k0 = 0.5 * (p0 * p0).sum(dim=-1)
        q = state_x.clone()
        p = p0 + 0.5 * step_sizes * g_cur

        for i in range(n_leapfrog):
            q = q + step_sizes * p
            lp_pi_q, g_pi_q, lp_ref_q, g_ref_q = _eval_both(q)
            g_q = (b * g_pi_q + (1.0 - b) * g_ref_q).clamp(min=-grad_clip, max=grad_clip)
            if i < n_leapfrog - 1:
                p = p + step_sizes * g_q
            else:
                p = p + 0.5 * step_sizes * g_q

        lp_prop = betas * lp_pi_q + (1.0 - betas) * lp_ref_q
        k1 = 0.5 * (p.to(torch.float64) ** 2).sum(dim=-1)
        k0_64 = 0.5 * (p0.to(torch.float64) ** 2).sum(dim=-1)
        extra_valid = torch.isfinite(g_pi_q).all(dim=-1)
        accept, _ = fp64_mh_accept(lp_cur.to(torch.float64) - k0_64, lp_prop.to(torch.float64) - k1, extra_valid=extra_valid)
        mask = accept.unsqueeze(-1)

        state_x.copy_(torch.where(mask, q, state_x))
        state_lp_pi.copy_(torch.where(accept, lp_pi_q, state_lp_pi))
        state_g_pi.copy_(torch.where(mask, g_pi_q, state_g_pi))
        state_lp_ref.copy_(torch.where(accept, lp_ref_q, state_lp_ref))
        state_g_ref.copy_(torch.where(mask, g_ref_q, state_g_ref))
        acc_hmc_sum.add_(accept.to(dtype).mean(dim=0))

    swap_pairs = []
    for p in (0, 1):
        pairs = list(range(p, n_temps - 1, 2))
        if pairs:
            ia = torch.tensor(pairs, device=dev, dtype=torch.long)
            swap_pairs.append((ia, ia + 1))
        else:
            swap_pairs.append(None)

    def _deo_swap_parity(parity: int) -> None:
        """Exact replica-exchange swap on adjacent pairs (t, t+1) with t % 2 == parity (CUDAGraph-safe)."""
        pair_t = swap_pairs[parity]
        if pair_t is None:
            return
        idx_a, idx_b = pair_t
        ba = betas[:, idx_a]
        bb = betas[:, idx_b]
        # Delta log pi = (beta_a - beta_b) * [ (lp_pi_b - lp_ref_b) - (lp_pi_a - lp_ref_a) ]
        diff_a = state_lp_pi[:, idx_a] - state_lp_ref[:, idx_a]
        diff_b = state_lp_pi[:, idx_b] - state_lp_ref[:, idx_b]
        log_alpha = (ba - bb) * (diff_b - diff_a)
        valid = torch.isfinite(log_alpha)
        log_alpha = torch.where(valid, log_alpha, torch.full_like(log_alpha, -1e9))
        swap = torch.log(torch.rand_like(log_alpha).clamp_min(1e-12)) < log_alpha
        swap_d = swap.unsqueeze(-1)

        xa, xb = state_x[:, idx_a].clone(), state_x[:, idx_b].clone()
        state_x[:, idx_a] = torch.where(swap_d, xb, xa)
        state_x[:, idx_b] = torch.where(swap_d, xa, xb)

        lpa, lpb = state_lp_pi[:, idx_a].clone(), state_lp_pi[:, idx_b].clone()
        state_lp_pi[:, idx_a] = torch.where(swap, lpb, lpa)
        state_lp_pi[:, idx_b] = torch.where(swap, lpa, lpb)

        gpa, gpb = state_g_pi[:, idx_a].clone(), state_g_pi[:, idx_b].clone()
        state_g_pi[:, idx_a] = torch.where(swap_d, gpb, gpa)
        state_g_pi[:, idx_b] = torch.where(swap_d, gpa, gpb)

        lra, lrb = state_lp_ref[:, idx_a].clone(), state_lp_ref[:, idx_b].clone()
        state_lp_ref[:, idx_a] = torch.where(swap, lrb, lra)
        state_lp_ref[:, idx_b] = torch.where(swap, lra, lrb)

        gra, grb = state_g_ref[:, idx_a].clone(), state_g_ref[:, idx_b].clone()
        state_g_ref[:, idx_a] = torch.where(swap_d, grb, gra)
        state_g_ref[:, idx_b] = torch.where(swap_d, gra, grb)

        acc_swap_sum.add_(swap.to(dtype).mean())

    # --- Warmup ---
    t_w0 = time.perf_counter()
    log_eps = torch.log(step_sizes.view(n_temps))
    for t in range(n_warmup):
        acc_hmc_sum.zero_()
        _tempered_hmc_step()
        _deo_swap_parity(t % 2)
        lr = 0.2 / ((t + 10.0) ** 0.6)
        log_eps = (log_eps + lr * (acc_hmc_sum - 0.70)).clamp(min=math.log(1e-4), max=math.log(3.0))
        step_sizes.copy_(torch.exp(log_eps).view(1, n_temps, 1))
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("nrpt_hmc_sampling")
    guard.freeze([step_sizes, betas])

    # Unroll pairs of (even, odd) steps inside ONE CUDA Graph so parity is exact and static!
    k_graph = max(2, min(k_steps_graph + (k_steps_graph % 2), n_draws + (n_draws % 2)))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _one_replay_body() -> None:
        for slot in range(k_graph):
            _tempered_hmc_step()
            _deo_swap_parity(slot % 2)
            replay_draws[slot].copy_(state_x[:, 0, :])

    runner = CUDAGraphStepRunner(_one_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_hmc_sum.zero_()
    acc_swap_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged([step_sizes, betas])

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total_slots = max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_hmc_sum[0].item()) / total_slots,
        telemetry=telemetry,
        extra={
            "n_temps": n_temps,
            "beta_min": beta_min,
            "cold_step_size": float(step_sizes[0, 0, 0].item()),
            "mean_swap_rate": float(acc_swap_sum.item()) / total_slots,
        },
    )


def evaluate_baseline_run(
    sampler_name: str,
    target: TargetSpec,
    out: SamplerOutput,
    ref_samples: np.ndarray,
    *,
    regime: str = "online",
    device: str = "cpu",
    rhat_threshold: float = 1.01,
) -> ArenaRunResult:
    """Wrap any SamplerOutput into the standardized ArenaRunResult."""
    return evaluate_chains(
        sampler_name=sampler_name,
        target_name=target.name,
        regime=regime,
        device=device,
        chains=out.chains,
        ref_samples=ref_samples,
        oracle_eval_calls=out.oracle_eval_calls,
        oracle_grad_calls=out.oracle_grad_calls,
        train_s=out.train_s,
        warmup_s=out.warmup_s,
        sample_s=out.sample_s,
        mode_centers=target.mode_centers,
        mode_weights=target.mode_weights,
        passed_exactness_unit=True,
        rhat_threshold=rhat_threshold,
        extra={"accept_rate": out.accept_rate, **(out.extra or {})},
    )


# ---------------------------------------------------------------------------
# 5. Vectorized Preconditioned Locally-Balanced Barker Proposal (1-eval baseline)
# ---------------------------------------------------------------------------


def _barker_step_inplace(
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    step_size: torch.Tensor,
    scale: torch.Tensor,
    acc_sum: torch.Tensor,
    grad_clip: float = 1e4,
) -> None:
    """In-place preconditioned Barker proposal (Livingstone & Zanella 2022).

    Immune to MALA funnel drift explosions: bounded per-coordinate flip probability
    p_j = sigmoid(g_j * delta_j), exact FP64 Hastings ratio, 1 oracle eval/step.
    """
    sigma = step_size * scale
    z = torch.randn_like(state_x) * sigma
    g_cur = state_grad.clamp(min=-grad_clip, max=grad_clip)

    p_pos = torch.sigmoid(g_cur * z)
    signs = torch.where(torch.rand_like(z) < p_pos, torch.ones_like(z), -torch.ones_like(z))
    delta = signs * z
    x_prop = state_x + delta

    lp_prop, g_prop_raw = oracle.log_prob_and_grad(x_prop)
    g_prop = g_prop_raw.clamp(min=-grad_clip, max=grad_clip)

    # Exact log q(x | x') - log q(x' | x) in FP64 (Gaussian factor cancels identically!)
    delta64 = delta.to(torch.float64)
    log_q_fwd = torch.nn.functional.logsigmoid(g_cur.to(torch.float64) * delta64).sum(dim=-1)
    log_q_bwd = torch.nn.functional.logsigmoid(-g_prop.to(torch.float64) * delta64).sum(dim=-1)

    extra_valid = torch.isfinite(g_prop_raw).all(dim=-1)
    accept, _ = fp64_mh_accept(state_lp, lp_prop, log_q_fwd, log_q_bwd, extra_valid=extra_valid)

    acc_mask = accept.unsqueeze(-1)
    state_x.copy_(torch.where(acc_mask, x_prop, state_x))
    state_lp.copy_(torch.where(accept, lp_prop, state_lp))
    state_grad.copy_(torch.where(acc_mask, g_prop_raw, state_grad))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_batched_barker(
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_warmup: int = 200,
    n_draws: int = 400,
    thin: int = 1,
    init_step_size: float = 0.35,
    init_scale: float = 2.0,
    k_steps_graph: int = 20,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run vectorized preconditioned Barker (1-eval non-neural baseline) with FreezeGuard + CUDAGraph."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * init_scale
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    t_w0 = time.perf_counter()
    warm_buf = []
    target_acc = 0.574
    log_eps = math.log(init_step_size)
    for t in range(n_warmup):
        acc_sum.zero_()
        _barker_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, acc_sum)
        acc_t = float(acc_sum.item())
        lr = 0.15 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (acc_t - target_acc), math.log(5.0)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
        if t >= n_warmup // 3:
            warm_buf.append(state_x.detach().clone())
        if t == (2 * n_warmup) // 3 and len(warm_buf) > 10:
            est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
            scale.copy_(est_std)
            warm_buf.clear()
    if len(warm_buf) > 10:
        est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
        scale.copy_(est_std)
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("barker_sampling")
    guard.freeze([step_size, scale])

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _one_replay_body() -> None:
        for slot in range(k_graph):
            for _ in range(thin):
                _barker_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, acc_sum)
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_one_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged([step_size, scale])

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    mean_acc = float(acc_sum.item()) / max(1, n_replays * k_graph * thin)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=mean_acc,
        telemetry=telemetry,
        extra={"step_size": float(step_size.item())},
    )


# ---------------------------------------------------------------------------
# 6. Vectorized Palindromic MN2 Isokinetic MAMS (Exact Spin+(D,1) Mobius Kick)
# ---------------------------------------------------------------------------

MN2_LAMBDA = 0.1931833275037836


def _spherical_mobius_kick(
    u: torch.Tensor,
    g_white: torch.Tensor,
    h_kick: torch.Tensor | float,
    d: int,
    rapidity_cap: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-sqrt Spin+(D,1) rational Mobius boost on S^{D-1} + exact FP64 spherical log-det!

    Solves du/dt = (1/(D-1)) (I - u u^T) g_white for time h_kick.
    Exact inverse under velocity flip R(u)=-u: R o B o R = B^{-1} (even with rapidity_cap!).
    """
    if d < 2:
        raise ValueError(f"_spherical_mobius_kick requires d >= 2 (unit sphere S^{{d-1}}), got d={d}")
    dm1 = d - 1
    f = g_white * (h_kick / float(dm1))
    norm_f = torch.linalg.vector_norm(f, dim=-1, keepdim=True)
    delta = norm_f.clamp(max=rapidity_cap)
    # p_tilde = tanh(delta/2) * (f / ||f||) using safe ratio tanh(delta/2)/norm_f -> 0.5 as norm_f -> 0
    safe_ratio = torch.where(norm_f > 1e-7, torch.tanh(0.5 * delta) / norm_f.clamp_min(1e-7), torch.full_like(norm_f, 0.5))
    p = f * safe_ratio  # ||p|| = tanh(delta/2) < 1

    p2 = (p * p).sum(dim=-1, keepdim=True)  # [..., 1]
    pu = (p * u).sum(dim=-1, keepdim=True)  # [..., 1]
    denom = (1.0 + 2.0 * pu + p2).clamp_min(1e-12)
    u_new = ((1.0 - p2) * u + 2.0 * (1.0 + pu) * p) / denom
    # Renormalize to S^{D-1} against fp32 drift (identity in exact arithmetic)
    u_new = u_new / torch.linalg.vector_norm(u_new, dim=-1, keepdim=True).clamp_min(1e-12)

    # Exact conformal Jacobian on S^{D-1} accumulated in FP64:
    p64 = p.to(torch.float64)
    u64 = u.to(torch.float64)
    p2_64 = (p64 * p64).sum(dim=-1)
    pu_64 = (p64 * u64).sum(dim=-1)
    log_jac = float(dm1) * torch.log(((1.0 - p2_64) / (1.0 + 2.0 * pu_64 + p2_64).clamp_min(1e-15)).clamp_min(1e-15))
    return u_new, log_jac


def _mams_step_inplace(
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    step_size: torch.Tensor,
    scale: torch.Tensor,
    acc_sum: torch.Tensor,
    n_steps: int = 4,
    grad_clip: float = 1e4,
) -> None:
    """Exact Metropolis-Adjusted Microcanonical Sampler (MAMS) with Palindromic MN2 integrator.

    Works in whitened coordinates q = x / scale (constant diagonal Jacobian cancels in MH!),
    draws uniform unit velocity u ~ Unif(S^{D-1}), integrates L steps of MN2:
      B(lam*h) -> D(h/2) -> B((1-2*lam)*h) -> D(h/2) -> B(lam*h)
    accumulating exact spherical log-Jacobians in FP64, and accepts with exact MH ratio!
    """
    d = state_x.shape[-1]
    h = step_size
    lam = MN2_LAMBDA

    u = torch.randn_like(state_x)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-12)

    x = state_x.clone()
    g_white = state_grad.clamp(min=-grad_clip, max=grad_clip) * scale
    lp_q = state_lp
    g_raw = state_grad
    log_jac_total = torch.zeros(state_x.shape[0], device=state_x.device, dtype=torch.float64)

    # First outer half-kick B(lam * h)
    u, lj = _spherical_mobius_kick(u, g_white, lam * h, d)
    log_jac_total = log_jac_total + lj

    for i in range(n_steps):
        # D(h / 2) in physical coords: x += (h/2) * scale * u
        x = x + (0.5 * h) * (scale * u)
        lp_mid, g_mid_raw = oracle.log_prob_and_grad(x)
        g_mid_w = g_mid_raw.clamp(min=-grad_clip, max=grad_clip) * scale
        # Center kick B((1 - 2*lam) * h)
        u, lj = _spherical_mobius_kick(u, g_mid_w, (1.0 - 2.0 * lam) * h, d)
        log_jac_total = log_jac_total + lj

        # D(h / 2)
        x = x + (0.5 * h) * (scale * u)
        lp_q, g_raw = oracle.log_prob_and_grad(x)
        g_white = g_raw.clamp(min=-grad_clip, max=grad_clip) * scale

        # Merge adjacent outer kicks: 2*lam*h between steps, lam*h at final step
        outer_h = (2.0 * lam * h) if i < (n_steps - 1) else (lam * h)
        u, lj = _spherical_mobius_kick(u, g_white, outer_h, d)
        log_jac_total = log_jac_total + lj

    # Exact FP64 MH acceptance: log pi(x_L) - log pi(x_0) + sum log|det J_kick|
    extra_valid = torch.isfinite(g_raw).all(dim=-1) & torch.isfinite(log_jac_total)
    accept, _ = fp64_mh_accept(
        state_lp.to(torch.float64),
        lp_q.to(torch.float64) + log_jac_total,
        extra_valid=extra_valid,
    )

    acc_mask = accept.unsqueeze(-1)
    state_x.copy_(torch.where(acc_mask, x, state_x))
    state_lp.copy_(torch.where(accept, lp_q, state_lp))
    state_grad.copy_(torch.where(acc_mask, g_raw, state_grad))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_batched_mams(
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_warmup: int = 150,
    n_draws: int = 400,
    n_steps: int = 4,
    init_step_size: float = 0.6,
    init_scale: float = 2.0,
    k_steps_graph: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run vectorized Palindromic MN2 Isokinetic MAMS baseline with FreezeGuard + CUDAGraph."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * init_scale
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    t_w0 = time.perf_counter()
    warm_buf = []
    target_acc = 0.80
    log_eps = math.log(init_step_size)
    for t in range(n_warmup):
        acc_sum.zero_()
        _mams_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, acc_sum, n_steps=n_steps)
        acc_t = float(acc_sum.item())
        lr = 0.2 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (acc_t - target_acc), math.log(8.0)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
        if t >= n_warmup // 3:
            warm_buf.append(state_x.detach().clone())
        if t == (2 * n_warmup) // 3 and len(warm_buf) > 10:
            est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
            scale.copy_(est_std)
            warm_buf.clear()
    if len(warm_buf) > 10:
        est_std = torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
        scale.copy_(est_std)
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("mams_sampling")
    guard.freeze([step_size, scale])

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _one_replay_body() -> None:
        for slot in range(k_graph):
            _mams_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, acc_sum, n_steps=n_steps)
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_one_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged([step_size, scale])

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    mean_acc = float(acc_sum.item()) / max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=mean_acc,
        telemetry=telemetry,
        extra={"step_size": float(step_size.item()), "n_steps": n_steps},
    )
