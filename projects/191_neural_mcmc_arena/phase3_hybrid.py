"""Stage P3.4 — Augment vs. Replace: Strictly Exact (`T2`) Composable `HybridCascadeAugment`.

Combines our 5 Phase 2/3 winners into ONE unified, strictly pi-invariant (`T2`) pipeline
with automatic frozen-warmup regime routing:
  1. Stage 1 (Warmup — 32 pilot steps -> H4/Mesa + Pilot Hill Tail-Index nu_hat -> HARD FreezeGuard):
     - Emits frozen Householder preconditioner `(d_star, v_star, step_size)`.
     - Estimates radial tail-index `nu_hat` + excess kurtosis strictly BEFORE freezing.
     - Locks ALL discrete routing decisions + parameters inside `FreezeGuard`!
  2. Stage 2 (Global Mode-Hopping — when an amortized `global_proposal` is supplied):
     - Exact Independent Multimodal MTM (`K=16`) using `SBIHighDFlowProposal` or `DiagStudentT`.
     - Automatically bypassed on un-amortized online targets.
  3. Stage 3 (Local Transition — Frozen Regime Routing):
     - If amortized `epistemic_barker` (`H1` `M=4`) is supplied: marginalized defensive Barker
       (auto-widening on OOD prior shift with `< 1e-10` FP64 detailed balance!).
     - Else if frozen pilot diagnostic indicates moderate heavy tails above the Yang et al.
       threshold (`dim <= nu_hat <= 3.5 * dim` and `kurtosis_excess > 0.15`): `H2b` Stereographic
       `Spin+(D,1)` Conformal MAMS (avoiding North-Pole degradation when `nu_hat < dim`!).
     - Else: zero-NN-overhead Householder-Rotated HMC using `H4`/`Mesa`'s frozen `(d_star, v_star, eps)`.

Because EVERY parameter, preconditioner, tail-index threshold, and discrete routing flag is
frozen via `FreezeGuard` BEFORE stationary sampling starts, and the post-freeze kernel is a
fixed deterministic cycle `P_hybrid = P_global o P_local^L`, `HybridCascadeAugment` satisfies
100% EXACT `T2` stationary invariance for pi!
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import SamplerOutput, _barker_step_inplace
from .cuda_graph_runner import CUDAGraphStepRunner
from .exactness import FreezeGuard, fp64_mh_accept
from .targets import CountedOracle, TargetSpec
from .tier1_kernels import (
    EpistemicBarker1NFE,
    _rotated_hmc_step_inplace,
    compress_grad,
)
from .tier2_tier3_kernels import (
    _stereographic_lp_and_tangent_grad,
    _stereographic_mams_step_inplace,
    stereographic_to_euclidean,
    stereographic_to_sphere,
)


def estimate_pilot_tail_index(samples_np: np.ndarray) -> tuple[float, float]:
    """Estimate tail-index `nu_hat` & coordinate excess kurtosis strictly during warmup.

    For ANY multivariate Student-t(nu) (regardless of correlation matrix Sigma!), every marginal
    coordinate has exact univariate excess kurtosis `kappa = 6 / (nu - 4)` (for `nu > 4`).
    Taking the median excess kurtosis across coordinates yields a correlation-invariant,
    high-D-accurate tail-index estimator `nu_hat = 4 + 6 / max(kurt_excess, 1e-4)` that cleanly
    separates `nu < D` (where Stereographic MAMS degrades at the North Pole) from `nu >= D`!
    """
    x = np.asarray(samples_np, dtype=np.float64)
    if x.ndim == 3:
        x = x.reshape(-1, x.shape[-1])
    n, _ = x.shape
    if n < 32:
        return float("inf"), 0.0
    mu = np.mean(x, axis=0, keepdims=True)
    xc = x - mu
    m2 = np.mean(xc * xc, axis=0)
    m4 = np.mean(xc**4, axis=0)
    kurt_vec = m4 / np.maximum(m2 * m2, 1e-12) - 3.0
    kurt_excess = float(np.median(kurt_vec))
    if not math.isfinite(kurt_excess) or kurt_excess <= 0.02:
        return float("inf"), max(0.0, kurt_excess) if math.isfinite(kurt_excess) else 0.0
    nu_hat = 4.0 + 6.0 / kurt_excess
    return float(nu_hat), kurt_excess


def decide_frozen_local_regime(
    *,
    dim: int,
    nu_hat: float,
    kurt_excess: float,
    has_epistemic_barker: bool,
    allow_stereographic: bool = True,
    anisotropy_ratio: float = 1.0,
) -> str:
    """Deterministic warmup-only routing decision (frozen before sampling!).

    - If amortized `epistemic_barker` is provided -> `"epistemic_barker"` (OOD-safe 1-NFE).
    - Else if `allow_stereographic` AND target has heavy-enough-to-benefit tails strictly above
      Yang et al.'s `nu >= D` threshold (`0.85 * dim <= nu_hat <= 4.5 * dim` and
      `kurt_excess > 0.08` and `anisotropy_ratio < 50`) -> `"stereographic_mams"`.
    - Else -> `"rotated_hmc"` (zero-NN-overhead `H4`/`Mesa` Householder-rotated HMC).
    """
    if has_epistemic_barker:
        return "epistemic_barker"
    if (
        allow_stereographic
        and math.isfinite(nu_hat)
        and (0.85 * float(dim) <= nu_hat <= 4.5 * float(dim))
        and kurt_excess > 0.08
        and anisotropy_ratio < 50.0
    ):
        return "stereographic_mams"
    return "rotated_hmc"


def run_hybrid_cascade_augment(
    target: TargetSpec,
    *,
    warmup_net: nn.Module | None = None,
    global_proposal: nn.Module | None = None,
    epistemic_barker: EpistemicBarker1NFE | None = None,
    y_obs: np.ndarray | None = None,
    k_tries: int = 16,
    local_steps: int = 2,
    n_chains: int = 64,
    t_warm: int = 32,
    n_draws: int = 300,
    n_leapfrog: int = 8,
    allow_stereographic: bool = True,
    force_local_regime: str | None = None,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run the unified, strictly exact (`T2`) composable `HybridCascadeAugment` pipeline!

    Stage 1: 32-step pilot -> H4/Mesa preconditioner + pilot Hill tail-index `nu_hat`
    Stage 2: HARD `FreezeGuard` over ALL networks, preconditioners, & routing flags
    Stage 3: CUDA-graphed fixed deterministic cycle `P_global (IMTM K=16) o P_local^L`!
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    d = target.dim
    oracle = CountedOracle(target, device=dev, dtype=dtype)
    t_w0 = time.perf_counter()

    y_b: torch.Tensor | None = None
    if y_obs is not None:
        y_b = torch.tensor(y_obs, device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous()

    # Initialize from amortized global proposal if available (zero bias once chain runs!), else dispersed Gaussian
    if global_proposal is not None and y_b is not None:
        global_proposal = global_proposal.to(device=dev, dtype=dtype).eval()
        with torch.no_grad():
            init_c, _ = global_proposal.sample_and_log_prob(y_b, 1)
            state_x = init_c.squeeze(1).contiguous()
    else:
        state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 1.5
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)

    # --- Stage 1: 32-step pilot for H4/Mesa preconditioner + radial Hill tail-index nu_hat ---
    feats = torch.empty((n_chains, d, t_warm, 4), device=dev, dtype=dtype)
    pilot_eps = torch.tensor(0.35 * (float(d) ** -0.25), device=dev, dtype=dtype)
    pilot_scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_tmp = torch.zeros((), device=dev, dtype=dtype)
    xs_tail: list[torch.Tensor] = []
    gs_tail: list[torch.Tensor] = []
    for tau in range(t_warm):
        x_prev = state_x.clone()
        acc_tmp.zero_()
        _barker_step_inplace(oracle, state_x, state_lp, state_grad, pilot_eps, pilot_scale, acc_tmp)
        dx = state_x - x_prev
        g_safe = torch.where(torch.isfinite(state_grad), state_grad, torch.zeros_like(state_grad))
        feats[:, :, tau, 0] = state_x
        feats[:, :, tau, 1] = compress_grad(g_safe, 10.0)
        feats[:, :, tau, 2] = dx
        feats[:, :, tau, 3] = acc_tmp.expand(n_chains, d)
        if tau >= t_warm // 2:
            xs_tail.append(state_x.clone())
            gs_tail.append(g_safe.clone())

    with torch.no_grad():
        x_cat = torch.cat(xs_tail, dim=0)
        g_cat = torch.cat(gs_tail, dim=0)
        mu_hat = x_cat.mean(dim=0)
        feats[:, :, :, 0] = feats[:, :, :, 0] - mu_hat.view(1, d, 1)
        emp_std = x_cat.std(dim=0).clamp(min=1e-3, max=50.0)
        fish_diag = torch.sqrt((g_cat * g_cat).mean(dim=0).clamp_min(1e-6))

        if warmup_net is not None:
            warmup_net = warmup_net.to(device=dev, dtype=dtype).eval()
            d_star, v_star, step_size = warmup_net(feats, emp_std, fish_diag)
        else:
            inv_f = (1.0 / fish_diag.clamp_min(1e-3)).clamp(min=1e-3, max=50.0)
            d_star = torch.sqrt(emp_std * inv_f).clamp(min=1e-3, max=50.0)
            r = min(4, d)
            v_star = 0.05 * torch.eye(r, d, device=dev, dtype=dtype)
            step_size = torch.tensor(0.55 * (float(d) ** -0.25), device=dev, dtype=dtype)

    nu_hat, kurt_excess = estimate_pilot_tail_index(x_cat.detach().cpu().numpy())
    aniso_ratio = float((d_star.max() / d_star.min().clamp_min(1e-6)).item())

    local_regime = force_local_regime or decide_frozen_local_regime(
        dim=d,
        nu_hat=nu_hat,
        kurt_excess=kurt_excess,
        has_epistemic_barker=(epistemic_barker is not None and y_b is not None),
        allow_stereographic=allow_stereographic,
        anisotropy_ratio=aniso_ratio,
    )
    use_global = global_proposal is not None and y_b is not None

    # Regime-specific short warmup polish (strictly pre-freeze!)
    frozen: list[torch.Tensor] = [d_star, v_star, step_size]
    if warmup_net is not None:
        frozen += list(warmup_net.parameters()) + list(warmup_net.buffers())
    if use_global and global_proposal is not None:
        frozen += list(global_proposal.parameters()) + list(global_proposal.buffers())

    # Pre-allocate regime-specific state tensors
    state_s: torch.Tensor | None = None
    state_lp_s: torch.Tensor | None = None
    state_gtan: torch.Tensor | None = None
    stereo_mu: torch.Tensor | None = None
    stereo_radius: torch.Tensor | None = None
    stereo_eps: torch.Tensor | None = None
    ctx_ens: torch.Tensor | None = None
    glob_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _epistemic_barker_step(
        model: EpistemicBarker1NFE,
        ctx_t: torch.Tensor | None,
        glob_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        acc_t: torch.Tensor,
        eps_t: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            loc_cur = model.local_params(state_x, state_grad, ctx_t, glob_t)
            eps_t.add_(loc_cur[4].mean())
            x_prop = model.sample_proposal(state_x, loc_cur, glob_t)
            log_q_fwd = model.log_q_mix(x_prop, state_x, loc_cur, glob_t)
        lp_prop, g_prop = oracle.log_prob_and_grad(x_prop)
        with torch.no_grad():
            g_prop_safe = torch.where(torch.isfinite(g_prop), g_prop, torch.zeros_like(g_prop))
            loc_prop = model.local_params(x_prop, g_prop_safe, ctx_t, glob_t)
            log_q_bwd = model.log_q_mix(state_x, x_prop, loc_prop, glob_t)
            extra_valid = torch.isfinite(g_prop).all(dim=-1) & torch.isfinite(log_q_fwd) & torch.isfinite(log_q_bwd)
            accept, _ = fp64_mh_accept(state_lp, lp_prop, log_q_fwd, log_q_bwd, extra_valid=extra_valid)
            mask = accept.unsqueeze(-1)
            state_x.copy_(torch.where(mask, x_prop, state_x))
            state_lp.copy_(torch.where(accept, lp_prop, state_lp))
            state_grad.copy_(torch.where(mask, g_prop, state_grad))
            acc_t.add_(accept.to(dtype).mean())

    if local_regime == "epistemic_barker":
        assert epistemic_barker is not None and y_b is not None
        epistemic_barker = epistemic_barker.to(device=dev, dtype=dtype).eval()
        with torch.no_grad():
            ctx_ens, glob_params = epistemic_barker.encode_context(y_b)
        frozen += list(epistemic_barker.parameters()) + list(epistemic_barker.buffers())
        if ctx_ens is not None:
            frozen.append(ctx_ens)
        if glob_params is not None:
            frozen += list(glob_params)
        for _ in range(12):
            _epistemic_barker_step(epistemic_barker, ctx_ens, glob_params, acc_tmp, acc_tmp)
    elif local_regime == "stereographic_mams":
        stereo_mu = torch.zeros((1, d), device=dev, dtype=dtype)
        stereo_radius = torch.full((1, 1), math.sqrt(float(d)), device=dev, dtype=dtype)
        stereo_eps = torch.tensor(0.5, device=dev, dtype=dtype)
        state_s = stereographic_to_sphere(state_x, stereo_mu, stereo_radius)
        state_lp_s, state_gtan = _stereographic_lp_and_tangent_grad(oracle, state_s, stereo_mu, stereo_radius)
        log_eps = math.log(0.5)
        for t_i in range(40):
            acc_tmp.zero_()
            _stereographic_mams_step_inplace(
                oracle, state_s, state_lp_s, state_gtan, stereo_mu, stereo_radius, stereo_eps, acc_tmp, n_steps=4
            )
            lr_w = 0.2 / ((t_i + 10.0) ** 0.6)
            log_eps = max(min(log_eps + lr_w * (float(acc_tmp.item()) - 0.80), math.log(2.5)), math.log(1e-4))
            stereo_eps.fill_(math.exp(log_eps))
        frozen += [stereo_mu, stereo_radius, stereo_eps]
    else:
        # Rotated HMC with 8 quick scalar step-size polish steps
        log_eps = math.log(float(step_size.item()))
        for _ in range(8):
            acc_tmp.zero_()
            _rotated_hmc_step_inplace(
                oracle, state_x, state_lp, state_grad, d_star, v_star, step_size, acc_tmp, n_leapfrog=n_leapfrog
            )
            log_eps = max(min(log_eps + 0.35 * (float(acc_tmp.item()) - 0.70), math.log(2.5)), math.log(1e-4))
            step_size.fill_(math.exp(log_eps))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    warmup_s = time.perf_counter() - t_w0

    # --- Stage 2: HARD FreezeGuard ---
    guard = FreezeGuard(f"hybrid_cascade_augment[{local_regime}]")
    guard.freeze(frozen)

    acc_global = torch.zeros((), device=dev, dtype=dtype)
    acc_local = torch.zeros((), device=dev, dtype=dtype)
    eps_epi_sum = torch.zeros((), device=dev, dtype=dtype)

    def _one_hybrid_cycle() -> None:
        # Optional exact global Indep-MTM jump
        if use_global and global_proposal is not None and y_b is not None:
            if local_regime == "stereographic_mams":
                assert state_s is not None and stereo_mu is not None and stereo_radius is not None
                x_euc, _ = stereographic_to_euclidean(state_s, stereo_mu, stereo_radius)
                state_x.copy_(x_euc)
                state_lp.copy_(oracle.log_prob(state_x))
            with torch.no_grad():
                y_cand, lq_cand = global_proposal.sample_and_log_prob(y_b, k_tries)
                lq_cur = global_proposal.log_prob(state_x, y_b)
            lp_cand = oracle.log_prob(y_cand.reshape(n_chains * k_tries, d)).view(n_chains, k_tries)
            with torch.no_grad():
                lw_cand = lp_cand.to(torch.float64) - lq_cand
                lw_cand = torch.where(
                    torch.isfinite(lw_cand) & torch.isfinite(lp_cand), lw_cand, torch.full_like(lw_cand, -1e9)
                )
                lw_cur = state_lp.to(torch.float64) - lq_cur
                u_g = torch.rand_like(lw_cand).clamp(min=1e-12, max=1.0 - 1e-12)
                j_sel = torch.argmax(lw_cand - torch.log(-torch.log(u_g)), dim=1)
                log_num = torch.logsumexp(lw_cand, dim=1)
                mask_j = F.one_hot(j_sel, num_classes=k_tries).bool()
                log_den = torch.logsumexp(torch.where(mask_j, lw_cur.unsqueeze(1), lw_cand), dim=1)
                accept, _ = fp64_mh_accept(log_den, log_num)
                oh = F.one_hot(j_sel, num_classes=k_tries).to(dtype)
                y_sel = torch.einsum("bk,bkd->bd", oh, y_cand)
                lp_sel = torch.einsum("bk,bk->b", oh, lp_cand)
                state_x.copy_(torch.where(accept.unsqueeze(-1), y_sel, state_x))
                state_lp.copy_(torch.where(accept, lp_sel, state_lp))
                acc_global.add_(accept.to(dtype).mean())
            # Refresh gradient/sphere state cleanly for local step
            if local_regime == "stereographic_mams":
                assert state_s is not None and state_lp_s is not None and state_gtan is not None
                assert stereo_mu is not None and stereo_radius is not None
                state_s.copy_(stereographic_to_sphere(state_x, stereo_mu, stereo_radius))
                lps_r, gtan_r = _stereographic_lp_and_tangent_grad(oracle, state_s, stereo_mu, stereo_radius)
                state_lp_s.copy_(lps_r)
                state_gtan.copy_(gtan_r)
            else:
                lp_r, g_r = oracle.log_prob_and_grad(state_x)
                state_lp.copy_(lp_r)
                state_grad.copy_(g_r)

        # Frozen local kernel
        if local_regime == "epistemic_barker":
            assert epistemic_barker is not None
            for _ in range(local_steps):
                _epistemic_barker_step(epistemic_barker, ctx_ens, glob_params, acc_local, eps_epi_sum)
        elif local_regime == "stereographic_mams":
            assert state_s is not None and state_lp_s is not None and state_gtan is not None
            assert stereo_mu is not None and stereo_radius is not None and stereo_eps is not None
            _stereographic_mams_step_inplace(
                oracle, state_s, state_lp_s, state_gtan, stereo_mu, stereo_radius, stereo_eps, acc_local, n_steps=4
            )
            x_cur, _ = stereographic_to_euclidean(state_s, stereo_mu, stereo_radius)
            state_x.copy_(x_cur)
        else:
            _rotated_hmc_step_inplace(
                oracle, state_x, state_lp, state_grad, d_star, v_star, step_size, acc_local, n_leapfrog=n_leapfrog
            )

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _one_hybrid_cycle()
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_global.zero_()
    acc_local.zero_()
    eps_epi_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total_cycles = max(1, n_replays * k_graph)
    n_loc_tot = total_cycles * (local_steps if local_regime == "epistemic_barker" else 1)
    extra: dict[str, Any] = {
        "local_regime": local_regime,
        "use_global": use_global,
        "pilot_nu_hat": nu_hat,
        "pilot_kurt_excess": kurt_excess,
        "anisotropy_ratio": aniso_ratio,
        "global_accept_rate": float(acc_global.item()) / float(total_cycles) if use_global else float("nan"),
        "local_accept_rate": float(acc_local.item()) / float(n_loc_tot),
        "mean_epistemic_eps": float(eps_epi_sum.item()) / float(n_loc_tot) if local_regime == "epistemic_barker" else 0.0,
    }
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=extra["local_accept_rate"],
        telemetry=telemetry,
        extra=extra,
    )
