"""Tier 1 Exact-Guarantee Neural Markov Kernels & Denoising Samplers (H1, H3, H4).

All three prototypes conform strictly to the arena contract:
- Static shapes (`torch.where` / Gumbel-max only, zero `.item()` syncs inside sampling loops).
- Zero cuSOLVER inside CUDA Graph capture (Householder reflections `Q(V) diag(d)` give exact
  O(rD) inverse, transpose, and log-det without Cholesky!).
- Proposals in strict IEEE fp32 (`allow_tf32=False`), MH / i-SIR log-ratios accumulated in fp64.
- Hard `FreezeGuard` preventing post-warmup adaptation leakage.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import SamplerOutput, _barker_step_inplace, _hmc_step_inplace, _spherical_mobius_kick, MN2_LAMBDA
from .cuda_graph_runner import CUDAGraphStepRunner, run_graphed_train_loop
from .exactness import FreezeGuard, fp64_mh_accept
from .targets import CountedOracle, TargetSpec

LOG_2PI = math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)


# ---------------------------------------------------------------------------
# Shared Primitive: Exact O(rD) Householder-Rotated SPD Preconditioner L = Q(V) diag(d)
# ---------------------------------------------------------------------------


def householder_apply(v: torch.Tensor, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Apply product of r Householder reflections Q = H_{r-1} ... H_0 (or Q^T if reverse=True).

    v: [..., r, D] reflection vectors
    x: [..., D] vector to transform
    Exact orthogonal map: ||Q(x)|| == ||x||, Q^T Q == I, |det Q| == 1, O(rD), zero Cholesky!
    """
    r = v.shape[-2]
    y = x
    indices = range(r - 1, -1, -1) if reverse else range(r)
    for k in indices:
        vk = v[..., k, :]  # [..., D]
        v2 = (vk * vk).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        dot = (vk * y).sum(dim=-1, keepdim=True)
        y = y - (2.0 * dot / v2) * vk
    return y


def householder_l_mul(v: torch.Tensor, d: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Compute L z = Q(v) (d * z)."""
    return householder_apply(v, d * z, reverse=False)


def householder_l_inv_mul(v: torch.Tensor, d: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute L^{-1} x = d^{-1} * (Q(v)^T x). Exact to machine precision."""
    return householder_apply(v, x, reverse=True) / d.clamp_min(1e-6)


def householder_lt_mul(v: torch.Tensor, d: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Compute L^T g = d * (Q(v)^T g)."""
    return d * householder_apply(v, g, reverse=True)


def compress_grad(g: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
    """Smooth bounded gradient compression g / sqrt(1 + ||g||^2 / scale^2)."""
    norm_sq = (g * g).sum(dim=-1, keepdim=True)
    return g / torch.sqrt(1.0 + norm_sq / (scale * scale))


def student_t_diag_log_prob(x: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor, nu: float = 5.0) -> torch.Tensor:
    """Exact multivariate isotropic/diagonal product Student-t log density in FP64.

    x, loc, scale: broadcastable [..., D] -> [...]
    """
    x64 = x.to(torch.float64)
    loc64 = loc.to(torch.float64)
    s64 = scale.to(torch.float64).clamp_min(1e-6)
    z = (x64 - loc64) / s64
    c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    lp_dim = c - torch.log(s64) - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
    return lp_dim.sum(dim=-1)


def sample_student_t_diag(loc: torch.Tensor, scale: torch.Tensor, nu: float = 5.0) -> torch.Tensor:
    """Sample from diagonal product Student-t(nu) for integer nu >= 2 via exact chi-square sum of normals."""
    if abs(nu - round(nu)) > 1e-6 or round(nu) < 2:
        raise ValueError(f"sample_student_t_diag requires integer nu >= 2 for exact chi2 sampling, got nu={nu}")
    nu_int = int(round(nu))
    z = torch.randn_like(loc)
    g = torch.randn((*loc.shape, nu_int), device=loc.device, dtype=loc.dtype)
    chi2 = (g * g).sum(dim=-1).clamp_min(1e-6)
    t_draw = z / torch.sqrt(chi2 / float(nu_int))
    return loc + scale * t_draw


# ---------------------------------------------------------------------------
# Fused M=4 Batched-bmm Ensemble MLP Primitive
# ---------------------------------------------------------------------------


class BatchedEnsembleLinear(nn.Module):
    """Fused M-member linear layer executed in ONE torch.bmm over [M, B, in] -> [M, B, out]."""

    def __init__(self, m: int, in_dim: int, out_dim: int, init_scale: float = 1.0) -> None:
        super().__init__()
        self.m = m
        self.in_dim = in_dim
        self.out_dim = out_dim
        bound = init_scale / math.sqrt(max(1, in_dim))
        self.weight = nn.Parameter(torch.empty(m, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(m, 1, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, B, in_dim]
        return torch.bmm(x, self.weight) + self.bias


class BatchedEnsembleMLP(nn.Module):
    """Compact M-member fused-bmm MLP with SiLU activations."""

    def __init__(self, m: int, in_dim: int, hidden: int, out_dim: int, final_scale: float = 0.05) -> None:
        super().__init__()
        self.fc1 = BatchedEnsembleLinear(m, in_dim, hidden)
        self.fc2 = BatchedEnsembleLinear(m, hidden, hidden)
        self.fc3 = BatchedEnsembleLinear(m, hidden, out_dim, init_scale=final_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.fc3(h)


# ===========================================================================
# H1 — EPISTEMIC-BARKER-1NFE: M=4 Fused-bmm Householder-Barker + Marginalized OOD MH
# ===========================================================================


class EpistemicBarker1NFE(nn.Module):
    """Amortized M_ens=4 fused-bmm 1-NFE state+gradient-conditioned Householder-Barker + Global Student-t MH.

    Exact Detailed Balance Guarantee:
      q_mix(theta' | theta, g, y) = (1 - eps(theta)) * (1/M) sum_m [(1-gamma) q_loc,m + gamma q_glob,m]
                                  + eps(theta) * q_def(theta' | theta, g)
    where eps(theta) in [eps_min, 1] is a DETERMINISTIC function of the M=4 epistemic disagreement
    evaluated symmetrically at (theta, g) AND (theta', g') inside the FP64 MH acceptance ratio!
    """

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        m_ens: int = 4,
        rank: int = 4,
        n_global_modes: int = 4,
        hidden: int = 96,
        gamma_global: float = 0.20,
        eps_min: float = 0.05,
        def_scale: float = 0.6,
        nu_def: float = 5.0,
        use_epistemic_gate: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.m_ens = m_ens
        self.rank = min(rank, dim)
        self.n_global_modes = n_global_modes
        self.gamma_global = float(gamma_global)
        self.eps_min = float(eps_min)
        self.def_scale = float(def_scale)
        if abs(nu_def - round(nu_def)) > 1e-6 or round(nu_def) < 2:
            raise ValueError(f"EpistemicBarker1NFE requires integer nu_def >= 2, got {nu_def}")
        self.nu_def = float(int(round(nu_def)))
        self.use_epistemic_gate = bool(use_epistemic_gate)

        # Independent per-member context encoder s_m(y) -> R^{ctx_dim} via fused BatchedEnsembleMLP
        # so all M=4 ensemble heads develop genuine epistemic disagreement on OOD shifted y!
        self.ctx_dim = 32 if obs_dim > 0 else 0
        if obs_dim > 0:
            self.ctx_net = BatchedEnsembleMLP(m_ens, obs_dim, 64, self.ctx_dim, final_scale=0.5)
            # Global K-component diagonal Student-t mixture head per ensemble member
            glob_out = n_global_modes * (1 + 2 * dim)
            self.global_net = BatchedEnsembleMLP(m_ens, self.ctx_dim, hidden, glob_out, final_scale=0.1)
        else:
            self.ctx_net = None
            self.global_net = None

        # Local Householder-Barker head per ensemble member:
        # Input: (theta [D], g_tilde [D], ctx_m [ctx_dim]) -> (log_d [D], V [rank * D], g_gain [1])
        loc_in = 2 * dim + self.ctx_dim
        loc_out = dim + self.rank * dim + 1
        self.local_net = BatchedEnsembleMLP(m_ens, loc_in, hidden, loc_out, final_scale=0.05)

        # Calibrated epistemic gate thresholds (frozen after training via FreezeGuard)
        self.register_buffer("epi_tau", torch.tensor(0.35))
        self.register_buffer("epi_beta", torch.tensor(6.0))
        self.register_buffer("log_d_bias", torch.tensor(-0.7))

    def encode_context(self, y: torch.Tensor | None) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Encode observation y once per dataset -> (ctx_m [M, B, ctx_dim], global_params (log_w, locs, scales))."""
        if self.ctx_net is None or y is None:
            return None, None
        y_m = y.unsqueeze(0).expand(self.m_ens, -1, -1)  # [M, B, obs_dim]
        ctx_m = F.silu(self.ctx_net(y_m))  # [M, B, ctx_dim]
        raw = self.global_net(ctx_m)  # [M, B, K*(1+2D)]
        k, d = self.n_global_modes, self.dim
        logits = raw[..., :k]
        log_w = F.log_softmax(logits, dim=-1)  # [M, B, K]
        locs = raw[..., k : k + k * d].reshape(self.m_ens, -1, k, d)
        log_scales = raw[..., k + k * d :].reshape(self.m_ens, -1, k, d).clamp(min=-2.5, max=2.0)
        scales = torch.exp(log_scales)
        return ctx_m, (log_w, locs, scales)

    def local_params(
        self,
        theta: torch.Tensor,
        grad: torch.Tensor,
        ctx: torch.Tensor | None,
        global_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute M-member local Householder-Barker parameters & deterministic epistemic weight eps(theta)."""
        b = theta.shape[0]
        g_tilde = compress_grad(grad, scale=10.0)
        th_m = theta.unsqueeze(0).expand(self.m_ens, b, -1)
        gt_m = g_tilde.unsqueeze(0).expand(self.m_ens, b, -1)
        if self.ctx_dim > 0 and ctx is None:
            raise ValueError(f"EpistemicBarker1NFE(obs_dim={self.obs_dim}) requires encoded context `ctx`.")
        if self.ctx_dim == 0 and ctx is not None:
            raise ValueError("EpistemicBarker1NFE(obs_dim=0) does not accept observation context `ctx`.")
        if ctx is not None:
            inp_m = torch.cat([th_m, gt_m, ctx], dim=-1)
        else:
            inp_m = torch.cat([th_m, gt_m], dim=-1)
        raw = self.local_net(inp_m)  # [M, B, D + r*D + 1]

        d = self.dim
        log_d = self.log_d_bias + 2.5 * torch.tanh(raw[..., :d] * 0.5)
        d_scale = torch.exp(log_d)
        v_raw = raw[..., d : d + self.rank * d].reshape(self.m_ens, b, self.rank, d)
        eye_r = torch.eye(self.rank, d, device=theta.device, dtype=theta.dtype).view(1, 1, self.rank, d)
        v_house = v_raw + 0.1 * eye_r
        gain = F.softplus(raw[..., -1:] + 0.5413)

        s_vec = gain * householder_lt_mul(v_house, d_scale, gt_m)

        if self.use_epistemic_gate and self.m_ens > 1:
            var_ld = log_d.var(dim=0, unbiased=False).mean(dim=-1)
            var_s = s_vec.var(dim=0, unbiased=False).mean(dim=-1)
            u_epi = var_ld + 0.25 * var_s
            if global_params is not None:
                locs = global_params[1]  # [M, B, K, D]
                u_epi = u_epi + 0.25 * locs.var(dim=0, unbiased=False).mean(dim=(-2, -1))
            eps_def = self.eps_min + (1.0 - self.eps_min) * torch.sigmoid(self.epi_beta * (u_epi - self.epi_tau))
            # Clamp ONCE here so sample_proposal() and log_q_mix() use the EXACT same eps_def (zero saturation mismatch!)
            eps_def = eps_def.clamp(min=1e-6, max=1.0 - 1e-6)
        else:
            val = min(max(self.eps_min, 1e-6), 1.0 - 1e-6) if self.use_epistemic_gate else 0.0
            eps_def = torch.full((b,), val, device=theta.device, dtype=theta.dtype)

        return d_scale, log_d, v_house, s_vec, eps_def

    def _log_q_local_all(
        self,
        theta_to: torch.Tensor,
        theta_from: torch.Tensor,
        d_scale: torch.Tensor,
        log_d: torch.Tensor,
        v_house: torch.Tensor,
        s_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Exact FP64 log q_loc,m(theta_to | theta_from) for all M members -> [M, B]."""
        delta = (theta_to - theta_from).unsqueeze(0).expand(self.m_ens, -1, -1)
        u = householder_l_inv_mul(v_house, d_scale, delta).to(torch.float64)
        s64 = s_vec.to(torch.float64)
        ld64 = log_d.to(torch.float64)
        lp_j = LOG_2 - 0.5 * (u * u) - 0.5 * LOG_2PI - F.softplus(-s64 * u) - ld64
        return lp_j.sum(dim=-1)

    def _log_q_global_all(
        self, theta_to: torch.Tensor, global_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Exact FP64 log q_glob,m(theta_to | y) for all M members -> [M, B]."""
        log_w, locs, scales = global_params  # [M, B, K], [M, B, K, D], [M, B, K, D]
        x = theta_to.unsqueeze(0).unsqueeze(2)  # [1, B, 1, D]
        comp_lp = student_t_diag_log_prob(x, locs, scales, nu=5.0)  # [M, B, K]
        return torch.logsumexp(log_w.to(torch.float64) + comp_lp, dim=-1)  # [M, B]

    def _log_q_defensive(self, theta_to: torch.Tensor, theta_from: torch.Tensor) -> torch.Tensor:
        """Heavy-tailed isotropic Student-t(nu=5) defensive local kernel -> [B] in FP64."""
        scale = torch.full_like(theta_from, self.def_scale)
        return student_t_diag_log_prob(theta_to, theta_from, scale, nu=self.nu_def)

    def log_q_mix(
        self,
        theta_to: torch.Tensor,
        theta_from: torch.Tensor,
        loc_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        global_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Exact Marginalized Defensive Mixture log-density log q_mix(theta_to | theta_from) in FP64 -> [B]."""
        d_scale, log_d, v_house, s_vec, eps_def = loc_params
        lq_loc = self._log_q_local_all(theta_to, theta_from, d_scale, log_d, v_house, s_vec)  # [M, B]
        if global_params is not None and self.gamma_global > 0.0:
            lq_glob = self._log_q_global_all(theta_to, global_params)  # [M, B]
            log_1mg = math.log(1.0 - self.gamma_global)
            log_g = math.log(self.gamma_global)
            lq_mem = torch.logaddexp(log_1mg + lq_loc, log_g + lq_glob)
        else:
            lq_mem = lq_loc
        # Uniform average over M ensemble members
        lq_ens = torch.logsumexp(lq_mem, dim=0) - math.log(float(self.m_ens))  # [B]

        if not self.use_epistemic_gate:
            return lq_ens
        lq_def = self._log_q_defensive(theta_to, theta_from)  # [B]
        eps64 = eps_def.to(torch.float64).clamp(min=1e-6, max=1.0 - 1e-6)
        return torch.logaddexp(torch.log1p(-eps64) + lq_ens, torch.log(eps64) + lq_def)

    def sample_proposal(
        self,
        theta_from: torch.Tensor,
        loc_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        global_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Draw 1 proposal per chain from q_mix(. | theta_from) — 100% static shapes, torch.where only!"""
        d_scale, _, v_house, s_vec, eps_def = loc_params
        b, d = theta_from.shape

        # Pick uniform ensemble member m ~ Unif{0..M-1} per chain
        m_idx = torch.randint(0, self.m_ens, (b,), device=theta_from.device)
        b_idx = torch.arange(b, device=theta_from.device)
        d_sel = d_scale[m_idx, b_idx]  # [B, D]
        v_sel = v_house[m_idx, b_idx]  # [B, r, D]
        s_sel = s_vec[m_idx, b_idx]  # [B, D]

        # Local Householder-Barker sample: z ~ N(0, I), flip sign with sigmoid(s * z), theta' = theta + L z'
        z = torch.randn_like(theta_from)
        p_pos = torch.sigmoid(s_sel * z)
        signs = torch.where(torch.rand_like(z) < p_pos, torch.ones_like(z), -torch.ones_like(z))
        x_loc = theta_from + householder_l_mul(v_sel, d_sel, signs * z)

        # Optional global Student-t mode-jump sample (via Gumbel-max over K components!)
        if global_params is not None and self.gamma_global > 0.0:
            log_w, locs, scales = global_params
            lw_sel = log_w[m_idx, b_idx]  # [B, K]
            gumbel = -torch.log(-torch.log(torch.rand_like(lw_sel).clamp(min=1e-7, max=1.0 - 1e-7)))
            k_idx = torch.argmax(lw_sel + gumbel, dim=-1)  # [B]
            loc_k = locs[m_idx, b_idx, k_idx]  # [B, D]
            sc_k = scales[m_idx, b_idx, k_idx]  # [B, D]
            x_glob = sample_student_t_diag(loc_k, sc_k, nu=5.0)
            use_glob = (torch.rand((b, 1), device=theta_from.device, dtype=theta_from.dtype) < self.gamma_global)
            x_ens = torch.where(use_glob, x_glob, x_loc)
        else:
            x_ens = x_loc

        # Defensive Student-t fallback sample
        if self.use_epistemic_gate:
            x_def = sample_student_t_diag(theta_from, torch.full_like(theta_from, self.def_scale), nu=self.nu_def)
            use_def = torch.rand((b,), device=theta_from.device, dtype=theta_from.dtype) < eps_def
            return torch.where(use_def.unsqueeze(-1), x_def, x_ens)
        return x_ens

    def train_amortized(
        self,
        theta_bank: torch.Tensor,
        y_bank: torch.Tensor | None,
        grad_fn,
        *,
        steps: int = 300,
        batch_size: int = 256,
        lr: float = 3e-3,
        perturb_scale: float = 0.5,
        k_steps_graph: int = 25,
        seed: int = 0,
    ) -> float:
        """Zero-Hessian amortized training via forward-KL NLL (global) + 1-step denoising Barker NLL (local).

        Each ensemble member m receives its own bootstrapped minibatch indices so the M=4 heads
        develop genuine epistemic disagreement outside the training support!
        """
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        dev = theta_bank.device
        opt = torch.optim.Adam(self.parameters(), lr=lr, capturable=(dev.type == "cuda"))
        n_total = theta_bank.shape[0]
        params_list = list(self.parameters())
        log_min = math.log(0.1)
        log_max = math.log(max(0.15, perturb_scale))

        def _train_step() -> None:
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n_total, (batch_size,), device=dev)
            th = theta_bank[idx]
            y_b = y_bank[idx] if y_bank is not None else None

            ctx, glob_p = self.encode_context(y_b)

            sig = torch.exp(torch.empty((batch_size, 1), device=dev, dtype=th.dtype).uniform_(log_min, log_max))
            th_tilde = th + sig * torch.randn_like(th)
            with torch.no_grad():
                _, g_tilde = grad_fn(th_tilde, y_b)
                g_tilde = torch.where(torch.isfinite(g_tilde), g_tilde, torch.zeros_like(g_tilde))

            d_s, log_d, v_h, s_v, _ = self.local_params(th_tilde, g_tilde, ctx, glob_p)
            delta = (th - th_tilde).unsqueeze(0).expand(self.m_ens, -1, -1)
            u = householder_l_inv_mul(v_h, d_s, delta)
            lp_loc = (LOG_2 - 0.5 * (u * u) - 0.5 * LOG_2PI - F.softplus(-s_v * u) - log_d).sum(dim=-1)
            # CUDA-Graph-safe Exponential(1) bootstrap weights via -log(U)
            boot_w = -torch.log(torch.rand((self.m_ens, batch_size), device=dev, dtype=th.dtype).clamp_min(1e-7))
            boot_w = boot_w / boot_w.mean(dim=-1, keepdim=True).clamp_min(1e-6)
            loss = -(boot_w * lp_loc).mean()

            if glob_p is not None:
                log_w, locs, scales = glob_p
                x_e = th.unsqueeze(0).unsqueeze(2)
                z = (x_e - locs) / scales.clamp_min(1e-5)
                nu = 5.0
                c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
                comp_lp = (c - torch.log(scales.clamp_min(1e-5)) - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)).sum(dim=-1)
                lq_glob = torch.logsumexp(log_w + comp_lp, dim=-1)
                loss = loss - (boot_w * lq_glob).mean()

            loss.backward()
            for p in params_list:
                if p.grad is not None:
                    p.grad.clamp_(-5.0, 5.0)
            opt.step()

        run_graphed_train_loop(_train_step, steps, k_steps=k_steps_graph, device=dev)

        # Calibrate epistemic threshold epi_tau to 95th percentile of in-distribution disagreement!
        with torch.no_grad():
            sub = min(1024, n_total)
            th_s = theta_bank[:sub]
            y_s = y_bank[:sub] if y_bank is not None else None
            ctx_s, glob_s = self.encode_context(y_s)
            _, g_s = grad_fn(th_s, y_s)
            g_s = torch.where(torch.isfinite(g_s), g_s, torch.zeros_like(g_s))
            _, log_d_s, _, s_v_s, _ = self.local_params(th_s, g_s, ctx_s, glob_s)
            if self.m_ens > 1:
                u_id = log_d_s.var(dim=0, unbiased=False).mean(dim=-1) + 0.25 * s_v_s.var(dim=0, unbiased=False).mean(dim=-1)
                if glob_s is not None:
                    u_id = u_id + 0.25 * glob_s[1].var(dim=0, unbiased=False).mean(dim=(-2, -1))
                q95 = torch.quantile(u_id, 0.95)
                self.epi_tau.fill_(float(q95.item()) * 1.4 + 0.05)

        return time.perf_counter() - t0


def run_epistemic_barker_1nfe(
    model: EpistemicBarker1NFE,
    target: TargetSpec,
    *,
    y_obs: torch.Tensor | None = None,
    n_chains: int = 64,
    n_burnin: int = 50,
    n_draws: int = 400,
    k_steps_graph: int = 20,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run frozen EpistemicBarker1NFE exact-MH sampler inside CUDAGraphStepRunner."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h1_epistemic_barker")
    frozen_params = list(model.parameters()) + list(model.buffers())
    guard.freeze(frozen_params)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    with torch.no_grad():
        if y_obs is not None:
            y_batch = y_obs.to(device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous()
            ctx, glob_p = model.encode_context(y_batch)
        else:
            ctx, glob_p = None, None

        # Warm-start from global mixture if available, else N(0, 2^2 I)
        if glob_p is not None:
            log_w, locs, scales = glob_p
            m_idx = torch.randint(0, model.m_ens, (n_chains,), device=dev)
            b_idx = torch.arange(n_chains, device=dev)
            gumbel = -torch.log(-torch.log(torch.rand_like(log_w[m_idx, b_idx]).clamp(min=1e-7, max=1.0 - 1e-7)))
            k_idx = torch.argmax(log_w[m_idx, b_idx] + gumbel, dim=-1)
            state_x = sample_student_t_diag(locs[m_idx, b_idx, k_idx], scales[m_idx, b_idx, k_idx], nu=5.0)
        else:
            state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 2.0

    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)
    eps_mean_sum = torch.zeros((), device=dev, dtype=dtype)

    def _one_step() -> None:
        with torch.no_grad():
            loc_cur = model.local_params(state_x, state_grad, ctx, glob_p)
            eps_mean_sum.add_(loc_cur[4].mean())
            x_prop = model.sample_proposal(state_x, loc_cur, glob_p)
            log_q_fwd = model.log_q_mix(x_prop, state_x, loc_cur, glob_p)
        lp_prop, g_prop = oracle.log_prob_and_grad(x_prop)
        with torch.no_grad():
            g_prop_safe = torch.where(torch.isfinite(g_prop), g_prop, torch.zeros_like(g_prop))
            loc_prop = model.local_params(x_prop, g_prop_safe, ctx, glob_p)
            log_q_bwd = model.log_q_mix(state_x, x_prop, loc_prop, glob_p)
            extra_valid = torch.isfinite(g_prop).all(dim=-1) & torch.isfinite(log_q_fwd) & torch.isfinite(log_q_bwd)
            accept, _ = fp64_mh_accept(state_lp, lp_prop, log_q_fwd, log_q_bwd, extra_valid=extra_valid)
            mask = accept.unsqueeze(-1)
            state_x.copy_(torch.where(mask, x_prop, state_x))
            state_lp.copy_(torch.where(accept, lp_prop, state_lp))
            state_grad.copy_(torch.where(mask, g_prop, state_grad))
            acc_sum.add_(accept.to(dtype).mean())

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        _one_step()
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _one_step()
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()
    eps_mean_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen_params)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total_steps = max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_sum.item()) / total_steps,
        telemetry=telemetry,
        extra={"mean_epistemic_eps": float(eps_mean_sum.item()) / total_steps, "m_ens": model.m_ens},
    )


# ===========================================================================
# H3 — PATH-ISIR-DDMC: Coarse-Schedule Posterior Denoiser + Exact Path-Space i-SIR
# ===========================================================================


class CoarsePosteriorDenoiser(nn.Module):
    """Compact amortized coarse-schedule VP Gaussian denoiser R_k(x_{k-1} | x_k, y).

    Exact for ANY K_diff (e.g. 8-12) and ANY imperfect denoiser when wrapped in Path-Space i-SIR!
    """

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        k_diff: int = 8,
        sigma_prior: float = 4.0,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.k_diff = k_diff
        self.sigma_prior = float(sigma_prior)

        # Exact OU-anchored VP schedule: stationary under p_prior = N(0, sigma_prior^2 I)
        # Forward: F_k(x_k | x_{k-1}) = N(sqrt(alpha_k) x_{k-1}, beta_k sigma_prior^2 I)
        # Exact OU reverse: R_k^OU(x_{k-1} | x_k) = N(sqrt(alpha_k) x_k, beta_k sigma_prior^2 I)
        # Telescoping property: at Delta_mu = 0, log_std_adj = 0, path weight = pi(x_0) / p_prior(x_0) EXACTLY!
        betas = torch.linspace(0.08, 0.35, k_diff, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("sqrt_alphas", torch.sqrt(alphas))
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_ab", torch.sqrt((1.0 - alpha_bars).clamp_min(1e-6)))
        self.register_buffer("rev_std_base", torch.sqrt(betas) * sigma_prior)
        # Tunable VT-DIS per-step log-variance multiplier (starts at exact OU std)
        self.log_std_adj = nn.Parameter(torch.zeros(k_diff))

        self.ctx_dim = 32 if obs_dim > 0 else 0
        if obs_dim > 0:
            self.ctx_net = nn.Sequential(
                nn.Linear(obs_dim, 64),
                nn.SiLU(),
                nn.Linear(64, self.ctx_dim),
                nn.SiLU(),
            )
        else:
            self.ctx_net = None

        # Predict residual drift Delta_mu(x_k, k, ctx) anchored on exact OU reversal sqrt(alpha_k) * x_k!
        self.step_emb = nn.Embedding(k_diff, 16)
        self.net = nn.Sequential(
            nn.Linear(dim + 16 + self.ctx_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def encode_context(self, y: torch.Tensor | None) -> torch.Tensor | None:
        if self.ctx_net is None or y is None:
            return None
        return self.ctx_net(y)

    def reverse_mean_std(
        self, x_k: torch.Tensor, k_idx: int, ctx: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute OU-anchored reverse Gaussian R_k(x_{k-1} | x_k, ctx) mean & scalar std."""
        lead_shape = x_k.shape[:-1]
        k_t = torch.full((*lead_shape,), k_idx, device=x_k.device, dtype=torch.long)
        emb = self.step_emb(k_t)
        if ctx is not None:
            inp = torch.cat([x_k / self.sigma_prior, emb, ctx], dim=-1)
        else:
            inp = torch.cat([x_k / self.sigma_prior, emb], dim=-1)
        delta_mu = self.net(inp) * (self.rev_std_base[k_idx] * 2.0)
        mean = self.sqrt_alphas[k_idx] * x_k + delta_mu
        rev_std = self.rev_std_base[k_idx] * torch.exp(self.log_std_adj[k_idx].clamp(min=-1.5, max=1.0))
        return mean, rev_std

    def train_denoiser(
        self,
        theta_bank: torch.Tensor,
        y_bank: torch.Tensor | None,
        *,
        steps: int = 400,
        batch_size: int = 256,
        lr: float = 3e-3,
        seed: int = 0,
    ) -> float:
        """Exact path-space KL / forward-trajectory NLL training on simulated (theta, y) pairs.

        Minimizes E_{x_0, x_{1:K} ~ F}[ -sum_k log R_k(x_{k-1} | x_k, y) ] = KL(Pi || Q) + const!
        Directly minimizes path-space importance weight variance!
        """
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        dev = theta_bank.device
        opt = torch.optim.Adam(self.parameters(), lr=lr, capturable=(dev.type == "cuda"))
        n_total = theta_bank.shape[0]
        params_list = list(self.parameters())

        def _train_step() -> None:
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n_total, (batch_size,), device=dev)
            x_prev = theta_bank[idx]
            y_b = y_bank[idx] if y_bank is not None else None
            ctx = self.encode_context(y_b)

            total_nll = torch.zeros((), device=dev, dtype=x_prev.dtype)
            for k_idx in range(self.k_diff):
                sa = self.sqrt_alphas[k_idx]
                f_std = self.rev_std_base[k_idx]
                x_cur = sa * x_prev + f_std * torch.randn_like(x_prev)
                mu_r, std_r = self.reverse_mean_std(x_cur, k_idx, ctx)
                total_nll = total_nll + (0.5 * (((x_prev - mu_r) / std_r) ** 2).mean() + torch.log(std_r))
                x_prev = x_cur
            loss = total_nll / float(self.k_diff)
            loss.backward()
            for p in params_list:
                if p.grad is not None:
                    p.grad.clamp_(-5.0, 5.0)
            opt.step()

        run_graphed_train_loop(_train_step, steps, k_steps=20, device=dev)
        return time.perf_counter() - t0


def _iso_gauss_log_prob_fp64(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor | float) -> torch.Tensor:
    """Exact isotropic Gaussian log density in FP64 -> [...] (100% CUDAGraph-safe, zero CPU->GPU copies)."""
    d = float(x.shape[-1])
    diff = x.to(torch.float64) - mean.to(torch.float64)
    if isinstance(std, torch.Tensor):
        s64 = std.to(torch.float64)
        return -0.5 * ((diff / s64) ** 2).sum(dim=-1) - d * (torch.log(s64) + 0.5 * LOG_2PI)
    s_val = float(std)
    return -0.5 * ((diff / s_val) ** 2).sum(dim=-1) - d * (math.log(s_val) + 0.5 * LOG_2PI)


def path_isir_ddmc_step_inplace(
    denoiser: CoarsePosteriorDenoiser,
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    ctx_single: torch.Tensor | None,
    m_cand: int,
    jump_sum: torch.Tensor,
) -> None:
    """Exact Batched GPU Path-Space i-SIR Transition (Hill 2026 DDMC Thm 1).

    Streaming path-weight accumulation (zero [B, M, K, D] VRAM allocation!),
    1 target log_prob call per new candidate (0 target grads!), Gumbel-max selection
    (100% static CUDA-Graph-capturable!), FP64 Radon-Nikodym path weights!
    """
    b, d = state_x.shape
    dev, dt = state_x.device, state_x.dtype
    k_diff = denoiser.k_diff
    sig_prior = denoiser.sigma_prior

    with torch.no_grad():
        # --- Path 0 (reference path anchored at current state_x): Forward F_1..F_K ---
        log_w0 = state_lp.to(torch.float64).clone()
        x_prev = state_x
        for k in range(k_diff):
            sa = denoiser.sqrt_alphas[k]
            f_std = torch.sqrt(denoiser.betas[k]) * sig_prior
            mean_f = sa * x_prev
            x_cur = mean_f + f_std * torch.randn_like(x_prev)
            # Accumulate log F_k(x_cur | x_prev) - log R_k(x_prev | x_cur, ctx)
            lp_f = _iso_gauss_log_prob_fp64(x_cur, mean_f, f_std)
            mu_r, std_r = denoiser.reverse_mean_std(x_cur, k, ctx_single)
            lp_r = _iso_gauss_log_prob_fp64(x_prev, mu_r, std_r)
            log_w0 = log_w0 + (lp_f - lp_r)
            x_prev = x_cur
        # Subtract log p_prior(x_K)
        log_w0 = log_w0 - _iso_gauss_log_prob_fp64(x_prev, torch.zeros_like(x_prev), sig_prior)

        # --- Paths 1..M_cand-1: Reverse R_K..R_1 in parallel ---
        m_new = m_cand - 1
        ctx_new = ctx_single.unsqueeze(1).expand(b, m_new, -1) if ctx_single is not None else None
        x_cur = torch.randn((b, m_new, d), device=dev, dtype=dt) * sig_prior
        log_w_new = -_iso_gauss_log_prob_fp64(x_cur, torch.zeros_like(x_cur), sig_prior)

        for k in range(k_diff - 1, -1, -1):
            mu_r, std_r = denoiser.reverse_mean_std(x_cur, k, ctx_new)
            x_prev = mu_r + std_r * torch.randn_like(x_cur)
            lp_r = _iso_gauss_log_prob_fp64(x_prev, mu_r, std_r)
            sa = denoiser.sqrt_alphas[k]
            f_std = torch.sqrt(denoiser.betas[k]) * sig_prior
            lp_f = _iso_gauss_log_prob_fp64(x_cur, sa * x_prev, f_std)
            log_w_new = log_w_new + (lp_f - lp_r)
            x_cur = x_prev

        # Evaluate target log_prob ONCE on all [B * (M_cand - 1), D] proposed x_0 (0 grads!)
        x_cand_flat = x_cur.reshape(b * m_new, d)
        lp_cand_flat = oracle.log_prob(x_cand_flat)
        lp_cand = lp_cand_flat.view(b, m_new)
        log_w_new = log_w_new + lp_cand.to(torch.float64)
        log_w_new = torch.where(torch.isfinite(log_w_new) & torch.isfinite(lp_cand), log_w_new, torch.full_like(log_w_new, -1e9))

        # Assemble [B, M_cand] candidates & FP64 log weights -> Gumbel-max categorical draw!
        all_lw = torch.cat([log_w0.unsqueeze(1), log_w_new], dim=1)  # [B, M_cand]
        all_x = torch.cat([state_x.unsqueeze(1), x_cur], dim=1)  # [B, M_cand, D]
        all_lp = torch.cat([state_lp.unsqueeze(1), lp_cand], dim=1)  # [B, M_cand]

        u_g = torch.rand_like(all_lw).clamp(min=1e-12, max=1.0 - 1e-12)
        gumbel = -torch.log(-torch.log(u_g))
        j_sel = torch.argmax(all_lw + gumbel, dim=1)  # [B]
        b_idx = torch.arange(b, device=dev)

        state_x.copy_(all_x[b_idx, j_sel])
        state_lp.copy_(all_lp[b_idx, j_sel])
        jump_sum.add_((j_sel != 0).to(jump_sum.dtype).mean())


def run_path_isir_ddmc(
    denoiser: CoarsePosteriorDenoiser,
    target: TargetSpec,
    *,
    y_obs: torch.Tensor | None = None,
    n_chains: int = 64,
    m_cand: int = 16,
    local_steps: int = 2,
    n_burnin: int = 30,
    n_draws: int = 400,
    local_step_size: float = 0.25,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run frozen Path-Space i-SIR DDMC interleaved with local Barker steps inside CUDAGraphStepRunner."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    denoiser = denoiser.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h3_path_isir_ddmc")
    frozen = list(denoiser.parameters()) + list(denoiser.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    with torch.no_grad():
        if y_obs is not None:
            y_b = y_obs.to(device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous()
            ctx_single = denoiser.encode_context(y_b)
        else:
            ctx_single = None

        # Warm-start from 1 reverse denoising rollout!
        state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * denoiser.sigma_prior
        for k in range(denoiser.k_diff - 1, -1, -1):
            mu_r, std_r = denoiser.reverse_mean_std(state_x, k, ctx_single)
            state_x = mu_r + std_r * torch.randn_like(state_x)

    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(local_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    jump_sum = torch.zeros((), device=dev, dtype=dtype)
    loc_acc_sum = torch.zeros((), device=dev, dtype=dtype)

    def _cycle_step() -> None:
        path_isir_ddmc_step_inplace(denoiser, oracle, state_x, state_lp, ctx_single, m_cand, jump_sum)
        if local_steps > 0:
            # Refresh grad at post-jump state once, then run local Barker moves
            lp_r, g_r = oracle.log_prob_and_grad(state_x)
            state_lp.copy_(lp_r)
            state_grad.copy_(g_r)
            for _ in range(local_steps):
                _barker_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, loc_acc_sum)

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        _cycle_step()
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _cycle_step()
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    jump_sum.zero_()
    loc_acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total_cycles = max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(jump_sum.item()) / total_cycles,
        telemetry=telemetry,
        extra={
            "m_cand": m_cand,
            "k_diff": denoiser.k_diff,
            "local_steps": local_steps,
            "local_accept_rate": float(loc_acc_sum.item()) / max(1, total_cycles * max(1, local_steps)),
        },
    )


# ===========================================================================
# H4 — TRAJ-CAUSAL-WARMUP: Dimension-Equivariant Causal Dilated Conv1D -> Frozen HMC
# ===========================================================================


class TrajCausalWarmupNet(nn.Module):
    """Dimension-equivariant Trajectory-Causal Dilated Conv1D over T_warm=32 pilot steps.

    Takes pilot trajectory features [C, D, T, 4] = (theta_centered, g_tilde, delta_theta, acc)
    -> causal dilated Conv1D (dilations 1, 2, 4, 8) along T
    -> cross-chain pool (mean, std) -> lightweight coordinate attention
    -> emits frozen Householder-SPD preconditioner (d* [D], V* [r, D]) and step size eps*!
    Works for ANY target dimension D zero-shot!
    """

    def __init__(self, hidden: int = 32, rank: int = 4) -> None:
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.in_proj = nn.Conv1d(4, hidden, kernel_size=1)
        # Causal dilated Conv1D stack (padding = dilation, slice [:, :, :-dilation])
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel_size=2, dilation=d) for d in (1, 2, 4, 8)])
        # Cross-chain pooled features (2*hidden) -> coordinate self-attention
        self.pool_proj = nn.Linear(2 * hidden, hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.attn_out = nn.Linear(hidden, hidden)
        # Per-coordinate outputs: log_d_delta [1] + V_row [rank] + eps_logit [1]
        self.coord_head = nn.Sequential(
            nn.Linear(hidden + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + rank + 1),
        )
        nn.init.zeros_(self.coord_head[-1].weight)
        nn.init.zeros_(self.coord_head[-1].bias)

    def forward(self, traj_feats: torch.Tensor, emp_std: torch.Tensor, fisher_diag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict frozen (d_star [D], v_star [r, D], step_size_star ()) from pilot trajectory.

        traj_feats: [C, D, T, 4]
        emp_std: [D] empirical coordinate std from pilot
        fisher_diag: [D] empirical RMS gradient norm per coordinate from pilot
        """
        c, d, t, _ = traj_feats.shape
        x = traj_feats.reshape(c * d, t, 4).transpose(1, 2)  # [C*D, 4, T]
        h = F.silu(self.in_proj(x))
        for conv, dil in zip(self.convs, (1, 2, 4, 8)):
            h_pad = F.pad(h, (dil, 0))
            h = h + F.silu(conv(h_pad))
        # Take final causal state at tau = T-1: [C, D, H]
        h_last = h[:, :, -1].reshape(c, d, self.hidden)
        h_mean = h_last.mean(dim=0)  # [D, H]
        h_std = h_last.std(dim=0, unbiased=False)  # [D, H]
        coord = F.silu(self.pool_proj(torch.cat([h_mean, h_std], dim=-1)))  # [D, H]

        # 1 lightweight coordinate self-attention block over j=1..D
        qkv = self.qkv(coord).reshape(d, 3, self.hidden)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = F.softmax((q @ k.T) / math.sqrt(float(self.hidden)), dim=-1)
        coord = coord + self.attn_out(attn @ v)

        # Anchor residual scale on geometric mean of empirical std & inverse Fisher RMS!
        inv_fish = 1.0 / fisher_diag.clamp_min(1e-3)
        anchor_log_d = 0.5 * (torch.log(emp_std.clamp(min=1e-3, max=50.0)) + torch.log(inv_fish.clamp(min=1e-3, max=50.0)))
        stats_in = torch.stack([torch.log(emp_std.clamp_min(1e-4)), torch.log(fisher_diag.clamp_min(1e-4))], dim=-1)
        out = self.coord_head(torch.cat([coord, stats_in], dim=-1))  # [D, 1 + r + 1]

        log_d = (anchor_log_d + 2.0 * torch.tanh(out[:, 0])).clamp(min=-4.0, max=4.0)
        d_star = torch.exp(log_d)
        r = min(self.rank, d)
        v_raw = out[:, 1 : 1 + r].T  # [r, D]
        eye_r = torch.eye(r, d, device=traj_feats.device, dtype=traj_feats.dtype)
        v_star = v_raw + 0.05 * eye_r
        # Dimension-aware HMC step-size anchor ~ 0.65 * D^{-1/4}
        eps_anchor = 0.65 * (float(d) ** -0.25)
        eps_star = torch.tensor(eps_anchor, device=traj_feats.device, dtype=traj_feats.dtype) * torch.exp(1.2 * torch.tanh(out[:, -1].mean()))
        return d_star, v_star, eps_star.clamp(min=0.01, max=1.5)

    def meta_train_fisher(self, *, steps: int = 200, lr: float = 3e-3, device: torch.device | str = "cpu", seed: int = 0) -> float:
        """Meta-train on diverse random rotated anisotropic Gaussians via exact Fisher Divergence Loss!

        L_Fisher(L*) = E[ || L*^T g(theta) + L*^{-1}(theta - mu) ||^2 ] / D
        Minimized uniquely when L* L*^T = Sigma (exact covariance preconditioner!).
        """
        dev = torch.device(device)
        self.to(dev)
        torch.manual_seed(seed)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        t0 = time.perf_counter()

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            # Vary dimension across training tasks so model stays 100% dimension-equivariant
            d = [8, 12, 16, 24][step % 4]
            c, t_w = 32, 32
            # Random orthogonal rotation + log-spaced eigenvalues (condition number 10..1000)
            a = torch.randn((d, d), device=dev)
            q_rot, _ = torch.linalg.qr(a)
            cond = 10.0 ** float(torch.empty(()).uniform_(1.0, 3.0).item())
            eigs = torch.logspace(-0.5 * math.log10(cond), 0.5 * math.log10(cond), d, device=dev)
            inv_cov = (q_rot * (1.0 / eigs).unsqueeze(0)) @ q_rot.T
            chol = q_rot * torch.sqrt(eigs).unsqueeze(0)

            # Simulate quick 32-step pilot MALA/Barker trajectory from dispersed start
            with torch.no_grad():
                x = torch.randn((c, d), device=dev) * 2.0
                feats = torch.empty((c, d, t_w, 4), device=dev)
                xs_all = []
                gs_all = []
                eps_p = 0.25 * (float(d) ** -0.25)
                for tau in range(t_w):
                    g = -(x @ inv_cov)
                    z = torch.randn_like(x) * eps_p
                    p_pos = torch.sigmoid(g.clamp(-50.0, 50.0) * z)
                    delta = torch.where(torch.rand_like(z) < p_pos, z, -z)
                    x_new = x + delta
                    lp_cur = -0.5 * ((x @ inv_cov) * x).sum(dim=-1)
                    lp_new = -0.5 * ((x_new @ inv_cov) * x_new).sum(dim=-1)
                    g_new = -(x_new @ inv_cov)
                    lq_f = F.logsigmoid(g.clamp(-50.0, 50.0) * delta).sum(dim=-1)
                    lq_b = F.logsigmoid(-g_new.clamp(-50.0, 50.0) * delta).sum(dim=-1)
                    acc = (torch.log(torch.rand_like(lp_cur).clamp_min(1e-7)) < (lp_new - lp_cur + lq_b - lq_f)).float()
                    dx = acc.unsqueeze(-1) * delta
                    x = x + dx
                    g_post = -(x @ inv_cov)
                    feats[:, :, tau, 0] = x
                    feats[:, :, tau, 1] = compress_grad(g_post, 10.0)
                    feats[:, :, tau, 2] = dx
                    feats[:, :, tau, 3] = acc.unsqueeze(-1).expand(c, d)
                    if tau >= t_w // 2:
                        xs_all.append(x.clone())
                        gs_all.append(g_post.clone())
                # Center x feature
                mu_hat = torch.cat(xs_all, dim=0).mean(dim=0)
                feats[:, :, :, 0] = feats[:, :, :, 0] - mu_hat.view(1, d, 1)
                emp_std = torch.cat(xs_all, dim=0).std(dim=0).clamp(min=1e-3, max=50.0)
                fish_diag = torch.sqrt((torch.cat(gs_all, dim=0) ** 2).mean(dim=0).clamp_min(1e-6))

                # Ground-truth samples from exact target for clean Fisher divergence evaluation!
                th_eval = torch.randn((128, d), device=dev) @ chol.T
                g_eval = -(th_eval @ inv_cov)

            d_star, v_star, _ = self(feats, emp_std, fish_diag)
            # Fisher divergence: || L*^T g(theta) + L*^{-1} theta ||^2 / D
            v_b = v_star.unsqueeze(0).expand(128, -1, -1)
            d_b = d_star.unsqueeze(0).expand(128, -1)
            lt_g = householder_lt_mul(v_b, d_b, g_eval)
            linv_x = householder_l_inv_mul(v_b, d_b, th_eval)
            loss = ((lt_g + linv_x) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
            opt.step()

        return time.perf_counter() - t0


def _rotated_hmc_step_inplace(
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    d_star: torch.Tensor,
    v_star: torch.Tensor,
    step_size: torch.Tensor,
    acc_sum: torch.Tensor,
    n_leapfrog: int = 8,
    grad_clip: float = 1e4,
) -> None:
    """Exact Householder-preconditioned HMC: q = L* u, L* = Q(v*) diag(d*), zero stationary NN calls!"""
    eps = step_size
    b = state_x.shape[0]
    v_b = v_star.unsqueeze(0).expand(b, -1, -1)
    d_b = d_star.unsqueeze(0).expand(b, -1)

    p0 = torch.randn_like(state_x)
    k0 = 0.5 * (p0.to(torch.float64) ** 2).sum(dim=-1)

    x = state_x.clone()
    g_u = householder_lt_mul(v_b, d_b, state_grad.clamp(min=-grad_clip, max=grad_clip))
    p = p0 + 0.5 * eps * g_u

    for i in range(n_leapfrog):
        # dx = eps * L* p
        x = x + eps * householder_l_mul(v_b, d_b, p)
        lp_q, g_raw = oracle.log_prob_and_grad(x)
        g_u = householder_lt_mul(v_b, d_b, g_raw.clamp(min=-grad_clip, max=grad_clip))
        if i < n_leapfrog - 1:
            p = p + eps * g_u
        else:
            p = p + 0.5 * eps * g_u

    k1 = 0.5 * (p.to(torch.float64) ** 2).sum(dim=-1)
    extra_valid = torch.isfinite(g_raw).all(dim=-1)
    accept, _ = fp64_mh_accept(state_lp.to(torch.float64) - k0, lp_q.to(torch.float64) - k1, extra_valid=extra_valid)
    mask = accept.unsqueeze(-1)
    state_x.copy_(torch.where(mask, x, state_x))
    state_lp.copy_(torch.where(accept, lp_q, state_lp))
    state_grad.copy_(torch.where(mask, g_raw, state_grad))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_traj_causal_warmup_hmc(
    warmup_net: TrajCausalWarmupNet,
    target: TargetSpec,
    *,
    n_chains: int = 64,
    t_warm: int = 32,
    n_draws: int = 400,
    n_leapfrog: int = 8,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run 32-step pilot -> TrajCausalWarmupNet -> HARD FreezeGuard -> Zero-NN-Overhead Rotated GPU-HMC!"""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    warmup_net = warmup_net.to(device=dev, dtype=dtype).eval()
    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim

    t_w0 = time.perf_counter()
    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 2.0
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)

    # 1. Pilot Barker steps (t_warm grad calls/chain) + 8 HMC step-size polish steps (8*n_leapfrog grad calls/chain)
    feats = torch.empty((n_chains, d, t_warm, 4), device=dev, dtype=dtype)
    pilot_eps = torch.tensor(0.35 * (float(d) ** -0.25), device=dev, dtype=dtype)
    pilot_scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_tmp = torch.zeros((), device=dev, dtype=dtype)
    xs_tail = []
    gs_tail = []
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
        d_star, v_star, step_size = warmup_net(feats, emp_std, fish_diag)

    # 8 quick scalar step-size polish steps (tiny cost, locks target ~0.70 acc rate)
    log_eps = math.log(float(step_size.item()))
    for t in range(8):
        acc_tmp.zero_()
        _rotated_hmc_step_inplace(oracle, state_x, state_lp, state_grad, d_star, v_star, step_size, acc_tmp, n_leapfrog=n_leapfrog)
        log_eps = max(min(log_eps + 0.35 * (float(acc_tmp.item()) - 0.70), math.log(2.5)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
    warmup_s = time.perf_counter() - t_w0

    # 2. HARD FreezeGuard: freeze BOTH emitted preconditioner AND warmup_net itself!
    guard = FreezeGuard("h4_traj_causal_warmup_hmc")
    frozen = list(warmup_net.parameters()) + list(warmup_net.buffers()) + [d_star, v_star, step_size]
    guard.freeze(frozen)

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _rotated_hmc_step_inplace(oracle, state_x, state_lp, state_grad, d_star, v_star, step_size, acc_sum, n_leapfrog=n_leapfrog)
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    mean_acc = float(acc_sum.item()) / max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=mean_acc,
        telemetry=telemetry,
        extra={"t_warm": t_warm, "step_size": float(step_size.item()), "n_leapfrog": n_leapfrog},
    )
