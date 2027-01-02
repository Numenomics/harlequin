"""Tier 2 (H2a, H2b, H5) & Tier 3 (H6) Exact-Guarantee Neural & Physics-Informed Samplers.

Includes:
- H2a: PalindromicGSympNet1NFE (weight-tied Huginn symplectic shear layers palindromically
       symmetrized around 1 midpoint true-target gradient kick; exact involution ||T(T(z))-z||<1e-12,
       |det J| == 1 identically, zero Hessian BPTT).
- H2b: StereographicConformalMAMS (adaptive stereographic compactification R^D <-> S^D +
       exact geodesic great-circle drift + zero-sqrt Spin+(D,1) rational Mobius velocity kick).
- H5 : BlockCausalAR_IndepMTM (Block-Causal b<=8 Coordinate-AR proposal + Independent Multimodal
       MTM at K oracle evals + Deterministic Cycle vs 2-Stage Masked DR-MH ablation + Pozza-Zanella
       local-MTM control).
- H6 : ExactDivNETS_SCLD (structured rank-r + separable potential with O(rD) exact closed-form
       Laplacian, NETS Action Matching + SCLD off-policy Log-Variance + adaptive SMC debiasing).
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import MN2_LAMBDA, SamplerOutput, _barker_step_inplace, _spherical_mobius_kick
from .cuda_graph_runner import CUDAGraphStepRunner, run_graphed_train_loop
from .exactness import FreezeGuard, fp64_mh_accept
from .targets import CountedOracle, TargetSpec
from .tier1_kernels import sample_student_t_diag, student_t_diag_log_prob

LOG_2PI = math.log(2.0 * math.pi)


# ===========================================================================
# H2a — Palindromic Weight-Tied Huginn G-SympNet (1-Gradient Midpoint Injection)
# ===========================================================================


class SymplecticShearBlock(nn.Module):
    """Exact volume-preserving G-SympNet shear block with exact O(Dh) closed-form inverse."""

    def __init__(self, dim: int, width: int = 32) -> None:
        super().__init__()
        self.dim = dim
        self.width = width
        # Potential shear V(q) = sum_j w_j log cosh(A_j q + b_j) -> grad_q V = A^T (w * tanh(Aq + b))
        self.a_mat = nn.Parameter(torch.randn(width, dim) * (0.2 / math.sqrt(dim)))
        self.b_vec = nn.Parameter(torch.zeros(width))
        self.w_vec = nn.Parameter(torch.zeros(width))
        # Kinetic shear K(p) = 0.5 c0 ||p||^2 + sum_j u_j log cosh(B_j p + d_j)
        self.c0_raw = nn.Parameter(torch.tensor(0.2))
        self.B_mat = nn.Parameter(torch.randn(width, dim) * (0.2 / math.sqrt(dim)))
        self.d_vec = nn.Parameter(torch.zeros(width))
        self.u_vec = nn.Parameter(torch.zeros(width))

    def _grad_v(self, q: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(q @ self.a_mat.T + self.b_vec)
        return (h * self.w_vec) @ self.a_mat

    def _grad_k(self, p: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(p @ self.B_mat.T + self.d_vec)
        c0 = F.softplus(self.c0_raw)
        return c0 * p + (h * self.u_vec) @ self.B_mat

    def forward_shear(self, q: torch.Tensor, p: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = p + scale * self._grad_v(q)
        q1 = q + scale * self._grad_k(p1)
        return q1, p1

    def inverse_shear(self, q: torch.Tensor, p: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q0 = q - scale * self._grad_k(p)
        p0 = p - scale * self._grad_v(q0)
        return q0, p0


class PalindromicGSympNet1NFE(nn.Module):
    """Weight-tied Huginn Palindromic G-SympNet around ONE midpoint true-target gradient kick!

    Let Psi(q, p) = Phi_L o ... o Phi_1(q, p) (weight-tied shear loops with cycle scalars),
    K_eps(q, p) = (q, p + eps * clip(grad_log_pi(q))), and R(q, p) = (q, -p).
    Define:
        T_sym = (R o Psi^{-1} o R) o K_eps o Psi
        T_inv = R o T_sym
    Then T_inv(T_inv(q, p)) == (q, p) IDENTICALLY and |det J_{T_inv}| == 1 IDENTICALLY!
    Requires ONLY 1 target gradient evaluation at the midpoint q_mid!
    """

    def __init__(self, dim: int, *, n_loops: int = 4, width: int = 32, init_eps: float = 0.25) -> None:
        super().__init__()
        self.dim = dim
        self.n_loops = n_loops
        self.block = SymplecticShearBlock(dim, width=width)
        self.loop_scales = nn.Parameter(torch.full((n_loops,), 0.25 / max(1, n_loops)))
        self.log_eps = nn.Parameter(torch.tensor(math.log(init_eps)))
        self.register_buffer("diag_scale", torch.ones(1, dim))

    def psi_forward(self, q: torch.Tensor, p: torch.Tensor, detach_pre: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        for ell in range(self.n_loops):
            if detach_pre > 0 and ell < detach_pre:
                with torch.no_grad():
                    q, p = self.block.forward_shear(q, p, self.loop_scales[ell])
            else:
                q, p = self.block.forward_shear(q, p, self.loop_scales[ell])
        return q, p

    def psi_inverse(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for ell in range(self.n_loops - 1, -1, -1):
            q, p = self.block.inverse_shear(q, p, self.loop_scales[ell])
        return q, p

    def apply_involution(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        grad_fn: Callable[[torch.Tensor], torch.Tensor],
        grad_clip: float = 1e4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exact involution T_inv = R o (R o Psi^{-1} o R) o K_eps o Psi = Psi^{-1} o R o K_eps o Psi.

        Verify: T_inv o T_inv = Psi^{-1} o (R o K_eps o R) o K_eps o Psi = Psi^{-1} o K_{-eps} o K_eps o Psi = Id!
        """
        eps = torch.exp(self.log_eps).clamp(min=1e-4, max=2.5)
        q_mid, p_mid = self.psi_forward(q, p)
        # Single midpoint true-target gradient kick in whitened coordinates!
        x_mid = q_mid * self.diag_scale
        g_mid = grad_fn(x_mid).clamp(min=-grad_clip, max=grad_clip) * self.diag_scale
        p_kicked = p_mid + eps * g_mid
        # Momentum flip R then Psi^{-1} -> exact involution!
        q_out, p_out = self.psi_inverse(q_mid, -p_kicked)
        return q_out, p_out

    def train_shadow_energy(
        self,
        target: TargetSpec,
        theta_samples: torch.Tensor,
        *,
        steps: int = 200,
        batch_size: int = 128,
        lr: float = 3e-3,
        esjd_weight: float = 0.05,
        k_steps_graph: int = 20,
        seed: int = 0,
    ) -> float:
        """Zero-Hessian shadow-Hamiltonian energy-conservation + ESJD training."""
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        dev, dt = theta_samples.device, theta_samples.dtype
        self.to(device=dev, dtype=dt)
        with torch.no_grad():
            std = theta_samples.std(dim=0, keepdim=True).clamp(min=0.05, max=20.0)
            self.diag_scale.copy_(std)

        lp_fn = target.bind_log_prob(dev, dt)
        lp_grad_fn = target.bind_log_prob_and_grad(dev, dt)
        opt = torch.optim.Adam(self.parameters(), lr=lr, capturable=(dev.type == "cuda"))
        n_total = theta_samples.shape[0]
        params_list = list(self.parameters())

        def _train_step() -> None:
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n_total, (batch_size,), device=dev)
            x0 = theta_samples[idx]
            q0 = x0 / self.diag_scale
            p0 = torch.randn_like(q0)

            eps = torch.exp(self.log_eps).clamp(min=1e-4, max=2.5)
            q_mid, p_mid = self.psi_forward(q0, p0, detach_pre=max(0, self.n_loops - 2))
            with torch.no_grad():
                _, g_mid = lp_grad_fn(q_mid * self.diag_scale)
                g_mid = torch.where(torch.isfinite(g_mid), g_mid.clamp(-1e3, 1e3), torch.zeros_like(g_mid))
            p_kicked = p_mid + eps * (g_mid * self.diag_scale)
            q1, p1 = self.psi_inverse(q_mid, -p_kicked)

            x1 = q1 * self.diag_scale
            lp0 = lp_fn(x0).detach()
            lp1 = lp_fn(x1)
            k0 = 0.5 * (p0 * p0).sum(dim=-1)
            k1 = 0.5 * (p1 * p1).sum(dim=-1)
            delta_h = (lp1 - k1) - (lp0 - k0)
            delta_h_safe = torch.where(torch.isfinite(delta_h), delta_h, torch.full_like(delta_h, -20.0))
            acc_prob = torch.exp(delta_h_safe.clamp(max=0.0))
            sq_jump = ((q1 - q0) ** 2).mean(dim=-1)
            loss = (delta_h_safe.clamp(-20.0, 20.0) ** 2).mean() - esjd_weight * (acc_prob * sq_jump).mean()
            loss.backward()
            for p in params_list:
                if p.grad is not None:
                    p.grad.clamp_(-5.0, 5.0)
            opt.step()

        run_graphed_train_loop(_train_step, steps, k_steps=k_steps_graph, device=dev)
        return time.perf_counter() - t0


def run_palindromic_sympnet_1nfe(
    model: PalindromicGSympNet1NFE,
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_burnin: int = 50,
    n_draws: int = 400,
    k_steps_graph: int = 20,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run frozen PalindromicGSympNet1NFE (1 grad + 1 lp eval/step, |det J|=1) inside CUDAGraphStepRunner."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h2a_palindromic_sympnet")
    frozen = list(model.parameters()) + list(model.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 2.0
    state_lp = oracle.log_prob(state_x)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    def _grad_only(xm: torch.Tensor) -> torch.Tensor:
        _, g = oracle.log_prob_and_grad(xm)
        return torch.where(torch.isfinite(g), g, torch.zeros_like(g))

    def _one_step() -> None:
        with torch.no_grad():
            q0 = state_x / model.diag_scale
            p0 = torch.randn_like(q0)
            q1, p1 = model.apply_involution(q0, p0, _grad_only)
            x1 = q1 * model.diag_scale
        lp1 = oracle.log_prob(x1)
        with torch.no_grad():
            k0 = 0.5 * (p0.to(torch.float64) ** 2).sum(dim=-1)
            k1 = 0.5 * (p1.to(torch.float64) ** 2).sum(dim=-1)
            accept, _ = fp64_mh_accept(state_lp.to(torch.float64) - k0, lp1.to(torch.float64) - k1)
            state_x.copy_(torch.where(accept.unsqueeze(-1), x1, state_x))
            state_lp.copy_(torch.where(accept, lp1, state_lp))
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

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_sum.item()) / max(1, n_replays * k_graph),
        telemetry=telemetry,
        extra={"n_loops": model.n_loops, "eps": float(torch.exp(model.log_eps).item())},
    )


# ===========================================================================
# H2b — Stereographic Conformal MAMS (Exact R^D <-> S^D + Geodesic Spin+(D,1) MN2)
# ===========================================================================


def stereographic_to_sphere(x: torch.Tensor, mu: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Inverse stereographic map R^D -> S^D: z = (x - mu) / R -> s = (2z / (1+||z||^2), (||z||^2 - 1)/(1+||z||^2))."""
    z = (x - mu) / radius
    r2 = (z * z).sum(dim=-1, keepdim=True)
    denom = 1.0 + r2
    s_head = (2.0 * z) / denom
    s_last = (r2 - 1.0) / denom
    return torch.cat([s_head, s_last], dim=-1)


def stereographic_to_euclidean(s: torch.Tensor, mu: torch.Tensor, radius: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward stereographic map S^D \\ {N} -> R^D + exact log|det J_Pi(s)| = D * log(R / (1 - s_{D+1})).

    Exact pushforward density on S^D:
      log pi_S(s) = log pi(Pi(s)) + D * log(R) - D * log(1 - s_{D+1})  (up to additive const).
    """
    d = s.shape[-1] - 1
    one_m_s = (1.0 - s[..., -1:]).clamp_min(1e-7)
    x = mu + radius * (s[..., :-1] / one_m_s)
    # Exact Jacobian on S^D -> R^D (up to constant 2^D): |det J| = (R / (1 - s_{D+1}))^D
    log_det = float(d) * (torch.log(radius.to(torch.float64)).squeeze(-1) - torch.log(one_m_s.to(torch.float64).squeeze(-1)))
    return x, log_det


def _stereographic_lp_and_tangent_grad(
    oracle: CountedOracle,
    s: torch.Tensor,
    mu: torch.Tensor,
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute log pi_S(s) (in FP64) and Riemannian tangent gradient grad_{S^D} log pi_S(s)."""
    d = s.shape[-1] - 1
    one_m_s = (1.0 - s[..., -1:]).clamp_min(1e-7)
    x = mu + radius * (s[..., :-1] / one_m_s)
    lp_x, g_x = oracle.log_prob_and_grad(x)
    g_x = torch.where(torch.isfinite(g_x), g_x.clamp(-1e4, 1e4), torch.zeros_like(g_x))
    log_det = float(d) * (torch.log(radius.to(torch.float64)).squeeze(-1) - torch.log(one_m_s.to(torch.float64).squeeze(-1)))
    lp_s = lp_x.to(torch.float64) + log_det

    # Chain rule for ambient gradient d(log pi_S)/ds:
    # dx_i/ds_j = (R / (1 - s_last)) delta_{ij}  for j < D
    # dx_i/ds_last = R * s_i / (1 - s_last)^2 = (x_i - mu_i) / (1 - s_last)
    # d(-D log(1 - s_last))/ds_last = D / (1 - s_last)
    grad_head = g_x * (radius / one_m_s)
    grad_last = ((g_x * (x - mu)).sum(dim=-1, keepdim=True) + float(d)) / one_m_s
    grad_amb = torch.cat([grad_head, grad_last], dim=-1)
    # Project to tangent space T_s S^D: g_tan = g_amb - (g_amb . s) s
    g_tan = grad_amb - (grad_amb * s).sum(dim=-1, keepdim=True) * s
    return lp_s, g_tan


def _spherical_geodesic_drift(s: torch.Tensor, v: torch.Tensor, h: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact great-circle geodesic drift on T_1 S^D: |det J| == 1, R o D(h) o R == D(-h) == D(h)^{-1}."""
    ch = torch.cos(h) if isinstance(h, torch.Tensor) else math.cos(h)
    sh = torch.sin(h) if isinstance(h, torch.Tensor) else math.sin(h)
    s_new = ch * s + sh * v
    v_new = -sh * s + ch * v
    # Re-orthonormalize against fp32 roundoff (identity in exact arithmetic)
    s_new = s_new / torch.linalg.vector_norm(s_new, dim=-1, keepdim=True).clamp_min(1e-12)
    v_new = v_new - (v_new * s_new).sum(dim=-1, keepdim=True) * s_new
    v_new = v_new / torch.linalg.vector_norm(v_new, dim=-1, keepdim=True).clamp_min(1e-12)
    return s_new, v_new


def _stereographic_mams_step_inplace(
    oracle: CountedOracle,
    state_s: torch.Tensor,
    state_lp_s: torch.Tensor,
    state_gtan: torch.Tensor,
    mu: torch.Tensor,
    radius: torch.Tensor,
    step_size: torch.Tensor,
    acc_sum: torch.Tensor,
    n_steps: int = 4,
) -> None:
    """Exact Palindromic MN2 Geodesic MAMS on compact sphere S^D with zero-sqrt Spin+(D,1) Mobius kick!"""
    d = state_s.shape[-1] - 1  # tangent space dimension is D, unit tangent sphere is S^{D-1}!
    h = step_size
    lam = MN2_LAMBDA

    # Sample uniform unit tangent velocity v in T_s S^D (orthogonal to s, ||v|| = 1)
    v = torch.randn_like(state_s)
    v = v - (v * state_s).sum(dim=-1, keepdim=True) * state_s
    v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-12)

    s = state_s.clone()
    g_tan = state_gtan
    lp_q = state_lp_s
    log_jac_total = torch.zeros(state_s.shape[0], device=state_s.device, dtype=torch.float64)

    # Note: because g_tan is orthogonal to s and v is orthogonal to s, the Spin+(D,1) Mobius boost
    # in R^{D+1} stays strictly inside T_s S^D and acts on S^{D-1} with exact factor (D-1)!
    v, lj = _spherical_mobius_kick(v, g_tan, lam * h, d)
    log_jac_total = log_jac_total + lj

    for i in range(n_steps):
        s, v = _spherical_geodesic_drift(s, v, 0.5 * h)
        _, g_mid = _stereographic_lp_and_tangent_grad(oracle, s, mu, radius)
        v, lj = _spherical_mobius_kick(v, g_mid, (1.0 - 2.0 * lam) * h, d)
        log_jac_total = log_jac_total + lj

        s, v = _spherical_geodesic_drift(s, v, 0.5 * h)
        lp_q, g_tan = _stereographic_lp_and_tangent_grad(oracle, s, mu, radius)
        outer_h = (2.0 * lam * h) if i < (n_steps - 1) else (lam * h)
        v, lj = _spherical_mobius_kick(v, g_tan, outer_h, d)
        log_jac_total = log_jac_total + lj

    # Exact FP64 MH acceptance on S^D!
    extra_valid = torch.isfinite(g_tan).all(dim=-1) & torch.isfinite(log_jac_total) & (s[..., -1] < 1.0 - 1e-6)
    accept, _ = fp64_mh_accept(state_lp_s, lp_q + log_jac_total, extra_valid=extra_valid)
    mask = accept.unsqueeze(-1)
    state_s.copy_(torch.where(mask, s, state_s))
    state_lp_s.copy_(torch.where(accept, lp_q, state_lp_s))
    state_gtan.copy_(torch.where(mask, g_tan, state_gtan))
    acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_stereographic_conformal_mams(
    target: TargetSpec,
    *,
    n_chains: int = 64,
    n_warmup: int = 120,
    n_draws: int = 400,
    n_steps: int = 4,
    init_step_size: float = 0.5,
    radius_scale: float | None = None,
    k_steps_graph: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run H2b Stereographic Conformal MAMS on compact sphere S^D with FreezeGuard + CUDAGraph."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    mu = torch.zeros((1, d), device=dev, dtype=dtype)
    rad_val = float(radius_scale) if radius_scale is not None else math.sqrt(float(d))
    radius = torch.full((1, 1), rad_val, device=dev, dtype=dtype)

    x0 = torch.randn((n_chains, d), device=dev, dtype=dtype) * 1.5
    state_s = stereographic_to_sphere(x0, mu, radius)
    state_lp_s, state_gtan = _stereographic_lp_and_tangent_grad(oracle, state_s, mu, radius)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    t_w0 = time.perf_counter()
    log_eps = math.log(init_step_size)
    for t in range(n_warmup):
        acc_sum.zero_()
        _stereographic_mams_step_inplace(oracle, state_s, state_lp_s, state_gtan, mu, radius, step_size, acc_sum, n_steps=n_steps)
        lr = 0.2 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (float(acc_sum.item()) - 0.80), math.log(2.5)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("h2b_stereographic_mams")
    guard.freeze([mu, radius, step_size])

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _stereographic_mams_step_inplace(oracle, state_s, state_lp_s, state_gtan, mu, radius, step_size, acc_sum, n_steps=n_steps)
            x_cur, _ = stereographic_to_euclidean(state_s, mu, radius)
            replay_draws[slot].copy_(x_cur)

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
    guard.assert_unchanged([mu, radius, step_size])

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_sum.item()) / max(1, n_replays * k_graph),
        telemetry=telemetry,
        extra={"radius": rad_val, "step_size": float(step_size.item())},
    )


# ===========================================================================
# H5 — Block-Causal Coordinate-AR + Independent Multimodal MTM + Cycle vs DR-MH
# ===========================================================================


class AmortizedStudentTMixtureGlobal(nn.Module):
    """Fast amortized K_comp-component Student-t(nu=5) global proposal q_glob(theta | y) for Independent MTM."""

    def __init__(self, dim: int, obs_dim: int, *, n_components: int = 8, hidden: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.n_components = n_components
        if obs_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, n_components * (1 + 2 * dim)),
            )
            self.static_params = None
        else:
            self.net = None
            self.static_params = nn.Parameter(torch.zeros(n_components * (1 + 2 * dim)))

    def get_params(self, y: torch.Tensor | None, batch_size: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k, d = self.n_components, self.dim
        if self.net is not None and y is not None:
            raw = self.net(y)  # [B, K*(1+2D)]
        else:
            assert self.static_params is not None
            raw = self.static_params.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1)
        log_w = F.log_softmax(raw[..., :k], dim=-1)  # [B, K]
        locs = raw[..., k : k + k * d].reshape(batch_size, k, d)
        scales = torch.exp(raw[..., k + k * d :].reshape(batch_size, k, d).clamp(min=-2.5, max=2.5))
        return log_w, locs, scales

    def sample_k(
        self,
        params: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        k_tries: int,
    ) -> torch.Tensor:
        """Draw [B, K_tries, D] independent candidates via Gumbel-max (100% CUDA-Graph safe!)."""
        log_w, locs, scales = params  # [B, C], [B, C, D], [B, C, D]
        b, c, d = locs.shape
        lw_exp = log_w.unsqueeze(1).expand(b, k_tries, c)
        gumbel = -torch.log(-torch.log(torch.rand_like(lw_exp).clamp(min=1e-7, max=1.0 - 1e-7)))
        comp = torch.argmax(lw_exp + gumbel, dim=-1)  # [B, K_tries]
        b_idx = torch.arange(b, device=locs.device).unsqueeze(1).expand(b, k_tries)
        loc_sel = locs[b_idx, comp]  # [B, K_tries, D]
        sc_sel = scales[b_idx, comp]
        return sample_student_t_diag(loc_sel, sc_sel, nu=5.0)

    def log_prob(self, x: torch.Tensor, params: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Exact FP64 log q_glob(x) for x of shape [B, ..., D] -> [B, ...]."""
        log_w, locs, scales = params
        if x.ndim == 2:
            # [B, 1, D] vs [B, C, D]
            comp_lp = student_t_diag_log_prob(x.unsqueeze(1), locs, scales, nu=5.0)
            return torch.logsumexp(log_w.to(torch.float64) + comp_lp, dim=-1)
        # x: [B, K_tries, D] -> [B, K_tries, 1, D] vs [B, 1, C, D]
        comp_lp = student_t_diag_log_prob(x.unsqueeze(2), locs.unsqueeze(1), scales.unsqueeze(1), nu=5.0)
        return torch.logsumexp(log_w.to(torch.float64).unsqueeze(1) + comp_lp, dim=-1)

    def train_mle(
        self,
        theta_bank: torch.Tensor,
        y_bank: torch.Tensor | None,
        *,
        steps: int = 400,
        batch_size: int = 256,
        lr: float = 4e-3,
        seed: int = 0,
    ) -> float:
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        n = theta_bank.shape[0]
        dev = theta_bank.device
        opt = torch.optim.Adam(self.parameters(), lr=lr, capturable=(dev.type == "cuda"))
        params_list = list(self.parameters())
        nu = 5.0
        c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)

        def _train_step() -> None:
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n, (batch_size,), device=dev)
            th = theta_bank[idx]
            yb = y_bank[idx] if y_bank is not None else None
            log_w, locs, scales = self.get_params(yb, batch_size, dev, th.dtype)
            z = (th.unsqueeze(1) - locs) / scales.clamp_min(1e-5)
            comp_lp = (c - torch.log(scales.clamp_min(1e-5)) - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)).sum(dim=-1)
            lq = torch.logsumexp(log_w + comp_lp, dim=-1)
            loss = -lq.mean()
            loss.backward()
            for p in params_list:
                if p.grad is not None:
                    p.grad.clamp_(-5.0, 5.0)
            opt.step()

        run_graphed_train_loop(_train_step, steps, k_steps=25, device=dev)
        return time.perf_counter() - t0


def indep_mtm_step_inplace(
    proposal: AmortizedStudentTMixtureGlobal,
    params: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    k_tries: int,
    acc_sum: torch.Tensor,
) -> None:
    """Exact Independent Multimodal Multiple-Try MH (K oracle evals, NOT 2K-1!).

    Draw y_{1..K} ~ q_glob(. | y) in ONE GPU batch -> w_k = pi(y_k) / q_glob(y_k).
    Select y_J ~ Categorical(w_{1..K}) via Gumbel-max.
    Accept with exact IMTM ratio:
        alpha = min(1, sum_{k=1}^K w_k / (w(x) + sum_{k != J} w_k))
    Satisfies EXACT detailed balance for pi!
    """
    b, d = state_x.shape
    dev = state_x.device
    with torch.no_grad():
        y_cand = proposal.sample_k(params, k_tries)  # [B, K, D]
        lq_cand = proposal.log_prob(y_cand, params)  # [B, K] fp64
        lq_cur = proposal.log_prob(state_x, params)  # [B] fp64

    lp_cand = oracle.log_prob(y_cand.reshape(b * k_tries, d)).view(b, k_tries)
    with torch.no_grad():
        lw_cand = lp_cand.to(torch.float64) - lq_cand
        lw_cand = torch.where(torch.isfinite(lw_cand) & torch.isfinite(lp_cand), lw_cand, torch.full_like(lw_cand, -1e9))
        lw_cur = state_lp.to(torch.float64) - lq_cur

        u_g = torch.rand_like(lw_cand).clamp(min=1e-12, max=1.0 - 1e-12)
        j_sel = torch.argmax(lw_cand - torch.log(-torch.log(u_g)), dim=1)  # [B]
        b_idx = torch.arange(b, device=dev)

        # Numerator: logsumexp(lw_cand)
        log_num = torch.logsumexp(lw_cand, dim=1)
        # Denominator: replace slot J with lw_cur, then logsumexp! (Zero -inf subtraction instability!)
        mask_j = F.one_hot(j_sel, num_classes=k_tries).bool()
        lw_rev_set = torch.where(mask_j, lw_cur.unsqueeze(1), lw_cand)
        log_den = torch.logsumexp(lw_rev_set, dim=1)

        accept, _ = fp64_mh_accept(log_den, log_num)
        y_sel = y_cand[b_idx, j_sel]
        lp_sel = lp_cand[b_idx, j_sel]
        state_x.copy_(torch.where(accept.unsqueeze(-1), y_sel, state_x))
        state_lp.copy_(torch.where(accept, lp_sel, state_lp))
        acc_sum.add_(accept.to(acc_sum.dtype).mean())


def run_indep_mtm_cycle(
    proposal: AmortizedStudentTMixtureGlobal,
    target: TargetSpec,
    *,
    y_obs: torch.Tensor | None = None,
    k_tries: int = 8,
    local_steps: int = 2,
    n_chains: int = 64,
    n_burnin: int = 30,
    n_draws: int = 400,
    local_step_size: float = 0.25,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run H5 Independent Multimodal MTM + Local Barker Deterministic Cycle inside CUDAGraphStepRunner."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    proposal = proposal.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h5_indep_mtm_cycle")
    frozen = list(proposal.parameters()) + list(proposal.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    with torch.no_grad():
        y_b = y_obs.to(device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous() if y_obs is not None else None
        params = proposal.get_params(y_b, n_chains, dev, dtype)
        state_x = proposal.sample_k(params, 1).squeeze(1)

    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(local_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    mtm_acc = torch.zeros((), device=dev, dtype=dtype)
    loc_acc = torch.zeros((), device=dev, dtype=dtype)

    def _cycle() -> None:
        indep_mtm_step_inplace(proposal, params, oracle, state_x, state_lp, k_tries, mtm_acc)
        if local_steps > 0:
            lp_r, g_r = oracle.log_prob_and_grad(state_x)
            state_lp.copy_(lp_r)
            state_grad.copy_(g_r)
            for _ in range(local_steps):
                _barker_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, loc_acc)

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        _cycle()
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _cycle()
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    mtm_acc.zero_()
    loc_acc.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total = max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(mtm_acc.item()) / total,
        telemetry=telemetry,
        extra={"k_tries": k_tries, "local_steps": local_steps, "local_acc": float(loc_acc.item()) / max(1, total * max(1, local_steps))},
    )


class BlockCausalARProposal(nn.Module):
    """Block-Causal Coordinate-AR proposal over blocks of size b (Gibbs-within-MH block factorization).

    Note: A full sweep iterates sequentially over all `n_blocks` blocks (`~2*D` conditional passes per sweep);
    varying `block_size` tests block conditional factorization (e.g. b=4, 8 vs full b=D).
    """

    def __init__(self, dim: int, obs_dim: int, *, block_size: int = 4, n_mix: int = 4, hidden: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.block_size = min(block_size, dim)
        self.n_mix = n_mix
        self.n_blocks = int(math.ceil(dim / self.block_size))
        # Per-block causal masked MLP: takes masked theta [D] + mask [D] + y [obs_dim] -> [b, 3 * n_mix]
        in_dim = 2 * dim + obs_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim * 3 * n_mix),
        )

    def _cond_1d_params(self, theta_masked: torch.Tensor, vis_mask: torch.Tensor, y: torch.Tensor | None, coord: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.obs_dim > 0 and y is None:
            raise ValueError(f"BlockCausalARProposal(obs_dim={self.obs_dim}) requires observation `y`.")
        if self.obs_dim == 0 and y is not None:
            raise ValueError("BlockCausalARProposal(obs_dim=0) does not accept observation `y`.")
        parts = [theta_masked, vis_mask]
        if y is not None and self.obs_dim > 0:
            parts.append(y)
        raw = self.net(torch.cat(parts, dim=-1)).view(theta_masked.shape[0], self.dim, 3 * self.n_mix)
        c_raw = raw[:, coord, :]  # [B, 3*K]
        k = self.n_mix
        log_w = F.log_softmax(c_raw[:, :k], dim=-1)
        loc = c_raw[:, k : 2 * k]
        scale = torch.exp(c_raw[:, 2 * k :].clamp(min=-2.5, max=2.5))
        return log_w, loc, scale

    def sample_and_log_q_block(
        self, theta: torch.Tensor, y: torch.Tensor | None, block_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propose new block values theta'_B and compute BOTH forward & reverse exact FP64 log-densities!"""
        b_size = theta.shape[0]
        dev, dt = theta.device, theta.dtype
        start = block_idx * self.block_size
        end = min(self.dim, start + self.block_size)

        # Base visible mask: everything OUTSIDE the block B is visible (=1)
        vis_base = torch.ones((b_size, self.dim), device=dev, dtype=dt)
        vis_base[:, start:end] = 0.0

        # Forward autoregressive sampling across j = start .. end-1 (<= 8 tiny steps)
        theta_prop = theta.clone()
        cur_vis = vis_base.clone()
        log_q_fwd = torch.zeros(b_size, device=dev, dtype=torch.float64)
        log_q_bwd = torch.zeros(b_size, device=dev, dtype=torch.float64)

        for j in range(start, end):
            # Forward conditional given theta_{-B} and already-sampled theta'_{start:j}
            lw_f, loc_f, sc_f = self._cond_1d_params(theta_prop * cur_vis, cur_vis, y, j)
            gumbel = -torch.log(-torch.log(torch.rand_like(lw_f).clamp(min=1e-7, max=1.0 - 1e-7)))
            k_sel = torch.argmax(lw_f + gumbel, dim=-1)
            b_idx = torch.arange(b_size, device=dev)
            val_new = sample_student_t_diag(loc_f[b_idx, k_sel].unsqueeze(-1), sc_f[b_idx, k_sel].unsqueeze(-1), nu=5.0).squeeze(-1)
            theta_prop[:, j] = val_new
            # Exact FP64 1D mixture log-density for forward draw
            lp_f = student_t_diag_log_prob(val_new.unsqueeze(-1).unsqueeze(-1), loc_f.unsqueeze(-1), sc_f.unsqueeze(-1), nu=5.0)
            log_q_fwd = log_q_fwd + torch.logsumexp(lw_f.to(torch.float64) + lp_f, dim=-1)

            # Reverse conditional given theta_{-B} and original theta_{start:j}
            lw_b, loc_b, sc_b = self._cond_1d_params(theta * cur_vis, cur_vis, y, j)
            val_old = theta[:, j]
            lp_b = student_t_diag_log_prob(val_old.unsqueeze(-1).unsqueeze(-1), loc_b.unsqueeze(-1), sc_b.unsqueeze(-1), nu=5.0)
            log_q_bwd = log_q_bwd + torch.logsumexp(lw_b.to(torch.float64) + lp_b, dim=-1)

            cur_vis[:, j] = 1.0

        return theta_prop, log_q_fwd, log_q_bwd

    def train_mle(
        self,
        theta_bank: torch.Tensor,
        y_bank: torch.Tensor | None,
        *,
        steps: int = 350,
        batch_size: int = 256,
        lr: float = 4e-3,
        seed: int = 0,
    ) -> float:
        """Train block-causal conditional conditionals via random block-masking MLE."""
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        n = theta_bank.shape[0]
        dev = theta_bank.device
        nu = 5.0
        c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n, (batch_size,), device=dev)
            th = theta_bank[idx]
            yb = y_bank[idx] if y_bank is not None else None
            blk = step % self.n_blocks
            start = blk * self.block_size
            end = min(self.dim, start + self.block_size)

            vis = torch.ones_like(th)
            vis[:, start:end] = 0.0
            loss = torch.zeros((), device=dev, dtype=th.dtype)
            for j in range(start, end):
                lw, loc, sc = self._cond_1d_params(th * vis, vis, yb, j)
                z = (th[:, j : j + 1] - loc) / sc.clamp_min(1e-5)
                comp_lp = c_t - torch.log(sc.clamp_min(1e-5)) - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
                loss = loss - torch.logsumexp(lw + comp_lp, dim=-1).mean()
                vis = vis.clone()
                vis[:, j] = 1.0
            (loss / float(max(1, end - start))).backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
            opt.step()
        return time.perf_counter() - t0


def run_block_causal_ar(
    ar_net: BlockCausalARProposal,
    target: TargetSpec,
    *,
    y_obs: torch.Tensor | None = None,
    n_chains: int = 64,
    n_burnin: int = 20,
    n_draws: int = 240,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run H5b Block-Causal Coordinate-AR MH sweeps across all blocks inside CUDAGraphStepRunner."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ar_net = ar_net.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h5_block_causal_ar")
    frozen = list(ar_net.parameters()) + list(ar_net.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    y_b = y_obs.to(device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous() if y_obs is not None else None
    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 1.5
    state_lp = oracle.log_prob(state_x)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    def _one_full_sweep() -> None:
        for blk in range(ar_net.n_blocks):
            with torch.no_grad():
                xp, lqf, lqb = ar_net.sample_and_log_q_block(state_x, y_b, blk)
            lpp = oracle.log_prob(xp)
            with torch.no_grad():
                acc, _ = fp64_mh_accept(state_lp, lpp, lqf, lqb)
                state_x.copy_(torch.where(acc.unsqueeze(-1), xp, state_x))
                state_lp.copy_(torch.where(acc, lpp, state_lp))
                acc_sum.add_(acc.to(dtype).mean())

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        _one_full_sweep()
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _one_full_sweep()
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
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_sum.item()) / max(1, n_replays * k_graph * ar_net.n_blocks),
        telemetry=telemetry,
        extra={"block_size": ar_net.block_size, "n_blocks": ar_net.n_blocks},
    )


def dr_mh_2stage_step_inplace(
    proposal: AmortizedStudentTMixtureGlobal,
    params: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    oracle: CountedOracle,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    local_std: float,
    acc1_sum: torch.Tensor,
    acc2_sum: torch.Tensor,
) -> None:
    """Exact 2-Stage Masked Delayed-Rejection MH (Mira 2001): Stage 1 Global Flow -> Stage 2 Symmetric Local RW.

    100% static shapes, torch.where only (zero branch divergence), FP64 exact acceptance ratios:
      alpha_1(x -> y1) = min(1, (pi(y1)/q1(y1)) / (pi(x)/q1(x)))
      alpha_2(x -> y2 | y1) = min(1, [pi(y2) * (1 - alpha_1(y2 -> y1))] / [pi(x) * (1 - alpha_1(x -> y1))])
    """
    with torch.no_grad():
        y1 = proposal.sample_k(params, 1).squeeze(1)  # [B, D]
        lq1_y1 = proposal.log_prob(y1, params)  # [B] fp64
        lq1_x = proposal.log_prob(state_x, params)  # [B] fp64
        y2 = state_x + local_std * torch.randn_like(state_x)
        lq1_y2 = proposal.log_prob(y2, params)  # [B] fp64

    lp_y1 = oracle.log_prob(y1)
    lp_y2 = oracle.log_prob(y2)

    with torch.no_grad():
        lw_x = state_lp.to(torch.float64) - lq1_x
        lw_y1 = lp_y1.to(torch.float64) - lq1_y1
        lw_y2 = lp_y2.to(torch.float64) - lq1_y2

        # Stage 1 exact IMH accept
        log_a1_xy1 = (lw_y1 - lw_x).clamp(max=0.0)
        log_a1_xy1 = torch.where(torch.isfinite(log_a1_xy1) & torch.isfinite(lp_y1), log_a1_xy1, torch.full_like(log_a1_xy1, -1e9))
        u1 = torch.log(torch.rand_like(log_a1_xy1).clamp_min(1e-15))
        acc1 = u1 < log_a1_xy1

        # Stage 2 exact Mira (2001) ratio using 1 - alpha_1(y2 -> y1) and 1 - alpha_1(x -> y1)
        a1_xy1 = torch.exp(log_a1_xy1)
        log_a1_y2y1 = (lw_y1 - lw_y2).clamp(max=0.0)
        a1_y2y1 = torch.exp(torch.where(torch.isfinite(log_a1_y2y1), log_a1_y2y1, torch.full_like(log_a1_y2y1, -1e9)))

        # Only meaningful when ~acc1 (so a1_xy1 < 1 strictly); clamp for numerical safety when acc1 is True
        one_m_x = (1.0 - a1_xy1).clamp_min(1e-15)
        one_m_y2 = (1.0 - a1_y2y1).clamp_min(0.0)
        log_num2 = lp_y2.to(torch.float64) + torch.log(one_m_y2.clamp_min(1e-300))
        log_den2 = state_lp.to(torch.float64) + torch.log(one_m_x)
        log_a2 = torch.where(one_m_y2 > 0.0, log_num2 - log_den2, torch.full_like(log_num2, -1e9))
        valid2 = torch.isfinite(log_a2) & torch.isfinite(lp_y2)
        log_a2 = torch.where(valid2, log_a2, torch.full_like(log_a2, -1e9))
        u2 = torch.log(torch.rand_like(log_a2).clamp_min(1e-15))
        acc2 = (~acc1) & (u2 < log_a2)

        new_x = torch.where(acc1.unsqueeze(-1), y1, torch.where(acc2.unsqueeze(-1), y2, state_x))
        new_lp = torch.where(acc1, lp_y1, torch.where(acc2, lp_y2, state_lp))
        state_x.copy_(new_x)
        state_lp.copy_(new_lp)
        acc1_sum.add_(acc1.to(acc1_sum.dtype).mean())
        acc2_sum.add_(acc2.to(acc2_sum.dtype).mean())


def run_dr_mh_ablation(
    proposal: AmortizedStudentTMixtureGlobal,
    target: TargetSpec,
    *,
    y_obs: torch.Tensor | None = None,
    local_std: float = 0.4,
    n_chains: int = 64,
    n_burnin: int = 30,
    n_draws: int = 240,
    k_steps_graph: int = 15,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Run H5c 2-Stage Masked Delayed-Rejection MH inside CUDAGraphStepRunner (vs Deterministic Cycle)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    proposal = proposal.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("h5_dr_mh_2stage")
    frozen = list(proposal.parameters()) + list(proposal.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    with torch.no_grad():
        y_b = y_obs.to(device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous() if y_obs is not None else None
        params = proposal.get_params(y_b, n_chains, dev, dtype)
        state_x = proposal.sample_k(params, 1).squeeze(1)

    state_lp = oracle.log_prob(state_x)
    acc1_sum = torch.zeros((), device=dev, dtype=dtype)
    acc2_sum = torch.zeros((), device=dev, dtype=dtype)

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        dr_mh_2stage_step_inplace(proposal, params, oracle, state_x, state_lp, local_std, acc1_sum, acc2_sum)
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            dr_mh_2stage_step_inplace(proposal, params, oracle, state_x, state_lp, local_std, acc1_sum, acc2_sum)
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    ev0, gr0 = oracle._eval_calls.clone(), oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(ev0)
    oracle._grad_calls.copy_(gr0)
    acc1_sum.zero_()
    acc2_sum.zero_()

    draws_host = np.empty((n_replays * k_graph, n_chains, d), dtype=np.float32)

    def _collect(r: int) -> None:
        draws_host[r * k_graph : (r + 1) * k_graph] = replay_draws.detach().cpu().numpy()

    telemetry = runner.run_replays(n_replays, on_replay_done=_collect)
    guard.assert_unchanged(frozen)

    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    total = max(1, n_replays * k_graph)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=telemetry.wall_s,
        accept_rate=(float(acc1_sum.item()) + float(acc2_sum.item())) / total,
        telemetry=telemetry,
        extra={"acc1_rate": float(acc1_sum.item()) / total, "acc2_rate": float(acc2_sum.item()) / total},
    )


def run_local_balanced_mtm(
    target: TargetSpec,
    *,
    k_tries: int = 8,
    n_chains: int = 16,
    n_warmup: int = 150,
    n_draws: int = 240,
    init_step_size: float = 0.25,
    k_steps_graph: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """Honest Local Locally-Balanced MTM (Liu 2000 + Gagnon-Maire-Zanella sqrt balancing) for Pozza-Zanella control.

    Proposes y_{1..K} ~ N(x, eps^2 diag(s^2)), weights w_k = sqrt(pi(y_k)/pi(x)), selects y_J,
    draws K-1 reverse points x*_{1..K-1} ~ N(y_J, eps^2 diag(s^2)) with x*_K = x, accepts via exact MTM ratio.
    Costs 2K - 1 oracle evals per step -> directly tests Pozza & Zanella (2025) O(log K) vs O(K) parallel chains!
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    state_x = torch.randn((n_chains, d), device=dev, dtype=dtype) * 1.5
    state_lp = oracle.log_prob(state_x)
    step_size = torch.tensor(init_step_size, device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)

    def _step() -> None:
        sig = step_size * scale  # [1, D]
        y_cand = state_x.unsqueeze(1) + torch.randn((n_chains, k_tries, d), device=dev, dtype=dtype) * sig.unsqueeze(1)
        lp_y = oracle.log_prob(y_cand.reshape(n_chains * k_tries, d)).view(n_chains, k_tries)
        # Locally balanced sqrt weights: log w_k = 0.5 * (lp_y_k - lp_x)
        lw_fwd = 0.5 * (lp_y.to(torch.float64) - state_lp.to(torch.float64).unsqueeze(1))
        lw_fwd = torch.where(torch.isfinite(lw_fwd) & torch.isfinite(lp_y), lw_fwd, torch.full_like(lw_fwd, -1e9))

        u_g = torch.rand_like(lw_fwd).clamp(min=1e-12, max=1.0 - 1e-12)
        j_sel = torch.argmax(lw_fwd - torch.log(-torch.log(u_g)), dim=1)
        b_idx = torch.arange(n_chains, device=dev)
        y_sel = y_cand[b_idx, j_sel]
        lp_sel = lp_y[b_idx, j_sel]

        # Draw K-1 reverse reference points around y_sel
        if k_tries > 1:
            x_rev = y_sel.unsqueeze(1) + torch.randn((n_chains, k_tries - 1, d), device=dev, dtype=dtype) * sig.unsqueeze(1)
            lp_rev = oracle.log_prob(x_rev.reshape(n_chains * (k_tries - 1), d)).view(n_chains, k_tries - 1)
            lp_rev_all = torch.cat([lp_rev, state_lp.unsqueeze(1)], dim=1)
        else:
            lp_rev_all = state_lp.unsqueeze(1)
        lw_bwd = 0.5 * (lp_rev_all.to(torch.float64) - lp_sel.to(torch.float64).unsqueeze(1))
        lw_bwd = torch.where(torch.isfinite(lw_bwd) & torch.isfinite(lp_rev_all), lw_bwd, torch.full_like(lw_bwd, -1e9))

        # Exact MTM acceptance for locally-balanced h(t)=sqrt(t):
        # alpha = min(1, [pi(y_J) * h(pi(x)/pi(y_J)) / sum_r h(pi(x*_r)/pi(y_J))] / [pi(x) * h(pi(y_J)/pi(x)) / sum_k h(pi(y_k)/pi(x))])
        # Note pi(y_J)*sqrt(pi(x)/pi(y_J)) == sqrt(pi(x)*pi(y_J)) == pi(x)*sqrt(pi(y_J)/pi(x)) -> CANCELS IDENTICALLY!
        # So log alpha = logsumexp(lw_fwd) - logsumexp(lw_bwd) !!
        log_num = torch.logsumexp(lw_fwd, dim=1)
        log_den = torch.logsumexp(lw_bwd, dim=1)
        accept, _ = fp64_mh_accept(log_den, log_num, extra_valid=torch.isfinite(lp_sel))
        state_x.copy_(torch.where(accept.unsqueeze(-1), y_sel, state_x))
        state_lp.copy_(torch.where(accept, lp_sel, state_lp))
        acc_sum.add_(accept.to(dtype).mean())

    t_w0 = time.perf_counter()
    log_eps = math.log(init_step_size)
    warm_buf = []
    for t in range(n_warmup):
        acc_sum.zero_()
        _step()
        lr = 0.15 / ((t + 10.0) ** 0.6)
        log_eps = max(min(log_eps + lr * (float(acc_sum.item()) - 0.50), math.log(5.0)), math.log(1e-4))
        step_size.fill_(math.exp(log_eps))
        if t >= n_warmup // 3:
            warm_buf.append(state_x.detach().clone())
    if len(warm_buf) > 10:
        scale.copy_(torch.cat(warm_buf, dim=0).std(dim=0, keepdim=True).clamp(min=0.05, max=20.0))
    warmup_s = time.perf_counter() - t_w0

    guard = FreezeGuard("h5_local_balanced_mtm")
    guard.freeze([step_size, scale])

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _step()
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
    guard.assert_unchanged([step_size, scale])
    chains = np.transpose(draws_host[:n_draws], (1, 0, 2)).astype(np.float64)
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=0.0,
        warmup_s=warmup_s,
        sample_s=telemetry.wall_s,
        accept_rate=float(acc_sum.item()) / max(1, n_replays * k_graph),
        telemetry=telemetry,
        extra={"k_tries": k_tries},
    )


# ===========================================================================
# H6 — Exact-Divergence Rank-r Potential NETS + SCLD Online Annealed SMC
# ===========================================================================


class ExactDivPotentialNet(nn.Module):
    """Structured rank-r + separable potential phi_t(x) with O(rD) EXACT closed-form grad & Laplacian!

    phi_t(x) = sum_{j=1}^r c_j(t) log cosh(a_j(t)^T x + b_j(t))
             + sum_{i=1}^D d_i(t) log cosh(s_i(t) x_i + e_i(t))
    ZERO Hutchinson trace variance, ZERO O(D) autodiff trace loops!
    """

    def __init__(self, dim: int, *, rank: int = 16, time_hidden: int = 32) -> None:
        super().__init__()
        self.dim = dim
        self.rank = rank
        out_dim = rank * (dim + 2) + dim * 3
        self.time_net = nn.Sequential(
            nn.Linear(4, time_hidden),
            nn.SiLU(),
            nn.Linear(time_hidden, time_hidden),
            nn.SiLU(),
            nn.Linear(time_hidden, out_dim),
        )
        # Initialize near zero so step-0 control drift is identically 0 (exact baseline Jarzynski bridge!)
        nn.init.zeros_(self.time_net[-1].weight)
        nn.init.zeros_(self.time_net[-1].bias)
        # Fixed random projection anchors so A(t) spans rich directions from step 1
        self.register_buffer("a_base", torch.randn(rank, dim) * (0.3 / math.sqrt(dim)))

    def _time_params(self, t_scalar: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feats = torch.stack([t_scalar, t_scalar * t_scalar, torch.sin(math.pi * t_scalar), torch.cos(math.pi * t_scalar)])
        raw = self.time_net(feats)
        r, d = self.rank, self.dim
        i0 = r * d
        a = self.a_base + 0.5 * raw[:i0].view(r, d)
        b = raw[i0 : i0 + r]
        c = 0.5 * torch.tanh(raw[i0 + r : i0 + 2 * r])
        rem = raw[i0 + 2 * r :].view(3, d)
        s = 0.5 + 0.5 * torch.tanh(rem[0])
        e = rem[1]
        d_w = 0.5 * torch.tanh(rem[2])
        return a, b, c, s, e, d_w

    def phi_grad_laplacian(self, x: torch.Tensor, t_scalar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact (phi(x) [B], grad phi(x) [B, D], Laplacian Delta phi(x) [B]) in O(rD)!"""
        a, b, c, s, e, d_w = self._time_params(t_scalar)
        # Ridge branch: z = x A^T + b  [B, r]
        z = x @ a.T + b
        # Stable log cosh(z) = |z| + log1p(exp(-2|z|)) - log 2
        abs_z = z.abs()
        lc_z = abs_z + torch.log1p(torch.exp(-2.0 * abs_z)) - math.log(2.0)
        th_z = torch.tanh(z)
        sech2_z = 1.0 - th_z * th_z
        a_norm2 = (a * a).sum(dim=-1)  # [r]

        # Separable branch: u = s * x + e  [B, D]
        u = x * s + e
        abs_u = u.abs()
        lc_u = abs_u + torch.log1p(torch.exp(-2.0 * abs_u)) - math.log(2.0)
        th_u = torch.tanh(u)
        sech2_u = 1.0 - th_u * th_u

        phi = (lc_z * c).sum(dim=-1) + (lc_u * d_w).sum(dim=-1)
        grad = (th_z * c) @ a + (th_u * d_w * s)
        lap = (sech2_z * (c * a_norm2)).sum(dim=-1) + (sech2_u * (d_w * s * s)).sum(dim=-1)
        return phi, grad, lap


def run_nets_scld_online(
    target: TargetSpec,
    *,
    n_particles: int = 256,
    n_steps: int = 32,
    dt_step: float = 0.08,
    ref_scale: float = 4.0,
    train_iters: int = 40,
    lr: float = 1e-2,
    ess_resample_thresh: float = 0.5,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[SamplerOutput, float]:
    """Run H6 Online SCLD Off-Policy Log-Variance + Exact Discrete Radon-Nikodym SMC Bridge.

    Uses ExactDivPotentialNet's conservative gradient drift u = grad phi_t trained by off-policy
    SCLD log-variance minimization (closed-form Laplacian is verified in unit tests for future
    PDE-residual extensions). Returns (SamplerOutput with honest ALL-IN train_s, unbiased log_z_hat).
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    pot_net = ExactDivPotentialNet(d, rank=min(16, max(4, d // 2))).to(device=dev, dtype=dtype)
    inv_ref_var = 1.0 / (ref_scale * ref_scale)
    log_z0 = 0.0
    log_norm_ref = -0.5 * d * math.log(2.0 * math.pi * ref_scale * ref_scale)

    betas = torch.linspace(0.0, 1.0, n_steps + 1, device=dev, dtype=dtype) ** 2.5

    def _ref_lp_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lp = -0.5 * inv_ref_var * (x * x).sum(dim=-1) + log_norm_ref
        g = -inv_ref_var * x
        return lp, g

    def _rollout_bridge(n_p: int, collect_cache: bool = False) -> tuple[torch.Tensor, torch.Tensor, float, list]:
        x = torch.randn((n_p, d), device=dev, dtype=dtype) * ref_scale
        log_w = torch.zeros(n_p, device=dev, dtype=torch.float64)
        log_z_acc = 0.0
        cache_traj = []

        lp_pi, g_pi = oracle.log_prob_and_grad(x)
        lp_0, g_0 = _ref_lp_grad(x)

        for k in range(n_steps):
            b0, b1 = betas[k], betas[k + 1]
            t_mid = 0.5 * (b0 + b1)
            # Annealed score s_k = (1-b0) g_0 + b0 g_pi
            s_cur = ((1.0 - b0) * g_0 + b0 * g_pi).clamp(-200.0, 200.0)
            with torch.no_grad():
                _, u_ctrl, _ = pot_net.phi_grad_laplacian(x, t_mid)
                u_ctrl = u_ctrl.clamp(-30.0, 30.0)

            mean_fwd = x + dt_step * (s_cur + u_ctrl)
            std_em = math.sqrt(2.0 * dt_step)
            x_next = mean_fwd + std_em * torch.randn_like(x)

            lp_pi_n, g_pi_n = oracle.log_prob_and_grad(x_next)
            lp_0_n, g_0_n = _ref_lp_grad(x_next)
            s_next = ((1.0 - b1) * g_0_n + b1 * g_pi_n).clamp(-200.0, 200.0)
            with torch.no_grad():
                _, u_ctrl_n, _ = pot_net.phi_grad_laplacian(x_next, t_mid)
                u_ctrl_n = u_ctrl_n.clamp(-30.0, 30.0)
            mean_bwd = x_next + dt_step * (s_next - u_ctrl_n)

            # Exact discrete Radon-Nikodym incremental weight (Unbiased Z for ANY u_ctrl!)
            lp_cur_ann = (1.0 - b0) * lp_0.to(torch.float64) + b0 * lp_pi.to(torch.float64)
            lp_nxt_ann = (1.0 - b1) * lp_0_n.to(torch.float64) + b1 * lp_pi_n.to(torch.float64)
            lq_fwd = -0.5 * (((x_next.to(torch.float64) - mean_fwd.to(torch.float64)) / std_em) ** 2).sum(dim=-1)
            lq_bwd = -0.5 * (((x.to(torch.float64) - mean_bwd.to(torch.float64)) / std_em) ** 2).sum(dim=-1)
            inc = (lp_nxt_ann - lp_cur_ann) + (lq_bwd - lq_fwd)
            inc = torch.where(torch.isfinite(inc), inc, torch.full_like(inc, -1e9))
            log_w = log_w + inc

            if collect_cache:
                cache_traj.append((x.detach().clone(), x_next.detach().clone(), s_cur.detach().clone(), s_next.detach().clone(), t_mid.detach().clone(), (lp_nxt_ann - lp_cur_ann).detach().clone()))

            x, lp_pi, g_pi, lp_0, g_0 = x_next, lp_pi_n, g_pi_n, lp_0_n, g_0_n

            # Adaptive ESS SMC resampling (preserves exact unbiased log Z!)
            lw_norm = log_w - torch.logsumexp(log_w, dim=0)
            ess = float(1.0 / torch.sum(torch.exp(2.0 * lw_norm)).item())
            if ess < ess_resample_thresh * n_p and k < n_steps - 1:
                log_z_acc += float((torch.logsumexp(log_w, dim=0) - math.log(float(n_p))).item())
                probs = torch.exp(lw_norm)
                idx = torch.multinomial(probs, num_samples=n_p, replacement=True)
                x = x[idx]
                lp_pi, g_pi = lp_pi[idx], g_pi[idx]
                lp_0, g_0 = lp_0[idx], g_0[idx]
                log_w.zero_()

        log_z_acc += float((torch.logsumexp(log_w, dim=0) - math.log(float(n_p))).item())
        return x, log_w, log_z_acc + log_z0, cache_traj

    # --- Online Training (ALL-IN wall-clock counted in train_s!) ---
    t_tr0 = time.perf_counter()
    _, _, _, traj = _rollout_bridge(max(64, n_particles // 2), collect_cache=True)
    opt = torch.optim.Adam(pot_net.parameters(), lr=lr)
    std_em = math.sqrt(2.0 * dt_step)
    for _ in range(train_iters):
        opt.zero_grad(set_to_none=True)
        # Off-policy SCLD Log-Variance loss on cached bridge transitions (ZERO extra target evals!)
        total_var = torch.zeros((), device=dev, dtype=dtype)
        for x_c, x_n, s_c, s_n, t_m, d_lp in traj:
            _, u_c, _ = pot_net.phi_grad_laplacian(x_c, t_m)
            _, u_n, _ = pot_net.phi_grad_laplacian(x_n, t_m)
            mf = x_c + dt_step * (s_c + u_c)
            mb = x_n + dt_step * (s_n - u_n)
            lqf = -0.5 * (((x_n - mf) / std_em) ** 2).sum(dim=-1)
            lqb = -0.5 * (((x_c - mb) / std_em) ** 2).sum(dim=-1)
            inc = d_lp.to(dtype) + (lqb - lqf)
            total_var = total_var + inc.var(unbiased=False)
        loss = total_var / float(len(traj))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pot_net.parameters(), 5.0)
        opt.step()
    train_s = time.perf_counter() - t_tr0

    # --- Hard FreezeGuard -> Independent Exact Evaluation Pass ---
    guard = FreezeGuard("h6_nets_scld_eval")
    frozen = list(pot_net.parameters()) + list(pot_net.buffers())
    guard.freeze(frozen)

    t_s0 = time.perf_counter()
    # Run 4 independent SMC bridges (each with n_particles // 2 particles) for honest split-Rhat & low-var log Z!
    n_chains_out = 4
    n_per_chain = max(128, n_particles // 2)
    chain_list = []
    log_zs = []
    for _ in range(n_chains_out):
        x_end, lw_end, lz, _ = _rollout_bridge(n_per_chain, collect_cache=False)
        log_zs.append(lz)
        probs = torch.exp(lw_end - torch.logsumexp(lw_end, dim=0))
        idx = torch.multinomial(probs, num_samples=n_per_chain, replacement=True)
        chain_list.append(x_end[idx].detach().cpu().numpy().astype(np.float64))
    sample_s = time.perf_counter() - t_s0
    guard.assert_unchanged(frozen)

    chains = np.stack(chain_list, axis=0)  # (4, n_per_chain, D)
    lz_arr = np.asarray(log_zs, dtype=np.float64)
    m_lz = float(np.max(lz_arr))
    log_z_hat = float(m_lz + math.log(float(np.mean(np.exp(lz_arr - m_lz)))))
    out = SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=0.0,
        sample_s=sample_s,
        extra={"log_z_hat": log_z_hat, "log_z_std": float(np.std(log_zs)), "n_steps": n_steps},
    )
    return out, log_z_hat
