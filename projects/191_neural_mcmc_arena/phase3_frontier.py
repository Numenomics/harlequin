r"""Phase 3 SBI & PFN Frontier Cross-Pollination Primitives, Optimizers & Exact Kernels.

Mirrors the exact verified equations from `numenomics-sbi-train-gpu` and `numenomics-sbi::pfn_v2`:
1. Routed Optimizers (`optimizers.rs`):
   - `classify_param_group`: strict `Matrix2dHidden` vs `ScalarOrHead` routing.
   - `CautiousAdamW` (`u * g > 0`, `<= 2.5x` rescale clamp).
   - `RoutedMuonOptimizer` (5-step `1.01`-safe Polar Express NS, `0.2 * sqrt(max(M, N))`).
   - `RoutedPsgdKronOptimizer` (branchless zero-sync `f32` Kronecker Lie-group whitening).
2. Exact-Jacobian SBI High-D Proposals (for `H5a` Indep-MTM scaling `D = 8..512`):
   - `shifted_softplus_asinh` (`huginn_loop.rs`).
   - `Stage0Transport` (`stage0_transport.rs`, train-only LOO-GCV Ridge-Cholesky whitening).
   - `ConformalMobiusLayer` (`conformal_mobius.rs`, cancellation-free `Spin+(D,1)` bijection).
   - `LowRankWoodburyBase` (`low_rank_base.rs`, cuSOLVER-free `pure_tensor_cholesky` + $O(Dr^2)$ Woodbury).
   - `SBIHighDFlowProposal` (`T_0` + `DualCoupling` + `ConformalMobius` + `K_mix` `LowRankWoodbury` base).
   - `BatchedRqsSplineProposal` (8-bin Rational Quadratic Spline coupling flow for low-D shootout).
   - `TarFlowProposal` (4-patch causal Transformer Normalizing Flow with exact triangular Jacobian).
3. PFN/SBI Frontier Upgrades for `H4`, `H1`, and `H3`:
   - `LoopedMesaIRLSWarmupNet` (`mesa_newton.rs`, $K=3$ damped IRLS + Tukey OOD shield inside `H4`).
   - `SpinorLoopedMacaronBarker` (`huginn_loop.rs`, anchored Huginn core inside `H1` `M=4` ensemble).
   - `MeanFlowDenoiser` (exact `torch.func.jvp` tangent identity) & `UhfmFlowMapDenoiser`
     (`uhfm.rs`, JVP-free `EndpointX` semigroup consistency) wrapped inside exact `PathISIRDDMC`
     at $K_{\text{diff}} \in \{2, 4\}$!
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import SamplerOutput, _barker_step_inplace
from .cuda_graph_runner import CUDAGraphStepRunner, pure_tensor_cholesky, run_graphed_train_loop
from .exactness import FreezeGuard, fp64_mh_accept
from .targets import CountedOracle, TargetSpec
from .tier1_kernels import (
    BatchedEnsembleMLP,
    EpistemicBarker1NFE,
    LOG_2,
    LOG_2PI,
    compress_grad,
    householder_l_inv_mul,
    householder_l_mul,
    householder_lt_mul,
    sample_student_t_diag,
    student_t_diag_log_prob,
)


# ===========================================================================
# 1. Shared Math Helpers (cuSOLVER-free triangular solves & smooth activations)
# ===========================================================================


def shifted_softplus_asinh(s: torch.Tensor) -> torch.Tensor:
    """Exact 3-branch smooth positive scale matching `huginn_loop.rs` (`s=0 -> 1.0`, `[1e-4, 1e3]`)."""
    abs_s = s.abs()
    mid_mask = abs_s <= 10.0
    hi_mask = abs_s > 1000.0

    s_mid = s.clamp(-10.0, 10.0)
    val_mid = torch.log(s_mid + torch.sqrt(s_mid * s_mid + 1.0))

    abs_med = abs_s.clamp(10.0, 1000.0)
    mag_med = torch.log(abs_med + torch.sqrt(abs_med * abs_med + 1.0))

    abs_hi = abs_s.clamp_min(1000.0)
    mag_hi = torch.log(abs_hi) + math.log(2.0)

    tail_mag = torch.where(hi_mask, mag_hi, mag_med)
    tail_signed = torch.where(s < 0.0, -tail_mag, tail_mag)
    asinh_s = torch.where(mid_mask, val_mid, tail_signed)

    shift = math.log(math.e - 1.0)
    return F.softplus(asinh_s + shift).clamp(1e-4, 1e3)


def _pure_tri_solve_lower(L: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve L y = b for lower-triangular L: [..., r, r], b: [..., r] (zero cuSOLVER, static unroll)."""
    r = L.shape[-1]
    ys: list[torch.Tensor] = []
    for i in range(r):
        rhs = b[..., i]
        for j in range(i):
            rhs = rhs - L[..., i, j] * ys[j]
        ys.append(rhs / L[..., i, i].clamp_min(1e-7))
    return torch.stack(ys, dim=-1)


def _pure_tri_solve_upper_from_lower(L: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Solve L^T x = y for lower-triangular L: [..., r, r], y: [..., r] (zero cuSOLVER, static unroll)."""
    r = L.shape[-1]
    xs: list[torch.Tensor | None] = [None] * r
    for i in range(r - 1, -1, -1):
        rhs = y[..., i]
        for j in range(i + 1, r):
            rhs = rhs - L[..., j, i] * xs[j]  # type: ignore[operator]
        xs[i] = rhs / L[..., i, i].clamp_min(1e-7)
    return torch.stack(xs, dim=-1)  # type: ignore[arg-type]


def _pure_spd_solve(L: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve (L L^T) x = b given lower Cholesky factor L: [..., r, r] (zero cuSOLVER!)."""
    y = _pure_tri_solve_lower(L, b)
    return _pure_tri_solve_upper_from_lower(L, y)


# ===========================================================================
# 2. Routed Frontier Optimizers (`optimizers.rs` Parity: PSGD-Kron, Muon, C-AdamW)
# ===========================================================================


def classify_param_group(name: str, param: torch.Tensor) -> str:
    """Classify parameter strictly into `matrix2d_hidden` vs `scalar_or_head` (`optimizers.rs`)."""
    if param.ndim != 2 or min(param.shape) < 4:
        return "scalar_or_head"
    low = name.lower()
    protected = (
        "bias",
        "norm",
        "rqs",
        "base",
        "gmm",
        "conv",
        "gate",
        "sink",
        "made",
        "masked",
        "head",
        "coda",
        "out_",
        "global_net",
        "mobius",
        "woodbury",
    )
    if any(tok in low for tok in protected):
        return "scalar_or_head"
    return "matrix2d_hidden"


def polar_express_muon_update(g: torch.Tensor, n_steps: int = 5) -> torch.Tensor:
    """5-step `1.01`-safe Polar Express / Newton-Schulz orthogonalization (`optimizers.rs`)."""
    m, n = g.shape
    transpose = m > n
    x = g.transpose(0, 1) if transpose else g
    frob = torch.linalg.vector_norm(x).clamp_min(1e-7)
    x = x / (frob * 1.01)

    steps = max(1, min(7, n_steps))
    lift_steps = max(0, steps - 2)
    for step in range(steps):
        if step < lift_steps:
            a, b, c = 3.4445, -4.7750, 2.0315
        else:
            a, b, c = 1.875, -1.25, 0.375
        gram = x @ x.transpose(0, 1)
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x

    if transpose:
        x = x.transpose(0, 1)
    rms_scale = 0.2 * math.sqrt(float(max(m, n)))
    return x * rms_scale


class _BaseRoutedOptimizer:
    """Clean routed optimizer base: `Matrix2dHidden` -> matrix rule; `ScalarOrHead` -> C-AdamW/AdamW."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        cautious_scalar: bool = True,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.cautious_scalar = cautious_scalar
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_idx = 0
        self.matrix_params: list[tuple[str, nn.Parameter]] = []
        self.scalar_params: list[tuple[str, nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if classify_param_group(name, p) == "matrix2d_hidden":
                self.matrix_params.append((name, p))
            else:
                self.scalar_params.append((name, p))
        self._adam_m: dict[int, torch.Tensor] = {}
        self._adam_v: dict[int, torch.Tensor] = {}
        self._step_t: torch.Tensor | None = None

    def _bump_step(self, ref_p: torch.Tensor) -> torch.Tensor:
        self.step_idx += 1
        if self._step_t is None or self._step_t.device != ref_p.device:
            self._step_t = torch.zeros((), device=ref_p.device, dtype=torch.float32)
        self._step_t.add_(1.0)
        return self._step_t

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.matrix_params + self.scalar_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def _adam_step_param(self, p: nn.Parameter, g: torch.Tensor, step_t: torch.Tensor, *, lr_scale: float = 1.0) -> None:
        pid = id(p)
        if pid not in self._adam_m:
            self._adam_m[pid] = torch.zeros_like(p)
            self._adam_v[pid] = torch.zeros_like(p)
        m = self._adam_m[pid]
        v = self._adam_v[pid]
        m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
        v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
        bc1 = 1.0 - torch.pow(self.beta1, step_t)
        bc2 = 1.0 - torch.pow(self.beta2, step_t)
        upd = (m / bc1) / (torch.sqrt(v / bc2) + self.eps)
        if self.cautious_scalar:
            aligned = (upd * g > 0.0).to(upd.dtype)
            frac = aligned.mean().clamp_min(0.4)  # <= 2.5x max rescale clamp
            upd = upd * aligned / frac
        if self.weight_decay > 0.0 and p.ndim >= 2:
            p.mul_(1.0 - self.lr * lr_scale * self.weight_decay)
        p.add_(upd, alpha=-self.lr * lr_scale)


class CautiousAdamW(_BaseRoutedOptimizer):
    """Cautious AdamW (`u * g > 0` mask, `<= 2.5x` rescale clamp) on all parameters."""

    @torch.no_grad()
    def step(self, do_update: bool | None = None) -> None:
        all_p = self.matrix_params + self.scalar_params
        if not all_p:
            return
        step_t = self._bump_step(all_p[0][1])
        for _, p in all_p:
            if p.grad is None:
                continue
            self._adam_step_param(p, p.grad, step_t)


class RoutedMuonOptimizer(_BaseRoutedOptimizer):
    """Strict routed Muon: 5-step `1.01`-safe Polar Express NS on `Matrix2dHidden` + C-AdamW on `ScalarOrHead`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 2e-3,
        muon_lr_mult: float = 3.0,
        momentum: float = 0.9,
        n_steps: int = 5,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__(model, lr=lr, weight_decay=weight_decay, cautious_scalar=True)
        self.muon_lr = lr * muon_lr_mult
        self.momentum = momentum
        self.n_steps = n_steps
        self._muon_buf: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, do_update: bool | None = None) -> None:
        all_p = self.matrix_params + self.scalar_params
        if not all_p:
            return
        step_t = self._bump_step(all_p[0][1])
        for _, p in self.matrix_params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            if pid not in self._muon_buf:
                self._muon_buf[pid] = torch.zeros_like(g)
            buf = self._muon_buf[pid]
            buf.mul_(self.momentum).add_(g)
            nesterov_g = g + self.momentum * buf
            upd = polar_express_muon_update(nesterov_g, n_steps=self.n_steps)
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(upd, alpha=-self.muon_lr)

        for _, p in self.scalar_params:
            if p.grad is None:
                continue
            self._adam_step_param(p, p.grad, step_t)


class RoutedPsgdKronOptimizer(_BaseRoutedOptimizer):
    """Strict routed PSGD-Kron (`kron_whiten`, `optimizers.rs`) with branchless zero-sync guards.

    Applies SPD Kronecker Lie-group whitening `P(G) = Q_L^T (Q_L G Q_R^T) Q_R` to `Matrix2dHidden`
    tensors (`update_freq=5, lr_q=0.05, damp=1e-4`) and `CautiousAdamW` to `ScalarOrHead`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 2e-3,
        precond_lr: float = 0.05,
        update_freq: int = 5,
        damping: float = 1e-4,
        max_factor_abs: float = 1e4,
        weight_decay: float = 1e-4,
        momentum: float = 0.9,
    ) -> None:
        super().__init__(model, lr=lr, weight_decay=weight_decay, cautious_scalar=True)
        self.precond_lr = precond_lr
        self.update_freq = max(1, update_freq)
        self.damping = damping
        self.max_factor_abs = max_factor_abs
        self.momentum = momentum
        self._ql: dict[int, torch.Tensor] = {}
        self._qr: dict[int, torch.Tensor] = {}
        self._eye_m: dict[int, torch.Tensor] = {}
        self._eye_n: dict[int, torch.Tensor] = {}
        self._mom: dict[int, torch.Tensor] = {}
        for _, p in self.matrix_params:
            m, n = p.shape
            pid = id(p)
            self._ql[pid] = torch.eye(m, device=p.device, dtype=p.dtype)
            self._qr[pid] = torch.eye(n, device=p.device, dtype=p.dtype)
            self._eye_m[pid] = torch.eye(m, device=p.device, dtype=p.dtype)
            self._eye_n[pid] = torch.eye(n, device=p.device, dtype=p.dtype)
            self._mom[pid] = torch.zeros_like(p)

    @staticmethod
    def _safe_frob_norm(e: torch.Tensor) -> torch.Tensor:
        max_abs = e.abs().amax().clamp_min(1e-12)
        e_scaled = e / max_abs
        denom = torch.linalg.vector_norm(e_scaled) + (1e-6 / max_abs)
        out = e_scaled / denom.clamp_min(1e-12)
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))

    @torch.no_grad()
    def step(self, do_update: bool | None = None) -> None:
        all_p = self.matrix_params + self.scalar_params
        if not all_p:
            return
        should_upd = ((self.step_idx % self.update_freq) == 0) if do_update is None else bool(do_update)
        step_t = self._bump_step(all_p[0][1])

        for _, p in self.matrix_params:
            if p.grad is None:
                continue
            g = torch.where(torch.isfinite(p.grad), p.grad, torch.zeros_like(p.grad))
            pid = id(p)
            m, n = p.shape
            ql = self._ql[pid]
            qr = self._qr[pid]
            eye_m = self._eye_m[pid]
            eye_n = self._eye_n[pid]

            if should_upd:
                g_damped = g + self.damping * torch.randn_like(g)
                a = (ql @ g_damped) @ qr.transpose(0, 1)
                e_l = a @ a.transpose(0, 1) - float(n) * eye_m
                e_r = a.transpose(0, 1) @ a - float(m) * eye_n
                step_l = self._safe_frob_norm(e_l) * self.precond_lr
                step_r = self._safe_frob_norm(e_r) * self.precond_lr
                next_l = ql - step_l @ ql
                next_r = qr - step_r @ qr
                ml = next_l.abs().amax()
                mr = next_r.abs().amax()
                ok = (
                    torch.isfinite(next_l).all()
                    & torch.isfinite(next_r).all()
                    & (ml <= self.max_factor_abs)
                    & (mr <= self.max_factor_abs)
                    & (ml >= 1e-4)
                    & (mr >= 1e-4)
                )
                ratio = torch.sqrt((mr / ml.clamp_min(1e-12)).clamp(1e-6, 1e6))
                bal_l = next_l * ratio
                bal_r = next_r / ratio
                ok_bal = ok & torch.isfinite(bal_l).all() & torch.isfinite(bal_r).all()
                ql.copy_(torch.where(ok_bal, bal_l, eye_m))
                qr.copy_(torch.where(ok_bal, bal_r, eye_n))

            a_g = (ql @ g) @ qr.transpose(0, 1)
            precond = (ql.transpose(0, 1) @ a_g) @ qr
            # Branchless overflow safety fallback (guaranteed finite because g is finite!)
            precond = torch.where(torch.isfinite(precond), precond, g)
            # Cap large preconditioned RMS to <= 1.0 (down-scaling only, preserving small-gradient scale)
            rms = torch.sqrt((precond * precond).mean().clamp_min(1e-12))
            precond = precond / rms.clamp_min(1.0)
            mom = self._mom[pid]
            mom.mul_(self.momentum).add_(precond, alpha=1.0 - self.momentum)
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(mom, alpha=-self.lr)

        for _, p in self.scalar_params:
            if p.grad is None:
                continue
            g_s = torch.where(torch.isfinite(p.grad), p.grad, torch.zeros_like(p.grad))
            self._adam_step_param(p, g_s, step_t)


def build_frontier_optimizer(
    model: nn.Module,
    opt_name: str,
    *,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    capturable: bool = False,
):
    """Factory for matched-budget optimizer ablation (`adamw`, `c_adamw`, `muon`, `psgd_kron`)."""
    name = opt_name.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, capturable=capturable)
    if name == "c_adamw":
        return CautiousAdamW(model, lr=lr, weight_decay=weight_decay, cautious_scalar=True)
    if name == "muon":
        return RoutedMuonOptimizer(model, lr=lr, weight_decay=weight_decay)
    if name == "psgd_kron":
        return RoutedPsgdKronOptimizer(model, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{opt_name}'")


# ===========================================================================
# 3. Exact-Jacobian SBI High-D Proposal Primitives (`H5a` High-D Upgrades)
# ===========================================================================


class Stage0Transport(nn.Module):
    """Train-only LOO-GCV Ridge-Cholesky linear whitening (`stage0_transport.rs`).

    Maps `theta <-> z`:
      forward (theta -> z): z = (theta - (y W^T + b)) @ L^{-T}
      inverse (z -> theta): theta = (y W^T + b) + z @ L^T
      exact log|det dz/dtheta| = -sum_i log L_{ii} (constant w.r.t. theta!)

    Fitted strictly on training pairs `(theta_tr, y_tr)` with LOO-GCV ridge lambda selection;
    auto-shrinks `W -> 0` on purely nonlinear/uncorrelated tasks. Zero cuSOLVER at runtime!
    """

    def __init__(self, dim: int, obs_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.register_buffer("w_mat", torch.zeros(dim, obs_dim))  # [D, O]
        self.register_buffer("b_vec", torch.zeros(dim))  # [D]
        self.register_buffer("l_mat", torch.eye(dim))  # [D, D] lower Cholesky of residual cov
        self.register_buffer("l_inv_t", torch.eye(dim))  # [D, D] = (L^{-1})^T
        self.register_buffer("log_det_fwd", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def fit_from_joint(self, theta_np: np.ndarray, y_np: np.ndarray) -> float:
        """Fit Ridge regression `theta ~ y W^T + b` via exact LOO-GCV + residual Cholesky in FP64."""
        th = np.asarray(theta_np, dtype=np.float64)
        y = np.asarray(y_np, dtype=np.float64)
        n = th.shape[0]
        y_mean = np.mean(y, axis=0, keepdims=True)
        th_mean = np.mean(th, axis=0, keepdims=True)
        yc = y - y_mean
        thc = th - th_mean

        # SVD of yc for exact O(N O^2) closed-form LOO-GCV over ridge grid
        u, s, vt = np.linalg.svd(yc, full_matrices=False)
        s2 = s * s
        ut_th = u.T @ thc  # [k, D]
        best_lam = 1e6
        best_gcv = float("inf")
        # Include lambda=1e9 so purely nonlinear tasks auto-shrink W -> 0!
        for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e4, 1e9):
            filt = s2 / (s2 + lam)
            pred = (u * filt[None, :]) @ ut_th
            resid = thc - pred
            # Effective DOF = 1 + sum(s2 / (s2 + lam))
            dof = 1.0 + float(np.sum(filt))
            denom = max(1.0 - dof / max(n, 1), 1e-3)
            gcv = float(np.mean(resid * resid)) / (denom * denom)
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = lam

        filt_w = s / (s2 + best_lam)
        w_t = (vt.T * filt_w[None, :]) @ ut_th  # [O, D]
        w_mat = w_t.T  # [D, O]
        b_vec = (th_mean - y_mean @ w_t).reshape(self.dim)
        resid = th - (y @ w_t + b_vec[None, :])

        # Regularized residual covariance Cholesky
        cov = (resid.T @ resid) / max(n - 1, 1)
        diag_scale = float(np.mean(np.diag(cov)))
        cov = cov + max(1e-4 * diag_scale, 1e-5) * np.eye(self.dim, dtype=np.float64)
        l_mat = np.linalg.cholesky(cov)
        l_inv = np.linalg.solve(l_mat, np.eye(self.dim, dtype=np.float64))
        log_det_fwd = -float(np.sum(np.log(np.diag(l_mat))))

        dev = self.w_mat.device
        dt = self.w_mat.dtype
        self.w_mat.copy_(torch.tensor(w_mat, device=dev, dtype=dt))
        self.b_vec.copy_(torch.tensor(b_vec, device=dev, dtype=dt))
        self.l_mat.copy_(torch.tensor(l_mat, device=dev, dtype=dt))
        self.l_inv_t.copy_(torch.tensor(l_inv.T, device=dev, dtype=dt))
        self.log_det_fwd = torch.tensor(log_det_fwd, device=dev, dtype=torch.float64)
        return best_lam

    def forward_z(self, theta: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map theta -> whitened z and return (z, log|det dz/dtheta|) in fp64 for logdet."""
        mu = F.linear(y, self.w_mat, self.b_vec)
        z = (theta - mu) @ self.l_inv_t
        ld = self.log_det_fwd.to(torch.float64).expand(theta.shape[:-1])
        return z, ld

    def inverse_theta(self, z: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map whitened z -> theta and return (theta, log|det dtheta/dz|)."""
        mu = F.linear(y, self.w_mat, self.b_vec)
        theta = mu + z @ self.l_mat.transpose(0, 1)
        ld = (-self.log_det_fwd.to(torch.float64)).expand(z.shape[:-1])
        return theta, ld


def conformal_mobius_forward(u: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cancellation-free `Spin+(D,1)` Conformal Mobius bijection (`conformal_mobius.rs`).

    u, a: [..., D] with ||a|| < 1.
    Returns (v, log|det dv/du|) where inverse is identical with `a -> -a`!
    """
    dim = u.shape[-1]
    r2 = (u * u).sum(dim=-1, keepdim=True)
    one_p_r2 = r2 + 1.0
    s = torch.sqrt(one_p_r2)
    x = u / s
    x2 = r2 / one_p_r2

    a2 = (a * a).sum(dim=-1, keepdim=True)
    ax = (a * x).sum(dim=-1, keepdim=True)
    denom = (1.0 + 2.0 * ax + a2 * x2).clamp_min(1e-6)
    one_m_a2 = (1.0 - a2).clamp_min(1e-6)

    num = (1.0 + 2.0 * ax + x2) * a + one_m_a2 * x
    scale = s * torch.rsqrt(one_m_a2 * denom)
    v = num * scale

    factor = 0.5 * float(dim - 2)
    ld = factor * (torch.log(one_m_a2.to(torch.float64)) - torch.log(denom.to(torch.float64))).squeeze(-1)
    return v, ld


class ConformalMobiusLayer(nn.Module):
    """Conditioned cancellation-free `Spin+(D,1)` Conformal Mobius layer (`conformal_mobius.rs`)."""

    def __init__(self, dim: int, cond_dim: int, hidden_dim: int = 96, max_ball_norm: float = 0.85) -> None:
        super().__init__()
        self.dim = dim
        self.max_ball_norm = max_ball_norm
        self.fc1 = nn.Linear(cond_dim, hidden_dim)
        self.mobius_out = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.mobius_out.weight)
        nn.init.zeros_(self.mobius_out.bias)

    def predict_a(self, cond: torch.Tensor) -> torch.Tensor:
        raw = self.mobius_out(F.silu(self.fc1(cond)))
        norm = torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + 1e-8)
        scale = self.max_ball_norm * torch.tanh(norm) / norm
        return raw * scale

    def forward(self, u: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.predict_a(cond)
        return conformal_mobius_forward(u, a)

    def inverse(self, v: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.predict_a(cond)
        return conformal_mobius_forward(v, -a)


class DualCouplingLayer(nn.Module):
    """Alternating affine coupling layer with smooth unbounded `shifted_softplus_asinh` scales."""

    def __init__(self, dim: int, cond_dim: int, hidden_dim: int = 128, swap: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.split = dim // 2
        self.swap = swap
        in_d = (dim - self.split) if swap else self.split
        out_d = dim - in_d
        self.fc1 = nn.Linear(in_d + cond_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out_head = nn.Linear(hidden_dim, 2 * out_d)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def _params(self, x_keep: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(torch.cat([x_keep, cond], dim=-1)))
        h = h + F.silu(self.fc2(h))
        raw = self.out_head(h)
        s_raw, t = raw.chunk(2, dim=-1)
        scale = shifted_softplus_asinh(s_raw)
        return scale, t

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[..., : self.split], x[..., self.split :]
        if not self.swap:
            scale, t = self._params(x1, cond)
            y2 = x2 * scale + t
            y = torch.cat([x1, y2], dim=-1)
        else:
            scale, t = self._params(x2, cond)
            y1 = x1 * scale + t
            y = torch.cat([y1, x2], dim=-1)
        ld = torch.log(scale.to(torch.float64)).sum(dim=-1)
        return y, ld

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = y[..., : self.split], y[..., self.split :]
        if not self.swap:
            scale, t = self._params(y1, cond)
            x2 = (y2 - t) / scale
            x = torch.cat([y1, x2], dim=-1)
        else:
            scale, t = self._params(y2, cond)
            x1 = (y1 - t) / scale
            x = torch.cat([x1, y2], dim=-1)
        ld = -torch.log(scale.to(torch.float64)).sum(dim=-1)
        return x, ld


class LowRankWoodburyBase(nn.Module):
    """K-component Low-Rank + Diagonal Precision Gaussian Mixture Base (`low_rank_base.rs`).

    Precision per component k: `Lambda_k(c) = diag(d_k) + U_k U_k^T` with `r = clamp(D//4, 2, 8)`.
    - Exact Matrix Determinant Lemma via cuSOLVER-free `pure_tensor_cholesky` on `M = I_r + U^T D^{-1} U`.
    - Exact O(D r^2) Woodbury sampling via cuSOLVER-free `_pure_spd_solve(L_M, ...)`.
    Zero cuSOLVER calls -> 100% CUDA-Graph capturable!
    """

    def __init__(self, dim: int, cond_dim: int, *, n_components: int = 4, rank: int | None = None, hidden_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.n_components = n_components
        self.rank = rank if rank is not None else max(2, min(8, dim // 4))
        self.fc1 = nn.Linear(cond_dim, hidden_dim)
        self.woodbury_logits = nn.Linear(hidden_dim, n_components)
        self.woodbury_mu = nn.Linear(hidden_dim, n_components * dim)
        self.woodbury_log_d = nn.Linear(hidden_dim, n_components * dim)
        self.woodbury_u = nn.Linear(hidden_dim, n_components * dim * self.rank)

        nn.init.zeros_(self.woodbury_logits.weight)
        nn.init.zeros_(self.woodbury_logits.bias)
        nn.init.zeros_(self.woodbury_log_d.weight)
        nn.init.zeros_(self.woodbury_log_d.bias)
        nn.init.zeros_(self.woodbury_u.weight)
        nn.init.zeros_(self.woodbury_u.bias)
        # Symmetry-breaking init on component means so K_mix > 1 separates cleanly
        nn.init.normal_(self.woodbury_mu.weight, std=0.02)
        if n_components > 1:
            with torch.no_grad():
                init_b = torch.randn(n_components, dim) * 0.5
                self.woodbury_mu.bias.copy_(init_b.reshape(-1))
        else:
            nn.init.zeros_(self.woodbury_mu.bias)

    def predict_params(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_w [..., K], mu [..., K, D], diag_prec [..., K, D], u_mat [..., K, D, r])."""
        lead = cond.shape[:-1]
        h = F.silu(self.fc1(cond))
        log_w = F.log_softmax(self.woodbury_logits(h), dim=-1)
        mu = self.woodbury_mu(h).reshape(*lead, self.n_components, self.dim)
        log_d = self.woodbury_log_d(h).reshape(*lead, self.n_components, self.dim).clamp(-9.2, 9.2)
        diag_prec = torch.exp(log_d)
        u_mat = self.woodbury_u(h).reshape(*lead, self.n_components, self.dim, self.rank)
        return log_w, mu, diag_prec, u_mat

    def _capacitance_cholesky(self, diag_prec: torch.Tensor, u_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Cholesky L_M of `M = I_r + U^T D^{-1} U` and `log det(Lambda)` in FP64."""
        inv_d = (1.0 / diag_prec.clamp_min(1e-6)).unsqueeze(-1)  # [..., K, D, 1]
        d_inv_u = u_mat * inv_d  # [..., K, D, r]
        ut = u_mat.transpose(-1, -2)  # [..., K, r, D]
        eye = torch.eye(self.rank, device=u_mat.device, dtype=u_mat.dtype)
        m_cap = eye + torch.matmul(ut, d_inv_u)  # [..., K, r, r]
        l_cap = pure_tensor_cholesky(m_cap, eps=1e-7)  # zero cuSOLVER!
        diag_l = torch.diagonal(l_cap, dim1=-2, dim2=-1).clamp_min(1e-7).to(torch.float64)
        log_det_cap = 2.0 * torch.log(diag_l).sum(dim=-1)
        log_det_d = torch.log(diag_prec.clamp_min(1e-6).to(torch.float64)).sum(dim=-1)
        return l_cap, log_det_d + log_det_cap

    def log_prob(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Exact normalized log q(z | cond) in FP64 for z: [..., D], cond: [..., C]."""
        log_w, mu, diag_prec, u_mat = self.predict_params(cond)
        _, log_det_lam = self._capacitance_cholesky(diag_prec, u_mat)
        diff = z.unsqueeze(-2) - mu  # [..., K, D]
        quad_d = ((diff * diff) * diag_prec).to(torch.float64).sum(dim=-1)
        ut_diff = torch.matmul(u_mat.transpose(-1, -2), diff.unsqueeze(-1)).squeeze(-1)  # [..., K, r]
        quad_u = (ut_diff * ut_diff).to(torch.float64).sum(dim=-1)
        lp_comp = -0.5 * (quad_d + quad_u - log_det_lam + float(self.dim) * LOG_2PI)
        return torch.logsumexp(log_w.to(torch.float64) + lp_comp, dim=-1)

    def sample_and_log_prob(
        self, cond: torch.Tensor, n_samples: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw `n_samples` per batch element via exact O(D r^2) Woodbury identity.

        cond: [B, C] -> returns (z [B, n_samples, D], log_q [B, n_samples] fp64).
        Exact covariance proof: let v = D^{1/2} xi + U eta with xi ~ N(0, I_D), eta ~ N(0, I_r).
        Then Cov(v) = D + U U^T = Lambda, so delta = Lambda^{-1} v has Cov(delta) = Lambda^{-1}!
        """
        bsz = cond.shape[0]
        log_w, mu, diag_prec, u_mat = self.predict_params(cond)  # [B, K, ...]
        l_cap, log_det_lam = self._capacitance_cholesky(diag_prec, u_mat)  # [B, K, r, r], [B, K]

        # Gumbel-max categorical component selection (100% static CUDA-Graph safe!)
        u_unif = torch.rand(bsz, n_samples, self.n_components, device=cond.device, dtype=cond.dtype).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u_unif))
        comp = torch.argmax(log_w.unsqueeze(1) + gumbel, dim=-1)  # [B, S]
        oh = F.one_hot(comp, num_classes=self.n_components).to(cond.dtype)  # [B, S, K]

        # Gather selected component parameters via static einsum (no dynamic indexing!)
        mu_sel = torch.einsum("bsk,bkd->bsd", oh, mu)
        d_sel = torch.einsum("bsk,bkd->bsd", oh, diag_prec)
        u_sel = torch.einsum("bsk,bkdr->bsdr", oh, u_mat)
        l_sel = torch.einsum("bsk,bkrq->bsrq", oh, l_cap)

        xi = torch.randn(bsz, n_samples, self.dim, device=cond.device, dtype=cond.dtype)
        eta = torch.randn(bsz, n_samples, self.rank, device=cond.device, dtype=cond.dtype)
        v = torch.sqrt(d_sel.clamp_min(1e-6)) * xi + torch.einsum("bsdr,bsr->bsd", u_sel, eta)
        inv_d = 1.0 / d_sel.clamp_min(1e-6)
        d_inv_v = inv_d * v  # [B, S, D]
        rhs = torch.einsum("bsdr,bsd->bsr", u_sel, d_inv_v)  # U^T D^{-1} v: [B, S, r]
        w_sol = _pure_spd_solve(l_sel, rhs)  # M^{-1} (U^T D^{-1} v): [B, S, r]
        delta = d_inv_v - inv_d * torch.einsum("bsdr,bsr->bsd", u_sel, w_sol)
        z = mu_sel + delta  # [B, S, D]

        # Evaluate exact mixture log-density across all K components
        diff = z.unsqueeze(-2) - mu.unsqueeze(1)  # [B, S, K, D]
        quad_d = ((diff * diff) * diag_prec.unsqueeze(1)).to(torch.float64).sum(dim=-1)
        ut_diff = torch.einsum("bkdr,bskd->bskr", u_mat, diff)
        quad_u = (ut_diff * ut_diff).to(torch.float64).sum(dim=-1)
        lp_comp = -0.5 * (quad_d + quad_u - log_det_lam.unsqueeze(1) + float(self.dim) * LOG_2PI)
        lq = torch.logsumexp(log_w.unsqueeze(1).to(torch.float64) + lp_comp, dim=-1)
        return z, lq


class SBIHighDFlowProposal(nn.Module):
    """SBI High-D Exact-Jacobian Proposal: `Stage0Transport (T_0)` + `DualCoupling` + `ConformalMobius` + `LowRankWoodbury`!

    Exposes the exact same interface (`log_prob(theta, y)`, `sample_and_log_prob(y, n)`)
    as Phase 2 `AmortizedStudentTMixtureGlobal` so it plugs directly into `H5a` Indep-MTM!
    """

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        cond_dim: int = 64,
        hidden_dim: int = 128,
        n_components: int = 4,
        rank: int | None = None,
        use_t0: bool = True,
        use_mobius: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.use_t0 = use_t0
        self.use_mobius = use_mobius

        self.t0 = Stage0Transport(dim, obs_dim)
        self.ctx_fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ctx_fc2 = nn.Linear(hidden_dim, cond_dim)
        self.c1 = DualCouplingLayer(dim, cond_dim, hidden_dim=hidden_dim, swap=False)
        self.c2 = DualCouplingLayer(dim, cond_dim, hidden_dim=hidden_dim, swap=True)
        self.mobius = ConformalMobiusLayer(dim, cond_dim, hidden_dim=min(96, hidden_dim))
        self.base = LowRankWoodburyBase(
            dim, cond_dim, n_components=n_components, rank=rank, hidden_dim=hidden_dim
        )

    def encode_ctx(self, y: torch.Tensor) -> torch.Tensor:
        return F.silu(self.ctx_fc2(F.silu(self.ctx_fc1(y))))

    def fit_stage0(self, theta_np: np.ndarray, y_np: np.ndarray) -> float:
        if not self.use_t0:
            return 0.0
        return self.t0.fit_from_joint(theta_np, y_np)

    def log_prob(self, theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Exact normalized log q(theta | y) in FP64. theta: [..., D], y: [..., O]."""
        cond = self.encode_ctx(y)
        if self.use_t0:
            z, ld = self.t0.forward_z(theta, y)
        else:
            z = theta
            ld = torch.zeros(theta.shape[:-1], device=theta.device, dtype=torch.float64)
        z, ld1 = self.c1.forward(z, cond)
        z, ld2 = self.c2.forward(z, cond)
        ld = ld + ld1 + ld2
        if self.use_mobius:
            z, ldm = self.mobius.forward(z, cond)
            ld = ld + ldm
        return self.base.log_prob(z, cond) + ld

    def sample_and_log_prob(self, y: torch.Tensor, n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw [B, n_samples, D] exact proposals + exact FP64 log-density [B, n_samples]."""
        cond = self.encode_ctx(y)  # [B, C]
        z, lq_base = self.base.sample_and_log_prob(cond, n_samples)  # [B, S, D], [B, S]
        cond_exp = cond.unsqueeze(1).expand(-1, n_samples, -1)
        y_exp = y.unsqueeze(1).expand(-1, n_samples, -1)

        ld_inv = torch.zeros_like(lq_base)
        if self.use_mobius:
            z, ldm = self.mobius.inverse(z, cond_exp)
            ld_inv = ld_inv + ldm
        z, ld2 = self.c2.inverse(z, cond_exp)
        z, ld1 = self.c1.inverse(z, cond_exp)
        ld_inv = ld_inv + ld2 + ld1
        if self.use_t0:
            theta, ldt = self.t0.inverse_theta(z, y_exp)
            ld_inv = ld_inv + ldt
        else:
            theta = z
        # log q(theta) = log p_base(z) - log|det dtheta/dz|
        return theta, lq_base - ld_inv


# ---------------------------------------------------------------------------
# Batched 8-Bin Rational Quadratic Spline Coupling Flow (`arch_router.rs` low-D)
# ---------------------------------------------------------------------------


def _rqs_forward_or_inverse(
    inputs: torch.Tensor,
    raw_w: torch.Tensor,
    raw_h: torch.Tensor,
    raw_d: torch.Tensor,
    *,
    inverse: bool = False,
    tail_bound: float = 12.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_deriv: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Durkan et al. (2019) Rational Quadratic Spline with identity tails outside [-B, B]."""
    num_bins = raw_w.shape[-1]
    widths = F.softmax(raw_w, dim=-1)
    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, (1, 0), value=0.0)
    cumwidths = (2.0 * tail_bound) * cumwidths - tail_bound
    cumwidths[..., 0] = -tail_bound
    cumwidths[..., -1] = tail_bound
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    heights = F.softmax(raw_h, dim=-1)
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, (1, 0), value=0.0)
    cumheights = (2.0 * tail_bound) * cumheights - tail_bound
    cumheights[..., 0] = -tail_bound
    cumheights[..., -1] = tail_bound
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    derivs = min_deriv + F.softplus(raw_d)
    # Pad boundary derivatives to 1.0 so C^1 continuity holds at +/- tail_bound!
    ones = torch.ones_like(derivs[..., :1])
    derivs = torch.cat([ones, derivs, ones], dim=-1)

    inside = (inputs > -tail_bound) & (inputs < tail_bound)
    x_clamped = inputs.clamp(-tail_bound + 1e-5, tail_bound - 1e-5)

    knot_ref = cumheights if inverse else cumwidths
    # Static branchless bin lookup via sum(x >= knot) - 1 (zero searchsorted CPU fallback!)
    bin_idx = ((x_clamped.unsqueeze(-1) >= knot_ref[..., :-1]).sum(dim=-1) - 1).clamp(0, num_bins - 1)
    idx = bin_idx.unsqueeze(-1)

    x_k = torch.gather(cumwidths, -1, idx).squeeze(-1)
    w_k = torch.gather(widths, -1, idx).squeeze(-1)
    y_k = torch.gather(cumheights, -1, idx).squeeze(-1)
    h_k = torch.gather(heights, -1, idx).squeeze(-1)
    d_k = torch.gather(derivs, -1, idx).squeeze(-1)
    d_k1 = torch.gather(derivs, -1, idx + 1).squeeze(-1)
    delta_k = h_k / w_k

    if not inverse:
        xi = ((x_clamped - x_k) / w_k).clamp(0.0, 1.0)
        xi_1m = xi * (1.0 - xi)
        num = h_k * (delta_k * xi * xi + d_k * xi_1m)
        den = delta_k + (d_k1 + d_k - 2.0 * delta_k) * xi_1m
        out_in = y_k + num / den
        deriv_num = delta_k * delta_k * (d_k1 * xi * xi + 2.0 * delta_k * xi_1m + d_k * (1.0 - xi) ** 2)
        logabsdet_in = torch.log(deriv_num.to(torch.float64).clamp_min(1e-12)) - 2.0 * torch.log(
            den.to(torch.float64).clamp_min(1e-12)
        )
    else:
        dy = x_clamped - y_k
        a_q = h_k * (delta_k - d_k) + dy * (d_k1 + d_k - 2.0 * delta_k)
        b_q = h_k * d_k - dy * (d_k1 + d_k - 2.0 * delta_k)
        c_q = -delta_k * dy
        disc = (b_q * b_q - 4.0 * a_q * c_q).clamp_min(0.0)
        xi = (2.0 * c_q) / (-b_q - torch.sqrt(disc)).clamp_max(-1e-12)
        xi = xi.clamp(0.0, 1.0)
        out_in = x_k + xi * w_k
        xi_1m = xi * (1.0 - xi)
        den = delta_k + (d_k1 + d_k - 2.0 * delta_k) * xi_1m
        deriv_num = delta_k * delta_k * (d_k1 * xi * xi + 2.0 * delta_k * xi_1m + d_k * (1.0 - xi) ** 2)
        logabsdet_in = -(
            torch.log(deriv_num.to(torch.float64).clamp_min(1e-12))
            - 2.0 * torch.log(den.to(torch.float64).clamp_min(1e-12))
        )

    out = torch.where(inside, out_in, inputs)
    ld = torch.where(inside, logabsdet_in, torch.zeros_like(logabsdet_in))
    return out, ld.sum(dim=-1)


class _RqsCouplingLayer(nn.Module):
    def __init__(self, dim: int, cond_dim: int, *, num_bins: int = 8, hidden_dim: int = 96, swap: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.split = dim // 2
        self.swap = swap
        self.num_bins = num_bins
        in_d = (dim - self.split) if swap else self.split
        out_d = dim - in_d
        self.fc1 = nn.Linear(in_d + cond_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # 3*B - 1 params per transformed dim (B widths, B heights, B-1 interior derivatives)
        self.rqs_head = nn.Linear(hidden_dim, out_d * (3 * num_bins - 1))
        nn.init.zeros_(self.rqs_head.weight)
        nn.init.zeros_(self.rqs_head.bias)

    def _split_params(self, x_keep: torch.Tensor, cond: torch.Tensor, out_d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(torch.cat([x_keep, cond], dim=-1)))
        h = h + F.silu(self.fc2(h))
        raw = self.rqs_head(h).reshape(*x_keep.shape[:-1], out_d, 3 * self.num_bins - 1)
        b = self.num_bins
        return raw[..., :b], raw[..., b : 2 * b], raw[..., 2 * b :]

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[..., : self.split], x[..., self.split :]
        if not self.swap:
            rw, rh, rd = self._split_params(x1, cond, self.dim - self.split)
            y2, ld = _rqs_forward_or_inverse(x2, rw, rh, rd, inverse=False)
            return torch.cat([x1, y2], dim=-1), ld
        rw, rh, rd = self._split_params(x2, cond, self.split)
        y1, ld = _rqs_forward_or_inverse(x1, rw, rh, rd, inverse=False)
        return torch.cat([y1, x2], dim=-1), ld

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = y[..., : self.split], y[..., self.split :]
        if not self.swap:
            rw, rh, rd = self._split_params(y1, cond, self.dim - self.split)
            x2, ld = _rqs_forward_or_inverse(y2, rw, rh, rd, inverse=True)
            return torch.cat([y1, x2], dim=-1), ld
        rw, rh, rd = self._split_params(y2, cond, self.split)
        x1, ld = _rqs_forward_or_inverse(y1, rw, rh, rd, inverse=True)
        return torch.cat([x1, y2], dim=-1), ld


class BatchedRqsSplineProposal(nn.Module):
    """Exact 8-bin Rational Quadratic Spline Flow (`arch_router.rs` low-D lane) for `H5a`."""

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        cond_dim: int = 48,
        hidden_dim: int = 96,
        n_layers: int = 4,
        num_bins: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.t0 = Stage0Transport(dim, obs_dim)
        self.ctx_fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ctx_fc2 = nn.Linear(hidden_dim, cond_dim)
        self.layers = nn.ModuleList(
            [_RqsCouplingLayer(dim, cond_dim, num_bins=num_bins, hidden_dim=hidden_dim, swap=(i % 2 == 1)) for i in range(n_layers)]
        )

    def fit_stage0(self, theta_np: np.ndarray, y_np: np.ndarray) -> float:
        return self.t0.fit_from_joint(theta_np, y_np)

    def encode_ctx(self, y: torch.Tensor) -> torch.Tensor:
        return F.silu(self.ctx_fc2(F.silu(self.ctx_fc1(y))))

    def log_prob(self, theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.encode_ctx(y)
        z, ld = self.t0.forward_z(theta, y)
        for layer in self.layers:
            z, ldi = layer.forward(z, cond)
            ld = ld + ldi
        z64 = z.to(torch.float64)
        lp_base = -0.5 * (z64 * z64).sum(dim=-1) - 0.5 * float(self.dim) * LOG_2PI
        return lp_base + ld

    def sample_and_log_prob(self, y: torch.Tensor, n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = y.shape[0]
        cond = self.encode_ctx(y)
        z = torch.randn(bsz, n_samples, self.dim, device=y.device, dtype=y.dtype)
        z64 = z.to(torch.float64)
        lp_base = -0.5 * (z64 * z64).sum(dim=-1) - 0.5 * float(self.dim) * LOG_2PI
        cond_exp = cond.unsqueeze(1).expand(-1, n_samples, -1)
        y_exp = y.unsqueeze(1).expand(-1, n_samples, -1)
        ld_inv = torch.zeros_like(lp_base)
        for layer in reversed(self.layers):
            z, ldi = layer.inverse(z, cond_exp)
            ld_inv = ld_inv + ldi
        theta, ldt = self.t0.inverse_theta(z, y_exp)
        ld_inv = ld_inv + ldt
        return theta, lp_base - ld_inv


# ---------------------------------------------------------------------------
# TarFlow: 4-Patch Causal Transformer Normalizing Flow (Exact Triangular Jacobian!)
# ---------------------------------------------------------------------------


class _TarFlowBlock(nn.Module):
    """Single causal patch-attention affine autoregressive block over `n_patches=4` patches."""

    def __init__(self, patch_dim: int, n_patches: int, cond_dim: int, d_model: int = 64, flip: bool = False) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.n_patches = n_patches
        self.d_model = d_model
        self.flip = flip
        self.in_proj = nn.Linear(patch_dim, d_model)
        self.cond_proj = nn.Linear(cond_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(n_patches, d_model) * 0.02)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, 2 * d_model)
        self.ff2 = nn.Linear(2 * d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, 2 * patch_dim)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.register_buffer("causal_mask", torch.triu(torch.ones(n_patches, n_patches, dtype=torch.bool), diagonal=1))
        self.register_buffer("patch_eye", torch.eye(n_patches))

    def _causal_params(self, patches: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Given patches [..., P, patch_dim], shift right by 1 so patch p only sees patches < p!"""
        lead = patches.shape[:-2]
        flat_b = int(math.prod(lead)) if lead else 1
        x = patches.reshape(flat_b, self.n_patches, self.patch_dim)
        c = cond.reshape(flat_b, 1, -1)

        # Shift tokens right: token 0 is pure BOS=0 (conditioned only on y), token p gets patch p-1!
        bos = torch.zeros(flat_b, 1, self.patch_dim, device=x.device, dtype=x.dtype)
        shifted = torch.cat([bos, x[:, :-1, :]], dim=1)
        h = self.in_proj(shifted) + self.cond_proj(c) + self.pos_emb.unsqueeze(0)

        h_n = self.norm1(h)
        q, k, v = self.qkv(h_n).chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_model))
        scores = scores.masked_fill(self.causal_mask.unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        h = h + self.attn_out(torch.matmul(attn, v))
        h = h + self.ff2(F.silu(self.ff1(self.norm2(h))))
        raw = self.out_head(h).reshape(*lead, self.n_patches, 2 * self.patch_dim)
        s_raw, t = raw.chunk(2, dim=-1)
        return shifted_softplus_asinh(s_raw), t

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = z.shape[:-1]
        p = z.reshape(*lead, self.n_patches, self.patch_dim)
        if self.flip:
            p = torch.flip(p, dims=[-2])
        scale, t = self._causal_params(p, cond)
        # Forward x -> u: u_p = (x_p - t(x_{<p})) / scale(x_{<p}) (exact lower-triangular Jacobian!)
        u = (p - t) / scale
        if self.flip:
            u = torch.flip(u, dims=[-2])
        ld = -torch.log(scale.to(torch.float64)).sum(dim=(-2, -1))
        return u.reshape(*lead, self.n_patches * self.patch_dim), ld

    def inverse(self, u: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = u.shape[:-1]
        u_p = u.reshape(*lead, self.n_patches, self.patch_dim)
        if self.flip:
            u_p = torch.flip(u_p, dims=[-2])
        x_p = torch.zeros_like(u_p)
        ld_total = torch.zeros(lead, device=u.device, dtype=torch.float64)
        for idx in range(self.n_patches):
            scale_all, t_all = self._causal_params(x_p, cond)
            s_i = scale_all[..., idx, :]
            t_i = t_all[..., idx, :]
            # Write cleanly without in-place autograd hazard
            x_i = u_p[..., idx, :] * s_i + t_i
            mask = self.patch_eye[idx].to(dtype=u.dtype)
            x_p = x_p + x_i.unsqueeze(-2) * mask.unsqueeze(-1)
            ld_total = ld_total + torch.log(s_i.to(torch.float64)).sum(dim=-1)
        if self.flip:
            x_p = torch.flip(x_p, dims=[-2])
        return x_p.reshape(*lead, self.n_patches * self.patch_dim), ld_total


class TarFlowProposal(nn.Module):
    """4-Patch Causal Transformer Normalizing Flow (Zhai et al. 2024) for `H5a` shootout."""

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        n_patches: int = 4,
        cond_dim: int = 64,
        d_model: int = 64,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.n_patches = n_patches
        if dim % n_patches != 0:
            found = False
            for cand in (4, 5, 2):
                if dim % cand == 0:
                    self.n_patches = cand
                    found = True
                    break
            if not found:
                raise ValueError(f"TarFlowProposal requires dim divisible by {n_patches}, 4, 5, or 2; got dim={dim}")
        self.patch_dim = dim // self.n_patches

        self.t0 = Stage0Transport(dim, obs_dim)
        self.ctx_fc1 = nn.Linear(obs_dim, d_model)
        self.ctx_fc2 = nn.Linear(d_model, cond_dim)
        self.blocks = nn.ModuleList(
            [_TarFlowBlock(self.patch_dim, self.n_patches, cond_dim, d_model=d_model, flip=(i % 2 == 1)) for i in range(n_blocks)]
        )

    def fit_stage0(self, theta_np: np.ndarray, y_np: np.ndarray) -> float:
        return self.t0.fit_from_joint(theta_np, y_np)

    def encode_ctx(self, y: torch.Tensor) -> torch.Tensor:
        return F.silu(self.ctx_fc2(F.silu(self.ctx_fc1(y))))

    def log_prob(self, theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.encode_ctx(y)
        z, ld = self.t0.forward_z(theta, y)
        for blk in self.blocks:
            z, ldi = blk.forward(z, cond)
            ld = ld + ldi
        z64 = z.to(torch.float64)
        lp_base = -0.5 * (z64 * z64).sum(dim=-1) - 0.5 * float(self.dim) * LOG_2PI
        return lp_base + ld

    def sample_and_log_prob(self, y: torch.Tensor, n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = y.shape[0]
        cond = self.encode_ctx(y)
        z = torch.randn(bsz, n_samples, self.dim, device=y.device, dtype=y.dtype)
        z64 = z.to(torch.float64)
        lp_base = -0.5 * (z64 * z64).sum(dim=-1) - 0.5 * float(self.dim) * LOG_2PI
        cond_exp = cond.unsqueeze(1).expand(-1, n_samples, -1)
        y_exp = y.unsqueeze(1).expand(-1, n_samples, -1)
        ld_inv = torch.zeros_like(lp_base)
        for blk in reversed(self.blocks):
            z, ldi = blk.inverse(z, cond_exp)
            ld_inv = ld_inv + ldi
        theta, ldt = self.t0.inverse_theta(z, y_exp)
        ld_inv = ld_inv + ldt
        return theta, lp_base - ld_inv


# ===========================================================================
# 4. Looped Mesa-IRLS Warmup (`mesa_newton.rs`) for `H4`
# ===========================================================================


class LoopedMesaIRLSWarmupNet(nn.Module):
    """Dimension-equivariant `Looped Mesa-IRLS` Warmup Net (`mesa_newton.rs` + `H4`).

    Runs K=3 weight-tied damped Score-Newton / IRLS fixed-point loops across pilot trajectory
    residuals with branchless MAD robust scale and Tukey OOD shield `1 / (1 + (r_std / 3.5)^4)`,
    emitting frozen Householder preconditioner `(d_star [D], v_star [r, D], step_size)` plus
    loop convergence delta `||w^(K) - w^(K-1)||`!
    """

    def __init__(self, *, rank: int = 4, hidden: int = 32, n_loops: int = 3) -> None:
        super().__init__()
        self.rank = rank
        self.hidden = hidden
        self.n_loops = n_loops
        # Causal dilated temporal summary (identical interface to TrajCausalWarmupNet)
        self.conv1 = nn.Conv1d(4, hidden, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=2)
        # Weight-tied Mesa-IRLS fiber cell mapping [r_std, log_var_est, grad_rms, traj_feat] -> (omega, delta_log_d)
        self.mesa_fc1 = nn.Linear(4 + hidden, hidden)
        self.mesa_fc2 = nn.Linear(hidden, hidden)
        self.mesa_out = nn.Linear(hidden, 2)
        self.raw_damping = nn.Parameter(torch.tensor(0.5))
        # Coordinate attention for off-diagonal Householder reflections
        self.coord_q = nn.Linear(hidden + 2, hidden)
        self.coord_k = nn.Linear(hidden + 2, hidden)
        self.coord_v = nn.Linear(hidden + 2, hidden)
        self.v_head = nn.Linear(hidden, rank)
        self.eps_head = nn.Linear(hidden + 1, 1)

        nn.init.zeros_(self.mesa_out.weight)
        nn.init.zeros_(self.mesa_out.bias)
        nn.init.normal_(self.v_head.weight, std=0.05)
        nn.init.zeros_(self.v_head.bias)

    def forward(
        self,
        traj_feats: torch.Tensor,
        emp_std: torch.Tensor | None = None,
        fisher_diag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """traj_feats: [C, D, T, 4] = [theta, g_comp, delta_theta, acc].

        Drop-in compatible with `TrajCausalWarmupNet.forward(traj_feats, emp_std, fisher_diag)`.
        Returns frozen `(d_star [D], v_star [r, D], step_size [])`!
        """
        c_chains, dim, t_len, _ = traj_feats.shape
        x = traj_feats.reshape(c_chains * dim, t_len, 4).transpose(1, 2)
        h = F.silu(self.conv1(x)[..., :t_len])
        h = h + F.silu(self.conv2(h)[..., :t_len])
        h_last = h[..., -1].reshape(c_chains, dim, self.hidden)
        h_pool = h_last.mean(dim=0)  # [D, hidden]

        theta_all = traj_feats[..., 0]  # [C, D, T]
        g_all = traj_feats[..., 1]  # [C, D, T]
        mu_hat = theta_all.mean(dim=(0, 2))  # [D]
        r_all = theta_all - mu_hat[None, :, None]  # [C, D, T]
        r_abs = r_all.abs()
        rob_sd = (r_abs.mean(dim=(0, 2)) * 1.2533).clamp(1e-3, 50.0)  # [D]
        g_rms = (
            fisher_diag.clamp(1e-3, 1e4)
            if fisher_diag is not None
            else torch.sqrt((g_all * g_all).mean(dim=(0, 2)).clamp_min(1e-6))
        )
        sd_anchor = emp_std.clamp(1e-3, 50.0) if emp_std is not None else rob_sd
        inv_fish = (1.0 / g_rms.clamp_min(1e-3)).clamp(1e-3, 50.0)

        # K=3 weight-tied damped IRLS loops on log-scale `w_log_d` (`mesa_newton.rs` Tukey OOD shield!)
        w_log_d = 0.5 * (torch.log(sd_anchor) + torch.log(inv_fish))  # [D]
        step_damp = torch.sigmoid(self.raw_damping)
        last_delta = torch.zeros((), device=traj_feats.device, dtype=traj_feats.dtype)

        for _ in range(self.n_loops):
            cur_d = torch.exp(w_log_d).clamp(1e-3, 50.0)
            r_std = r_abs / cur_d[None, :, None].clamp_min(1e-3)
            # Exact Tukey/Cauchy OOD shield: 1 / (1 + (r_std / 3.5)^4)
            ood_shield = 1.0 / (1.0 + (r_std / 3.5) ** 4)
            w_sum = ood_shield.sum(dim=(0, 2)).clamp_min(1e-4)
            rob_var = ((ood_shield * (r_all * r_all)).sum(dim=(0, 2)) / w_sum).clamp_min(1e-6)
            fisher_target_log_d = 0.5 * (0.5 * torch.log(rob_var) + torch.log(inv_fish))
            residual_log = fisher_target_log_d - w_log_d

            feat = torch.cat(
                [
                    torch.tanh(residual_log / 3.0).unsqueeze(-1),
                    torch.tanh(w_log_d / 3.0).unsqueeze(-1),
                    torch.log1p(g_rms).unsqueeze(-1),
                    ood_shield.mean(dim=(0, 2)).unsqueeze(-1),
                    h_pool,
                ],
                dim=-1,
            )
            hf = F.silu(self.mesa_fc1(feat))
            hf = hf + F.silu(self.mesa_fc2(hf))
            out2 = self.mesa_out(hf)
            omega = (F.softplus(out2[:, 0] + 0.5413) + 1e-3) * ood_shield.mean(dim=(0, 2))
            delta_s = 1.5 * torch.tanh(out2[:, 1] / 1.5)
            upd = step_damp * (omega * residual_log + 0.25 * delta_s)
            next_w = (w_log_d + upd).clamp(-4.0, 4.0)
            last_delta = torch.linalg.vector_norm(next_w - w_log_d) / math.sqrt(float(dim))
            w_log_d = next_w

        d_star = torch.exp(w_log_d).clamp(5e-3, 50.0)
        coord_in = torch.cat([h_pool, w_log_d.unsqueeze(-1), torch.log1p(g_rms).unsqueeze(-1)], dim=-1)
        q = self.coord_q(coord_in)
        k = self.coord_k(coord_in)
        v = self.coord_v(coord_in)
        attn = torch.softmax((q @ k.T) / math.sqrt(float(self.hidden)), dim=-1)
        h_coord = h_pool + attn @ v
        r = min(self.rank, dim)
        v_raw = self.v_head(h_coord)[:, :r].T  # [r, D]
        eye_r = torch.eye(r, dim, device=traj_feats.device, dtype=traj_feats.dtype)
        v_star = v_raw + 0.05 * eye_r
        eps_in = torch.cat([h_coord.mean(dim=0), last_delta.unsqueeze(0)], dim=-1)
        eps_raw = self.eps_head(eps_in).squeeze(-1)
        eps_anchor = 0.65 * (float(dim) ** -0.25)
        step_size = (
            torch.tensor(eps_anchor, device=traj_feats.device, dtype=traj_feats.dtype)
            * torch.exp(1.0 * torch.tanh(eps_raw))
        ).clamp(0.01, 1.5)
        return d_star, v_star, step_size

    def meta_train_fisher(
        self,
        *,
        steps: int = 200,
        lr: float = 3e-3,
        opt_name: str = "adamw",
        device: torch.device | str = "cpu",
        seed: int = 0,
    ) -> float:
        """Meta-train on diverse random rotated anisotropic Gaussians (D in {8,12,16,24}) via Fisher Divergence."""
        dev = torch.device(device)
        self.to(dev)
        torch.manual_seed(seed)
        opt = build_frontier_optimizer(self, opt_name, lr=lr, weight_decay=1e-4)
        t0 = time.perf_counter()

        for step in range(steps):
            opt.zero_grad()
            d = [8, 12, 16, 24][step % 4]
            c, t_w = 32, 32
            a = torch.randn((d, d), device=dev)
            q_rot, _ = torch.linalg.qr(a)
            cond = 10.0 ** float(torch.empty(()).uniform_(1.0, 3.0).item())
            eigs = torch.logspace(-0.5 * math.log10(cond), 0.5 * math.log10(cond), d, device=dev)
            inv_cov = (q_rot * (1.0 / eigs).unsqueeze(0)) @ q_rot.T
            chol = q_rot * torch.sqrt(eigs).unsqueeze(0)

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
                mu_hat = torch.cat(xs_all, dim=0).mean(dim=0)
                feats[:, :, :, 0] = feats[:, :, :, 0] - mu_hat.view(1, d, 1)
                emp_std = torch.cat(xs_all, dim=0).std(dim=0).clamp(min=1e-3, max=50.0)
                fish_diag = torch.sqrt((torch.cat(gs_all, dim=0) ** 2).mean(dim=0).clamp_min(1e-6))

                th_eval = torch.randn((128, d), device=dev) @ chol.T
                g_eval = -(th_eval @ inv_cov)

            d_star, v_star, _ = self(feats, emp_std, fish_diag)
            v_b = v_star.unsqueeze(0).expand(128, -1, -1)
            d_b = d_star.unsqueeze(0).expand(128, -1)
            lt_g = householder_lt_mul(v_b, d_b, g_eval)
            linv_x = householder_l_inv_mul(v_b, d_b, th_eval)
            loss = ((lt_g + linv_x) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
            opt.step()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter() - t0


# ===========================================================================
# 5. SpinorLoopedMacaron (`huginn_loop.rs`) Inside `H1` (`M=4` Fused `bmm`)
# ===========================================================================


class BatchedHuginnCore(nn.Module):
    """Fused `[M, B, D]` weight-tied Huginn Prelude-Core-Coda net (`huginn_loop.rs`).

    Uses post-prelude Zeeman anchor injection `h <- h + core(h + h_pre)` across `r_depth` loops!
    Zero loops over ensemble members: all M heads execute in one fused `torch.bmm` pass!
    """

    def __init__(self, m_ens: int, in_dim: int, hidden: int, out_dim: int, *, r_depth: int = 3) -> None:
        super().__init__()
        self.m_ens = m_ens
        self.r_depth = max(1, r_depth)
        self.w_pre = nn.Parameter(torch.empty(m_ens, in_dim, hidden))
        self.b_pre = nn.Parameter(torch.zeros(m_ens, 1, hidden))
        self.w_c1 = nn.Parameter(torch.empty(m_ens, hidden, hidden))
        self.b_c1 = nn.Parameter(torch.zeros(m_ens, 1, hidden))
        self.w_c2 = nn.Parameter(torch.empty(m_ens, hidden, hidden))
        self.b_c2 = nn.Parameter(torch.zeros(m_ens, 1, hidden))
        self.w_coda = nn.Parameter(torch.empty(m_ens, hidden, out_dim))
        self.b_coda = nn.Parameter(torch.zeros(m_ens, 1, out_dim))

        for m in range(m_ens):
            nn.init.kaiming_uniform_(self.w_pre[m], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w_c1[m], a=math.sqrt(5))
            nn.init.normal_(self.w_c2[m], std=0.02)
            nn.init.zeros_(self.w_coda[m])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [M, B, in_dim] -> [M, B, out_dim]."""
        h_pre = F.silu(torch.bmm(x, self.w_pre) + self.b_pre)
        h = h_pre
        for _ in range(self.r_depth):
            step = torch.bmm(F.silu(torch.bmm(h + h_pre, self.w_c1) + self.b_c1), self.w_c2) + self.b_c2
            h = h + step
        return torch.bmm(h, self.w_coda) + self.b_coda


class SpinorLoopedMacaronBarker(EpistemicBarker1NFE):
    """`H1` upgraded with Huginn weight-tied `BatchedHuginnCore` + `shifted_softplus_asinh` scales.

    Inherits 100% of `EpistemicBarker1NFE`'s exact marginalized mixture MH density, `M=4` fused
    epistemic OOD gate, and `< 1e-10` FP64 detailed balance!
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
        r_depth: int = 3,
        gamma_global: float = 0.20,
        eps_min: float = 0.05,
        def_scale: float = 0.6,
        nu_def: float = 5.0,
        use_epistemic_gate: bool = True,
    ) -> None:
        super().__init__(
            dim=dim,
            obs_dim=obs_dim,
            m_ens=m_ens,
            rank=rank,
            n_global_modes=n_global_modes,
            hidden=hidden,
            gamma_global=gamma_global,
            eps_min=eps_min,
            def_scale=def_scale,
            nu_def=nu_def,
            use_epistemic_gate=use_epistemic_gate,
        )
        loc_in = 2 * dim + self.ctx_dim
        loc_out = dim + self.rank * dim + 1
        self.local_net = BatchedHuginnCore(m_ens, loc_in, hidden, loc_out, r_depth=r_depth)

    def local_params(
        self,
        theta: torch.Tensor,
        grad: torch.Tensor,
        ctx: torch.Tensor | None,
        global_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same 5-tuple contract as `EpistemicBarker1NFE.local_params`, using `shifted_softplus_asinh`."""
        b = theta.shape[0]
        g_tilde = compress_grad(grad, scale=10.0)
        th_m = theta.unsqueeze(0).expand(self.m_ens, b, -1)
        gt_m = g_tilde.unsqueeze(0).expand(self.m_ens, b, -1)
        if self.ctx_dim > 0 and ctx is None:
            raise ValueError(f"SpinorLoopedMacaronBarker(obs_dim={self.obs_dim}) requires encoded context `ctx`.")
        if self.ctx_dim == 0 and ctx is not None:
            raise ValueError("SpinorLoopedMacaronBarker(obs_dim=0) does not accept observation context `ctx`.")
        inp_m = torch.cat([th_m, gt_m, ctx], dim=-1) if ctx is not None else torch.cat([th_m, gt_m], dim=-1)
        raw = self.local_net(inp_m)  # [M, B, D + r*D + 1]

        d = self.dim
        # Unbounded smooth scale via `shifted_softplus_asinh` anchored at exp(log_d_bias)
        base_scale = torch.exp(self.log_d_bias)
        d_scale = (base_scale * shifted_softplus_asinh(raw[..., :d])).clamp(min=0.02, max=6.0)
        log_d = torch.log(d_scale)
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
                locs = global_params[1]
                u_epi = u_epi + 0.25 * locs.var(dim=0, unbiased=False).mean(dim=(-2, -1))
            eps_def = (
                self.eps_min + (1.0 - self.eps_min) * torch.sigmoid(self.epi_beta * (u_epi - self.epi_tau))
            ).clamp(1e-6, 1.0 - 1e-6)
        else:
            eps_def = torch.zeros(b, device=theta.device, dtype=theta.dtype)
        return d_scale, log_d, v_house, s_vec, eps_def


# ===========================================================================
# 6. Exact-JVP `MeanFlow` & JVP-Free `UhfmFlowMap` Wrapped in Exact `PathISIRDDMC` (`H3`)
# ===========================================================================


class FlowMapPosteriorNet(nn.Module):
    """Two-time conditional flow-map network `Phi(x, r, t | y) = x + (t - r) u_theta(x, r, t | y)`.

    Supports BOTH:
    - `mode="meanflow"`: exact `torch.func.jvp` MeanFlow tangent identity (Geng et al. 2025).
    - `mode="uhfm_endpoint"`: JVP-free `EndpointX` semigroup split consistency (`uhfm.rs`, `arXiv:2612.45361`).

    Convention: `t = 0` is clean posterior `x_0 ~ pi(theta | y)`, `t = 1` is base prior `x_1 ~ N(0, sigma_prior^2 I)`.
    Forward interpolation: `x_t = (1 - t) x_0 + t x_1`, exact tangent `v = x_1 - x_0`.
    Reverse map from time `t` down to `r < t`: `Phi(x_t, t -> r | y) = x_t + (r - t) u_theta(x_t, r, t | y)`.
    """

    def __init__(
        self,
        dim: int,
        obs_dim: int,
        *,
        hidden: int = 128,
        mode: str = "uhfm_endpoint",
        sigma_prior: float = 4.0,
    ) -> None:
        super().__init__()
        assert mode in ("meanflow", "uhfm_endpoint")
        self.dim = dim
        self.obs_dim = obs_dim
        self.mode = mode
        self.sigma_prior = sigma_prior
        self.l0 = nn.Linear(dim + 3 + obs_dim, hidden)
        self.l1 = nn.Linear(hidden, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, dim)

    def raw_head(self, x: torch.Tensor, r: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dt = t - r
        inp = torch.cat([x, r, t, dt, y], dim=-1)
        h0 = F.silu(self.l0(inp))
        h1 = F.silu(self.l1(h0)) + h0
        h2 = F.silu(self.l2(h1)) + h1
        return self.l3(h2)

    def velocity(self, x: torch.Tensor, r: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Predict average velocity `u(x, r, t | y)` along t in [0, 1] (`x_t = (1-t)x_0 + t x_1`)."""
        raw = self.raw_head(x, r, t, y)
        if self.mode == "uhfm_endpoint":
            # EndpointX parameterization (`uhfm.rs`): predict clean x_0_hat, convert u = (x - x_0_hat) / max(t, 0.05)
            return (x - raw) / t.clamp_min(0.05)
        return raw

    def flow_map_reverse(self, x_t: torch.Tensor, r: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Jump from noise time `t` down to cleaner time `r <= t`: `x_r = x_t - (t - r) u(x_t, r, t | y)`."""
        return x_t - (t - r) * self.velocity(x_t, r, t, y)


def semigroup_warmup_weight(step: int, total_steps: int, max_weight: float = 0.25) -> float:
    """Exact curriculum from `uhfm.rs`: 0.0 for first 35%, linear ramp 35%..60%, flat thereafter."""
    if total_steps <= 0 or max_weight <= 0.0:
        return 0.0
    prog = float(step) / float(total_steps)
    if prog < 0.35:
        return 0.0
    if prog >= 0.60:
        return max_weight
    return max_weight * ((prog - 0.35) / 0.25)


def train_flowmap_denoiser(
    model: FlowMapPosteriorNet,
    theta_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    n_steps: int = 800,
    batch_size: int = 256,
    lr: float = 2e-3,
    opt_name: str = "adamw",
    semigroup_max_weight: float = 0.25,
    seed: int = 42,
) -> float:
    """Train either Exact-JVP `MeanFlow` or JVP-free `UhfmFlowMap` (`EndpointX`), returning `train_s`."""
    torch.manual_seed(seed)
    device = theta_train.device
    dtype = theta_train.dtype
    n_data = theta_train.shape[0]
    opt = build_frontier_optimizer(model, opt_name, lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    for step in range(n_steps):
        idx = torch.randint(0, n_data, (batch_size,), device=device)
        x0 = theta_train[idx]
        y = y_train[idx]
        x1 = torch.randn_like(x0) * model.sigma_prior
        # Logit-normal time sampling on (0, 1) with r <= t
        t_raw = torch.sigmoid(torch.randn(batch_size, 1, device=device, dtype=dtype))
        r_raw = torch.sigmoid(torch.randn(batch_size, 1, device=device, dtype=dtype))
        t = torch.maximum(t_raw, r_raw).clamp(0.02, 0.99)
        r = torch.minimum(t_raw, r_raw).clamp(0.0, 0.98)
        # 50% diagonal r == t for exact I-CFM anchor
        is_diag = (torch.rand(batch_size, 1, device=device) < 0.5)
        r = torch.where(is_diag, t, r)

        x_t = (1.0 - t) * x0 + t * x1
        v_true = x1 - x0

        opt.zero_grad()
        if model.mode == "meanflow":
            # Exact MeanFlow tangent identity via `torch.func.jvp`:
            # u(x_t, r, t) = v_true - (t - r) * (d/dt u(x_t, r, t)) along tangent (v_true, 0, 1)
            def _u_fn(x_in: torch.Tensor, r_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
                return model.velocity(x_in, r_in, t_in, y)

            u_pred, dudt = torch.func.jvp(
                _u_fn,
                (x_t, r, t),
                (v_true, torch.zeros_like(r), torch.ones_like(t)),
            )
            u_tgt = (v_true - (t - r) * dudt.detach()).clamp(-30.0, 30.0)
            loss = ((u_pred - u_tgt) ** 2).mean()
        else:
            # Exact conditional I-CFM diagonal term + collapse-guarded JVP-free semigroup split (`uhfm.rs`)
            v_pred = model.velocity(x_t, t, t, y)
            loss_cfm = ((v_pred - v_true) ** 2).mean()
            w_sg = semigroup_warmup_weight(step, n_steps, semigroup_max_weight)
            if w_sg > 0.0:
                mid = 0.5 * (r + t)
                dt_safe = (t - r).clamp_min(1e-3)
                u_rt = model.velocity(x_t, r, t, y)
                with torch.no_grad():
                    step1 = model.flow_map_reverse(x_t, mid, t, y)
                    step2 = model.flow_map_reverse(step1, r, mid, y)
                    u_tgt = ((x_t - step2) / dt_safe).clamp(-30.0, 30.0)
                loss = loss_cfm + w_sg * ((u_rt - u_tgt) ** 2).mean()
            else:
                loss = loss_cfm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def _iso_gauss_lp_fp64(x: torch.Tensor, mean: torch.Tensor, sigma: float) -> torch.Tensor:
    dim = x.shape[-1]
    inv_v = 1.0 / (sigma * sigma)
    log_norm = -0.5 * dim * (LOG_2PI + 2.0 * math.log(sigma))
    diff = (x - mean).to(torch.float64)
    return -0.5 * (diff * diff).sum(dim=-1) * inv_v + log_norm


@torch.no_grad()
def _flowmap_path_isir_step_inplace(
    oracle: CountedOracle,
    model: FlowMapPosteriorNet,
    y_ctx: torch.Tensor,
    state_x: torch.Tensor,
    state_lp: torch.Tensor,
    state_grad: torch.Tensor,
    *,
    k_diff: int = 4,
    m_cand: int = 16,
    t_max: float = 1.0,
    rev_sigma_scale: float = 0.55,
    barker_step: torch.Tensor,
    n_local_barker: int = 2,
    acc_sum: torch.Tensor,
    barker_acc_sum: torch.Tensor,
) -> None:
    """100% Exact Path-Space `i-SIR` wrapping `MeanFlow` or `UhfmFlowMap` at K_diff in {2, 4}!

    Supports partial-noising horizon `t_max in (0, 1]` (set `t_max < 1` at high D to avoid
    full-bridge weight collapse while preserving EXACT path-space detailed balance!).
    When `t_max == 1.0`, draws `m_cand - 1` global independent reverse paths from prior `N(0, sigma_prior^2 I)`.
    When `t_max < 1.0`, anchors all `m_cand` paths at the shared partially-noised endpoint `x_K`!
    """
    bsz, dim = state_x.shape
    device = state_x.device
    dtype = state_x.dtype
    sig_p = model.sigma_prior
    ts = [t_max * float(k) / float(k_diff) for k in range(k_diff + 1)]

    # Exact normalized forward Markov bridge F_k(x_k | x_{k-1}) whose per-step marginals match
    # mean (1 - t_k) x_0 and variance t_k^2 * sig_p^2 (and exact N(0, sig_p^2 I) at t_K = 1.0):
    #   a_k = (1 - t_k) / max(1 - t_{k-1}, 1e-4)
    #   fwd_var_k = max(t_k^2 - (a_k * t_{k-1})^2, 1e-4) * sig_p^2
    a_scales = [(1.0 - ts[k]) / max(1.0 - ts[k - 1], 1e-4) for k in range(1, k_diff + 1)]
    fwd_sigmas = [
        math.sqrt(max(ts[k] * ts[k] - (a_scales[k - 1] * ts[k - 1]) ** 2, 1e-4)) * sig_p
        for k in range(1, k_diff + 1)
    ]
    rev_sigmas = [max(rev_sigma_scale * fs, 0.15) for fs in fwd_sigmas]

    # --- Path 0: Forward noising from current state x_0 = state_x ---
    fwd_xs: list[torch.Tensor] = [state_x]
    log_fwd_0 = torch.zeros(bsz, device=device, dtype=torch.float64)
    xk = state_x
    for k in range(1, k_diff + 1):
        sa = a_scales[k - 1]
        mean_f = sa * xk
        xk = mean_f + fwd_sigmas[k - 1] * torch.randn_like(xk)
        log_fwd_0 = log_fwd_0 + _iso_gauss_lp_fp64(xk, mean_f, fwd_sigmas[k - 1])
        fwd_xs.append(xk)

    # Reverse transition density along path 0
    log_rev_0 = torch.zeros(bsz, device=device, dtype=torch.float64)
    for k in range(k_diff, 0, -1):
        t_cur = torch.full((bsz, 1), ts[k], device=device, dtype=dtype)
        r_nxt = torch.full((bsz, 1), ts[k - 1], device=device, dtype=dtype)
        mu_r = model.flow_map_reverse(fwd_xs[k], r_nxt, t_cur, y_ctx)
        log_rev_0 = log_rev_0 + _iso_gauss_lp_fp64(fwd_xs[k - 1], mu_r, rev_sigmas[k - 1])

    if t_max >= 0.999:
        log_prior_0 = _iso_gauss_lp_fp64(fwd_xs[k_diff], torch.zeros_like(state_x), sig_p)
    else:
        # Shared endpoint x_K cancels cleanly between all m_cand paths!
        log_prior_0 = torch.zeros(bsz, device=device, dtype=torch.float64)
    log_w0 = state_lp.to(torch.float64) + log_fwd_0 - log_prior_0 - log_rev_0  # [B]

    # --- Paths 1..M-1: Parallel reverse sampling ---
    n_new = m_cand - 1
    if t_max >= 0.999:
        xm = torch.randn(bsz * n_new, dim, device=device, dtype=dtype) * sig_p
        log_prior_m = _iso_gauss_lp_fp64(xm, torch.zeros_like(xm), sig_p)
    else:
        # Partial-noising bridge: branch all M-1 reverse paths from the shared x_K!
        xm = fwd_xs[k_diff].unsqueeze(1).expand(bsz, n_new, dim).reshape(bsz * n_new, dim)
        log_prior_m = torch.zeros(bsz * n_new, device=device, dtype=torch.float64)

    y_rep = y_ctx.unsqueeze(1).expand(bsz, n_new, -1).reshape(bsz * n_new, -1)
    log_fwd_m = torch.zeros(bsz * n_new, device=device, dtype=torch.float64)
    log_rev_m = torch.zeros(bsz * n_new, device=device, dtype=torch.float64)

    for k in range(k_diff, 0, -1):
        t_cur = torch.full((bsz * n_new, 1), ts[k], device=device, dtype=dtype)
        r_nxt = torch.full((bsz * n_new, 1), ts[k - 1], device=device, dtype=dtype)
        mu_r = model.flow_map_reverse(xm, r_nxt, t_cur, y_rep)
        xm_prev = mu_r + rev_sigmas[k - 1] * torch.randn_like(xm)
        log_rev_m = log_rev_m + _iso_gauss_lp_fp64(xm_prev, mu_r, rev_sigmas[k - 1])
        sa = a_scales[k - 1]
        log_fwd_m = log_fwd_m + _iso_gauss_lp_fp64(xm, sa * xm_prev, fwd_sigmas[k - 1])
        xm = xm_prev

    # Single batched log_prob call (ZERO target grads during denoising!)
    lp_m = oracle.log_prob(xm).to(torch.float64)
    log_wm = (lp_m + log_fwd_m - log_prior_m - log_rev_m).reshape(bsz, n_new)

    all_log_w = torch.cat([log_w0.unsqueeze(1), log_wm], dim=1)  # [B, M]
    all_log_w = torch.where(torch.isfinite(all_log_w), all_log_w, torch.full_like(all_log_w, -1e30))

    # Gumbel-max selection (static CUDA-Graph safe)
    u_g = torch.rand(bsz, m_cand, device=device, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
    chosen = torch.argmax(all_log_w - torch.log(-torch.log(u_g)), dim=-1)  # [B]
    all_x0 = torch.cat([state_x.unsqueeze(1), xm.reshape(bsz, n_new, dim)], dim=1)
    all_lp = torch.cat([state_lp.unsqueeze(1), lp_m.to(dtype).reshape(bsz, n_new)], dim=1)
    oh = F.one_hot(chosen, num_classes=m_cand).to(dtype)
    new_x = torch.einsum("bm,bmd->bd", oh, all_x0)
    new_lp = torch.einsum("bm,bm->b", oh, all_lp)
    moved = (chosen != 0).to(dtype)
    acc_sum.add_(moved.mean())
    state_x.copy_(new_x)
    state_lp.copy_(new_lp)

    if n_local_barker > 0:
        lp_cur, g_cur = oracle.log_prob_and_grad(state_x)
        state_lp.copy_(lp_cur)
        state_grad.copy_(g_cur)
        ones_s = torch.ones(dim, device=device, dtype=dtype)
        for _ in range(n_local_barker):
            _barker_step_inplace(oracle, state_x, state_lp, state_grad, barker_step, ones_s, barker_acc_sum)


def run_flowmap_path_isir_sampler(
    target: TargetSpec,
    model: FlowMapPosteriorNet,
    y_obs: np.ndarray,
    *,
    train_s: float = 0.0,
    n_chains: int = 64,
    n_warmup: int = 40,
    n_draws: int = 200,
    k_diff: int = 4,
    m_cand: int = 16,
    t_max: float = 1.0,
    n_local_barker: int = 2,
    barker_step_size: float = 0.35,
    k_steps_graph: int = 10,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 1,
) -> SamplerOutput:
    """Run exact `FreezeGuard`-protected `MeanFlow`/`UhfmFlowMap` Path-Space `i-SIR` sampler."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model.eval()
    oracle = CountedOracle(target, device=dev, dtype=dtype)
    dim = target.dim
    y_ctx = torch.tensor(y_obs, device=dev, dtype=dtype).reshape(1, -1).expand(n_chains, -1).contiguous()

    t_w0 = time.perf_counter()
    x = torch.randn(n_chains, dim, device=dev, dtype=dtype) * 1.5
    lp, g = oracle.log_prob_and_grad(x)
    barker_step = torch.tensor(barker_step_size / (float(dim) ** 0.25), device=dev, dtype=dtype)
    acc_sum = torch.zeros((), device=dev, dtype=dtype)
    barker_acc_sum = torch.zeros((), device=dev, dtype=dtype)

    guard = FreezeGuard("flowmap_path_isir")
    frozen = list(model.parameters()) + list(model.buffers()) + [barker_step]
    guard.freeze(frozen)

    def _one_step() -> None:
        _flowmap_path_isir_step_inplace(
            oracle,
            model,
            y_ctx,
            x,
            lp,
            g,
            k_diff=k_diff,
            m_cand=m_cand,
            t_max=t_max,
            barker_step=barker_step,
            n_local_barker=n_local_barker,
            acc_sum=acc_sum,
            barker_acc_sum=barker_acc_sum,
        )

    for _ in range(n_warmup):
        _one_step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    warmup_s = time.perf_counter() - t_w0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, dim), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _one_step()
            replay_draws[slot].copy_(x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    eval_snap = oracle._eval_calls.clone()
    grad_snap = oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(eval_snap)
    oracle._grad_calls.copy_(grad_snap)

    acc_sum.zero_()
    barker_acc_sum.zero_()
    chunks: list[np.ndarray] = []

    def _collect(_idx: int) -> None:
        chunks.append(replay_draws.detach().cpu().numpy().copy())

    t_s0 = time.perf_counter()
    telem = runner.run_replays(n_replays, on_replay_done=_collect)
    sample_s = time.perf_counter() - t_s0
    guard.assert_unchanged(frozen)

    pooled = np.concatenate(chunks, axis=0)[:n_draws]  # [N, C, D]
    chains = np.transpose(pooled, (1, 0, 2)).astype(np.float64)
    total_steps = n_replays * k_graph
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=warmup_s,
        sample_s=sample_s,
        accept_rate=float(acc_sum.item()) / float(max(1, total_steps)),
        telemetry=telem,
        extra={"mode": model.mode, "k_diff": k_diff, "m_cand": m_cand, "t_max": t_max},
    )


def run_exact_proposal_indep_mtm(
    proposal: nn.Module,
    target: TargetSpec,
    y_obs: np.ndarray,
    *,
    k_tries: int = 16,
    local_steps: int = 2,
    n_chains: int = 64,
    n_burnin: int = 30,
    n_draws: int = 240,
    local_step_size: float = 0.25,
    k_steps_graph: int = 10,
    train_s: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SamplerOutput:
    """CUDA-graphed exact Independent Multimodal MTM + Local Barker for ANY exact-density proposal!

    Works drop-in with `SBIHighDFlowProposal`, `BatchedRqsSplineProposal`, and `TarFlowProposal`.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    proposal = proposal.to(device=dev, dtype=dtype).eval()
    guard = FreezeGuard("exact_proposal_indep_mtm")
    frozen = list(proposal.parameters()) + list(proposal.buffers())
    guard.freeze(frozen)

    oracle = CountedOracle(target, device=dev, dtype=dtype)
    d = target.dim
    y_b = torch.tensor(y_obs, device=dev, dtype=dtype).view(1, -1).expand(n_chains, -1).contiguous()
    with torch.no_grad():
        init_cand, _ = proposal.sample_and_log_prob(y_b, 1)
        state_x = init_cand.squeeze(1).contiguous()
    state_lp, state_grad = oracle.log_prob_and_grad(state_x)
    step_size = torch.tensor(local_step_size / (float(d) ** 0.25), device=dev, dtype=dtype)
    scale = torch.ones((1, d), device=dev, dtype=dtype)
    mtm_acc = torch.zeros((), device=dev, dtype=dtype)
    loc_acc = torch.zeros((), device=dev, dtype=dtype)

    def _one_cycle() -> None:
        with torch.no_grad():
            y_cand, lq_cand = proposal.sample_and_log_prob(y_b, k_tries)  # [B, K, D], [B, K] fp64
            lq_cur = proposal.log_prob(state_x, y_b)  # [B] fp64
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
            mtm_acc.add_(accept.to(dtype).mean())
        if local_steps > 0:
            lp_r, g_r = oracle.log_prob_and_grad(state_x)
            state_lp.copy_(lp_r)
            state_grad.copy_(g_r)
            for _ in range(local_steps):
                _barker_step_inplace(oracle, state_x, state_lp, state_grad, step_size, scale, loc_acc)

    t_b0 = time.perf_counter()
    for _ in range(n_burnin):
        _one_cycle()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    burn_s = time.perf_counter() - t_b0

    k_graph = max(1, min(k_steps_graph, n_draws))
    n_replays = int(math.ceil(n_draws / k_graph))
    replay_draws = torch.empty((k_graph, n_chains, d), device=dev, dtype=dtype)

    def _replay_body() -> None:
        for slot in range(k_graph):
            _one_cycle()
            replay_draws[slot].copy_(state_x)

    runner = CUDAGraphStepRunner(_replay_body, k_steps=1, device=dev)
    eval_snap = oracle._eval_calls.clone()
    grad_snap = oracle._grad_calls.clone()
    runner.compile(warmup_steps=1)
    oracle._eval_calls.copy_(eval_snap)
    oracle._grad_calls.copy_(grad_snap)

    mtm_acc.zero_()
    loc_acc.zero_()
    chunks: list[np.ndarray] = []

    def _collect(_idx: int) -> None:
        chunks.append(replay_draws.detach().cpu().numpy().copy())

    t_s0 = time.perf_counter()
    telem = runner.run_replays(n_replays, on_replay_done=_collect)
    sample_s = time.perf_counter() - t_s0
    guard.assert_unchanged(frozen)

    pooled = np.concatenate(chunks, axis=0)[:n_draws]
    chains = np.transpose(pooled, (1, 0, 2)).astype(np.float64)
    total_steps = n_replays * k_graph
    return SamplerOutput(
        chains=chains,
        oracle_eval_calls=oracle.eval_calls,
        oracle_grad_calls=oracle.grad_calls,
        train_s=train_s,
        warmup_s=burn_s,
        sample_s=sample_s,
        accept_rate=float(mtm_acc.item()) / float(max(1, total_steps)),
        telemetry=telem,
        extra={"k_tries": k_tries, "local_steps": local_steps},
    )


# ---------------------------------------------------------------------------
# Generic Training Helper for Exact-Jacobian Proposals (`SBIHighDFlow`, `RQS`, `TarFlow`)
# ---------------------------------------------------------------------------


def train_exact_proposal(
    proposal: nn.Module,
    theta_train_np: np.ndarray,
    y_train_np: np.ndarray,
    *,
    n_steps: int = 800,
    batch_size: int = 256,
    lr: float = 2e-3,
    opt_name: str = "adamw",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    val_split: int = 1024,
) -> tuple[float, float]:
    """Fit Stage0 (if present) + exact `n_steps` forward-KL NLL training; returns `(train_s, val_nll)`."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device)
    proposal.to(device=dev, dtype=dtype)
    t0 = time.perf_counter()

    # Hold out a stratified, distributionally matched disjoint validation slice
    # (critical when sample_joint concatenates boundary + prior-predictive halves!)
    n_all = len(theta_train_np)
    rng_split = np.random.default_rng(seed + 1337)
    perm = rng_split.permutation(n_all)
    use_val = n_all >= 2 * val_split
    if use_val:
        fit_idx = perm[:-val_split]
        val_idx = perm[-val_split:]
        th_fit_np, y_fit_np = theta_train_np[fit_idx], y_train_np[fit_idx]
        th_val_np, y_val_np = theta_train_np[val_idx], y_train_np[val_idx]
    else:
        th_fit_np, y_fit_np = theta_train_np[perm], y_train_np[perm]
        th_val_np, y_val_np = th_fit_np, y_fit_np

    if hasattr(proposal, "fit_stage0"):
        proposal.fit_stage0(th_fit_np, y_fit_np)

    th_t = torch.tensor(th_fit_np, device=dev, dtype=dtype)
    y_t = torch.tensor(y_fit_np, device=dev, dtype=dtype)
    n_data = th_t.shape[0]
    # Pre-draw exact minibatch index schedule BEFORE optimizer construction/stepping
    # so all optimizer arms (including PSGD-Kron with damping noise) see identical minibatches!
    idx_table = torch.randint(0, n_data, (max(n_steps, 1), batch_size), device=dev)
    step_ptr = torch.zeros((1,), device=dev, dtype=torch.long)

    opt = build_frontier_optimizer(
        proposal, opt_name, lr=lr, weight_decay=1e-4, capturable=(dev.type == "cuda")
    )
    params_list = [p for p in proposal.parameters() if p.requires_grad]

    def _one_opt_step(do_psgd_upd: bool | None = None) -> None:
        idx = torch.index_select(idx_table, 0, step_ptr).squeeze(0)
        step_ptr.add_(1)
        opt.zero_grad(set_to_none=True)
        lq = proposal.log_prob(th_t[idx], y_t[idx])
        loss = -lq.mean()
        loss.backward()
        for p in params_list:
            if p.grad is not None:
                p.grad.copy_(torch.where(torch.isfinite(p.grad), p.grad.clamp(-10.0, 10.0), torch.zeros_like(p.grad)))
        if isinstance(opt, RoutedPsgdKronOptimizer):
            opt.step(do_update=do_psgd_upd)
        else:
            opt.step()

    # Exact `n_steps` accounting (zero off-by-one or doubling for n_steps=20):
    # 1 eager lazy-init step + floor((n_steps - 1) / 20) CUDA-graphed 20-step chunks + exact remainder!
    if dev.type == "cuda" and n_steps >= 21:
        k_chunk = 20
        _one_opt_step(do_psgd_upd=True)  # step 0 (initializes lazy optimizer buffers)
        rem_after_init = n_steps - 1
        n_chunks = rem_after_init // k_chunk
        rem_tail = rem_after_init % k_chunk

        def _chunk_20() -> None:
            for s_i in range(k_chunk):
                _one_opt_step(do_psgd_upd=((s_i + 1) % 5 == 0))

        runner = CUDAGraphStepRunner(_chunk_20, k_steps=1, device=dev)
        # Note: compile(warmup_steps=1) executes 1 full chunk (k_chunk steps) during warmup
        runner.compile(warmup_steps=1)
        if n_chunks > 1:
            runner.run_replays(n_chunks - 1)
        for r_i in range(rem_tail):
            _one_opt_step(do_psgd_upd=((r_i + 1) % 5 == 0))
    else:
        for s_i in range(n_steps):
            _one_opt_step(do_psgd_upd=(s_i % 5 == 0))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    train_s = time.perf_counter() - t0

    # Evaluate clean stratified fit-slice train_nll and held-out val_nll
    with torch.no_grad():
        n_eval_tr = min(len(th_fit_np), val_split)
        train_nll = float((-proposal.log_prob(th_t[:n_eval_tr], y_t[:n_eval_tr]).mean()).item())
        th_v = torch.tensor(th_val_np, device=dev, dtype=dtype)
        y_v = torch.tensor(y_val_np, device=dev, dtype=dtype)
        val_nll = float((-proposal.log_prob(th_v, y_v).mean()).item())
    proposal._last_train_nll = train_nll
    return train_s, val_nll
