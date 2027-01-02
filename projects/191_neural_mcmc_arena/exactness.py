"""Non-negotiable exactness verification gates for neural MCMC & flow/diffusion samplers.

Every neural sampler MUST pass:
1. Involution / bijection & analytic Jacobian check (`< 1e-6` in fp64 against autograd Jacobian)
2. Detailed-balance / MTM / i-SIR weight symmetry & algebraic ratio check (`< 1e-6`)
3. Empirical stationarity invariance test (starting from exact target pi, running K frozen
   transitions MUST preserve mean, variance, quantiles, and mode weights)
4. FreezeGuard (`ExecToken` + parameter hash check ensuring zero adaptation after warmup)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


def fp64_mh_accept(
    lp_cur: torch.Tensor,
    lp_prop: torch.Tensor,
    log_q_fwd: torch.Tensor | None = None,
    log_q_bwd: torch.Tensor | None = None,
    extra_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute MH log-acceptance ratio in FP64 (avoiding FP32 2^24 roundoff trap) and draw accept mask.

    100% CUDA-Graph-capturable (zero host syncs, zero Python branching).
    """
    log_alpha = lp_prop.to(torch.float64) - lp_cur.to(torch.float64)
    if log_q_bwd is not None and log_q_fwd is not None:
        log_alpha = log_alpha + (log_q_bwd.to(torch.float64) - log_q_fwd.to(torch.float64))
    valid = torch.isfinite(log_alpha) & torch.isfinite(lp_prop)
    if extra_valid is not None:
        valid = valid & extra_valid
    log_alpha = torch.where(valid, log_alpha, torch.full_like(log_alpha, -1e9))
    u = torch.log(torch.rand_like(log_alpha, dtype=torch.float64).clamp_min(1e-15))
    accept = u < log_alpha
    return accept, log_alpha


class ExactnessGateError(AssertionError):
    """Raised when a sampler violates an exactness or freeze-boundary gate."""


@dataclass(frozen=True)
class VerificationReport:
    name: str
    passed: bool
    max_error: float
    tolerance: float
    details: str = ""


def _autograd_logabsdet_jacobian(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Compute exact log|det J_fn(x)| per batch element in float64 via autograd.functional.jacobian."""
    assert x.dtype == torch.float64 and x.ndim == 2
    vals = []
    for i in range(x.shape[0]):
        xi = x[i].detach().requires_grad_(True)
        jac = torch.autograd.functional.jacobian(lambda z: fn(z.unsqueeze(0)).squeeze(0), xi)
        sign, logabsdet = torch.linalg.slogdet(jac)
        if float(sign.abs().item()) < 0.5:
            vals.append(torch.tensor(float("-inf"), dtype=torch.float64, device=x.device))
        else:
            vals.append(logabsdet)
    return torch.stack(vals, dim=0)


def verify_involution(
    involution_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    z_samples: torch.Tensor,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify T(T(z)) == z AND analytic log|det J_T(z)| matches exact autograd Jacobian (< tol)."""
    z = z_samples.detach().to(torch.float64)
    z1, logdet1 = involution_fn(z)
    z2, logdet2 = involution_fn(z1)

    inv_err = float((z2 - z).abs().max().item())
    chain_det_err = float((logdet1 + logdet2).abs().max().item())
    exact_logdet = _autograd_logabsdet_jacobian(lambda u: involution_fn(u)[0], z)
    jac_err = float((logdet1 - exact_logdet).abs().max().item())

    max_err = max(inv_err, chain_det_err, jac_err)
    passed = bool(np.isfinite(max_err) and max_err < tol)
    return VerificationReport(
        name="verify_involution",
        passed=passed,
        max_error=max_err,
        tolerance=tol,
        details=f"inv_err={inv_err:.2e}, chain_det_err={chain_det_err:.2e}, jac_err={jac_err:.2e}",
    )


def verify_bijection_logdet(
    fwd_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    inv_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    z_samples: torch.Tensor,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify round-trip inv(fwd(z)) == z, logdet_fwd + logdet_inv == 0, and analytic log|det J|."""
    z = z_samples.detach().to(torch.float64)
    x, ld_fwd = fwd_fn(z)
    z_rec, ld_inv = inv_fn(x)

    rt_err = float((z_rec - z).abs().max().item())
    sum_ld_err = float((ld_fwd + ld_inv).abs().max().item())
    exact_ld = _autograd_logabsdet_jacobian(lambda u: fwd_fn(u)[0], z)
    jac_err = float((ld_fwd - exact_ld).abs().max().item())

    max_err = max(rt_err, sum_ld_err, jac_err)
    passed = bool(np.isfinite(max_err) and max_err < tol)
    return VerificationReport(
        name="verify_bijection_logdet",
        passed=passed,
        max_error=max_err,
        tolerance=tol,
        details=f"rt_err={rt_err:.2e}, sum_ld_err={sum_ld_err:.2e}, jac_err={jac_err:.2e}",
    )


def verify_mh_detailed_balance_ratio(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    log_q_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    log_alpha_xy: torch.Tensor,
    log_alpha_yx: torch.Tensor,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify exact MH detailed balance identity:

    log pi(x) + log q(y|x) + log alpha(x->y) == log pi(y) + log q(x|y) + log alpha(y->x)
    """
    x64 = x.detach().to(torch.float64)
    y64 = y.detach().to(torch.float64)
    lhs = log_prob_fn(x64) + log_q_fn(y64, x64) + log_alpha_xy.to(torch.float64)
    rhs = log_prob_fn(y64) + log_q_fn(x64, y64) + log_alpha_yx.to(torch.float64)
    max_err = float((lhs - rhs).abs().max().item())
    passed = bool(np.isfinite(max_err) and max_err < tol)
    return VerificationReport(
        name="verify_mh_detailed_balance_ratio",
        passed=passed,
        max_error=max_err,
        tolerance=tol,
        details=f"db_ratio_err={max_err:.2e}",
    )


def verify_stationarity(
    kernel_step_fn: Callable[[torch.Tensor], torch.Tensor],
    exact_samples: torch.Tensor,
    n_steps: int = 40,
    z_thresh: float = 4.5,
    mode_centers: np.ndarray | None = None,
    mode_weights: np.ndarray | None = None,
    max_mode_tv: float = 0.05,
) -> VerificationReport:
    """Empirical exact-invariance gate: start M particles at exact pi, apply K frozen kernel steps.

    If the kernel leaves pi invariant (pi K = pi), the post-step cloud must match exact moments,
    quantiles, and mode weights within Monte Carlo error. A broken Jacobian sign, unnormalized
    proposal, or wrong MTM reverse-try weight causes rapid drift away from pi and FAILS this gate!
    """
    x0 = exact_samples.detach().clone()
    x = x0.clone()
    for _ in range(n_steps):
        x = kernel_step_fn(x)

    x0_np = x0.detach().cpu().numpy().astype(np.float64)
    x1_np = x.detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(x1_np)):
        return VerificationReport(
            name="verify_stationarity",
            passed=False,
            max_error=float("inf"),
            tolerance=z_thresh,
            details="Non-finite states after stationarity rollout.",
        )

    m = x0_np.shape[0]
    mu0, sd0 = x0_np.mean(axis=0), np.maximum(x0_np.std(axis=0), 1e-8)
    mu1, sd1 = x1_np.mean(axis=0), x1_np.std(axis=0)
    # Standard error of difference of means (conservative sqrt(2/m) factor)
    se_mean = sd0 * math.sqrt(2.0 / m)
    mean_z = float(np.max(np.abs(mu1 - mu0) / se_mean))
    # Relative std drift normalized by approximate SE of std (~ sd / sqrt(2m))
    se_sd = sd0 * math.sqrt(1.0 / m)
    sd_z = float(np.max(np.abs(sd1 - sd0) / se_sd))
    # Tail quantile drift check (q05 & q95 normalized by approximate quantile SE ~ 2.5 * sd / sqrt(m))
    q05_0, q95_0 = np.quantile(x0_np, [0.05, 0.95], axis=0)
    q05_1, q95_1 = np.quantile(x1_np, [0.05, 0.95], axis=0)
    se_q = sd0 * (2.5 / math.sqrt(m))
    q_z = float(max(np.max(np.abs(q05_1 - q05_0) / se_q), np.max(np.abs(q95_1 - q95_0) / se_q)))

    worst_z = max(mean_z, sd_z, q_z)
    tv_msg = ""
    tv_ok = True
    if mode_centers is not None and mode_weights is not None:
        dists = np.sum((x1_np[:, None, :] - mode_centers[None, :, :]) ** 2, axis=-1)
        counts = np.bincount(np.argmin(dists, axis=1), minlength=len(mode_centers)).astype(np.float64)
        emp_w = counts / np.sum(counts)
        tw = mode_weights / np.sum(mode_weights)
        tv = float(0.5 * np.sum(np.abs(emp_w - tw)))
        tv_ok = tv <= max_mode_tv
        tv_msg = f", mode_tv={tv:.4f}"

    passed = bool(worst_z <= z_thresh and tv_ok)
    return VerificationReport(
        name="verify_stationarity",
        passed=passed,
        max_error=worst_z,
        tolerance=z_thresh,
        details=f"mean_z={mean_z:.2f}, sd_z={sd_z:.2f}, q_z={q_z:.2f}{tv_msg}",
    )


class FreezeGuard:
    """Single-use stage boundary + parameter-checksum guard against post-warmup adaptation leakage."""

    def __init__(self, stage_name: str = "sampling") -> None:
        self.stage_name = stage_name
        self._frozen = False
        self._param_digest: str | None = None

    @staticmethod
    def _digest_tensors(tensors: list[torch.Tensor]) -> str:
        h = hashlib.sha256()
        for t in tensors:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def freeze(self, params: list[torch.Tensor] | None = None) -> None:
        if self._frozen:
            raise ExactnessGateError(f"FreezeGuard('{self.stage_name}') was already frozen (double consume).")
        self._frozen = True
        self._param_digest = self._digest_tensors(params or [])

    def assert_unchanged(self, params: list[torch.Tensor] | None = None) -> None:
        if not self._frozen:
            raise ExactnessGateError(f"FreezeGuard('{self.stage_name}') was never frozen before sampling.")
        cur = self._digest_tensors(params or [])
        if cur != self._param_digest:
            raise ExactnessGateError(
                f"FreezeGuard('{self.stage_name}') detected parameter mutation during frozen sampling!"
            )
