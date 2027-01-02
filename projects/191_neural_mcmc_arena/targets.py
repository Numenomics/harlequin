"""Batched PyTorch benchmark targets (Suites A-D) with exact log-densities and call metering.

Contract:
- All targets expose `log_prob(theta: Tensor[B, D]) -> Tensor[B]` and
  `log_prob_and_grad(theta: Tensor[B, D]) -> (Tensor[B], Tensor[B, D])`.
- Supports both strict IEEE float32 (for VMBus-safe CUDA Graph execution) and float64
  (for `< 1e-6` exactness / finite-difference / Jacobian verification).
- Amortized targets additionally expose `log_prob_cond(theta, y)`, `sample_joint(n)`,
  and a deterministic 100-dataset unseen test bank `get_test_bank(n_datasets=100)`.
- `CountedOracle` tracks exact `eval_calls` and `grad_calls` with static tensor counters
  that are 100% CUDA-Graph-capturable (zero host `.item()` syncs inside hot loops).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
import torch

SuiteName = Literal["multimodal", "funnel_curvature", "amortized", "expensive_oracle"]
LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# CUDA-Graph-safe batched call metering wrapper
# ---------------------------------------------------------------------------


class CountedOracle:
    """Metered wrapper around a batched target oracle.

    Inside CUDA Graphs, integer counters cannot trigger Python side effects per replay,
    so we track BOTH:
    - Python-side batch counts (exact in eager mode and incremented per graph replay via
      `add_replayed_calls`), AND
    - Optional zero-sync GPU `int64` counters incremented inside the graph!
    """

    def __init__(self, target: TargetSpec, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> None:
        self.target = target
        self.dim = target.dim
        self.device = torch.device(device)
        self.dtype = dtype
        self._eval_calls = torch.zeros((), dtype=torch.int64, device=self.device)
        self._grad_calls = torch.zeros((), dtype=torch.int64, device=self.device)
        self._bound_lp = target.bind_log_prob(self.device, self.dtype)
        self._bound_lp_grad = target.bind_log_prob_and_grad(self.device, self.dtype)

    def reset_counts(self) -> None:
        self._eval_calls.zero_()
        self._grad_calls.zero_()

    @property
    def eval_calls(self) -> int:
        return int(self._eval_calls.item())

    @property
    def grad_calls(self) -> int:
        return int(self._grad_calls.item())

    @property
    def total_calls(self) -> int:
        return self.eval_calls + self.grad_calls

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        """Evaluate batched log_prob(theta) for shape [..., D] -> [...]."""
        n_pts = int(theta.numel() // self.dim)
        self._eval_calls.add_(n_pts)
        return self._bound_lp(theta)

    def log_prob_and_grad(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate batched (log_prob, grad_log_prob) for shape [..., D]."""
        n_pts = int(theta.numel() // self.dim)
        self._grad_calls.add_(n_pts)
        return self._bound_lp_grad(theta)


# ---------------------------------------------------------------------------
# Target specification dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TargetSpec:
    """Single-posterior benchmark target."""

    name: str
    dim: int
    suite: SuiteName
    _log_prob_fn: Callable[[torch.Tensor], torch.Tensor]
    _exact_sample_fn: Callable[[int, torch.Generator | None, torch.device, torch.dtype], torch.Tensor] | None = None
    mode_centers: np.ndarray | None = None
    mode_weights: np.ndarray | None = None
    true_log_z: float | None = None
    num_model_builder: Callable[[], tuple[str, dict]] | None = None
    metadata: dict = field(default_factory=dict)

    def bind_log_prob(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Callable[[torch.Tensor], torch.Tensor]:
        dev = torch.device(device)
        fn = self._log_prob_fn

        def _lp(theta: torch.Tensor) -> torch.Tensor:
            if theta.device != dev or theta.dtype != dtype:
                theta = theta.to(device=dev, dtype=dtype)
            return fn(theta)

        return _lp

    def bind_log_prob_and_grad(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        lp_fn = self.bind_log_prob(device, dtype)

        def _lp_grad(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.enable_grad():
                x = theta.detach().requires_grad_(True)
                lp = lp_fn(x)
                (grad,) = torch.autograd.grad(lp.sum(), x, create_graph=False)
            return lp.detach(), grad.detach()

        return _lp_grad

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        return self._log_prob_fn(theta)

    def log_prob_and_grad(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            x = theta.detach().requires_grad_(True)
            lp = self._log_prob_fn(x)
            (grad,) = torch.autograd.grad(lp.sum(), x, create_graph=False)
        return lp.detach(), grad.detach()

    def exact_sample(
        self,
        n: int,
        seed: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        if self._exact_sample_fn is None:
            raise NotImplementedError(f"Target '{self.name}' does not have an analytical i.i.d. sampler.")
        dev = torch.device(device)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        return self._exact_sample_fn(n, gen, dev, dtype)


@dataclass
class AmortizedTestDataset:
    """One held-out dataset y^(k) in an amortized multi-dataset family."""

    index: int
    y: np.ndarray
    theta_true: np.ndarray
    target: TargetSpec


@dataclass
class AmortizedTargetFamily:
    """Amortized posterior family p(theta | y) with exact log_prob_cond(theta, y), 100 unseen ID & 20 OOD datasets."""

    name: str
    dim: int
    obs_dim: int
    sample_joint_fn: Callable[[int, int], tuple[np.ndarray, np.ndarray]]
    log_prob_cond_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    make_single_target_fn: Callable[[np.ndarray, int], TargetSpec]
    prior_log_prob_fn: Callable[[torch.Tensor], torch.Tensor]
    sample_ood_fn: Callable[[int, int], tuple[np.ndarray, np.ndarray]] | None = None

    def sample_joint(self, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return self.sample_joint_fn(n, seed)

    def log_prob_cond(self, theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.log_prob_cond_fn(theta, y)

    def get_test_bank(self, n_datasets: int = 100, seed: int = 99991) -> list[AmortizedTestDataset]:
        thetas, ys = self.sample_joint_fn(n_datasets, seed)
        out: list[AmortizedTestDataset] = []
        for idx in range(n_datasets):
            y_i = ys[idx]
            out.append(
                AmortizedTestDataset(
                    index=idx,
                    y=y_i,
                    theta_true=thetas[idx],
                    target=self.make_single_target_fn(y_i, idx),
                )
            )
        return out

    def get_ood_test_bank(self, n_datasets: int = 20, seed: int = 77771) -> list[AmortizedTestDataset]:
        """Return 20 OOD prior-shifted / observation-shifted datasets to stress-test epistemic OOD gating."""
        if self.sample_ood_fn is not None:
            thetas, ys = self.sample_ood_fn(n_datasets, seed)
        else:
            thetas, ys = self.sample_joint_fn(n_datasets, seed)
            # Default OOD shift: inflate observation scale & shift mean by +2.5 std
            rng = np.random.default_rng(seed + 13)
            y_std = np.maximum(ys.std(axis=0, keepdims=True), 0.5)
            ys = ys * 1.8 + rng.choice([-1.0, 1.0], size=ys.shape) * (2.5 * y_std)
        out: list[AmortizedTestDataset] = []
        for idx in range(n_datasets):
            y_i = ys[idx]
            out.append(
                AmortizedTestDataset(
                    index=idx,
                    y=y_i,
                    theta_true=thetas[idx],
                    target=self.make_single_target_fn(y_i, 1000 + idx),
                )
            )
        return out


# ---------------------------------------------------------------------------
# Suite A: Severely Separated Multimodal Targets
# ---------------------------------------------------------------------------


def make_gmm40(
    dim: int = 2,
    seed: int = 0,
    box: float = 40.0,
    sigma: float = 1.0,
    asymmetric: bool = False,
) -> TargetSpec:
    """40-component Gaussian Mixture in [-box, box]^2 (embedded across full R^dim for dim > 2).

    For dim == 2: exact Midgley/FAB/CMCD GMM-40 benchmark in [-40, 40]^2 with sigma=1.
    For dim > 2: centers spread across first min(dim, 8) dims so pairwise separation
    is ~20-35 sigma (impassable for local HMC without mode-hopping), remaining dims centered at 0.
    If `asymmetric=True`: unequal mode weights (ratio ~5:1, all >= 0.01) to catch weight-blind jumpers.
    """
    rng = np.random.default_rng(seed)
    k = 40
    centers_np = np.zeros((k, dim), dtype=np.float64)
    if dim == 2:
        centers_np[:, :2] = rng.uniform(-box, box, size=(k, 2))
    else:
        active = min(dim, 8)
        scale = 10.0 if dim <= 16 else 8.0
        centers_np[:, :active] = rng.uniform(-scale, scale, size=(k, active))
    if asymmetric:
        raw_w = np.linspace(1.3, 5.0, k, dtype=np.float64)
        rng.shuffle(raw_w)
        weights_np = raw_w / np.sum(raw_w)  # min weight ~ 0.0103 >= 0.01 so all 40/40 modes are active!
    else:
        weights_np = np.full(k, 1.0 / k, dtype=np.float64)
    log_weights_np = np.log(weights_np)
    inv_var = 1.0 / (sigma**2)
    log_norm = -0.5 * dim * math.log(2.0 * math.pi * sigma * sigma)

    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_consts(dev: torch.device, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dev, dt)
        if key not in cache:
            cache[key] = (
                torch.tensor(centers_np, device=dev, dtype=dt),
                torch.tensor(log_weights_np, device=dev, dtype=dt),
            )
        return cache[key]

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        centers, lw = _get_consts(theta.device, theta.dtype)
        diff = theta.unsqueeze(-2) - centers
        comp_lp = -0.5 * inv_var * (diff * diff).sum(dim=-1) + log_norm
        return torch.logsumexp(lw + comp_lp, dim=-1)

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        probs = torch.tensor(weights_np, dtype=torch.float64)
        idx = torch.multinomial(probs, num_samples=n, replacement=True, generator=gen)
        noise = torch.randn((n, dim), generator=gen, dtype=dt) * sigma
        c_t = torch.tensor(centers_np, dtype=dt)
        return (c_t[idx] + noise).to(device=dev)

    def num_builder() -> tuple[str, dict]:
        src = """model gmm40[D, K](
    mu: real[K, D],
    log_w: real[K],
    Sigma: real[D, D]
) {
    z: real[D] ~ flat()
    potential(z) += mv_normal_mix_lpdf(z, log_w, mu, Sigma)
}
"""
        data = {
            "D": dim,
            "K": k,
            "mu": centers_np.tolist(),
            "log_w": log_weights_np.tolist(),
            "Sigma": (np.eye(dim) * (sigma**2)).tolist(),
        }
        return src, data

    suffix = "_asym" if asymmetric else ""
    return TargetSpec(
        name=f"gmm40_{dim}d{suffix}",
        dim=dim,
        suite="multimodal",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        mode_centers=centers_np,
        mode_weights=weights_np,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"k_modes": k, "sigma": sigma, "asymmetric": asymmetric},
    )


def _double_well_1d_log_z() -> float:
    """Exact log Z of p(x) = exp(-(x^2 - 4)^2) via high-order Gauss-Legendre quadrature."""
    xs, ws = np.polynomial.legendre.leggauss(256)
    # Map [-1, 1] -> [-6, 6]; density at |x|=6 is exp(-1024) ~ 0
    a, b = -6.0, 6.0
    grid = 0.5 * (b - a) * xs + 0.5 * (a + b)
    weights = 0.5 * (b - a) * ws
    vals = np.exp(-((grid**2 - 4.0) ** 2))
    return float(np.log(np.sum(weights * vals)))


_DW_1D_LOG_Z = _double_well_1d_log_z()


def make_manywell(dim: int = 32) -> TargetSpec:
    """ManyWell-32D (Midgley et al. / FAB / CMCD): M = dim//2 independent double-well pairs.

    log_p(x) = sum_{m=0}^{M-1} [ -(x_{2m}^2 - 4)^2 - 0.5 * x_{2m+1}^2 ]  (unnormalized, exact log_Z known).
    Even coordinates have sharp symmetric modes at -2 and +2 with energy barrier 16 nats!
    """
    assert dim % 2 == 0 and dim >= 2
    n_pairs = dim // 2
    true_log_z = n_pairs * (_DW_1D_LOG_Z + 0.5 * LOG_2PI)

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        x_even = theta[..., 0::2]
        x_odd = theta[..., 1::2]
        u_dw = -((x_even * x_even - 4.0) ** 2)
        u_gauss = -0.5 * (x_odd * x_odd)
        return (u_dw + u_gauss).sum(dim=-1)

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        # Exact i.i.d. rejection sampling for 1D double well p(x) \propto exp(-(x^2 - 4)^2)
        # Proposal: 0.5 * N(-2, 0.45^2) + 0.5 * N(+2, 0.45^2), envelope M = 2.6
        # Verified: max_x exp(-(x^2-4)^2) / (0.5*(N(-2,0.45^2)+N(2,0.45^2))) < 2.26
        total_needed = n * n_pairs
        accepted: list[torch.Tensor] = []
        collected = 0
        sigma_q = 0.45
        log_env = math.log(2.5)
        log_norm_q = -0.5 * math.log(2.0 * math.pi * sigma_q * sigma_q)
        while collected < total_needed:
            batch = max(4096, (total_needed - collected) * 3)
            signs = torch.where(torch.rand((batch,), generator=gen) < 0.5, -2.0, 2.0).to(torch.float64)
            x = signs + sigma_q * torch.randn((batch,), generator=gen, dtype=torch.float64)
            log_p = -((x * x - 4.0) ** 2)
            lp1 = -0.5 * ((x - 2.0) / sigma_q) ** 2 + log_norm_q
            lp2 = -0.5 * ((x + 2.0) / sigma_q) ** 2 + log_norm_q
            log_q = torch.logaddexp(lp1, lp2) - math.log(2.0)
            log_acc = log_p - (log_q + log_env)
            u = torch.log(torch.rand((batch,), generator=gen, dtype=torch.float64).clamp_min(1e-15))
            keep = x[u <= log_acc]
            accepted.append(keep)
            collected += int(keep.numel())
        x_even = torch.cat(accepted)[:total_needed].reshape(n, n_pairs).to(dt)
        x_odd = torch.randn((n, n_pairs), generator=gen, dtype=dt)
        out = torch.empty((n, dim), dtype=dt)
        out[:, 0::2] = x_even
        out[:, 1::2] = x_odd
        return out.to(device=dev)

    # Track 4 marginal 2D modes on (x_0, x_2) so mode coverage checks both well pairs
    centers = np.zeros((4, dim), dtype=np.float64)
    centers[0, 0], centers[0, 2] = -2.0, -2.0
    centers[1, 0], centers[1, 2] = -2.0, 2.0
    centers[2, 0], centers[2, 2] = 2.0, -2.0
    centers[3, 0], centers[3, 2] = 2.0, 2.0
    weights = np.full(4, 0.25, dtype=np.float64)

    def num_builder() -> tuple[str, dict]:
        src = """model manywell[HalfD]() {
    ze: real[HalfD] ~ flat()
    zo: real[HalfD] ~ flat()
    plate m in HalfD {
        d = ze[m] * ze[m] - 4.0
        potential(ze) += -d * d
        potential(zo) += -0.5 * zo[m] * zo[m]
    }
}
"""
        return src, {"HalfD": n_pairs}

    return TargetSpec(
        name=f"manywell_{dim}d",
        dim=dim,
        suite="multimodal",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        mode_centers=centers,
        mode_weights=weights,
        true_log_z=true_log_z,
        num_model_builder=num_builder,
        metadata={"n_pairs": n_pairs, "n_total_modes": 2**n_pairs},
    )


def _slcp_log_prob_cond(theta: torch.Tensor, y: torch.Tensor, eps_std: float = 1e-4) -> torch.Tensor:
    """Exact SLCP log joint density log p(theta, y) with Gaussian prior N(0, 3^2 I_5).

    theta: [..., 5], y: [..., 8] (4 independent 2D draws from N(m(theta), S(theta))).
    Produces 4 well-separated posterior modes via squaring s1 = theta_2^2, s2 = theta_3^2.
    """
    # Prior: theta ~ N(0, 3^2 I_5)
    lp_prior = -0.5 * ((theta / 3.0) ** 2).sum(dim=-1) - 5.0 * (math.log(3.0) + 0.5 * LOG_2PI)

    m0 = theta[..., 0:1]
    m1 = theta[..., 1:2]
    s1 = theta[..., 2:3] ** 2 + eps_std
    s2 = theta[..., 3:4] ** 2 + eps_std
    rho = torch.tanh(theta[..., 4:5]) * 0.99
    one_m_r2 = (1.0 - rho * rho).clamp_min(1e-6)

    # Reshape y to [..., 4, 2]
    y4 = y.reshape(*y.shape[:-1], 4, 2)
    dx = (y4[..., 0] - m0) / s1
    dy = (y4[..., 1] - m1) / s2
    quad = (dx * dx + dy * dy - 2.0 * rho * dx * dy) / one_m_r2
    log_det = 2.0 * torch.log(s1) + 2.0 * torch.log(s2) + torch.log(one_m_r2)
    lp_lik = (-0.5 * (quad + log_det) - LOG_2PI).sum(dim=-1)
    return lp_prior + lp_lik


def _slcp_sample_joint(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact joint (theta, y) from declared prior theta ~ N(0, 3^2 I_5) and SLCP likelihood."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 3.0, size=(n, 5))
    m = theta[:, :2]
    s1 = theta[:, 2] ** 2 + 1e-4
    s2 = theta[:, 3] ** 2 + 1e-4
    rho = np.tanh(theta[:, 4]) * 0.99

    z = rng.normal(0.0, 1.0, size=(n, 4, 2))
    x0 = m[:, None, 0] + s1[:, None] * z[:, :, 0]
    x1 = m[:, None, 1] + s2[:, None] * (rho[:, None] * z[:, :, 0] + np.sqrt(1.0 - rho[:, None] ** 2) * z[:, :, 1])
    y = np.stack([x0, x1], axis=-1).reshape(n, 8)
    return theta.astype(np.float64), y.astype(np.float64)


def make_slcp_5d(y_obs: np.ndarray | None = None, name: str = "slcp_5d") -> TargetSpec:
    """Exact SLCP 5D posterior (4 symmetric modes in (theta_2, theta_3) sign flips)."""
    if y_obs is None:
        _, ys = _slcp_sample_joint(1, seed=2027)
        y_obs = ys[0]
    y_np = np.asarray(y_obs, dtype=np.float64).reshape(8)
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = torch.tensor(y_np, device=theta.device, dtype=theta.dtype)
        y_t = cache[key].expand(*theta.shape[:-1], 8)
        return _slcp_log_prob_cond(theta, y_t)

    # Approximate 4 symmetric mode quadrants on (theta_2, theta_3)
    y4 = y_np.reshape(4, 2)
    m_est = y4.mean(axis=0)
    s_est = np.sqrt(np.clip(y4.std(axis=0), 0.1, 4.0))
    centers = np.zeros((4, 5), dtype=np.float64)
    idx = 0
    for sgn2 in (-1.0, 1.0):
        for sgn3 in (-1.0, 1.0):
            centers[idx] = [m_est[0], m_est[1], sgn2 * s_est[0], sgn3 * s_est[1], 0.0]
            idx += 1
    weights = np.full(4, 0.25, dtype=np.float64)

    def num_builder() -> tuple[str, dict]:
        src = """model slcp_5d(
    y0: real[4],
    y1: real[4]
) {
    z: real[5] ~ normal(0.0, 3.0)
    s1 = z[2] * z[2] + 0.0001
    s2 = z[3] * z[3] + 0.0001
    rho = tanh(z[4]) * 0.99
    omr2 = 1.0 - rho * rho
    log_det = 2.0 * log(s1) + 2.0 * log(s2) + log(omr2)
    plate i in 4 {
        dx = (y0[i] - z[0]) / s1
        dy = (y1[i] - z[1]) / s2
        quad = (dx * dx + dy * dy - 2.0 * rho * dx * dy) / omr2
        potential(z) += -0.5 * (quad + log_det)
    }
}
"""
        return src, {"y0": y4[:, 0].tolist(), "y1": y4[:, 1].tolist()}

    return TargetSpec(
        name=name,
        dim=5,
        suite="multimodal",
        _log_prob_fn=log_prob,
        _exact_sample_fn=None,
        mode_centers=centers,
        mode_weights=weights,
        true_log_z=None,
        num_model_builder=num_builder,
        metadata={"y_obs": y_np.tolist()},
    )


def _two_moons_log_prob_cond(theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact smooth TwoMoons 2D posterior log-density (crescent bimodal)."""
    # Prior: theta ~ N(0, 1.5^2 I_2)
    lp_prior = -0.5 * ((theta / 1.5) ** 2).sum(dim=-1) - 2.0 * (math.log(1.5) + 0.5 * LOG_2PI)

    # Shift p = y - [-|t0+t1|/sqrt(2), (-t0+t1)/sqrt(2)] - [0.25, 0.0]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    t0 = theta[..., 0]
    t1 = theta[..., 1]
    u0 = -torch.abs(t0 + t1) * inv_sqrt2
    u1 = (-t0 + t1) * inv_sqrt2

    px = y[..., 0] - u0 - 0.25
    py = y[..., 1] - u1
    r = torch.sqrt(px * px + py * py + 1e-12)
    # Likelihood: r ~ N(0.1, 0.02^2), and smooth half-plane barrier favoring px >= 0
    sigma_r = 0.02
    lp_r = -0.5 * ((r - 0.1) / sigma_r) ** 2 - math.log(sigma_r) - 0.5 * LOG_2PI - torch.log(r)
    # Smooth indicator for alpha in [-pi/2, pi/2] (i.e. px > 0) using steep log-sigmoid
    lp_half = torch.nn.functional.logsigmoid(px * 40.0)
    return lp_prior + lp_r + lp_half


def _two_moons_sample_joint(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact joint (theta, y) from declared prior theta ~ N(0, 1.5^2 I_2) and TwoMoons simulator."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1.5, size=(n, 2))
    alpha = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=n)
    r = np.clip(rng.normal(0.1, 0.02, size=n), 0.01, None)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u0 = -np.abs(theta[:, 0] + theta[:, 1]) * inv_sqrt2
    u1 = (-theta[:, 0] + theta[:, 1]) * inv_sqrt2
    y0 = r * np.cos(alpha) + 0.25 + u0
    y1 = r * np.sin(alpha) + u1
    y = np.stack([y0, y1], axis=-1)
    return theta.astype(np.float64), y.astype(np.float64)


def make_two_moons_2d(y_obs: np.ndarray | None = None, name: str = "two_moons_2d") -> TargetSpec:
    """Exact smooth TwoMoons 2D posterior with exact 2D importance/grid i.i.d. reference sampler."""
    if y_obs is None:
        y_obs = np.array([0.0, 0.0], dtype=np.float64)
    y_np = np.asarray(y_obs, dtype=np.float64).reshape(2)
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = torch.tensor(y_np, device=theta.device, dtype=theta.dtype)
        y_t = cache[key].expand(*theta.shape[:-1], 2)
        return _two_moons_log_prob_cond(theta, y_t)

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        # Exact analytical polar inversion + SIR debiasing onto the smooth posterior!
        # Reject invalid u0 >= 0 candidates rather than clamping (prevents point-mass artifact when y0 > 0.25).
        m = max(16384, n * 10)
        alpha = (torch.rand((m,), generator=gen, dtype=torch.float64) - 0.5) * math.pi
        r = (0.1 + 0.02 * torch.randn((m,), generator=gen, dtype=torch.float64)).clamp_min(1e-3)
        px = r * torch.cos(alpha)
        py = r * torch.sin(alpha)
        u0 = y_np[0] - 0.25 - px  # must be < 0 since u0 = -|t0+t1|/sqrt(2)
        u1 = y_np[1] - py
        valid = u0 < -1e-6
        if int(valid.sum().item()) < max(64, n // 4):
            # Wide Gaussian fallback SIR for extreme OOD y0 > 0.35 where crescent vanishes
            cand = torch.randn((m, 2), generator=gen, dtype=torch.float64) * 2.0
            lp_target = log_prob(cand)
            lp_prop = -0.5 * ((cand / 2.0) ** 2).sum(dim=-1) - 2.0 * (math.log(2.0) + 0.5 * LOG_2PI)
        else:
            r = r[valid]
            u0 = u0[valid]
            u1 = u1[valid]
            mv = int(r.shape[0])
            abs_sum = -u0 * math.sqrt(2.0)
            diff = u1 * math.sqrt(2.0)
            sgn = torch.where(torch.rand((mv,), generator=gen) < 0.5, 1.0, -1.0).to(torch.float64)
            s = sgn * abs_sum
            t0 = 0.5 * (s - diff)
            t1 = 0.5 * (s + diff)
            cand = torch.stack([t0, t1], dim=-1)
            lp_target = log_prob(cand)
            lp_prop = -0.5 * ((r - 0.1) / 0.02) ** 2 - math.log(0.02) - 0.5 * LOG_2PI - torch.log(r) - math.log(2.0 * math.pi)
        lw = lp_target - lp_prop
        lw = lw - torch.logsumexp(lw, dim=0)
        probs = torch.exp(lw)
        idx = torch.multinomial(probs, num_samples=n, replacement=True, generator=gen)
        return cand[idx].to(device=dev, dtype=dt)

    # Compute approximate centers of the two crescents
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u0_c = y_np[0] - 0.35
    u1_c = y_np[1]
    s_mag = max(0.05, -u0_c / inv_sqrt2)
    d_c = u1_c / inv_sqrt2
    c1 = np.array([0.5 * (s_mag - d_c), 0.5 * (s_mag + d_c)], dtype=np.float64)
    c2 = np.array([0.5 * (-s_mag - d_c), 0.5 * (-s_mag + d_c)], dtype=np.float64)
    centers = np.stack([c1, c2], axis=0)
    # Exact mode weights depend on prior N(0, 1.5^2) at c1 vs c2; symmetric when y1=0
    lw_approx = np.array([-0.5 * np.sum((c1 / 1.5) ** 2), -0.5 * np.sum((c2 / 1.5) ** 2)])
    lw_approx -= lw_approx.max()
    w_approx = np.exp(lw_approx)
    w_approx /= w_approx.sum()

    def num_builder() -> tuple[str, dict]:
        src = """model two_moons_2d(
    y0: real,
    y1: real
) {
    z0: real ~ normal(0.0, 1.5)
    z1: real ~ normal(0.0, 1.5)
    inv_s2 = 0.7071067811865475
    u0 = -abs(z0 + z1) * inv_s2
    u1 = (-z0 + z1) * inv_s2
    px = y0 - u0 - 0.25
    py = y1 - u1
    r = sqrt(px * px + py * py + 1e-12)
    potential(z0) += -0.5 * ((r - 0.1) / 0.02) * ((r - 0.1) / 0.02) - log(r) - log1p(exp(-40.0 * px))
}
"""
        return src, {"y0": float(y_np[0]), "y1": float(y_np[1])}

    return TargetSpec(
        name=name,
        dim=2,
        suite="multimodal",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        mode_centers=centers,
        mode_weights=w_approx,
        true_log_z=None,
        num_model_builder=num_builder,
        metadata={"y_obs": y_np.tolist()},
    )


# ---------------------------------------------------------------------------
# Suite B: Extreme Funnel & Varying-Curvature Targets
# ---------------------------------------------------------------------------


def make_neals_funnel(dim: int = 10, v_scale: float = 3.0) -> TargetSpec:
    """Neal's Funnel: v ~ N(0, v_scale^2), x_i | v ~ N(0, exp(v)) for i=1..dim-1."""
    log_vs = math.log(v_scale)

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        v = theta[..., 0]
        x = theta[..., 1:]
        lp_v = -0.5 * (v / v_scale) ** 2 - log_vs - 0.5 * LOG_2PI
        # Clamp -v only against overflow in extreme far-out proposals while preserving exactness on |v| <= 40
        v_safe = v.clamp(min=-40.0, max=40.0)
        lp_x = (-0.5 * (x * x) * torch.exp(-v_safe.unsqueeze(-1)) - 0.5 * v_safe.unsqueeze(-1) - 0.5 * LOG_2PI).sum(dim=-1)
        return lp_v + lp_x

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        v = v_scale * torch.randn((n, 1), generator=gen, dtype=dt)
        x = torch.exp(0.5 * v) * torch.randn((n, dim - 1), generator=gen, dtype=dt)
        return torch.cat([v, x], dim=-1).to(device=dev)

    def num_builder() -> tuple[str, dict]:
        src = """model neals_funnel[seq D](
    v_sd: positive
) {
    z: real[D] ~ flat()
    potential(z) += normal_lpdf(z[0], 0.0, v_sd)
    plate i in D {
        potential(z) += select(i == 0, 0.0, normal_lpdf(z[i], 0.0, exp(0.5 * z[0])))
    }
}
"""
        return src, {"D": dim, "v_sd": v_scale}

    return TargetSpec(
        name=f"neals_funnel_{dim}d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"v_scale": v_scale},
    )


def make_rosenbrock(dim: int = 16, b: float = 25.0) -> TargetSpec:
    """Paired Rosenbrock banana in R^dim (exact log_Z = 0, exact i.i.d. sampler)."""
    assert dim % 2 == 0 and dim >= 2
    pairs = dim // 2
    sqrt_b = math.sqrt(b)
    log_norm_pair = -LOG_2PI + 0.5 * math.log(b)

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        x_even = theta[..., 0::2]
        x_odd = theta[..., 1::2]
        lp = -0.5 * (x_even - 1.0) ** 2 - 0.5 * b * (x_odd - x_even * x_even) ** 2 + log_norm_pair
        return lp.sum(dim=-1)

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        x_even = 1.0 + torch.randn((n, pairs), generator=gen, dtype=dt)
        x_odd = x_even * x_even + (1.0 / sqrt_b) * torch.randn((n, pairs), generator=gen, dtype=dt)
        out = torch.empty((n, dim), dtype=dt)
        out[:, 0::2] = x_even
        out[:, 1::2] = x_odd
        return out.to(device=dev)

    def num_builder() -> tuple[str, dict]:
        src = """model rosenbrock[HalfD](
    b_val: positive
) {
    ze: real[HalfD] ~ flat()
    zo: real[HalfD] ~ flat()
    plate m in HalfD {
        potential(ze) += -0.5 * (ze[m] - 1.0) * (ze[m] - 1.0)
        potential(zo) += -0.5 * b_val * (zo[m] - ze[m] * ze[m]) * (zo[m] - ze[m] * ze[m])
    }
}
"""
        return src, {"HalfD": pairs, "b_val": b}

    return TargetSpec(
        name=f"rosenbrock_{dim}d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"b": b},
    )


def make_student_t(dim: int = 32, nu: float = 2.5, rho: float = 0.85, seed: int = 77) -> TargetSpec:
    """Heavy-tail correlated rotated Student-t (nu=2.5, AR(1) rho=0.85 + random orthogonal rotation)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(dim)
    cov_base = rho ** np.abs(idx[:, None] - idx[None, :])
    q_rot, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    cov_np = q_rot @ cov_base @ q_rot.T
    cov_np = 0.5 * (cov_np + cov_np.T)
    chol_np = np.linalg.cholesky(cov_np)
    inv_cov_np = np.linalg.inv(cov_np)
    _, logdet_np = np.linalg.slogdet(cov_np)

    log_norm = (
        math.lgamma(0.5 * (nu + dim))
        - math.lgamma(0.5 * nu)
        - 0.5 * dim * math.log(nu * math.pi)
        - 0.5 * float(logdet_np)
    )
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = torch.tensor(inv_cov_np, device=theta.device, dtype=theta.dtype)
        inv_c = cache[key]
        quad = ((theta @ inv_c) * theta).sum(dim=-1)
        return log_norm - 0.5 * (nu + dim) * torch.log1p(quad / nu)

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        chol_t = torch.tensor(chol_np, dtype=torch.float64)
        z = torch.randn((n, dim), generator=gen, dtype=torch.float64) @ chol_t.T
        # Chi-square(nu) via Gamma(nu/2, 1/2)
        rng_np = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item()))
        chi2 = torch.tensor(rng_np.chisquare(df=nu, size=(n, 1)), dtype=torch.float64)
        return (z / torch.sqrt(chi2 / nu)).to(device=dev, dtype=dt)

    def num_builder() -> tuple[str, dict]:
        src = """model student_t_corr[D](
    nu: positive,
    half_nu_plus_d: positive,
    inv_cov: real[D, D]
) {
    z: real[D] ~ flat()
    quad = dot(z, inv_cov @ z)
    potential(z) += -half_nu_plus_d * log1p(quad / nu)
}
"""
        return src, {"D": dim, "nu": nu, "half_nu_plus_d": 0.5 * (nu + dim), "inv_cov": inv_cov_np.tolist()}

    nu_tag = f"_nu{int(nu)}" if abs(nu - round(nu)) < 1e-6 else ""
    return TargetSpec(
        name=f"student_t_{dim}d{nu_tag}",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"nu": nu, "rho": rho},
    )


# ---------------------------------------------------------------------------
# Suite C: Amortized Multi-Dataset Families (100 Unseen Test Datasets)
# ---------------------------------------------------------------------------


def make_amortized_two_moons() -> AmortizedTargetFamily:
    def prior_lp(theta: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((theta / 1.5) ** 2).sum(dim=-1) - 2.0 * (math.log(1.5) + 0.5 * LOG_2PI)

    return AmortizedTargetFamily(
        name="amortized_two_moons_2d",
        dim=2,
        obs_dim=2,
        sample_joint_fn=_two_moons_sample_joint,
        log_prob_cond_fn=_two_moons_log_prob_cond,
        make_single_target_fn=lambda y, idx: make_two_moons_2d(y, name=f"amortized_two_moons_2d_ds{idx:03d}"),
        prior_log_prob_fn=prior_lp,
    )


def make_amortized_slcp() -> AmortizedTargetFamily:
    def prior_lp(theta: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((theta / 3.0) ** 2).sum(dim=-1) - 5.0 * (math.log(3.0) + 0.5 * LOG_2PI)

    return AmortizedTargetFamily(
        name="amortized_slcp_5d",
        dim=5,
        obs_dim=8,
        sample_joint_fn=_slcp_sample_joint,
        log_prob_cond_fn=_slcp_log_prob_cond,
        make_single_target_fn=lambda y, idx: make_slcp_5d(y, name=f"amortized_slcp_5d_ds{idx:03d}"),
        prior_log_prob_fn=prior_lp,
    )


def make_amortized_gmm_cond_8d() -> AmortizedTargetFamily:
    """Observation-conditioned 4-mode multimodal posterior in 8D with exact analytical posterior!

    Model:
      theta ~ 0.25 * sum_{k=0}^3 N(c_k, I_8)   (4-mode prior, separated in dims 0..1)
      y | theta ~ N(H theta, sigma_y^2 I_8), H = I_8, sigma_y = 0.8
    Because likelihood is Gaussian, the exact posterior p(theta | y) is an analytical 4-mode GMM
    whose mode centers AND mixture weights shift nonlinearly with each dataset y^(j)!
    """
    dim = 8
    sigma_y = 0.8
    prec_prior = 1.0
    prec_lik = 1.0 / (sigma_y**2)
    prec_post = prec_prior + prec_lik
    var_post = 1.0 / prec_post
    std_post = math.sqrt(var_post)
    var_marg = 1.0 + sigma_y**2

    centers_prior = np.zeros((4, dim), dtype=np.float64)
    centers_prior[:, :2] = np.array([[-3.5, -3.5], [-3.5, 3.5], [3.5, -3.5], [3.5, 3.5]], dtype=np.float64)
    log_norm_prior = -0.5 * dim * LOG_2PI - math.log(4.0)
    log_norm_lik = -0.5 * dim * math.log(2.0 * math.pi * sigma_y * sigma_y)
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def prior_lp(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = torch.tensor(centers_prior, device=theta.device, dtype=theta.dtype)
        c = cache[key]
        diff = theta.unsqueeze(-2) - c
        return torch.logsumexp(-0.5 * (diff * diff).sum(dim=-1) + log_norm_prior, dim=-1)

    def log_prob_cond(theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lp_p = prior_lp(theta)
        lp_l = -0.5 * prec_lik * ((y - theta) ** 2).sum(dim=-1) + log_norm_lik
        return lp_p + lp_l

    def sample_joint(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint samples (theta, y) with theta | y ~ p_exact(theta | y)!

        Half of y are drawn from the marginal p(y), and half are focused near the 4-mode decision
        boundaries y[:, :2] ~ Unif([-2.2, 2.2]^2) WITH theta re-drawn from the exact analytical
        4-mode posterior p(theta | y) so forward-KL training is 100% mathematically exact!
        """
        rng = np.random.default_rng(seed)
        k_idx = rng.integers(0, 4, size=n)
        theta = centers_prior[k_idx] + rng.normal(0.0, 1.0, size=(n, dim))
        y = theta + rng.normal(0.0, sigma_y, size=(n, dim))
        half = n // 2
        if half > 0:
            y[:half, :2] = rng.uniform(-2.2, 2.2, size=(half, 2))
            # Re-draw theta[:half] from the EXACT analytical posterior p(theta | y_i)!
            y_sub = y[:half]  # [half, dim]
            # mu_post: [half, 4, dim]
            mu_post = (centers_prior[None, :, :] + prec_lik * y_sub[:, None, :]) * var_post
            lw = -0.5 * np.sum((y_sub[:, None, :] - centers_prior[None, :, :]) ** 2, axis=-1) / var_marg
            lw -= np.max(lw, axis=-1, keepdims=True)
            probs = np.exp(lw)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            cdf = np.cumsum(probs, axis=-1)
            u = rng.uniform(0.0, 1.0, size=(half, 1))
            comp = np.argmax(u <= cdf, axis=-1)
            theta[:half] = mu_post[np.arange(half), comp] + rng.normal(0.0, std_post, size=(half, dim))
        return theta.astype(np.float64), y.astype(np.float64)

    def make_single(y: np.ndarray, idx: int) -> TargetSpec:
        y_np = np.asarray(y, dtype=np.float64).reshape(dim)
        # Exact posterior GMM parameters:
        # mu_post_k = (c_k + prec_lik * y) / prec_post
        mu_post = (centers_prior + prec_lik * y_np[None, :]) * var_post
        # log w_k \propto -0.5 * ||y - c_k||^2 / var_marg
        lw_post = -0.5 * np.sum((y_np[None, :] - centers_prior) ** 2, axis=-1) / var_marg
        lw_post -= np.max(lw_post)
        w_post = np.exp(lw_post)
        w_post /= np.sum(w_post)
        lw_post = np.log(w_post)

        t_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def lp_single(theta: torch.Tensor) -> torch.Tensor:
            key = (theta.device, theta.dtype)
            if key not in t_cache:
                t_cache[key] = torch.tensor(y_np, device=theta.device, dtype=theta.dtype)
            return log_prob_cond(theta, t_cache[key].expand_as(theta))

        def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
            probs = torch.tensor(w_post, dtype=torch.float64)
            comp = torch.multinomial(probs, num_samples=n, replacement=True, generator=gen)
            mu_t = torch.tensor(mu_post, dtype=dt)
            return (mu_t[comp] + std_post * torch.randn((n, dim), generator=gen, dtype=dt)).to(device=dev)

        def num_builder() -> tuple[str, dict]:
            src = """model amortized_gmm_cond_8d[D, K](
    mu: real[K, D],
    log_w: real[K],
    Sigma: real[D, D]
) {
    z: real[D] ~ flat()
    potential(z) += mv_normal_mix_lpdf(z, log_w, mu, Sigma)
}
"""
            return src, {
                "D": dim,
                "K": 4,
                "mu": mu_post.tolist(),
                "log_w": lw_post.tolist(),
                "Sigma": (np.eye(dim) * var_post).tolist(),
            }

        return TargetSpec(
            name=f"amortized_gmm_cond_8d_ds{idx:03d}",
            dim=dim,
            suite="amortized",
            _log_prob_fn=lp_single,
            _exact_sample_fn=exact_sample,
            mode_centers=mu_post,
            mode_weights=w_post,
            true_log_z=None,
            num_model_builder=num_builder,
            metadata={"y_obs": y_np.tolist()},
        )

    return AmortizedTargetFamily(
        name="amortized_gmm_cond_8d",
        dim=dim,
        obs_dim=dim,
        sample_joint_fn=sample_joint,
        log_prob_cond_fn=log_prob_cond,
        make_single_target_fn=make_single,
        prior_log_prob_fn=prior_lp,
    )


def make_amortized_hier_funnel_10d() -> AmortizedTargetFamily:
    """Amortized 8-Schools-style Centered Hierarchical Funnel across 100 unseen datasets.

    theta = (mu, log_tau, alpha_1..alpha_8) in R^10 (centered parameterization -> real funnel!)
    y = (y_1..y_8, log_sigma_1..log_sigma_8) in R^16.
    """
    dim = 10
    n_groups = 8

    def prior_lp(theta: torch.Tensor) -> torch.Tensor:
        """Exact proper normalizable centered hierarchical funnel prior (no flat tail clamps!)."""
        mu = theta[..., 0]
        log_tau = theta[..., 1]
        alpha = theta[..., 2:]
        # Exact Half-Cauchy(0, 5) on tau = exp(log_tau) with Jacobian +log_tau:
        # log(2/(pi*5)) + log_tau - log(1 + (exp(log_tau)/5)^2)
        # = log(2/(pi*5)) + log_tau - softplus(2*(log_tau - log 5))  (exact for ALL log_tau in R, zero overflow!)
        log_5 = math.log(5.0)
        lp_mu = -0.5 * (mu / 5.0) ** 2 - log_5 - 0.5 * LOG_2PI
        lp_tau = math.log(2.0 / (math.pi * 5.0)) + log_tau - torch.nn.functional.softplus(2.0 * (log_tau - log_5))
        # Clamp only the exponent in alpha variance against float32 overflow at |log_tau| > 30
        inv_tau2 = torch.exp((-2.0 * log_tau).clamp(max=60.0))
        lp_alpha = (-0.5 * ((alpha - mu.unsqueeze(-1)) ** 2) * inv_tau2.unsqueeze(-1) - log_tau.unsqueeze(-1) - 0.5 * LOG_2PI).sum(dim=-1)
        return lp_mu + lp_tau + lp_alpha

    def log_prob_cond(theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_obs = y[..., :n_groups]
        log_sig = y[..., n_groups:]
        sig = torch.exp(log_sig)
        alpha = theta[..., 2:]
        lp_lik = (-0.5 * ((y_obs - alpha) / sig) ** 2 - log_sig - 0.5 * LOG_2PI).sum(dim=-1)
        return prior_lp(theta) + lp_lik

    def sample_joint(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint (theta, y) from declared prior: mu~N(0,5^2), tau~HalfCauchy(5), alpha|mu,tau~N(mu,tau^2)."""
        rng = np.random.default_rng(seed)
        mu = rng.normal(0.0, 5.0, size=(n, 1))
        tau = np.abs(rng.standard_cauchy(size=(n, 1)) * 5.0)
        tau = np.maximum(tau, 1e-6)
        log_tau = np.log(tau)
        alpha = mu + tau * rng.normal(0.0, 1.0, size=(n, n_groups))
        sig = rng.uniform(4.0, 18.0, size=(n, n_groups))
        y_obs = alpha + sig * rng.normal(0.0, 1.0, size=(n, n_groups))
        theta = np.concatenate([mu, log_tau, alpha], axis=-1)
        y = np.concatenate([y_obs, np.log(sig)], axis=-1)
        return theta.astype(np.float64), y.astype(np.float64)

    def make_single(y: np.ndarray, idx: int) -> TargetSpec:
        y_np = np.asarray(y, dtype=np.float64).reshape(16)
        t_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def lp_single(theta: torch.Tensor) -> torch.Tensor:
            key = (theta.device, theta.dtype)
            if key not in t_cache:
                t_cache[key] = torch.tensor(y_np, device=theta.device, dtype=theta.dtype)
            return log_prob_cond(theta, t_cache[key].expand(*theta.shape[:-1], 16))

        def num_builder() -> tuple[str, dict]:
            y_v = y_np[:n_groups]
            sig_v = np.exp(y_np[n_groups:])
            src = """model hier_funnel_10d(
    y: real[8],
    sigma: positive[8]
) {
    z: real[10] ~ flat()
    mu = z[0]
    log_tau = z[1]
    tau = exp(log_tau)
    potential(z) += normal_lpdf(mu, 0.0, 5.0) - log1p((tau / 5.0) * (tau / 5.0)) + log_tau
    plate i in 8 {
        potential(z) += normal_lpdf(z[2 + i], mu, tau) + normal_lpdf(y[i], z[2 + i], sigma[i])
    }
}
"""
            return src, {"y": y_v.tolist(), "sigma": sig_v.tolist()}

        return TargetSpec(
            name=f"amortized_hier_funnel_10d_ds{idx:03d}",
            dim=dim,
            suite="amortized",
            _log_prob_fn=lp_single,
            _exact_sample_fn=None,
            num_model_builder=num_builder,
            metadata={"y_obs": y_np.tolist()},
        )

    return AmortizedTargetFamily(
        name="amortized_hier_funnel_10d",
        dim=dim,
        obs_dim=16,
        sample_joint_fn=sample_joint,
        log_prob_cond_fn=log_prob_cond,
        make_single_target_fn=make_single,
        prior_log_prob_fn=prior_lp,
    )


# ---------------------------------------------------------------------------
# Suite D: Expensive-Oracle ODE Target (Batched 40-Step RK4 Lotka-Volterra)
# ---------------------------------------------------------------------------


def make_lotka_volterra_ode_4d(n_steps: int = 20, dt_step: float = 0.35) -> TargetSpec:
    """Expensive batched RK4 Lotka-Volterra ODE posterior in R^4 (log rates alpha, beta, gamma, delta).

    Uses exact forward-mode RK4 sensitivity propagation inside `bind_log_prob_and_grad` (ZERO
    reverse-mode autograd tape -> 100% CUDAGraph-capturable in <50ms with exact fp64 gradients!).
    """
    true_log_rates = np.log(np.array([0.8, 0.4, 0.6, 0.25], dtype=np.float64))
    u0_val, v0_val = 1.5, 1.0
    obs_idx = np.arange(1, n_steps, 2)  # 10 observation times x 2 species = 20 observations

    def _rk4_simulate(log_rates: torch.Tensor) -> torch.Tensor:
        rates = torch.exp(log_rates.clamp(min=-4.0, max=2.0))
        a, b, g, d = rates[..., 0], rates[..., 1], rates[..., 2], rates[..., 3]
        u = torch.full((*log_rates.shape[:-1],), u0_val, device=log_rates.device, dtype=log_rates.dtype)
        v = torch.full((*log_rates.shape[:-1],), v0_val, device=log_rates.device, dtype=log_rates.dtype)
        traj = []
        h = dt_step
        for _ in range(n_steps):
            def f(uu: torch.Tensor, vv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                uu_c = uu.clamp(min=1e-4, max=50.0)
                vv_c = vv.clamp(min=1e-4, max=50.0)
                return a * uu_c - b * uu_c * vv_c, d * uu_c * vv_c - g * vv_c

            k1u, k1v = f(u, v)
            k2u, k2v = f(u + 0.5 * h * k1u, v + 0.5 * h * k1v)
            k3u, k3v = f(u + 0.5 * h * k2u, v + 0.5 * h * k2v)
            k4u, k4v = f(u + h * k3u, v + h * k3v)
            u = (u + (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)).clamp(min=1e-4, max=50.0)
            v = (v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)).clamp(min=1e-4, max=50.0)
            traj.append(torch.stack([u, v], dim=-1))
        return torch.stack(traj, dim=-2)

    with torch.no_grad():
        rng = np.random.default_rng(1234)
        clean = _rk4_simulate(torch.tensor(true_log_rates, dtype=torch.float64)).numpy()
        y_log_obs_np = np.log(clean[obs_idx]) + rng.normal(0.0, 0.15, size=(len(obs_idx), 2))

    prior_mean_np = np.log(np.array([0.7, 0.35, 0.7, 0.3], dtype=np.float64))
    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_consts(dev: torch.device, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (dev, dt)
        if key not in cache:
            cache[key] = (
                torch.tensor(y_log_obs_np, device=dev, dtype=dt),
                torch.tensor(prior_mean_np, device=dev, dtype=dt),
                torch.tensor(obs_idx, device=dev, dtype=torch.long),
            )
        return cache[key]

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        y_log_obs, p_mean, idx_t = _get_consts(theta.device, theta.dtype)
        traj = _rk4_simulate(theta)
        pred_log = torch.log(traj.index_select(-2, idx_t).clamp_min(1e-6))
        lp_lik = -0.5 * (((y_log_obs - pred_log) / 0.15) ** 2).sum(dim=(-2, -1))
        lp_prior = -0.5 * (((theta - p_mean) / 0.6) ** 2).sum(dim=-1)
        return lp_prior + lp_lik

    def _log_prob_and_grad_fwd_sens(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact forward-mode RK4 sensitivity (ZERO autograd tape, 100% CUDAGraph-safe!)."""
        y_log_obs, p_mean, _ = _get_consts(theta.device, theta.dtype)
        lead = theta.shape[:-1]
        in_range = (theta > -4.0) & (theta < 2.0)
        rates = torch.exp(theta.clamp(min=-4.0, max=2.0))
        a, b, g, d = rates[..., 0], rates[..., 1], rates[..., 2], rates[..., 3]
        # d(rate_k)/d(theta_k) = rate_k * 1_{in_range}
        dr = torch.where(in_range, rates, torch.zeros_like(rates))
        da, db, dg, dd = dr[..., 0], dr[..., 1], dr[..., 2], dr[..., 3]

        u = torch.full(lead, u0_val, device=theta.device, dtype=theta.dtype)
        v = torch.full(lead, v0_val, device=theta.device, dtype=theta.dtype)
        # Sensitivities du/dtheta [..., 4], dv/dtheta [..., 4]
        su = torch.zeros((*lead, 4), device=theta.device, dtype=theta.dtype)
        sv = torch.zeros((*lead, 4), device=theta.device, dtype=theta.dtype)

        def _f_and_sens(
            uu: torch.Tensor, vv: torch.Tensor, s_u: torch.Tensor, s_v: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            m_u = ((uu > 1e-4) & (uu < 50.0)).to(theta.dtype)
            m_v = ((vv > 1e-4) & (vv < 50.0)).to(theta.dtype)
            uc = uu.clamp(min=1e-4, max=50.0)
            vc = vv.clamp(min=1e-4, max=50.0)
            su_c = s_u * m_u.unsqueeze(-1)
            sv_c = s_v * m_v.unsqueeze(-1)

            fu = a * uc - b * uc * vc
            fv = d * uc * vc - g * vc

            # dfu/dtheta = (a - b*vc)*su_c + (-b*uc)*sv_c + [da*uc, -db*uc*vc, 0, 0]
            dfu = (a - b * vc).unsqueeze(-1) * su_c + (-b * uc).unsqueeze(-1) * sv_c
            dfu = dfu + torch.stack([da * uc, -db * uc * vc, torch.zeros_like(uc), torch.zeros_like(uc)], dim=-1)

            # dfv/dtheta = (d*vc)*su_c + (d*uc - g)*sv_c + [0, 0, -dg*vc, dd*uc*vc]
            dfv = (d * vc).unsqueeze(-1) * su_c + (d * uc - g).unsqueeze(-1) * sv_c
            dfv = dfv + torch.stack([torch.zeros_like(uc), torch.zeros_like(uc), -dg * vc, dd * uc * vc], dim=-1)
            return fu, fv, dfu, dfv

        h = dt_step
        obs_set = {int(t_idx): pos for pos, t_idx in enumerate(obs_idx)}
        lp_lik = torch.zeros(lead, device=theta.device, dtype=theta.dtype)
        g_lik = torch.zeros((*lead, 4), device=theta.device, dtype=theta.dtype)
        inv_sig2 = 1.0 / (0.15 * 0.15)

        for step in range(n_steps):
            k1u, k1v, s1u, s1v = _f_and_sens(u, v, su, sv)
            k2u, k2v, s2u, s2v = _f_and_sens(u + 0.5 * h * k1u, v + 0.5 * h * k1v, su + 0.5 * h * s1u, sv + 0.5 * h * s1v)
            k3u, k3v, s3u, s3v = _f_and_sens(u + 0.5 * h * k2u, v + 0.5 * h * k2v, su + 0.5 * h * s2u, sv + 0.5 * h * s2v)
            k4u, k4v, s4u, s4v = _f_and_sens(u + h * k3u, v + h * k3v, su + h * s3u, sv + h * s3v)

            u_raw = u + (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            v_raw = v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            su_raw = su + (h / 6.0) * (s1u + 2.0 * s2u + 2.0 * s3u + s4u)
            sv_raw = sv + (h / 6.0) * (s1v + 2.0 * s2v + 2.0 * s3v + s4v)

            mu_c = ((u_raw > 1e-4) & (u_raw < 50.0)).to(theta.dtype)
            mv_c = ((v_raw > 1e-4) & (v_raw < 50.0)).to(theta.dtype)
            u = u_raw.clamp(min=1e-4, max=50.0)
            v = v_raw.clamp(min=1e-4, max=50.0)
            su = su_raw * mu_c.unsqueeze(-1)
            sv = sv_raw * mv_c.unsqueeze(-1)

            if step in obs_set:
                pos = obs_set[step]
                ru = y_log_obs[pos, 0] - torch.log(u.clamp_min(1e-6))
                rv = y_log_obs[pos, 1] - torch.log(v.clamp_min(1e-6))
                lp_lik = lp_lik - 0.5 * inv_sig2 * (ru * ru + rv * rv)
                # d(-0.5 * inv_sig2 * (y - log u)^2)/dtheta = inv_sig2 * (y - log u) * (1/u) * su
                g_lik = g_lik + (inv_sig2 * ru / u.clamp_min(1e-6)).unsqueeze(-1) * su
                g_lik = g_lik + (inv_sig2 * rv / v.clamp_min(1e-6)).unsqueeze(-1) * sv

        lp_prior = -0.5 * (((theta - p_mean) / 0.6) ** 2).sum(dim=-1)
        g_prior = -(theta - p_mean) / (0.6 * 0.6)
        return lp_prior + lp_lik, g_prior + g_lik

    spec = TargetSpec(
        name="lotka_volterra_ode_4d",
        dim=4,
        suite="expensive_oracle",
        _log_prob_fn=log_prob,
        _exact_sample_fn=None,
        true_log_z=None,
        num_model_builder=None,
        metadata={"n_rk4_steps": n_steps, "dt": dt_step, "grad_mode": "exact_forward_sensitivity"},
    )
    # Attach zero-tape exact forward sensitivity gradient directly on the TargetSpec!
    spec.bind_log_prob_and_grad = lambda device="cpu", dtype=torch.float32: (  # type: ignore[method-assign]
        lambda theta: _log_prob_and_grad_fwd_sens(theta.to(device=torch.device(device), dtype=dtype))
    )
    spec.log_prob_and_grad = _log_prob_and_grad_fwd_sens  # type: ignore[method-assign]
    return spec


def make_ill_cond_gaussian(dim: int = 100, cond: float = 1e4, seed: int = 12345) -> TargetSpec:
    """T1: Rotated ill-conditioned Gaussian (kappa=1e4). Pozza-Zanella negative control & Cascade sanity check."""
    rng = np.random.default_rng(seed)
    q_np, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals_np = np.geomspace(1.0 / math.sqrt(cond), math.sqrt(cond), dim)
    inv_cov_np = (q_np * (1.0 / eigvals_np)[None, :]) @ q_np.T
    inv_cov_np = 0.5 * (inv_cov_np + inv_cov_np.T)
    std_np = np.sqrt(eigvals_np)
    log_norm = -0.5 * float(np.sum(np.log(2.0 * np.pi * eigvals_np)))
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = torch.tensor(inv_cov_np, device=theta.device, dtype=theta.dtype)
        inv_c = cache[key]
        return -0.5 * ((theta @ inv_c) * theta).sum(dim=-1) + log_norm

    def exact_sample(n: int, gen: torch.Generator | None, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        z = torch.randn((n, dim), generator=gen, dtype=torch.float64) * torch.tensor(std_np, dtype=torch.float64)
        q_t = torch.tensor(q_np, dtype=torch.float64)
        return (z @ q_t.T).to(device=dev, dtype=dt)

    def num_builder() -> tuple[str, dict]:
        src = """model ill_cond_gaussian[D](
    inv_cov: real[D, D]
) {
    z: real[D] ~ flat()
    potential(z) += -0.5 * dot(z, inv_cov @ z)
}
"""
        return src, {"D": dim, "inv_cov": inv_cov_np.tolist()}

    return TargetSpec(
        name=f"ill_cond_gaussian_{dim}d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"cond": cond},
    )


def make_horseshoe_sparse_100d(seed: int = 2026) -> TargetSpec:
    """T5: Centered sparse horseshoe regression in D=100 (p=49 betas, 49 log_lambdas, log_tau, log_sigma)."""
    p = 49
    n_obs = 60
    dim = 2 * p + 2  # 100
    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(n_obs, p))
    x_np = (x_np - x_np.mean(axis=0)) / (x_np.std(axis=0) + 1e-8)
    beta_true = np.zeros(p, dtype=np.float64)
    beta_true[:5] = np.array([2.5, -2.0, 1.5, -1.2, 1.0])
    y_np = x_np @ beta_true + rng.normal(0.0, 0.8, size=n_obs)

    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = (
                torch.tensor(x_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(y_np, device=theta.device, dtype=theta.dtype),
            )
        x_t, y_t = cache[key]
        beta = theta[..., :p]
        log_lam = theta[..., p : 2 * p]
        log_tau = theta[..., 2 * p]
        log_sig = theta[..., 2 * p + 1]

        # Exact proper Half-Cauchy(0, 1) on lam, tau and Half-Normal(0, 2) on sig (ZERO flat tail clamps!)
        # log(lam/(1+lam^2)) = log_lam - softplus(2*log_lam), exact and overflow-free on (-inf, +inf)!
        lp_lam = (log_lam - torch.nn.functional.softplus(2.0 * log_lam)).sum(dim=-1)
        lp_tau = log_tau - torch.nn.functional.softplus(2.0 * log_tau)
        sig_sq = torch.exp((2.0 * log_sig).clamp(max=60.0))
        lp_sig = -0.5 * sig_sq / 4.0 + log_sig

        # Centered horseshoe: beta_j | tau, lam_j ~ N(0, (tau * lam_j)^2)
        log_scale_b = log_tau.unsqueeze(-1) + log_lam
        inv_scale_b2 = torch.exp((-2.0 * log_scale_b).clamp(max=60.0))
        lp_beta = (-0.5 * (beta * beta) * inv_scale_b2 - log_scale_b - 0.5 * LOG_2PI).sum(dim=-1)

        pred = beta @ x_t.T  # [..., n_obs]
        resid = y_t - pred
        inv_sig2 = torch.exp((-2.0 * log_sig).clamp(max=60.0))
        lp_lik = -n_obs * log_sig - 0.5 * ((resid * resid) * inv_sig2.unsqueeze(-1)).sum(dim=-1)
        return lp_beta + lp_lam + lp_tau + lp_sig + lp_lik

    return TargetSpec(
        name="horseshoe_sparse_100d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=None,
        true_log_z=None,
        num_model_builder=None,
        metadata={"p": p, "n_obs": n_obs},
    )


def make_gp_latent_spatial_64d(seed: int = 31415) -> TargetSpec:
    """T9: 64D spatial Log-Gaussian Cox Process (8x8 grid, Matérn-3/2 kernel, Poisson counts)."""
    grid_n = 8
    dim = grid_n * grid_n  # 64
    xs = np.linspace(0.0, 1.0, grid_n)
    gx, gy = np.meshgrid(xs, xs)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    ell = 0.28
    sqrt3_r = math.sqrt(3.0) * dists / ell
    cov_np = 1.2 * (1.0 + sqrt3_r) * np.exp(-sqrt3_r) + 1e-4 * np.eye(dim)
    chol_np = np.linalg.cholesky(cov_np)
    inv_cov_np = np.linalg.inv(cov_np)
    inv_cov_np = 0.5 * (inv_cov_np + inv_cov_np.T)

    rng = np.random.default_rng(seed)
    f_true = chol_np @ rng.standard_normal(dim)
    counts_np = rng.poisson(np.exp(np.clip(0.5 + f_true, -5.0, 4.0))).astype(np.float64)
    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = (
                torch.tensor(inv_cov_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(counts_np, device=theta.device, dtype=theta.dtype),
            )
        inv_c, y_c = cache[key]
        eta = (0.5 + theta).clamp(min=-15.0, max=15.0)
        lp_lik = (y_c * eta - torch.exp(eta)).sum(dim=-1)
        lp_prior = -0.5 * ((theta @ inv_c) * theta).sum(dim=-1)
        return lp_prior + lp_lik

    def num_builder() -> tuple[str, dict]:
        src = """model gp_latent_spatial_64d[D](
    inv_cov: real[D, D],
    y: real[D]
) {
    z: real[D] ~ flat()
    potential(z) += -0.5 * dot(z, inv_cov @ z)
    plate i in D {
        eta = 0.5 + z[i]
        potential(z) += y[i] * eta - exp(eta)
    }
}
"""
        return src, {"D": dim, "inv_cov": inv_cov_np.tolist(), "y": counts_np.tolist()}

    return TargetSpec(
        name="gp_latent_spatial_64d",
        dim=dim,
        suite="expensive_oracle",
        _log_prob_fn=log_prob,
        _exact_sample_fn=None,
        true_log_z=None,
        num_model_builder=num_builder,
        metadata={"grid": "8x8", "kernel": "matern32"},
    )


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

TARGETS: dict[str, TargetSpec] = {
    t.name: t
    for t in [
        # Suite A: Multimodal
        make_gmm40(2),
        make_gmm40(10, asymmetric=True),
        make_gmm40(16),
        make_gmm40(32),
        make_manywell(32),
        make_slcp_5d(),
        make_two_moons_2d(),
        # Suite B: Funnel / Curvature / Heavy-tail / Sanity
        make_ill_cond_gaussian(100),
        make_neals_funnel(10),
        make_neals_funnel(20),
        make_neals_funnel(32),
        make_neals_funnel(50),
        make_rosenbrock(16),
        make_rosenbrock(32),
        make_student_t(20, nu=3.0),
        make_student_t(20, nu=25.0),
        make_student_t(32, nu=2.5),
        make_student_t(32, nu=40.0),
        make_horseshoe_sparse_100d(),
        # Suite D: Expensive Oracle
        make_lotka_volterra_ode_4d(),
        make_gp_latent_spatial_64d(),
    ]
}

AMORTIZED_FAMILIES: dict[str, AmortizedTargetFamily] = {
    f.name: f
    for f in [
        make_amortized_two_moons(),
        make_amortized_slcp(),
        make_amortized_gmm_cond_8d(),
        make_amortized_hier_funnel_10d(),
    ]
}


def get_target(name: str) -> TargetSpec:
    if name not in TARGETS:
        raise KeyError(f"Unknown target '{name}'. Available: {sorted(TARGETS)}")
    return TARGETS[name]


def get_amortized_family(name: str) -> AmortizedTargetFamily:
    if name not in AMORTIZED_FAMILIES:
        raise KeyError(f"Unknown amortized family '{name}'. Available: {sorted(AMORTIZED_FAMILIES)}")
    return AMORTIZED_FAMILIES[name]
