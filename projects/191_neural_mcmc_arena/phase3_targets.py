"""Phase 3 Dimension-Scaling (D=8..512) and Posterior-Geometry Benchmark Targets.

Adds clean, exact-analytical high-dimensional targets and amortized families without
modifying any Phase 2 files:
- Ladder A: `make_amortized_gmm_cond_nd(dim)` for D in {8, 32, 64, 128, 256, 512}
  (4 separated active modes in dims 0..3 + strongly correlated 2x2 block-rotated Gaussian
  structure across all remaining dims; exact closed-form analytical posterior, exact i.i.d.
  sampler, exact OOD bank, and O(D) `.num` model for Cascade so JSON parsing never bottlenecks).
- Ladder B: `make_ill_cond_gaussian_nd(dim, kappa=1e4)` for D in {32, 64, 128, 256, 512}
  (non-axis-aligned 2x2 block-rotated kappa=1e4 Gaussian, O(D) exact `.num` model).
- Geometry Matrix Additions:
  * `make_hier_funnel_64d(whitebox_num=False|True)`: 64D hierarchical centered funnel with
    exact i.i.d. sampler and BOTH black-box and white-box `.num` formulations for Cascade.
  * `make_gmm_64d()`: 64D 8-mode asymmetric separated high-barrier GMM with exact sampler.
  * `make_student_t_32d_sweep()`: exact Student-t 32D at nu in {3, 16, 32, 40} for H2b's
    exact nu / D phase transition curve.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .targets import (
    LOG_2PI,
    AmortizedTargetFamily,
    TargetSpec,
    make_student_t,
)


def _block_rotation_params(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic orthogonal 2x2 Givens block-rotation angles (cos, sin) of length dim//2."""
    assert dim % 2 == 0 and dim >= 2
    n_blocks = dim // 2
    angles = np.array([0.55 + 0.17 * (b % 7) for b in range(n_blocks)], dtype=np.float64)
    return np.cos(angles), np.sin(angles)


def _rot_apply_np(x: np.ndarray, c: np.ndarray, s: np.ndarray, transpose: bool = False) -> np.ndarray:
    """Apply block-diagonal 2x2 orthogonal rotation R (or R^T) to [..., D] numpy array."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    out = np.empty_like(x)
    if not transpose:
        out[..., 0::2] = c * even - s * odd
        out[..., 1::2] = s * even + c * odd
    else:
        out[..., 0::2] = c * even + s * odd
        out[..., 1::2] = -s * even + c * odd
    return out


def _rot_apply_torch(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Apply block-diagonal 2x2 orthogonal rotation R (or R^T) to [..., D] torch tensor."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    if not transpose:
        y0 = c * even - s * odd
        y1 = s * even + c * odd
    else:
        y0 = c * even + s * odd
        y1 = -s * even + c * odd
    return torch.stack([y0, y1], dim=-1).reshape_as(x)


# ---------------------------------------------------------------------------
# Ladder A: Amortized Multimodal + Block-Correlated Scaling Family (D = 8..512)
# ---------------------------------------------------------------------------


def make_amortized_gmm_cond_nd(dim: int, sigma_y: float = 0.8) -> AmortizedTargetFamily:
    """High-D observation-conditioned 4-mode multimodal + correlated posterior (exact analytical!).

    In orthogonal 2x2 block-rotated coordinates u = R^T theta:
      - Active dims 0..3: 4 separated Gaussian mixture modes with centers c_k in R^4
        (separation > 6.4 sigma_prior) and unit prior variance.
      - Correlated tail dims 4..D-1: independent Gaussians in rotated u with alternating
        stds s_{2b}=2.2, s_{2b+1}=0.35 (creating strong off-diagonal correlation |rho|~0.93
        in theta = R u within every 2x2 block, breaking diagonal proposals at high D!).
      - Likelihood: y | theta ~ N(theta, sigma_y^2 I_D), isotropic hence diagonal in u = R^T y.

    Because R is orthogonal, p(theta | y) is exact analytical in u = R^T theta for ALL D <= 512,
    supports exact i.i.d. sampling, exact OOD banks, and O(D) `.num` models for Cascade!
    """
    assert dim >= 8 and dim % 2 == 0, f"dim must be even >= 8, got {dim}"
    cos_np, sin_np = _block_rotation_params(dim)
    # Keep active 0..3 unrotated (identity blocks on 0..1 and 2..3) so mode centers stay clean,
    # and strongly rotate all tail blocks 2..dim//2-1!
    cos_np[:2] = 1.0
    sin_np[:2] = 0.0

    # 4 separated mode centers in dims 0..3 (distance >= 6.4 between distinct modes)
    centers_active = np.array(
        [
            [-3.2, -3.2, -2.2, -2.2],
            [-3.2, 3.2, -2.2, 2.2],
            [3.2, -3.2, 2.2, -2.2],
            [3.2, 3.2, 2.2, 2.2],
        ],
        dtype=np.float64,
    )
    # Tail prior stds in rotated coordinates u[4:]
    tail_stds = np.empty(dim - 4, dtype=np.float64)
    tail_stds[0::2] = 2.2
    tail_stds[1::2] = 0.35
    tail_var = tail_stds**2
    tail_prec = 1.0 / tail_var

    prec_lik = 1.0 / (sigma_y**2)
    prec_post_act = 1.0 + prec_lik
    var_post_act = 1.0 / prec_post_act
    std_post_act = math.sqrt(var_post_act)
    var_marg_act = 1.0 + sigma_y**2

    prec_post_tail = tail_prec + prec_lik
    var_post_tail = 1.0 / prec_post_tail
    std_post_tail = np.sqrt(var_post_tail)

    log_norm_act = -0.5 * 4.0 * LOG_2PI - math.log(4.0)
    log_norm_tail = -0.5 * (dim - 4) * LOG_2PI - float(np.sum(np.log(tail_stds)))
    log_norm_lik = -0.5 * dim * math.log(2.0 * math.pi * sigma_y * sigma_y)

    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def _get_tensors(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        key = (device, dtype)
        if key not in cache:
            cache[key] = (
                torch.tensor(cos_np, device=device, dtype=dtype),
                torch.tensor(sin_np, device=device, dtype=dtype),
                torch.tensor(centers_active, device=device, dtype=dtype),
                torch.tensor(tail_prec, device=device, dtype=dtype),
            )
        return cache[key]

    def prior_lp(theta: torch.Tensor) -> torch.Tensor:
        c_t, s_t, centers_t, t_prec_t = _get_tensors(theta.device, theta.dtype)
        u = _rot_apply_torch(theta, c_t, s_t, transpose=True)
        u_act = u[..., :4]
        u_tail = u[..., 4:]
        diff = u_act.unsqueeze(-2) - centers_t
        lp_act = torch.logsumexp(-0.5 * (diff * diff).sum(dim=-1) + log_norm_act, dim=-1)
        lp_tail = -0.5 * ((u_tail * u_tail) * t_prec_t).sum(dim=-1) + log_norm_tail
        return lp_act + lp_tail

    def log_prob_cond(theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lp_p = prior_lp(theta)
        lp_l = -0.5 * prec_lik * ((y - theta) ** 2).sum(dim=-1) + log_norm_lik
        return lp_p + lp_l

    def _exact_posterior_params(y_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu_post_act [4, 4], probs [4], mu_post_tail [D-4]) in rotated u-space."""
        y_u = _rot_apply_np(y_np, cos_np, sin_np, transpose=True)
        y_act = y_u[:4]
        y_tail = y_u[4:]
        mu_act = (centers_active + prec_lik * y_act[None, :]) * var_post_act
        lw = -0.5 * np.sum((y_act[None, :] - centers_active) ** 2, axis=-1) / var_marg_act
        lw = lw - np.max(lw)
        probs = np.exp(lw)
        probs = probs / np.sum(probs)
        mu_tail = (prec_lik * y_tail) * var_post_tail
        return mu_act, probs, mu_tail

    def sample_joint(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint (theta, y) with half y focused near 4-mode boundaries & exact posterior theta."""
        rng = np.random.default_rng(seed)
        k_idx = rng.integers(0, 4, size=n)
        u = np.empty((n, dim), dtype=np.float64)
        u[:, :4] = centers_active[k_idx] + rng.normal(0.0, 1.0, size=(n, 4))
        u[:, 4:] = rng.normal(0.0, tail_stds, size=(n, dim - 4))
        theta = _rot_apply_np(u, cos_np, sin_np, transpose=False)
        y = theta + rng.normal(0.0, sigma_y, size=(n, dim))

        half = n // 2
        if half > 0:
            y[:half, :4] = rng.uniform(-2.0, 2.0, size=(half, 4))
            y_sub_u = _rot_apply_np(y[:half], cos_np, sin_np, transpose=True)
            y_act = y_sub_u[:, :4]  # [half, 4]
            y_tail = y_sub_u[:, 4:]  # [half, D-4]

            mu_act = (centers_active[None, :, :] + prec_lik * y_act[:, None, :]) * var_post_act
            lw = -0.5 * np.sum((y_act[:, None, :] - centers_active[None, :, :]) ** 2, axis=-1) / var_marg_act
            lw -= np.max(lw, axis=-1, keepdims=True)
            probs = np.exp(lw)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            cdf = np.cumsum(probs, axis=-1)
            u_rand = rng.uniform(0.0, 1.0, size=(half, 1))
            comp = np.argmax(u_rand <= cdf, axis=-1)

            u_post = np.empty((half, dim), dtype=np.float64)
            u_post[:, :4] = mu_act[np.arange(half), comp] + rng.normal(0.0, std_post_act, size=(half, 4))
            u_post[:, 4:] = (prec_lik * y_tail) * var_post_tail[None, :] + rng.normal(
                0.0, std_post_tail, size=(half, dim - 4)
            )
            theta[:half] = _rot_apply_np(u_post, cos_np, sin_np, transpose=False)

        return theta, y

    def make_single(y: np.ndarray, idx: int) -> TargetSpec:
        y_np = np.asarray(y, dtype=np.float64).reshape(dim)
        mu_act, probs, mu_tail = _exact_posterior_params(y_np)

        # Full D-dim mode centers in theta space for mode_mass_tv / missing_modes
        centers_u_full = np.zeros((4, dim), dtype=np.float64)
        centers_u_full[:, :4] = mu_act
        centers_u_full[:, 4:] = mu_tail[None, :]
        centers_theta_full = _rot_apply_np(centers_u_full, cos_np, sin_np, transpose=False)

        single_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def lp(theta: torch.Tensor) -> torch.Tensor:
            key = (theta.device, theta.dtype)
            if key not in single_cache:
                single_cache[key] = torch.tensor(y_np, device=theta.device, dtype=theta.dtype)
            return log_prob_cond(theta, single_cache[key].expand_as(theta))

        def exact_sample(n: int, gen: torch.Generator | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            seed_val = int(gen.initial_seed()) if gen is not None else 9001 + idx
            rng = np.random.default_rng(seed_val)
            comp = rng.choice(4, size=n, p=probs)
            u_out = np.empty((n, dim), dtype=np.float64)
            u_out[:, :4] = mu_act[comp] + rng.normal(0.0, std_post_act, size=(n, 4))
            u_out[:, 4:] = mu_tail[None, :] + rng.normal(0.0, std_post_tail, size=(n, dim - 4))
            theta_out = _rot_apply_np(u_out, cos_np, sin_np, transpose=False)
            return torch.tensor(theta_out, device=device, dtype=dtype)

        def num_builder() -> tuple[str, dict]:
            # O(D) `.num` model using even/odd arrays so JSON stays tiny even at D=512!
            half_d = dim // 2
            src = """model gmm_cond_nd[seq H](
    y_even: real[H],
    y_odd: real[H],
    c_rot: real[H],
    s_rot: real[H],
    tail_prec_e: positive[H],
    tail_prec_o: positive[H],
    prec_lik: positive
) {
    ze: real[H] ~ flat()
    zo: real[H] ~ flat()
    ue = c_rot * ze + s_rot * zo
    uo = -s_rot * ze + c_rot * zo
    l0 = -0.5 * ((ue[0] + 3.2)^2 + (uo[0] + 3.2)^2 + (ue[1] + 2.2)^2 + (uo[1] + 2.2)^2)
    l1 = -0.5 * ((ue[0] + 3.2)^2 + (uo[0] - 3.2)^2 + (ue[1] + 2.2)^2 + (uo[1] - 2.2)^2)
    l2 = -0.5 * ((ue[0] - 3.2)^2 + (uo[0] + 3.2)^2 + (ue[1] - 2.2)^2 + (uo[1] + 2.2)^2)
    l3 = -0.5 * ((ue[0] - 3.2)^2 + (uo[0] - 3.2)^2 + (ue[1] - 2.2)^2 + (uo[1] - 2.2)^2)
    s01 = l0 + softplus(l1 - l0)
    s23 = l2 + softplus(l3 - l2)
    potential(ze) += s01 + softplus(s23 - s01)
    potential(ze) += -0.5 * sum(tail_prec_e * ue^2) - 0.5 * sum(tail_prec_o * uo^2)
    potential(ze) += -0.5 * prec_lik * (sum((ze - y_even)^2) + sum((zo - y_odd)^2))
}
"""
            tp_e = np.zeros(half_d, dtype=np.float64)
            tp_o = np.zeros(half_d, dtype=np.float64)
            # Zero out active indices 0..1 (handled by 4-mode GMM); keep tail_prec on 2..H-1!
            tp_e[2:] = tail_prec[0::2]
            tp_o[2:] = tail_prec[1::2]
            # Numenomics `positive[H]` requires strictly > 0; add tiny floor 1e-12 on active slots (negligible)
            tp_e[:2] = 1e-12
            tp_o[:2] = 1e-12
            return src, {
                "H": half_d,
                "y_even": y_np[0::2].tolist(),
                "y_odd": y_np[1::2].tolist(),
                "c_rot": cos_np.tolist(),
                "s_rot": sin_np.tolist(),
                "tail_prec_e": tp_e.tolist(),
                "tail_prec_o": tp_o.tolist(),
                "prec_lik": prec_lik,
            }

        return TargetSpec(
            name=f"amortized_gmm_cond_{dim}d_ds{idx:03d}",
            dim=dim,
            suite="amortized",
            _log_prob_fn=lp,
            _exact_sample_fn=exact_sample,
            mode_centers=centers_theta_full,
            mode_weights=probs,
            num_model_builder=num_builder,
            metadata={"y_obs": y_np.tolist(), "dim": dim},
        )

    return AmortizedTargetFamily(
        name=f"amortized_gmm_cond_{dim}d",
        dim=dim,
        obs_dim=dim,
        sample_joint_fn=sample_joint,
        log_prob_cond_fn=log_prob_cond,
        make_single_target_fn=make_single,
        prior_log_prob_fn=prior_lp,
    )


# ---------------------------------------------------------------------------
# Ladder B: High-D Non-Axis-Aligned Ill-Conditioned Gaussian (D = 32..512)
# ---------------------------------------------------------------------------


def make_ill_cond_gaussian_nd(dim: int, kappa: float = 1e4) -> TargetSpec:
    """Block-rotated ill-conditioned Gaussian with condition number kappa=1e4 and O(D) `.num` model.

    Eigenvalues are log-spaced from sigma=1.0 down to 1/sqrt(kappa)=0.01 and paired across
    2x2 orthogonal Givens blocks (pairing large & small scales together so every 2x2 block is
    genuinely non-diagonal with condition number up to kappa!).
    """
    assert dim >= 4 and dim % 2 == 0
    half_d = dim // 2
    cos_np, sin_np = _block_rotation_params(dim)
    # Pair largest with smallest stds inside each 2x2 rotated block for maximum cross-coordinate tilt!
    stds_hi = np.geomspace(1.0, math.sqrt(1.0 / math.sqrt(kappa)), half_d)
    stds_lo = np.geomspace(1.0 / math.sqrt(kappa), math.sqrt(1.0 / math.sqrt(kappa)), half_d)
    stds = np.empty(dim, dtype=np.float64)
    stds[0::2] = stds_hi
    stds[1::2] = stds_lo
    inv_var = 1.0 / (stds**2)
    log_norm = -0.5 * dim * LOG_2PI - float(np.sum(np.log(stds)))

    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = (
                torch.tensor(cos_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(sin_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(inv_var, device=theta.device, dtype=theta.dtype),
            )
        c_t, s_t, iv_t = cache[key]
        u = _rot_apply_torch(theta, c_t, s_t, transpose=True)
        return -0.5 * (u * u * iv_t).sum(dim=-1) + log_norm

    def exact_sample(n: int, gen: torch.Generator | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        seed_val = int(gen.initial_seed()) if gen is not None else 7000 + dim
        rng = np.random.default_rng(seed_val)
        u = rng.normal(0.0, stds, size=(n, dim))
        theta = _rot_apply_np(u, cos_np, sin_np, transpose=False)
        return torch.tensor(theta, device=device, dtype=dtype)

    def num_builder() -> tuple[str, dict]:
        src = """model ill_cond_rot_nd[H](
    c_rot: real[H],
    s_rot: real[H],
    inv_var_e: positive[H],
    inv_var_o: positive[H]
) {
    ze: real[H] ~ flat()
    zo: real[H] ~ flat()
    ue = c_rot * ze + s_rot * zo
    uo = -s_rot * ze + c_rot * zo
    potential(ze) += -0.5 * (sum(inv_var_e * ue^2) + sum(inv_var_o * uo^2))
}
"""
        return src, {
            "H": half_d,
            "c_rot": cos_np.tolist(),
            "s_rot": sin_np.tolist(),
            "inv_var_e": inv_var[0::2].tolist(),
            "inv_var_o": inv_var[1::2].tolist(),
        }

    return TargetSpec(
        name=f"ill_cond_rot_{dim}d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"kappa": kappa, "dim": dim},
    )


# ---------------------------------------------------------------------------
# Geometry Matrix: 64D Hierarchical Funnel (Black-Box + White-Box Cascade!)
# ---------------------------------------------------------------------------


def make_hier_funnel_64d(*, whitebox_num: bool = False) -> TargetSpec:
    """64D centered hierarchical funnel (8-schools-style) with exact i.i.d. sampler.

    Model:
      z[0] = mu ~ N(0, 2^2)
      z[1] = v  ~ N(0, 3^2)   (log-variance neck spanning exp(-4.5)..exp(+4.5)!)
      z[2..63] = alpha_i | mu, v ~ N(mu, exp(v))

    Supports BOTH:
      - `whitebox_num=False` (`hier_funnel_64d`): black-box potential `.num` (hides DAG from Cascade)
      - `whitebox_num=True`  (`hier_funnel_64d_whitebox`): white-box hierarchical `.num`
        allowing Cascade's compiler to detect the funnel DAG and auto-non-center!
    """
    dim = 64
    n_groups = dim - 2
    sigma_mu = 2.0
    sigma_v = 3.0
    log_norm_mu = -0.5 * LOG_2PI - math.log(sigma_mu)
    log_norm_v = -0.5 * LOG_2PI - math.log(sigma_v)

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        mu = theta[..., 0]
        v = theta[..., 1]
        alpha = theta[..., 2:]
        lp_mu = -0.5 * (mu / sigma_mu) ** 2 + log_norm_mu
        lp_v = -0.5 * (v / sigma_v) ** 2 + log_norm_v
        v_safe = v.clamp(-25.0, 25.0)
        inv_var = torch.exp(-v_safe)
        diff = alpha - mu.unsqueeze(-1)
        lp_alpha = -0.5 * (diff * diff).sum(dim=-1) * inv_var - 0.5 * n_groups * (v + LOG_2PI)
        return lp_mu + lp_v + lp_alpha

    def exact_sample(n: int, gen: torch.Generator | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        seed_val = int(gen.initial_seed()) if gen is not None else 6401
        rng = np.random.default_rng(seed_val)
        mu = rng.normal(0.0, sigma_mu, size=(n, 1))
        v = rng.normal(0.0, sigma_v, size=(n, 1))
        alpha = mu + rng.normal(0.0, 1.0, size=(n, n_groups)) * np.exp(0.5 * v)
        out = np.concatenate([mu, v, alpha], axis=-1)
        return torch.tensor(out, device=device, dtype=dtype)

    def num_builder_blackbox() -> tuple[str, dict]:
        src = """model hier_funnel_64d_bb[seq D]() {
    z: real[D] ~ flat()
    potential(z) += normal_lpdf(z[0], 0.0, 2.0)
    potential(z) += normal_lpdf(z[1], 0.0, 3.0)
    plate i in D {
        potential(z) += select(i < 2, 0.0, normal_lpdf(z[i], z[0], exp(0.5 * z[1])))
    }
}
"""
        return src, {"D": dim}

    def num_builder_whitebox() -> tuple[str, dict]:
        src = """model hier_funnel_64d_wb[G]() {
    mu ~ normal(0.0, 2.0)
    v ~ normal(0.0, 3.0)
    alpha: real[G] ~ normal(mu, exp(0.5 * v))
}
"""
        return src, {"G": n_groups}

    return TargetSpec(
        name="hier_funnel_64d_whitebox" if whitebox_num else "hier_funnel_64d",
        dim=dim,
        suite="funnel_curvature",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        true_log_z=0.0,
        num_model_builder=num_builder_whitebox if whitebox_num else num_builder_blackbox,
        metadata={"whitebox_num": whitebox_num, "n_groups": n_groups},
    )


# ---------------------------------------------------------------------------
# Geometry Matrix: 64D 8-Mode Asymmetric High-Barrier GMM
# ---------------------------------------------------------------------------


def make_gmm_64d() -> TargetSpec:
    """64D 8-mode asymmetric separated high-barrier GMM with correlated tail dims & exact sampler.

    Active dims 0..2: 8 corners of [-3.5, +3.5]^3 with sigma=0.75 (barrier > 21 nats!) and
    asymmetric weights (max/min ~ 4.2x).
    Tail dims 3..63: correlated block-rotated Gaussian (even/odd pairs in dims 4..63).
    """
    dim = 64
    sigma_act = 0.75
    centers_act = np.array(
        [[sx, sy, sz] for sx in (-3.5, 3.5) for sy in (-3.5, 3.5) for sz in (-3.5, 3.5)],
        dtype=np.float64,
    )
    raw_w = np.array([1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.6, 4.2], dtype=np.float64)
    weights = raw_w / np.sum(raw_w)
    log_weights = np.log(weights)

    cos_np, sin_np = _block_rotation_params(dim)
    cos_np[:2] = 1.0
    sin_np[:2] = 0.0

    tail_stds = np.ones(dim - 3, dtype=np.float64)
    # Dims 4..63 (indices 1..60 of tail) have alternating 1.8 / 0.45 rotated scales
    tail_stds[1::2] = 1.8
    tail_stds[2::2] = 0.45
    tail_inv_var = 1.0 / (tail_stds**2)

    log_norm_act = -0.5 * 3.0 * math.log(2.0 * math.pi * sigma_act * sigma_act)
    log_norm_tail = -0.5 * (dim - 3) * LOG_2PI - float(np.sum(np.log(tail_stds)))

    centers_full = np.zeros((8, dim), dtype=np.float64)
    centers_full[:, :3] = centers_act

    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        key = (theta.device, theta.dtype)
        if key not in cache:
            cache[key] = (
                torch.tensor(cos_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(sin_np, device=theta.device, dtype=theta.dtype),
                torch.tensor(centers_act, device=theta.device, dtype=theta.dtype),
                torch.tensor(log_weights, device=theta.device, dtype=theta.dtype),
                torch.tensor(tail_inv_var, device=theta.device, dtype=theta.dtype),
            )
        c_t, s_t, mu_t, lw_t, tiv_t = cache[key]
        u = _rot_apply_torch(theta, c_t, s_t, transpose=True)
        u_act = u[..., :3]
        u_tail = u[..., 3:]
        diff = (u_act.unsqueeze(-2) - mu_t) / sigma_act
        lp_act = torch.logsumexp(-0.5 * (diff * diff).sum(dim=-1) + log_norm_act + lw_t, dim=-1)
        lp_tail = -0.5 * (u_tail * u_tail * tiv_t).sum(dim=-1) + log_norm_tail
        return lp_act + lp_tail

    def exact_sample(n: int, gen: torch.Generator | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        seed_val = int(gen.initial_seed()) if gen is not None else 6408
        rng = np.random.default_rng(seed_val)
        comp = rng.choice(8, size=n, p=weights)
        u = np.empty((n, dim), dtype=np.float64)
        u[:, :3] = centers_act[comp] + rng.normal(0.0, sigma_act, size=(n, 3))
        u[:, 3:] = rng.normal(0.0, tail_stds, size=(n, dim - 3))
        theta = _rot_apply_np(u, cos_np, sin_np, transpose=False)
        return torch.tensor(theta, device=device, dtype=dtype)

    def num_builder() -> tuple[str, dict]:
        half_d = dim // 2
        src = """model gmm_64d_8mode[seq H, seq K](
    c_rot: real[H],
    s_rot: real[H],
    inv_var_e: positive[H],
    inv_var_o: positive[H],
    inv_sig2: positive,
    lw: real[K]
) {
    ze: real[H] ~ flat()
    zo: real[H] ~ flat()
    ue = c_rot * ze + s_rot * zo
    uo = -s_rot * ze + c_rot * zo
    x0 = ue[0]
    x1 = uo[0]
    x2 = ue[1]
    l0 = lw[0] - 0.5 * inv_sig2 * ((x0 + 3.5)^2 + (x1 + 3.5)^2 + (x2 + 3.5)^2)
    l1 = lw[1] - 0.5 * inv_sig2 * ((x0 + 3.5)^2 + (x1 + 3.5)^2 + (x2 - 3.5)^2)
    l2 = lw[2] - 0.5 * inv_sig2 * ((x0 + 3.5)^2 + (x1 - 3.5)^2 + (x2 + 3.5)^2)
    l3 = lw[3] - 0.5 * inv_sig2 * ((x0 + 3.5)^2 + (x1 - 3.5)^2 + (x2 - 3.5)^2)
    l4 = lw[4] - 0.5 * inv_sig2 * ((x0 - 3.5)^2 + (x1 + 3.5)^2 + (x2 + 3.5)^2)
    l5 = lw[5] - 0.5 * inv_sig2 * ((x0 - 3.5)^2 + (x1 + 3.5)^2 + (x2 - 3.5)^2)
    l6 = lw[6] - 0.5 * inv_sig2 * ((x0 - 3.5)^2 + (x1 - 3.5)^2 + (x2 + 3.5)^2)
    l7 = lw[7] - 0.5 * inv_sig2 * ((x0 - 3.5)^2 + (x1 - 3.5)^2 + (x2 - 3.5)^2)
    a01 = l0 + softplus(l1 - l0)
    a23 = l2 + softplus(l3 - l2)
    a45 = l4 + softplus(l5 - l4)
    a67 = l6 + softplus(l7 - l6)
    a03 = a01 + softplus(a23 - a01)
    a47 = a45 + softplus(a67 - a45)
    potential(ze) += a03 + softplus(a47 - a03)
    potential(ze) += -0.5 * (sum(inv_var_e * ue^2) + sum(inv_var_o * uo^2))
}
"""
        iv_e = np.full(half_d, 1e-12, dtype=np.float64)
        iv_o = np.full(half_d, 1e-12, dtype=np.float64)
        # uo[1] is dim 3 (tail index 0, std=1.0), and dims 4..63 are indices 2..31
        iv_o[1] = tail_inv_var[0]
        iv_e[2:] = tail_inv_var[1::2]
        iv_o[2:] = tail_inv_var[2::2]
        return src, {
            "H": half_d,
            "K": 8,
            "c_rot": cos_np.tolist(),
            "s_rot": sin_np.tolist(),
            "inv_var_e": iv_e.tolist(),
            "inv_var_o": iv_o.tolist(),
            "inv_sig2": 1.0 / (sigma_act**2),
            "lw": log_weights.tolist(),
        }

    return TargetSpec(
        name="gmm_64d",
        dim=dim,
        suite="multimodal",
        _log_prob_fn=log_prob,
        _exact_sample_fn=exact_sample,
        mode_centers=centers_full,
        mode_weights=weights,
        true_log_z=0.0,
        num_model_builder=num_builder,
        metadata={"n_modes": 8, "sigma_act": sigma_act},
    )


# ---------------------------------------------------------------------------
# Registries for Phase 3 Targets & Scaling Ladders
# ---------------------------------------------------------------------------

SCALING_DIMS: tuple[int, ...] = (8, 32, 64, 128, 256, 512)
ANISO_SCALING_DIMS: tuple[int, ...] = (32, 64, 128, 256, 512)
STUDENT_T_32D_NUS: tuple[float, ...] = (3.0, 16.0, 32.0, 40.0)


def get_phase3_amortized_family(dim: int) -> AmortizedTargetFamily:
    return make_amortized_gmm_cond_nd(dim)


def get_phase3_targets() -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {
        "hier_funnel_64d": make_hier_funnel_64d(whitebox_num=False),
        "hier_funnel_64d_whitebox": make_hier_funnel_64d(whitebox_num=True),
        "gmm_64d": make_gmm_64d(),
    }
    for d in ANISO_SCALING_DIMS:
        t = make_ill_cond_gaussian_nd(d, kappa=1e4)
        out[t.name] = t
    for nu in STUDENT_T_32D_NUS:
        t = make_student_t(dim=32, nu=nu, rho=0.6)
        out[t.name] = t
    return out
