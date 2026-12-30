"""172 · MAD-Path: Metropolis-Adjusted Diffusion Path MCMC (arXiv:2607.11631).

Exactness tier: T2 (exact path-space Metropolis-Hastings targeting pi).

Core idea:
    Power tempering p_beta(x) proportional to pi(x)^beta distorts relative mode
    weights whenever modes have unequal widths (a wide mode of scale sigma_B gains
    a factor (sigma_B / sigma_A)^{d*(1-beta)} over a narrow mode of scale sigma_A).

    Gaussian convolution along a noise ladder 0 = sigma_0 < sigma_1 < ... < sigma_T,
        p_k(x) = (pi * N(0, sigma_k^2 I))(x),
    preserves relative mode weights EXACTLY for every sigma_k >= 0.

    Augmenting x_0 ~ pi with the forward Gaussian noising path
        Pi(x_{0:T}) = pi(x_0) * prod_{k=1}^T N(x_k; x_{k-1}, Delta_k I),
        Delta_k = sigma_k^2 - sigma_{k-1}^2,
    leaves the marginal of x_0 strictly equal to pi. Given a deterministic score
    oracle s_k(x) approx grad log p_k(x) (analytic for GMMs or deterministic
    quasi-Monte-Carlo Tweedie estimator for black-box targets), the reverse
    denoising transition
        r_k(x_{k-1} | x_k) = N(x_{k-1}; x_k + Delta_k * s_k(x_k), v_k I)
    proposes a new path x'_{0:m} from a perturbed or regenerated coarse state x'_m.
    The path-space Metropolis-Hastings filter
        alpha = min(1, W(x'_{0:m}) / W(x_{0:m}) * K_m(x_m | x'_m) / K_m(x'_m | x_m))
    with log W(x_{0:m}) = log pi(x_0) + sum_{k=1}^m [log q_k(x_k | x_{k-1})
                                                     - log r_k(x_{k-1} | x_k)]
    cancels ALL score-approximation and finite-step discretization bias, yielding
    a strictly pi-invariant Markov chain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Standard 2D & d >= 6 targets (pure NumPy FP64, self-contained)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GaussianMixtureTarget:
    """Isotropic-component Gaussian mixture with possibly asymmetric widths."""

    name: str
    means: np.ndarray  # (K, d)
    stds: np.ndarray  # (K,)
    weights: np.ndarray  # (K,)

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    def log_prob(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        diff = x[None, :] - self.means  # (K, d)
        var = self.stds**2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * var)
        comp = np.log(self.weights) + log_norm - 0.5 * np.sum(diff**2, axis=1) / var
        return float(logsumexp(comp))

    def log_prob_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized log_prob for X of shape (N, d)."""
        diff = X[:, None, :] - self.means[None, :, :]  # (N, K, d)
        var = self.stds**2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * var)
        comp = (
            np.log(self.weights)[None, :]
            + log_norm[None, :]
            - 0.5 * np.sum(diff**2, axis=2) / var[None, :]
        )
        return logsumexp(comp, axis=1)

    def convolved_log_prob(self, x: np.ndarray, sigma: float) -> float:
        """Exact log density of (pi * N(0, sigma^2 I))(x)."""
        x = np.asarray(x, dtype=np.float64)
        diff = x[None, :] - self.means
        var = self.stds**2 + sigma**2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * var)
        comp = np.log(self.weights) + log_norm - 0.5 * np.sum(diff**2, axis=1) / var
        return float(logsumexp(comp))

    def convolved_score(self, x: np.ndarray, sigma: float) -> np.ndarray:
        """Exact analytic score grad_x log (pi * N(0, sigma^2 I))(x)."""
        x = np.asarray(x, dtype=np.float64)
        diff = x[None, :] - self.means  # (K, d)
        var = self.stds**2 + sigma**2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * var)
        comp = np.log(self.weights) + log_norm - 0.5 * np.sum(diff**2, axis=1) / var
        resp = np.exp(comp - logsumexp(comp))  # (K,)
        # grad_x comp_k = -(x - mu_k) / var_k
        return -np.sum((resp / var)[:, None] * diff, axis=0)

    def exact_sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.means[idx] + self.stds[idx, None] * rng.standard_normal((n, self.dim))

    def mode_assignments(self, X: np.ndarray) -> np.ndarray:
        """Assign each sample to its highest-posterior component."""
        diff = X[:, None, :] - self.means[None, :, :]
        var = self.stds**2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * var)
        comp = (
            np.log(self.weights)[None, :]
            + log_norm[None, :]
            - 0.5 * np.sum(diff**2, axis=2) / var[None, :]
        )
        return np.argmax(comp, axis=1)

    def diffusion_mode_weights(self, sigma: float) -> np.ndarray:
        """Exact relative mode weights of pi * N(0, sigma^2 I): invariant in sigma!"""
        _ = sigma
        return self.weights.copy()

    def power_tempered_mode_weights(self, beta: float) -> np.ndarray:
        """Exact mode weights under naive power tempering pi(x)^beta for well-separated modes.

        For separated modes, integral (w_k * N(x; mu_k, s_k^2 I))^beta dx
        is proportional to w_k^beta * (s_k^2)^{(d/2) * (1 - beta)}.
        """
        log_z_k = beta * np.log(self.weights) + 0.5 * self.dim * (1.0 - beta) * np.log(
            self.stds**2
        )
        return np.exp(log_z_k - logsumexp(log_z_k))


def make_asymmetric_four_modes() -> GaussianMixtureTarget:
    """2D Four Modes with identical true weights [0.25]*4 but 5x width asymmetry.

    Two narrow modes (std=0.22) and two wide modes (std=1.10) at (+/-3.5, +/-3.5).
    Naive power tempering pi^beta catastrophically suppresses the narrow modes.
    """
    means = np.array(
        [[-3.5, -3.5], [-3.5, 3.5], [3.5, -3.5], [3.5, 3.5]], dtype=np.float64
    )
    stds = np.array([0.22, 1.10, 1.10, 0.22], dtype=np.float64)
    weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    return GaussianMixtureTarget(
        name="asymmetric_four_modes_2d", means=means, stds=stds, weights=weights
    )


def make_gmm_6d() -> GaussianMixtureTarget:
    """6D asymmetric-width 4-mode Gaussian mixture for d >= 6 sanity verification."""
    means = np.zeros((4, 6), dtype=np.float64)
    means[:, :2] = np.array([[-3.0, -3.0], [-3.0, 3.0], [3.0, -3.0], [3.0, 3.0]])
    stds = np.array([0.45, 0.85, 0.85, 0.45], dtype=np.float64)
    weights = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64)
    return GaussianMixtureTarget(
        name="asymmetric_four_modes_6d", means=means, stds=stds, weights=weights
    )


def banana_log_prob(x: np.ndarray, a: float = 1.0, b: float = 1.0, c: float = 0.5) -> float:
    """2D Rosenbrock/Banana: x0 ~ N(0, a^2), x1 | x0 ~ N(c * (x0^2 - a^2), b^2).

    Exact moments:
        E[x0] = 0, Var(x0) = a^2,
        E[x1] = 0, Var(x1) = b^2 + 2 * c^2 * a^4.
    """
    x = np.asarray(x, dtype=np.float64)
    x0, x1 = x[0], x[1]
    mean1 = c * (x0 * x0 - a * a)
    return float(
        -0.5 * (x0 / a) ** 2
        - 0.5 * ((x1 - mean1) / b) ** 2
        - np.log(2.0 * np.pi * a * b)
    )


def banana_log_prob_batch(
    X: np.ndarray, a: float = 1.0, b: float = 1.0, c: float = 0.5
) -> np.ndarray:
    x0 = X[:, 0]
    x1 = X[:, 1]
    mean1 = c * (x0 * x0 - a * a)
    return (
        -0.5 * (x0 / a) ** 2
        - 0.5 * ((x1 - mean1) / b) ** 2
        - np.log(2.0 * np.pi * a * b)
    )


def ring_log_prob_batch(X: np.ndarray, radius: float = 3.0, width: float = 0.35) -> np.ndarray:
    """2D Ring target: r = ||x|| concentrated around `radius` with width `width`."""
    r = np.linalg.norm(X, axis=1)
    return -0.5 * ((r - radius) / width) ** 2


# ---------------------------------------------------------------------------
# Deterministic score oracles (required for exact T2 path-space MH)
# ---------------------------------------------------------------------------


class TweedieMCScoreOracle:
    """Deterministic antithetic Monte-Carlo Tweedie score estimator.

    For p_sigma = pi * N(0, sigma^2 I), Tweedie's identity gives:
        grad_x log p_sigma(x) = (1 / sigma) * E_{z ~ N(0, I)}[w(x, z) * z],
        w(x, z) = pi(x + sigma * z) / E[pi(x + sigma * z)].

    By freezing a fixed bank of antithetic standard normal perturbations {+/- z_j},
    the oracle is a PURE deterministic function of (x, sigma). Thus the induced
    reverse kernel r_k(x_{k-1} | x_k) is strictly identical in forward and reverse
    MH evaluations, guaranteeing exact T2 pi-invariance even with finite M!
    """

    def __init__(
        self,
        log_prob_batch: Callable[[np.ndarray], np.ndarray],
        dim: int,
        n_pairs: int = 48,
        seed: int = 17201,
        max_norm: float = 50.0,
    ) -> None:
        self.log_prob_batch = log_prob_batch
        self.dim = dim
        self.max_norm = max_norm
        rng = np.random.default_rng(seed)
        half = rng.standard_normal((n_pairs, dim))
        # Antithetic pairing ensures exact zero mean of perturbations
        self.z_bank = np.vstack([half, -half])  # (2 * n_pairs, dim)

    def __call__(self, x: np.ndarray, sigma: float) -> np.ndarray:
        pts = x[None, :] + sigma * self.z_bank  # (M, d)
        lp = self.log_prob_batch(pts)
        # Stabilize log-weights
        lw = lp - logsumexp(lp)
        w = np.exp(lw)
        score = (w @ self.z_bank) / max(sigma, 1e-12)
        norm = float(np.linalg.norm(score))
        if norm > self.max_norm:
            score = score * (self.max_norm / norm)
        return score


# ---------------------------------------------------------------------------
# MAD-Path Sampler (exact path-space MH)
# ---------------------------------------------------------------------------


@dataclass
class MADPathConfig:
    """Configuration for MAD-Path diffusion MCMC."""

    sigma_min: float = 0.15
    sigma_max: float = 5.0
    n_levels: int = 14
    # Reference coarse distribution N(ref_mean, ref_scale^2 I) for full-path
    # independence regeneration moves (mode teleportation!)
    ref_scale: float | None = None
    # Probability of attempting a full-path regeneration (vs partial-depth move)
    p_regen: float = 0.5
    # Top-level random-walk step scale as fraction of sigma_m for partial moves
    rw_scale_frac: float = 0.65
    # Minimum variance floor for the final denoising step k=1 (sigma_0 = 0)
    final_var_frac: float = 0.5
    # Optional clipped score norm to prevent numerical overflow in reverse kernel
    score_clip: float = 60.0


@dataclass
class MADPathResult:
    samples: np.ndarray  # (n_samples, d)
    accept_rate: float
    regen_accept_rate: float
    partial_accept_rate: float
    log_weights_diff: np.ndarray
    sigmas: np.ndarray


def _gaussian_logpdf_iso(x: np.ndarray, mean: np.ndarray, var: float) -> float:
    d = x.shape[0]
    diff = x - mean
    return float(-0.5 * d * np.log(2.0 * np.pi * var) - 0.5 * np.dot(diff, diff) / var)


class MADPathSampler:
    """Metropolis-Adjusted Diffusion Path MCMC (T2 MH-exact).

    Maintains a Markov chain on x_0 targeting pi(x_0) with zero score bias and
    zero discretization bias.

    Each step:
      1. Choose path depth m in {1, ..., T} (either full m = T regeneration or
         partial depth m sampled from {1, ..., T}).
      2. Exact Gibbs lift into path space: forward-noise x_0 -> x_1 -> ... -> x_m
         using q_k(x_k | x_{k-1}) = N(x_{k-1}, Delta_k I).
      3. Propose coarse endpoint x'_m:
         - Regeneration (m = T): independent draw x'_T ~ q_ref = N(0, ref_scale^2 I).
         - Partial depth: symmetric perturbation x'_m = x_m + h_m * eps.
      4. Reverse-denoise x'_m -> x'_{m-1} -> ... -> x'_0 using the deterministic
         score-guided Gaussian kernel r_k(x'_{k-1} | x'_k).
      5. Compute exact path-space MH acceptance ratio:
            log alpha = log W(x'_{0:m}) - log W(x_{0:m})
         where for regeneration
            log W(x_{0:T}) = log pi(x_0) + sum_{k=1}^T [log q_k - log r_k] - log q_ref(x_T),
         and for symmetric partial moves the q_ref term is absent (K_m cancels).
    """

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        score_fn: Callable[[np.ndarray, float], np.ndarray],
        dim: int,
        cfg: MADPathConfig | None = None,
        ref_mean: np.ndarray | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.score_fn = score_fn
        self.dim = dim
        self.cfg = cfg or MADPathConfig()
        self.ref_mean = (
            np.zeros(dim, dtype=np.float64)
            if ref_mean is None
            else np.asarray(ref_mean, dtype=np.float64)
        )

        # Geometric noise ladder: sigma_0 = 0, sigma_1 = sigma_min, ..., sigma_T = sigma_max
        geom = np.geomspace(self.cfg.sigma_min, self.cfg.sigma_max, self.cfg.n_levels)
        self.sigmas = np.concatenate([[0.0], geom])
        self.deltas = np.diff(self.sigmas**2)  # Delta_k = sigma_k^2 - sigma_{k-1}^2
        assert np.all(self.deltas > 0.0)

        # Reverse kernel variances v_k:
        # Exact Gaussian posterior variance for isotropic prior is Delta_k * sigma_{k-1}^2 / sigma_k^2.
        # For k = 1 (sigma_0 = 0), use final_var_frac * Delta_1 so support is all of R^d.
        self.rev_vars = np.empty_like(self.deltas)
        self.rev_vars[0] = self.cfg.final_var_frac * self.deltas[0]
        for k in range(1, len(self.deltas)):
            self.rev_vars[k] = self.deltas[k] * (
                (self.sigmas[k] ** 2) / (self.sigmas[k + 1] ** 2)
            )

        self.ref_scale = (
            self.cfg.ref_scale
            if self.cfg.ref_scale is not None
            else float(np.sqrt(self.cfg.sigma_max**2 + 4.0))
        )

    def _safe_score(self, x: np.ndarray, sigma: float) -> np.ndarray:
        s = np.asarray(self.score_fn(x, sigma), dtype=np.float64)
        norm = float(np.linalg.norm(s))
        if norm > self.cfg.score_clip:
            s = s * (self.cfg.score_clip / norm)
        return s

    def _reverse_mean(self, x_k: np.ndarray, k: int) -> np.ndarray:
        """Tweedie reverse mean from level k (1-indexed) to level k-1."""
        sigma_k = float(self.sigmas[k])
        delta_k = float(self.deltas[k - 1])
        return x_k + delta_k * self._safe_score(x_k, sigma_k)

    def _forward_noise(
        self, x0: np.ndarray, depth: int, rng: np.random.Generator
    ) -> np.ndarray:
        path = np.empty((depth + 1, self.dim), dtype=np.float64)
        path[0] = x0
        for k in range(1, depth + 1):
            path[k] = path[k - 1] + np.sqrt(self.deltas[k - 1]) * rng.standard_normal(
                self.dim
            )
        return path

    def _reverse_denoise(
        self, x_top: np.ndarray, depth: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        path = np.empty((depth + 1, self.dim), dtype=np.float64)
        path[depth] = x_top
        rev_means: list[np.ndarray] = [np.empty(self.dim)] * depth
        for k in range(depth, 0, -1):
            mean = self._reverse_mean(path[k], k)
            rev_means[k - 1] = mean
            std = np.sqrt(self.rev_vars[k - 1])
            path[k - 1] = mean + std * rng.standard_normal(self.dim)
        return path, rev_means

    def path_log_weight(
        self,
        path: np.ndarray,
        depth: int,
        include_ref: bool,
        cached_rev_means: list[np.ndarray] | None = None,
    ) -> float:
        """Compute log W(x_{0:depth}) for exact path-space MH."""
        lp0 = self.log_prob(path[0])
        if not np.isfinite(lp0):
            return -np.inf
        log_q = 0.0
        log_r = 0.0
        for k in range(1, depth + 1):
            log_q += _gaussian_logpdf_iso(path[k], path[k - 1], float(self.deltas[k - 1]))
            rev_mean = (
                self._reverse_mean(path[k], k)
                if cached_rev_means is None
                else cached_rev_means[k - 1]
            )
            log_r += _gaussian_logpdf_iso(
                path[k - 1], rev_mean, float(self.rev_vars[k - 1])
            )
        lw = lp0 + log_q - log_r
        if include_ref:
            lw -= _gaussian_logpdf_iso(path[depth], self.ref_mean, self.ref_scale**2)
        return float(lw)

    def step(
        self, x0: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, bool, bool, float]:
        """Execute one exact MAD-Path MH step.

        Returns:
            (new_x0, accepted, is_regen, log_alpha_raw)
        """
        T = self.cfg.n_levels
        is_regen = bool(rng.random() < self.cfg.p_regen)

        if is_regen:
            depth = T
            path_cur = self._forward_noise(x0, depth, rng)
            x_top_prop = self.ref_mean + self.ref_scale * rng.standard_normal(self.dim)
            path_prop, prop_means = self._reverse_denoise(x_top_prop, depth, rng)
            lw_cur = self.path_log_weight(path_cur, depth, include_ref=True)
            lw_prop = self.path_log_weight(
                path_prop, depth, include_ref=True, cached_rev_means=prop_means
            )
        else:
            depth = int(rng.integers(1, T + 1))
            path_cur = self._forward_noise(x0, depth, rng)
            step_std = self.cfg.rw_scale_frac * float(self.sigmas[depth])
            x_top_prop = path_cur[depth] + step_std * rng.standard_normal(self.dim)
            path_prop, prop_means = self._reverse_denoise(x_top_prop, depth, rng)
            lw_cur = self.path_log_weight(path_cur, depth, include_ref=False)
            lw_prop = self.path_log_weight(
                path_prop, depth, include_ref=False, cached_rev_means=prop_means
            )

        log_alpha = lw_prop - lw_cur
        if np.isfinite(log_alpha) and np.log(rng.random()) < min(0.0, log_alpha):
            return path_prop[0].copy(), True, is_regen, float(log_alpha)
        return x0, False, is_regen, float(log_alpha)

    def sample(
        self,
        n_samples: int,
        burn_in: int = 200,
        x_init: np.ndarray | None = None,
        seed: int = 0,
    ) -> MADPathResult:
        rng = np.random.default_rng(seed)
        x = (
            self.ref_mean + rng.standard_normal(self.dim)
            if x_init is None
            else np.asarray(x_init, dtype=np.float64).copy()
        )
        total = burn_in + n_samples
        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        log_diffs = np.empty(n_samples, dtype=np.float64)

        n_acc = 0
        n_regen = 0
        n_regen_acc = 0
        n_part = 0
        n_part_acc = 0

        for it in range(total):
            x, acc, is_regen, ld = self.step(x, rng)
            if it >= burn_in:
                idx = it - burn_in
                samples[idx] = x
                log_diffs[idx] = ld
                n_acc += int(acc)
                if is_regen:
                    n_regen += 1
                    n_regen_acc += int(acc)
                else:
                    n_part += 1
                    n_part_acc += int(acc)

        return MADPathResult(
            samples=samples,
            accept_rate=n_acc / max(n_samples, 1),
            regen_accept_rate=n_regen_acc / max(n_regen, 1),
            partial_accept_rate=n_part_acc / max(n_part, 1),
            log_weights_diff=log_diffs,
            sigmas=self.sigmas.copy(),
        )


# ---------------------------------------------------------------------------
# Baseline: naive power-tempered SMC/AIS weight distortion demonstration
# ---------------------------------------------------------------------------


def empirical_power_tempered_weights(
    gmm: GaussianMixtureTarget,
    beta: float,
    n_mc: int = 40_000,
    seed: int = 0,
) -> np.ndarray:
    """Estimate mode weights of pi(x)^beta via exact importance sampling from a broad mixture."""
    rng = np.random.default_rng(seed)
    # Broad proposal covering all modes uniformly
    prop_stds = np.sqrt(gmm.stds**2 / max(beta, 0.05) + 0.5)
    prop_weights = np.full(len(gmm.weights), 1.0 / len(gmm.weights))
    prop = GaussianMixtureTarget("prop", gmm.means, prop_stds, prop_weights)
    X = prop.exact_sample(rng, n_mc)
    log_target = beta * gmm.log_prob_batch(X)
    log_prop = prop.log_prob_batch(X)
    lw = log_target - log_prop
    w = np.exp(lw - logsumexp(lw))
    assign = gmm.mode_assignments(X)
    return np.array([w[assign == k].sum() for k in range(len(gmm.weights))])


if __name__ == "__main__":
    gmm = make_asymmetric_four_modes()
    print("=== Asymmetric-Width Four Modes: Diffusion Path vs Power Tempering ===")
    print(f"True mode weights:           {np.round(gmm.weights, 4).tolist()}")
    for beta in (0.5, 0.25, 0.1):
        pw = gmm.power_tempered_mode_weights(beta)
        print(f"Power tempering beta={beta:4.2f}:   {np.round(pw, 4).tolist()}")
    for sig in (0.5, 1.5, 4.0):
        dw = gmm.diffusion_mode_weights(sig)
        print(f"Diffusion path sigma={sig:4.2f}:   {np.round(dw, 4).tolist()}")

    sampler = MADPathSampler(
        log_prob=gmm.log_prob,
        score_fn=gmm.convolved_score,
        dim=2,
        cfg=MADPathConfig(sigma_min=0.12, sigma_max=5.5, n_levels=14, p_regen=0.6),
    )
    res = sampler.sample(n_samples=4000, burn_in=400, seed=42)
    assign = gmm.mode_assignments(res.samples)
    emp = np.bincount(assign, minlength=4) / len(assign)
    print(
        f"\nMAD-Path empirical weights:  {np.round(emp, 4).tolist()} "
        f"(acc={res.accept_rate:.3f}, regen={res.regen_accept_rate:.3f}, "
        f"partial={res.partial_accept_rate:.3f})"
    )
