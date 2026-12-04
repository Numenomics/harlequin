"""[IMMUTABLE] Held-in and held-out benchmark target log-densities and analytical samplers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True


SplitType = Literal["held_in", "held_out"]


@dataclass(frozen=True)
class Target:
    """Benchmark target distribution."""

    name: str
    dim: int
    split: SplitType
    log_prob: Callable[[jax.Array], jax.Array]
    exact_sample: Callable[[jax.Array, int], jax.Array] | None = None
    mode_centers: np.ndarray | None = None
    true_weights: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Analytical target constructors
# ---------------------------------------------------------------------------


def _make_neals_funnel(name: str, dim: int, split: SplitType) -> Target:
    log_2pi = jnp.log(2.0 * jnp.pi)
    log_3 = jnp.log(3.0)

    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        lp_v = -0.5 * (v / 3.0) ** 2 - log_3 - 0.5 * log_2pi
        lp_x = jnp.sum(-0.5 * (x**2) * jnp.exp(-v) - 0.5 * v - 0.5 * log_2pi)
        return lp_v + lp_x

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        v = 3.0 * jax.random.normal(k1, (n, 1))
        x = jnp.exp(0.5 * v) * jax.random.normal(k2, (n, dim - 1))
        return jnp.concatenate([v, x], axis=-1)

    return Target(name=name, dim=dim, split=split, log_prob=log_prob, exact_sample=exact_sample)


def _make_rosenbrock_10d() -> Target:
    dim = 10
    b = 25.0
    sqrt_b = jnp.sqrt(b)
    log_norm = -0.5 * jnp.log(2.0 * jnp.pi) + 0.5 * jnp.log(b) - 0.5 * jnp.log(2.0 * jnp.pi)

    def log_prob(theta: jax.Array) -> jax.Array:
        x_even = theta[0::2]
        x_odd = theta[1::2]
        lp = -0.5 * (x_even - 1.0) ** 2 - 0.5 * b * (x_odd - x_even**2) ** 2 + log_norm
        return jnp.sum(lp)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        pairs = dim // 2
        x_even = 1.0 + jax.random.normal(k1, (n, pairs))
        x_odd = x_even**2 + (1.0 / sqrt_b) * jax.random.normal(k2, (n, pairs))
        out = jnp.empty((n, dim), dtype=x_even.dtype)
        out = out.at[:, 0::2].set(x_even)
        out = out.at[:, 1::2].set(x_odd)
        return out

    return Target(
        name="rosenbrock_10d",
        dim=dim,
        split="held_in",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def _make_gmm(
    name: str,
    dim: int,
    split: SplitType,
    centers_np: np.ndarray,
    weights_np: np.ndarray,
    sigma: float,
) -> Target:
    centers = jnp.asarray(centers_np, dtype=jnp.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    log_weights = jnp.log(weights)
    inv_var = 1.0 / (sigma**2)
    log_norm = -0.5 * dim * jnp.log(2.0 * jnp.pi * sigma**2)

    def log_prob(theta: jax.Array) -> jax.Array:
        diff = theta[None, :] - centers  # (K, D)
        comp_lp = -0.5 * inv_var * jnp.sum(diff**2, axis=-1) + log_norm
        return jax.scipy.special.logsumexp(log_weights + comp_lp)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        idx = jax.random.categorical(k1, log_weights, shape=(n,))
        noise = sigma * jax.random.normal(k2, (n, dim))
        return centers[idx] + noise

    return Target(
        name=name,
        dim=dim,
        split=split,
        log_prob=log_prob,
        exact_sample=exact_sample,
        mode_centers=centers_np.copy(),
        true_weights=weights_np.copy(),
    )


def _make_gmm_4mode_10d() -> Target:
    dim = 10
    centers = np.zeros((4, dim), dtype=np.float64)
    coords = np.array([[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]], dtype=np.float64)
    centers[:, :2] = coords
    weights = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float64)
    return _make_gmm("gmm_4mode_10d", dim, "held_in", centers, weights, sigma=0.6)


def _make_gmm_8mode_20d() -> Target:
    dim = 20
    centers = np.zeros((8, dim), dtype=np.float64)
    idx = 0
    for s0 in (-4.0, 4.0):
        for s1 in (-4.0, 4.0):
            for s2 in (-4.0, 4.0):
                centers[idx, :3] = [s0, s1, s2]
                idx += 1
    weights = np.array([0.08, 0.12, 0.10, 0.15, 0.18, 0.12, 0.10, 0.15], dtype=np.float64)
    return _make_gmm("gmm_8mode_20d", dim, "held_out", centers, weights, sigma=0.6)


def _make_ill_cond_gaussian_100d() -> Target:
    dim = 100
    rng = np.random.default_rng(12345)
    q_np, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals_np = np.geomspace(1e-2, 1e2, dim)  # condition number 1e4
    q = jnp.asarray(q_np, dtype=jnp.float64)
    eigvals = jnp.asarray(eigvals_np, dtype=jnp.float64)
    std = jnp.sqrt(eigvals)
    log_norm = -0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * eigvals))

    def log_prob(theta: jax.Array) -> jax.Array:
        proj = q.T @ theta
        return -0.5 * jnp.sum((proj**2) / eigvals) + log_norm

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        z = jax.random.normal(key, (n, dim)) * std[None, :]
        return z @ q.T

    return Target(
        name="ill_cond_gaussian_100d",
        dim=dim,
        split="held_in",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def _make_student_t_10d() -> Target:
    dim = 10
    nu = 2.5
    rho = 0.5
    idx = np.arange(dim)
    cov_np = rho ** np.abs(idx[:, None] - idx[None, :])
    chol_np = np.linalg.cholesky(cov_np)
    inv_cov_np = np.linalg.inv(cov_np)
    _, logdet_np = np.linalg.slogdet(cov_np)

    chol = jnp.asarray(chol_np, dtype=jnp.float64)
    inv_cov = jnp.asarray(inv_cov_np, dtype=jnp.float64)
    log_norm = (
        jax.scipy.special.gammaln(0.5 * (nu + dim))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * dim * jnp.log(nu * jnp.pi)
        - 0.5 * float(logdet_np)
    )

    def log_prob(theta: jax.Array) -> jax.Array:
        quad = theta @ inv_cov @ theta
        return log_norm - 0.5 * (nu + dim) * jnp.log1p(quad / nu)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (n, dim)) @ chol.T
        u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n, 1))
        return z / jnp.sqrt(u / nu)

    return Target(
        name="student_t_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


# ---------------------------------------------------------------------------
# Hierarchical & regression targets (NUTS reference)
# ---------------------------------------------------------------------------


def _make_eight_schools() -> Target:
    y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=jnp.float64)
    sigma = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=jnp.float64)
    dim = 10  # mu (1), log_tau (1), eta (8)

    def log_prob(theta: jax.Array) -> jax.Array:
        mu = theta[0]
        log_tau = theta[1]
        eta = theta[2:]
        tau = jnp.exp(log_tau)

        # mu ~ N(0, 5^2)
        lp_mu = -0.5 * (mu / 5.0) ** 2
        # tau ~ HalfCauchy(0, 5) with Jacobian + log_tau
        lp_tau = -jnp.log1p((tau / 5.0) ** 2) + log_tau
        # eta ~ N(0, I_8)
        lp_eta = -0.5 * jnp.sum(eta**2)
        # y ~ N(mu + tau * eta, sigma^2)
        school_eff = mu + tau * eta
        lp_lik = -0.5 * jnp.sum(((y - school_eff) / sigma) ** 2)
        return lp_mu + lp_tau + lp_eta + lp_lik

    return Target(name="eight_schools", dim=dim, split="held_in", log_prob=log_prob)


def _make_german_credit() -> Target:
    rng = np.random.default_rng(42)
    n_obs = 1000
    n_feat = 24
    dim = n_feat + 1  # intercept + 24 standardized features

    # Generate correlated standardized features
    cov_half = rng.normal(0.0, 0.25, size=(n_feat, n_feat))
    x_raw = rng.normal(0.0, 1.0, size=(n_obs, n_feat)) @ (np.eye(n_feat) + cov_half)
    x_std = (x_raw - x_raw.mean(axis=0)) / (x_raw.std(axis=0) + 1e-8)
    x_design_np = np.concatenate([np.ones((n_obs, 1)), x_std], axis=1)

    beta_true = np.zeros(dim)
    beta_true[0] = -0.5
    beta_true[1:7] = np.array([0.8, -0.6, 0.5, -0.4, 0.35, -0.3])
    logits_true = x_design_np @ beta_true
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y_np = rng.binomial(1, probs_true).astype(np.float64)

    x_design = jnp.asarray(x_design_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)
    prior_std = 2.0

    def log_prob(theta: jax.Array) -> jax.Array:
        logits = x_design @ theta
        lp_lik = jnp.sum(y * logits - jnp.logaddexp(0.0, logits))
        lp_prior = -0.5 * jnp.sum((theta / prior_std) ** 2)
        return lp_lik + lp_prior

    return Target(name="german_credit", dim=dim, split="held_in", log_prob=log_prob)


def _make_horseshoe_regression() -> Target:
    rng = np.random.default_rng(2025)
    n_obs = 80
    p = 8
    dim = 2 * p + 2  # z (8), log_lambda (8), log_tau (1), log_sigma (1)

    x_np = rng.normal(0.0, 1.0, size=(n_obs, p))
    x_np = (x_np - x_np.mean(axis=0)) / (x_np.std(axis=0) + 1e-8)
    beta_true = np.array([2.5, -1.8, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    y_np = x_np @ beta_true + rng.normal(0.0, 0.7, size=n_obs)

    x = jnp.asarray(x_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        z = theta[:p]
        log_lam = theta[p : 2 * p]
        log_tau = theta[2 * p]
        log_sigma = theta[2 * p + 1]

        lam = jnp.exp(log_lam)
        tau = jnp.exp(log_tau)
        sigma = jnp.exp(log_sigma)

        beta = tau * lam * z
        resid = y - x @ beta

        lp_z = -0.5 * jnp.sum(z**2)
        # Half-Cauchy(0, 1) on lam and tau with log Jacobian
        lp_lam = jnp.sum(-jnp.log1p(lam**2) + log_lam)
        lp_tau = -jnp.log1p(tau**2) + log_tau
        # Half-Normal(0, 2) on sigma with log Jacobian
        lp_sigma = -0.5 * (sigma / 2.0) ** 2 + log_sigma
        lp_lik = -n_obs * log_sigma - 0.5 * jnp.sum((resid / sigma) ** 2)
        return lp_z + lp_lam + lp_tau + lp_sigma + lp_lik

    return Target(name="horseshoe_regression", dim=dim, split="held_out", log_prob=log_prob)


def _make_hier_logistic() -> Target:
    rng = np.random.default_rng(777)
    n_groups = 10
    p = 6
    n_obs = 250
    dim = 2 + n_groups + p  # mu_alpha, log_sigma_alpha, alpha_raw[10], beta[6]

    group_idx_np = rng.integers(0, n_groups, size=n_obs)
    x_np = rng.normal(0.0, 1.0, size=(n_obs, p))
    alpha_true = rng.normal(0.2, 0.8, size=n_groups)
    beta_true = np.array([0.9, -0.7, 0.5, -0.4, 0.2, -0.1])
    logits_true = alpha_true[group_idx_np] + x_np @ beta_true
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y_np = rng.binomial(1, probs_true).astype(np.float64)

    group_idx = jnp.asarray(group_idx_np, dtype=jnp.int32)
    x = jnp.asarray(x_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        mu_alpha = theta[0]
        log_sigma_alpha = theta[1]
        alpha_raw = theta[2 : 2 + n_groups]
        beta = theta[2 + n_groups :]

        sigma_alpha = jnp.exp(log_sigma_alpha)
        alpha = mu_alpha + sigma_alpha * alpha_raw

        logits = alpha[group_idx] + x @ beta
        lp_lik = jnp.sum(y * logits - jnp.logaddexp(0.0, logits))
        lp_mu = -0.5 * (mu_alpha / 3.0) ** 2
        lp_sig = -0.5 * (sigma_alpha / 2.0) ** 2 + log_sigma_alpha
        lp_alpha_raw = -0.5 * jnp.sum(alpha_raw**2)
        lp_beta = -0.5 * jnp.sum((beta / 2.0) ** 2)
        return lp_lik + lp_mu + lp_sig + lp_alpha_raw + lp_beta

    return Target(name="hier_logistic", dim=dim, split="held_out", log_prob=log_prob)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_TARGET_LIST: list[Target] = [
    # Held-in
    _make_neals_funnel("neals_funnel_10d", 10, "held_in"),
    _make_neals_funnel("neals_funnel_50d", 50, "held_in"),
    _make_rosenbrock_10d(),
    _make_gmm_4mode_10d(),
    _make_ill_cond_gaussian_100d(),
    _make_eight_schools(),
    _make_german_credit(),
    # Held-out
    _make_neals_funnel("neals_funnel_20d", 20, "held_out"),
    _make_gmm_8mode_20d(),
    _make_student_t_10d(),
    _make_horseshoe_regression(),
    _make_hier_logistic(),
]

TARGETS: dict[str, Target] = {t.name: t for t in _TARGET_LIST}


def get_target(name: str) -> Target:
    """Return a target by name."""
    if name not in TARGETS:
        raise KeyError(f"Unknown target '{name}'. Available: {sorted(TARGETS)}")
    return TARGETS[name]


def list_targets(split: SplitType | None = None) -> list[str]:
    """List registered target names, optionally filtered by split."""
    if split is None:
        return list(TARGETS.keys())
    return [t.name for t in _TARGET_LIST if t.split == split]


__all__ = ["SplitType", "Target", "TARGETS", "get_target", "list_targets"]
