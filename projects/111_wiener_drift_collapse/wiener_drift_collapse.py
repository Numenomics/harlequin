"""
projects/111_wiener_drift_collapse/wiener_drift_collapse.py
Project #111: Analytic marginalization of person-level Wiener drift in
hierarchical latent-trait regression.

The key identity (issue #9, Proposal A1) is that for a diffusion decision
model (DDM) with boundary separation ``a``, bias ``w = 1/2``, non-decision
time ``t0`` and drift ``d``, the log first-passage density of one trial is

    log f(T, dec; d, a) = log f0(T; a) + A_trial * d - T * d**2 / 2,
    A_trial = (a/2) * (2*dec - 1),   T = rt - t0,

where ``f0(T; a)`` is the *zero-drift* first-passage series.  ``f0`` does not
depend on ``d`` (nor on the response sign), so it can be computed once per
trial and cached.  Summing over trials gives person-level sufficient
statistics ``T = sum_j T_j`` and ``A = sum_j A_trial``.

For an additive person-level drift ``d = alpha1 + u`` with ``u ~ N(0, tau1^2)``
and a Gaussian trait regression ``y ~ N(beta0 + beta1*u + ..., sigma^2)`` the
integral over ``u`` is exactly Gaussian and therefore analytic:

    log f_i(0) + h*u - Q*u^2/2,   Q = 1/tau1^2 + T + beta1^2/sigma^2,
                                 h = A - T*alpha1 + beta1*e0/sigma^2,

    log int f_i(u) du = log f_i(0) + log sqrt(2*pi/Q) + h^2/(2Q),
    u | data ~ N(h/Q, 1/Q).

All code runs in float64 (``import shared`` enables ``jax_enable_x64``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

import shared  # noqa: F401  # Enables jax_enable_x64

assert jax.config.jax_enable_x64, (
    "wiener_drift_collapse.py requires jax_enable_x64=True for stable Wiener series."
)

PI = jnp.pi
_TWO_PI = 2.0 * jnp.pi

# ---------------------------------------------------------------------------
# DDM variants: where the drift-collapse identity applies.
# ---------------------------------------------------------------------------
# "exact"      -> closed-form Gaussian collapse over drift
# "quadrature" -> drift integral needs 1D quadrature (zero extra Wiener calls)
# "stage2"     -> outside this PoC (generalized diffusion path estimator)
MODEL_VARIANTS: list[dict[str, Any]] = [
    {
        "name": "ddm_additive_gaussian_drift",
        "drift": "alpha1 + u",
        "bias": "w = 1/2",
        "status": "exact",
        "note": "Gaussian collapse; conditional restoration u|data ~ N(h/Q, 1/Q).",
    },
    {
        "name": "ddm_exponential_drift",
        "drift": "exp(alpha1 + u)",
        "bias": "w = 1/2",
        "status": "quadrature",
        "note": "f0 cached; 1D quadrature over u needs no extra Wiener series calls.",
    },
    {
        "name": "ddm_additive_known_bias",
        "drift": "alpha1 + u",
        "bias": "w != 1/2 known",
        "status": "exact",
        "note": "Identity holds with the trial tilt A=(a/2)sum(2dec-1) replaced by "
        "the corresponding known-bias Girsanov tilt; not implemented here.",
    },
    {
        "name": "ddm_leak_urgency_collapsing",
        "drift": "mu(x,t)",
        "bias": "two-barrier",
        "status": "stage2",
        "note": "Generalized diffusion: Girsanov-Poisson path estimator, outside this PoC.",
    },
]


# ---------------------------------------------------------------------------
# 1. Zero-drift first-passage series (independent of drift and of response)
# ---------------------------------------------------------------------------


def _log_f0_eigenfunction(T: jax.Array, a: jax.Array, k_max: int = 201) -> jax.Array:
    """Large-time eigenfunction series for the zero-drift density at w = 1/2.

    f0(T;a) = pi/a^2 sum_{k odd} k (-1)^((k-1)/2) exp(-k^2 pi^2 T / (2 a^2)).
    """
    k = jnp.arange(1, k_max + 1, dtype=jnp.float64)
    k = jnp.reshape(k, (-1,) + (1,) * T.ndim)
    odd = (k % 2) == 1
    sign = jnp.where((k % 4) == 1, 1.0, -1.0)
    expo = -(k * k) * PI * PI * T / (2.0 * a * a)
    expo_masked = jnp.where(odd, expo, -jnp.inf)
    m = jnp.max(expo_masked, axis=0)
    terms = jnp.where(odd, k * sign * jnp.exp(expo - m), 0.0)
    return jnp.log(PI / (a * a)) + m + jnp.log(jnp.maximum(jnp.sum(terms, axis=0), 1e-300))


def _log_f0_reflection(T: jax.Array, a: jax.Array, k_max: int = 96) -> jax.Array:
    """Small-time reflection (method-of-images) series, zero drift, w = 1/2.

    f0(T;a) = 1/(sqrt(2 pi) T^{3/2}) sum_k [d1 e^{-d1^2/(2T)} - d2 e^{-d2^2/(2T)}],
    d1 = a/2 - 2 k a, d2 = 3a/2 - 2 k a.
    """
    k = jnp.arange(-k_max, k_max + 1, dtype=jnp.float64)
    k = jnp.reshape(k, (-1,) + (1,) * T.ndim)
    d1 = 0.5 * a - 2.0 * k * a
    d2 = 1.5 * a - 2.0 * k * a
    e1 = -(d1 * d1) / (2.0 * T)
    e2 = -(d2 * d2) / (2.0 * T)
    m = jnp.maximum(jnp.max(e1, axis=0), jnp.max(e2, axis=0))
    s = jnp.sum(d1 * jnp.exp(e1 - m) - d2 * jnp.exp(e2 - m), axis=0)
    return (
        -jnp.log(2.0)
        - 0.5 * jnp.log(_TWO_PI)
        - 1.5 * jnp.log(T)
        + m
        + jnp.log(jnp.maximum(s, 1e-300))
    )


def log_first_passage_zero_drift(T: jax.Array, a: jax.Array) -> jax.Array:
    """Cached, drift- and response-independent log first-passage series f0(T;a).

    Switches between the reflection series (small T) and the eigenfunction
    series (large T); both represent the same density.  Supports T > 0.
    """
    T = jnp.asarray(T, dtype=jnp.float64)
    a = jnp.asarray(a, dtype=jnp.float64)
    return jnp.where(
        T < 0.5 * a * a,
        _log_f0_reflection(T, a),
        _log_f0_eigenfunction(T, a),
    )


# ---------------------------------------------------------------------------
# 2. Wiener log-likelihood with drift tilt (additive linear drift)
# ---------------------------------------------------------------------------


def wiener_logpdf_trial(
    rt: jax.Array,
    dec: jax.Array,
    t0: jax.Array,
    a: jax.Array,
    drift: jax.Array,
) -> jax.Array:
    """log f(rt, dec; drift, a, t0, w=1/2) for one trial (dec=1 upper, 0 lower)."""
    T = rt - t0
    log_f0 = log_first_passage_zero_drift(T, a)
    return log_f0 + 0.5 * a * drift * (2.0 * dec - 1.0) - 0.5 * T * drift * drift


@dataclass(frozen=True)
class PersonStats:
    """Drift-independent sufficient statistics for one person."""

    log_f0_sum: jax.Array  # sum_j log f0(T_j; a)
    A: jax.Array  # (a/2) sum_j (2 dec_j - 1)
    T: jax.Array  # sum_j (rt_j - t0)


def person_stats(rt: jax.Array, dec: jax.Array, t0: jax.Array, a: jax.Array) -> PersonStats:
    """Compute cached sufficient statistics; requires all rt - t0 > 0 (support wall)."""
    Tj = rt - t0
    log_f0 = jnp.sum(log_first_passage_zero_drift(Tj, a))
    A = 0.5 * a * jnp.sum(2.0 * dec - 1.0)
    return PersonStats(log_f0_sum=log_f0, A=A, T=jnp.sum(Tj))


# ---------------------------------------------------------------------------
# 3. Exact additive-drift collapse and conditional restoration
# ---------------------------------------------------------------------------


def collapse_additive(
    stats: PersonStats,
    alpha1: jax.Array,
    tau1: jax.Array,
    beta1: jax.Array,
    e0: jax.Array,
    sigma: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact log marginal over u for additive drift d = alpha1 + u.

    Returns (log_marginal_with_prior_constant, h, Q).
    """
    A, T, log_f0 = stats.A, stats.T, stats.log_f0_sum
    Q = 1.0 / (tau1 * tau1) + T + (beta1 * beta1) / (sigma * sigma)
    h = A - T * alpha1 + beta1 * e0 / (sigma * sigma)
    log_const = (
        log_f0
        + A * alpha1
        - 0.5 * T * alpha1 * alpha1
        - 0.5 * e0 * e0 / (sigma * sigma)
        - 0.5 * jnp.log(_TWO_PI * tau1 * tau1)
    )
    log_marg = log_const + 0.5 * jnp.log(_TWO_PI / Q) + 0.5 * h * h / Q
    return log_marg, h, Q


def restore_additive(h: jax.Array, Q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact conditional restoration u | data ~ N(mean, var)."""
    return h / Q, 1.0 / Q


# ---------------------------------------------------------------------------
# 4. Exponential-drift variant: cached f0 + 1D quadrature (no extra series)
# ---------------------------------------------------------------------------


def exp_drift_log_marginal(
    stats: PersonStats,
    alpha1: jax.Array,
    tau1: jax.Array,
    beta1: jax.Array,
    e0: jax.Array,
    sigma: jax.Array,
    n_nodes: int = 4001,
    span: float = 12.0,
) -> jax.Array:
    """1D quadrature over u for d = exp(alpha1 + u) using cached f0.

    The Wiener series is *not* re-evaluated at any node: only ``stats.log_f0_sum``
    enters the integrand.
    """
    A, T, log_f0 = stats.A, stats.T, stats.log_f0_sum
    u = jnp.linspace(-span * tau1, span * tau1, n_nodes)
    du = u[1] - u[0]
    d = jnp.exp(alpha1 + u)
    log_integrand = (
        log_f0
        + A * d
        - 0.5 * T * d * d
        - 0.5 * u * u / (tau1 * tau1)
        - 0.5 * (e0 - beta1 * u) ** 2 / (sigma * sigma)
    )
    m = jnp.max(log_integrand)
    log_int = m + jnp.log(jnp.sum(jnp.exp(log_integrand - m)) * du)
    return log_int - 0.5 * jnp.log(_TWO_PI * tau1 * tau1)


# ---------------------------------------------------------------------------
# 5. Hierarchical regression: profile marginal over beta1
# ---------------------------------------------------------------------------


def beta1_log_posterior_grid(
    rt: jax.Array,
    dec: jax.Array,
    t0: jax.Array,
    a: jax.Array,
    u2: jax.Array,
    u3: jax.Array,
    y: jax.Array,
    beta0: jax.Array,
    beta2: jax.Array,
    beta3: jax.Array,
    alpha1: jax.Array,
    tau1: jax.Array,
    sigma: jax.Array,
    beta1_grid: jax.Array,
    beta1_prior_sd: float = 1.0,
) -> jax.Array:
    """Unnormalized log posterior of beta1 with u1 collapsed analytically.

    All persons share the same a and t0; ``rt``/``dec`` have shape (N, M).
    ``e0_i = y_i - beta0 - beta2 u2_i - beta3 u3_i`` does not depend on beta1.
    """
    N = rt.shape[0]
    Tj = rt - t0
    log_f0 = jax.vmap(lambda row: jnp.sum(log_first_passage_zero_drift(row, a)))(Tj)
    A_arr = 0.5 * a * jnp.sum(2.0 * dec - 1.0, axis=1)
    T_arr = jnp.sum(Tj, axis=1)
    e0 = y - beta0 - beta2 * u2 - beta3 * u3  # (N,)

    def _one(b1: jax.Array) -> jax.Array:
        def _person(lf_i: jax.Array, A_i: jax.Array, T_i: jax.Array, e_i: jax.Array) -> jax.Array:
            stats = PersonStats(log_f0_sum=lf_i, A=A_i, T=T_i)
            log_marg, _, _ = collapse_additive(stats, alpha1, tau1, b1, e_i, sigma)
            return log_marg

        log_marg = jax.vmap(_person)(log_f0, A_arr, T_arr, e0)
        log_prior = -0.5 * (b1 / beta1_prior_sd) ** 2 - 0.5 * jnp.log(
            _TWO_PI * beta1_prior_sd**2
        )
        return jnp.sum(log_marg) + log_prior

    return jax.vmap(_one)(beta1_grid)
