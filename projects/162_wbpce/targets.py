"""Benchmark targets for wbpce with exact gold references.

Every target exists twice: as a JAX ``log_prob`` (used by wbpce) and as a JSON
``spec`` that ``cascade_baseline`` (Rust, Cascade v0.5) implements line by line.
Gold references are exact i.i.d. draws or quadrature, never long MCMC runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

HALF_LN_2PI = 0.5 * np.log(2.0 * np.pi)
ES_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
ES_SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


@dataclass
class BenchTarget:
    name: str
    dim: int
    log_prob: Callable
    spec: dict
    gold: np.ndarray  # (n_gold, dim) exact draws
    log_z: float  # exact log normalizing constant of log_prob
    theta_init: np.ndarray
    mode_means: np.ndarray | None = None  # (K, dim) for mode-mass checks
    mode_weights: np.ndarray | None = None
    notes: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- eight schools


def eight_schools(n_gold: int = 20_000, seed: int = 0) -> BenchTarget:
    y, sig = jnp.asarray(ES_Y), jnp.asarray(ES_SIGMA)

    def log_prob(th):
        mu, log_tau, theta = th[0], th[1], th[2:]
        tau = jnp.exp(log_tau)
        lp = -HALF_LN_2PI - jnp.log(5.0) - 0.5 * mu**2 / 25.0
        lp += jnp.log(2.0 / (jnp.pi * 5.0)) - jnp.log1p((tau / 5.0) ** 2) + log_tau
        lp += jnp.sum(-HALF_LN_2PI - log_tau - 0.5 * (theta - mu) ** 2 * jnp.exp(-2.0 * log_tau))
        lp += jnp.sum(-HALF_LN_2PI - jnp.log(sig) - 0.5 * (theta - y) ** 2 / sig**2)
        return lp

    # Exact reference: (mu, log_tau) on a fine grid with theta integrated analytically.
    mu_g = np.linspace(-40.0, 50.0, 901)
    lt_g = np.linspace(-14.0, 5.0, 951)
    M, LT = np.meshgrid(mu_g, lt_g, indexing="ij")
    T2 = np.exp(2.0 * LT)
    v = ES_SIGMA[None, None, :] ** 2 + T2[..., None]
    ll = np.sum(-HALF_LN_2PI - 0.5 * np.log(v) - 0.5 * (ES_Y - M[..., None]) ** 2 / v, axis=-1)
    tau = np.exp(LT)
    lprior = (-HALF_LN_2PI - np.log(5.0) - 0.5 * M**2 / 25.0) + (
        np.log(2.0 / (np.pi * 5.0)) - np.log1p((tau / 5.0) ** 2) + LT
    )
    lj = ll + lprior
    cell = (mu_g[1] - mu_g[0]) * (lt_g[1] - lt_g[0])
    log_z = float(logsumexp(lj) + np.log(cell))
    rng = np.random.default_rng(seed)
    p = np.exp(lj - logsumexp(lj)).ravel()
    idx = rng.choice(p.size, size=n_gold, p=p)
    mu_s = M.ravel()[idx] + (rng.random(n_gold) - 0.5) * (mu_g[1] - mu_g[0])
    lt_s = LT.ravel()[idx] + (rng.random(n_gold) - 0.5) * (lt_g[1] - lt_g[0])
    prec = 1.0 / ES_SIGMA**2 + np.exp(-2.0 * lt_s)[:, None]
    mean = (ES_Y / ES_SIGMA**2 + mu_s[:, None] * np.exp(-2.0 * lt_s)[:, None]) / prec
    th = mean + rng.standard_normal((n_gold, 8)) / np.sqrt(prec)
    gold = np.column_stack([mu_s, lt_s, th])
    return BenchTarget(
        "eight_schools_centered",
        10,
        log_prob,
        {"family": "eight_schools"},
        gold,
        log_z,
        np.zeros(10),
    )


# ----------------------------------------------------------------------------- funnel


def funnel(dim: int = 10, v_scale: float = 3.0, n_gold: int = 20_000, seed: int = 1) -> BenchTarget:
    def log_prob(th):
        v, x = th[0], th[1:]
        lp = -HALF_LN_2PI - jnp.log(v_scale) - 0.5 * v**2 / v_scale**2
        return lp + jnp.sum(-HALF_LN_2PI - 0.5 * v - 0.5 * x**2 * jnp.exp(-v))

    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, v_scale, n_gold)
    x = rng.standard_normal((n_gold, dim - 1)) * np.exp(0.5 * v)[:, None]
    return BenchTarget(
        f"neals_funnel_{dim}d",
        dim,
        log_prob,
        {"family": "funnel", "dim": dim, "v_scale": v_scale},
        np.column_stack([v, x]),
        0.0,
        np.zeros(dim),
    )


# ----------------------------------------------------------------------------- rotated banana


def _rotated_banana(name, dim, a, b, sigma, sds, rot, n_gold, seed, notes=None):
    rot_j = jnp.asarray(rot)
    sds_j = jnp.asarray(sds)

    def log_prob(x):
        z = rot_j.T @ x
        r = z[1] - b * (z[0] ** 2 - a**2)
        lp = -2.0 * HALF_LN_2PI - np.log(a) - np.log(sigma) - 0.5 * z[0] ** 2 / a**2 - 0.5 * r**2 / sigma**2
        if dim > 2:
            lp += jnp.sum(-HALF_LN_2PI - jnp.log(sds_j) - 0.5 * z[2:] ** 2 / sds_j**2)
        return lp

    rng = np.random.default_rng(seed)
    z = np.empty((n_gold, dim))
    z[:, 0] = rng.normal(0.0, a, n_gold)
    z[:, 1] = b * (z[:, 0] ** 2 - a**2) + sigma * rng.standard_normal(n_gold)
    if dim > 2:
        z[:, 2:] = rng.standard_normal((n_gold, dim - 2)) * np.asarray(sds)[None, :]
    gold = z @ rot.T
    spec = {
        "family": "rotated_banana",
        "dim": dim,
        "a": a,
        "b": b,
        "sigma": sigma,
        "sds": list(map(float, sds)),
        "rot": list(map(float, np.asarray(rot).ravel())),
    }
    return BenchTarget(name, dim, log_prob, spec, gold, 0.0, np.zeros(dim), notes=notes or {})


def banana_2d(n_gold: int = 20_000, seed: int = 2) -> BenchTarget:
    c = np.cos(np.pi / 4)
    rot = np.array([[c, -c], [c, c]])
    return _rotated_banana("rosenbrock_banana_rot45_2d", 2, 1.0, 1.0, 0.3, [], rot, n_gold, seed)


def banana_100d(n_gold: int = 20_000, seed: int = 3) -> BenchTarget:
    dim = 100
    rng = np.random.default_rng(1234)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q = q * np.sign(np.diag(r))[None, :]
    sds = 0.2 * np.logspace(0.0, 1.5, dim - 2)  # covariance condition number 1e3
    return _rotated_banana(
        "rotated_banana_100d", dim, 1.0, 1.0, 0.5, sds, q, n_gold, seed, notes={"active_basis": q[:, :2]}
    )


# ----------------------------------------------------------------------------- mixture


def mixture_3mode_10d(n_gold: int = 20_000, seed: int = 4) -> BenchTarget:
    dim = 10
    w = np.array([0.6, 0.3, 0.1])
    means = np.zeros((3, dim))
    means[0, 0], means[1, 0] = -5.0, 5.0
    means[2, 1] = 5.0 * np.sqrt(3.0)  # equilateral triangle with side 10
    scales = np.array([1.0, 0.7, 1.3])
    w_j, m_j, s_j = jnp.asarray(w), jnp.asarray(means), jnp.asarray(scales)

    def log_prob(x):
        q = jnp.sum((x[None, :] - m_j) ** 2, axis=1)
        comp = jnp.log(w_j) - dim * (HALF_LN_2PI + jnp.log(s_j)) - 0.5 * q / s_j**2
        m = jnp.max(comp)
        return m + jnp.log(jnp.sum(jnp.exp(comp - m)))

    rng = np.random.default_rng(seed)
    k = rng.choice(3, size=n_gold, p=w)
    gold = means[k] + rng.standard_normal((n_gold, dim)) * scales[k][:, None]
    spec = {
        "family": "mixture",
        "dim": dim,
        "weights": w.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
    }
    return BenchTarget(
        "mixture_3mode_10d", dim, log_prob, spec, gold, 0.0, np.zeros(dim), mode_means=means, mode_weights=w
    )


ALL_TARGETS = {
    "eight_schools_centered": eight_schools,
    "neals_funnel_10d": funnel,
    "rosenbrock_banana_rot45_2d": banana_2d,
    "mixture_3mode_10d": mixture_3mode_10d,
    "rotated_banana_100d": banana_100d,
}
