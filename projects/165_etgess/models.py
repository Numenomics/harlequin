"""Benchmark models in the structured forms each engine takes (plus a flat log_prob each)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  (x64)
from fibers import FiberModel
from hoist import LinearModel
from scan import ChainModel

LOG2PI = float(np.log(2 * np.pi))


# ----------------------------------------------------------------------------- eight schools


def eight_schools():
    """Centred eight schools: phi = (mu, log tau), z_b = theta_b. Same density as
    shared.targets eight_schools after the change of variables theta = mu + tau eta."""
    y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sig = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    def log_glob(phi):
        mu, lt = phi
        tau = jnp.exp(lt)
        return -0.5 * (mu / 5.0) ** 2 - jnp.log1p((tau / 5.0) ** 2) + lt

    def log_local(phi, z, b):
        mu, lt = phi
        tau = jnp.exp(lt)
        th = z[0]
        return -0.5 * ((th - mu) / tau) ** 2 - lt - 0.5 * ((y[b] - th) / sig[b]) ** 2

    def to_eps(phi, z, b):
        return (z - phi[0]) / jnp.exp(phi[1])

    def from_eps(phi, e, b):
        return phi[0] + jnp.exp(phi[1]) * e, jnp.sum(phi[1] * jnp.ones_like(e))

    fm = FiberModel(2, 8, 1, log_glob, log_local, np.asarray(y)[:, None] * 0.0, np.full((8, 1), 5.0), to_eps, from_eps)

    def flat(theta):  # non-centred (mu, log tau, eta)
        mu, lt, eta = theta[0], theta[1], theta[2:]
        return log_glob(theta[:2]) - 0.5 * jnp.sum(eta**2) - 0.5 * jnp.sum(((y - mu - jnp.exp(lt) * eta) / sig) ** 2)

    return fm, flat, 10


# ----------------------------------------------------------------------------- random-intercept logistic


def ri_logistic(N=1000, n_per=6, seed=0, d_b=1):
    """N groups, n_per Bernoulli obs each. phi = (mu, log sigma[, beta slope mean]).
    d_b = 1: random intercept; d_b = 3: intercept + 2 random slopes (shared scale)."""
    rng = np.random.default_rng(seed)
    mu0, sd0 = -0.3, 1.2
    a = mu0 + sd0 * rng.normal(size=(N, d_b))
    Xg = rng.normal(size=(N, n_per, d_b))
    Xg[..., 0] = 1.0
    eta = np.einsum("nkd,nd->nk", Xg, a)
    Y = (rng.uniform(size=eta.shape) < 1 / (1 + np.exp(-eta))).astype(float)
    Xg_, Y_ = jnp.asarray(Xg), jnp.asarray(Y)
    dg = 2

    def log_glob(phi):
        mu, ls = phi
        return -0.5 * (mu / 3.0) ** 2 - 0.5 * (jnp.exp(ls) / 2.0) ** 2 + ls

    def log_local(phi, z, b):
        mu, ls = phi
        s = jnp.exp(ls)
        prior = -0.5 * jnp.sum(((z - mu) / s) ** 2) - d_b * ls - 0.5 * d_b * LOG2PI
        e = Xg_[b] @ z
        return prior + jnp.sum(Y_[b] * e - jnp.logaddexp(0.0, e))

    def to_eps(phi, z, b):
        return (z - phi[0]) / jnp.exp(phi[1])

    def from_eps(phi, e, b):
        return phi[0] + jnp.exp(phi[1]) * e, d_b * phi[1]

    fm = FiberModel(dg, N, d_b, log_glob, log_local, np.zeros((N, d_b)), np.full((N, d_b), 1.5), to_eps, from_eps)

    def flat(theta):  # non-centred joint for NUTS
        mu, ls, e = theta[0], theta[1], theta[2:].reshape(N, d_b)
        z = mu + jnp.exp(ls) * e
        lin = jnp.einsum("nkd,nd->nk", Xg_, z)
        return log_glob(theta[:2]) - 0.5 * jnp.sum(e**2) + jnp.sum(Y_ * lin - jnp.logaddexp(0.0, lin))

    return fm, flat, dg + N * d_b


# ----------------------------------------------------------------------------- stochastic volatility


def stoch_vol(T=500, seed=1):
    """x_t = m + rho (x_{t-1} - m) + s eps; y_t ~ N(0, exp(x_t)). phi = (m, atanh rho, log s)."""
    rng = np.random.default_rng(seed)
    m0, r0, s0 = -1.0, 0.95, 0.25
    x = np.zeros(T)
    x[0] = m0 + s0 / np.sqrt(1 - r0**2) * rng.normal()
    for t in range(1, T):
        x[t] = m0 + r0 * (x[t - 1] - m0) + s0 * rng.normal()
    y = jnp.asarray(np.exp(x / 2) * rng.normal(size=T))

    def log_glob(phi):
        m, ar, ls = phi
        r = jnp.tanh(ar)
        # m ~ N(0, 2^2); (rho+1)/2 ~ Beta(20, 1.5) with tanh Jacobian; s ~ HalfNormal(1) on log scale
        lr = 19.0 * jnp.log1p(r) + 0.5 * jnp.log1p(-r) + jnp.log1p(-r * r)
        return -0.5 * (m / 2.0) ** 2 + lr - 0.5 * jnp.exp(2 * ls) + ls

    def log_init(phi, x1):
        m, ar, ls = phi
        r = jnp.tanh(ar)
        sd = jnp.exp(ls) / jnp.sqrt(1 - r * r)
        return -0.5 * ((x1 - m) / sd) ** 2 - jnp.log(sd) - 0.5 * LOG2PI

    def log_trans(phi, xp, xn):
        m, ar, ls = phi
        r = jnp.tanh(ar)
        return -0.5 * ((xn - m - r * (xp - m)) / jnp.exp(ls)) ** 2 - ls - 0.5 * LOG2PI

    def log_obs(phi, xt, t):
        return -0.5 * y[t] ** 2 * jnp.exp(-xt) - 0.5 * xt - 0.5 * LOG2PI

    cm = ChainModel(T, 3, log_glob, log_init, log_trans, log_obs, np.array([-1.0, 1.5, -1.5]), np.array([0.5, 0.5, 0.5]), 1.0)

    def flat(theta):  # non-centred for NUTS: theta = (phi, e_1..T)
        phi, e = theta[:3], theta[3:]
        m, ar, ls = phi
        r = jnp.tanh(ar)
        s = jnp.exp(ls)

        def step(xp, et):
            xn = m + r * (xp - m) + s * et
            return xn, xn

        x1 = m + s / jnp.sqrt(1 - r * r) * e[0]
        _, xs = jax.lax.scan(step, x1, e[1:])
        xx = jnp.concatenate([x1[None], xs])
        lo = jnp.sum(-0.5 * y**2 * jnp.exp(-xx) - 0.5 * xx - 0.5 * LOG2PI)
        return log_glob(phi) - 0.5 * jnp.sum(e**2) - 0.5 * T * LOG2PI + lo

    return cm, flat, 3 + T, dict(x=x, y=np.asarray(y))


# ----------------------------------------------------------------------------- logistic regression


def logistic(N=1000, d=25, seed=42, prior_sd=2.0, kink=False):
    """German-credit-style logistic regression; kink=True swaps the Gaussian prior for a
    Laplace (L1) prior, a non-smooth posterior."""
    rng = np.random.default_rng(seed)
    C = rng.normal(0, 0.25, size=(d - 1, d - 1))
    Xr = rng.normal(size=(N, d - 1)) @ (np.eye(d - 1) + C)
    Xs = (Xr - Xr.mean(0)) / Xr.std(0)
    X = np.concatenate([np.ones((N, 1)), Xs], 1)
    bt = np.zeros(d)
    bt[0] = -0.5
    bt[1:7] = [0.8, -0.6, 0.5, -0.4, 0.35, -0.3]
    y = (rng.uniform(size=N) < 1 / (1 + np.exp(-X @ bt))).astype(float)

    def loglik(eta, yy):
        return yy * eta - jnp.logaddexp(0.0, eta)

    if kink:
        b_ = prior_sd / np.sqrt(2)

        def log_prior(th):
            return jnp.sum(-jnp.abs(th) / b_ - jnp.log(2 * b_))

        def sample_prior(key, n):
            return b_ * jax.random.laplace(key, (n, d), jnp.float64)
    else:

        def log_prior(th):
            return jnp.sum(-0.5 * (th / prior_sd) ** 2 - jnp.log(prior_sd) - 0.5 * LOG2PI)

        def sample_prior(key, n):
            return prior_sd * jax.random.normal(key, (n, d), jnp.float64)

    lm = LinearModel(X, y, loglik, log_prior, sample_prior)
    Xj, yj = jnp.asarray(X), jnp.asarray(y)

    def flat(th):
        return log_prior(th) + jnp.sum(loglik(Xj @ th, yj))

    return lm, flat, d
