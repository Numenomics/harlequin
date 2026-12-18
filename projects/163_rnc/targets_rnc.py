"""Benchmark targets for rnc: the five wbpce targets plus two that probe the wbpce cracks.

* ``poisson_hier_40`` is a centered, non-conjugate hierarchy. Its transverse curvature
  depends on the hyperparameters, so a constant-Omega slice is biased (crack 3).
* ``mixture_unbalanced_20d`` puts 3 % of the mass in a narrow mode whose peak density is
  e^10 times higher than the main mode. The MAP is the wrong mode, and a score-only
  weighting cannot see the mass ratio (cracks 1 and 2).

Gold references are exact i.i.d. draws (or quadrature), as in project 162.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "162_wbpce"))
from targets import ALL_TARGETS as WBPCE_TARGETS  # noqa: E402
from targets import HALF_LN_2PI, BenchTarget  # noqa: E402

# ----------------------------------------------------------------------------- Poisson hierarchy


def poisson_hier(n_groups: int = 40, n_gold: int = 20_000, seed: int = 5) -> BenchTarget:
    rng = np.random.default_rng(777)
    mu_true, tau_true, mu_sd = 1.0, 0.6, 2.0
    z_true = mu_true + tau_true * rng.standard_normal(n_groups)
    y = rng.poisson(np.exp(z_true)).astype(float)
    y_j, lf = jnp.asarray(y), jnp.asarray(gammaln(y + 1.0))

    def log_prob(th):
        mu, lt, z = th[0], th[1], th[2:]
        tau = jnp.exp(lt)
        lp = -HALF_LN_2PI - jnp.log(mu_sd) - 0.5 * mu**2 / mu_sd**2
        lp += jnp.log(2.0 / jnp.pi) - jnp.log1p(tau**2) + lt
        lp += jnp.sum(-HALF_LN_2PI - lt - 0.5 * (z - mu) ** 2 * jnp.exp(-2.0 * lt))
        return lp + jnp.sum(y_j * z - jnp.exp(z) - lf)

    # Gold: (mu, log_tau) grid with every z_j integrated by adaptive Gauss-Hermite (40 nodes),
    # then z_j | mu, tau, y_j by inverse CDF on a fine 1-D grid.
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(40)
    mu_g = np.linspace(-1.5, 3.0, 361)
    lt_g = np.linspace(-6.0, 1.5, 401)

    def group_loglik(mu, lt):
        """log int N(z; mu, tau) Pois(y_j | e^z) dz for every group; mu, lt broadcastable."""
        tau2 = np.exp(2.0 * lt)[..., None]
        m = np.broadcast_to(mu[..., None], np.broadcast(mu[..., None], tau2, y).shape).copy()
        z = np.log(y + 0.5) * np.ones_like(m)
        for _ in range(30):  # Newton for the mode of f(z) = y z - e^z - (z - mu)^2 / 2 tau^2
            gz = y - np.exp(z) - (z - m) / tau2
            hz = -np.exp(z) - 1.0 / tau2
            z = z - np.clip(gz / hz, -2.0, 2.0)
        s = 1.0 / np.sqrt(np.exp(z) + 1.0 / tau2)
        nodes = z[..., None] + s[..., None] * gh_x
        f = (
            -HALF_LN_2PI
            - 0.5 * np.log(tau2)[..., None]
            - 0.5 * (nodes - m[..., None]) ** 2 / tau2[..., None]
            + y[:, None] * nodes
            - np.exp(nodes)
            - gammaln(y + 1.0)[:, None]
        )
        return logsumexp(f + 0.5 * gh_x**2 + np.log(gh_w), axis=-1) + np.log(s)

    M, LT = np.meshgrid(mu_g, lt_g, indexing="ij")
    lj = np.empty_like(M)
    for i in range(len(mu_g)):
        lj[i] = group_loglik(M[i], LT[i]).sum(-1)
    tau = np.exp(LT)
    lj += -HALF_LN_2PI - np.log(mu_sd) - 0.5 * M**2 / mu_sd**2 + np.log(2.0 / np.pi) - np.log1p(tau**2) + LT
    cell = (mu_g[1] - mu_g[0]) * (lt_g[1] - lt_g[0])
    log_z = float(logsumexp(lj) + np.log(cell))
    grng = np.random.default_rng(seed)
    p = np.exp(lj - logsumexp(lj)).ravel()
    idx = grng.choice(p.size, size=n_gold, p=p)
    mu_s = M.ravel()[idx] + (grng.random(n_gold) - 0.5) * (mu_g[1] - mu_g[0])
    lt_s = LT.ravel()[idx] + (grng.random(n_gold) - 0.5) * (lt_g[1] - lt_g[0])
    zz = np.empty((n_gold, n_groups))
    grid = np.linspace(-8.0, 8.0, 801)
    for c in range(0, n_gold, 500):
        mu_c, lt_c = mu_s[c : c + 500, None], lt_s[c : c + 500, None]
        tau2 = np.exp(2.0 * lt_c)
        z = np.log(y + 0.5) * np.ones((len(mu_c), n_groups))
        for _ in range(30):
            gz = y - np.exp(z) - (z - mu_c) / tau2
            z = z - np.clip(gz / (-np.exp(z) - 1.0 / tau2), -2.0, 2.0)
        s = 1.0 / np.sqrt(np.exp(z) + 1.0 / tau2)
        pts = z[..., None] + s[..., None] * grid  # (B, J, G)
        lf_ = y[:, None] * pts - np.exp(pts) - 0.5 * (pts - mu_c[..., None]) ** 2 / tau2[..., None]
        pw = np.exp(lf_ - lf_.max(-1, keepdims=True))
        cdf = np.cumsum(pw, -1)
        cdf /= cdf[..., -1:]
        u = grng.random((len(mu_c), n_groups, 1))
        k = np.clip((cdf < u).sum(-1), 1, len(grid) - 1)
        lo = np.take_along_axis(pts, k[..., None] - 1, -1)[..., 0]
        hi = np.take_along_axis(pts, k[..., None], -1)[..., 0]
        zz[c : c + 500] = lo + (hi - lo) * grng.random(lo.shape)
    gold = np.column_stack([mu_s, lt_s, zz])
    spec = {"family": "poisson_hier", "y": y.tolist(), "mu_sd": mu_sd}
    th0 = np.concatenate([[0.0, 0.0], np.zeros(n_groups)])
    return BenchTarget(f"poisson_hier_{n_groups}", 2 + n_groups, log_prob, spec, gold, log_z, th0)


# ----------------------------------------------------------------------------- unbalanced mixture


def mixture_unbalanced_20d(n_gold: int = 20_000, seed: int = 6) -> BenchTarget:
    dim = 20
    w = np.array([0.97, 0.03])
    means = np.zeros((2, dim))
    means[0, 0], means[1, 0] = -4.0, 4.0
    scales = np.array([1.0, 0.5])  # minor mode: peak density e^{10.4} higher than the major one
    w_j, m_j, s_j = jnp.asarray(w), jnp.asarray(means), jnp.asarray(scales)

    def log_prob(x):
        q = jnp.sum((x[None, :] - m_j) ** 2, axis=1)
        comp = jnp.log(w_j) - dim * (HALF_LN_2PI + jnp.log(s_j)) - 0.5 * q / s_j**2
        return jax.scipy.special.logsumexp(comp)

    rng = np.random.default_rng(seed)
    k = rng.choice(2, size=n_gold, p=w)
    gold = means[k] + rng.standard_normal((n_gold, dim)) * scales[k][:, None]
    spec = {"family": "mixture", "dim": dim, "weights": w.tolist(), "means": means.tolist(), "scales": scales.tolist()}
    return BenchTarget(
        "mixture_unbalanced_20d", dim, log_prob, spec, gold, 0.0, np.zeros(dim), mode_means=means, mode_weights=w
    )


ALL_TARGETS = dict(WBPCE_TARGETS)
ALL_TARGETS["poisson_hier_40"] = poisson_hier
ALL_TARGETS["mixture_unbalanced_20d"] = mixture_unbalanced_20d
