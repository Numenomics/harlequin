"""Extension (not in the spec): a Laplace mixture over the basins Stage 2 already found.

The L-BFGS paths of Stage 2 end in every basin they reach. A few Newton steps turn the
distinct endpoints into modes, and each mode gets a Student-t component with its exact
Hessian as precision and its Laplace evidence as weight. Mixed into q_full, these
components let the importance weights (which see log p values) fix the mode masses
that the Stein weights cannot see.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from fermi_stein import psd_clip


class Basins(NamedTuple):
    means: jnp.ndarray  # (B, d)
    chols: jnp.ndarray  # (B, d, d) Cholesky factors of the t scale matrices
    log_w: jnp.ndarray  # (B,) normalised log weights
    df: float


def _dedupe(pts, vals, wsd, merge_tol=1.0):
    """Indices of ``pts`` by decreasing ``vals``, dropping points within the merge radius."""
    d = pts.shape[1]
    keep = []
    for i in np.argsort(-vals):
        if all(np.linalg.norm((pts[i] - pts[j]) / wsd) > merge_tol * np.sqrt(d) * 0.25 for j in keep):
            keep.append(i)
    return keep


def count_basin_candidates(finals, sig, merge_tol=1.0):
    """Distinct L-BFGS end points (no target evaluations)."""
    x, f = finals
    ok = np.isfinite(f)
    return len(_dedupe(x[ok], f[ok], np.sqrt(sig), merge_tol))


def find_basins(log_prob_u, finals, sig, meter, newton_steps=8, max_basins=8, merge_tol=1.0, inflate=1.2, df=10.0):
    x, f = finals
    ok = np.isfinite(f)
    x, f = x[ok], f[ok]
    d = x.shape[1]
    vg = jax.jit(jax.value_and_grad(log_prob_u))
    hess = jax.jit(jax.hessian(log_prob_u))
    wsd = np.sqrt(sig)

    def dedupe(pts, vals):
        return _dedupe(pts, vals, wsd, merge_tol)

    cand = dedupe(x, f)[: 2 * max_basins]
    modes = []
    for i in cand:
        u = x[i].copy()
        for _ in range(newton_steps):
            lp, g = vg(jnp.asarray(u))
            H = np.asarray(hess(jnp.asarray(u)))
            meter.add(1 + d, "basins")
            if not (np.isfinite(lp) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
                break
            J = psd_clip(-H)
            step = np.linalg.solve(J, np.asarray(g))
            nrm = np.linalg.norm(step / wsd)
            u = u + step * min(1.0, 3.0 * np.sqrt(d) / max(nrm, 1e-300))
            if nrm < 1e-6:
                break
        lp = float(vg(jnp.asarray(u))[0])
        H = np.asarray(hess(jnp.asarray(u)))
        meter.add(1 + d, "basins")
        if np.isfinite(lp) and np.all(np.isfinite(H)):  # skip candidates in overflow regions
            modes.append((u, lp, psd_clip(-H)))
    if not modes:
        return Basins(jnp.zeros((0, d)), jnp.zeros((0, d, d)), jnp.zeros(0), df)
    pts = np.array([m[0] for m in modes])
    vals = np.array([m[1] for m in modes])
    keep = dedupe(pts, vals)[:max_basins]
    means, chols, logw = [], [], []
    for i in keep:
        u, lp, J = modes[i]
        cov = inflate * np.linalg.inv(J)
        chols.append(np.linalg.cholesky(0.5 * (cov + cov.T)))
        means.append(u)
        logw.append(lp + 0.5 * d * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(J)[1])
    logw = np.array(logw)
    logw = logw - (logw.max() + np.log(np.sum(np.exp(logw - logw.max()))))
    sel = logw > -12.0
    return Basins(jnp.asarray(np.array(means)[sel]), jnp.asarray(np.array(chols)[sel]), jnp.asarray(logw[sel] - np.log(np.sum(np.exp(logw[sel])))), df)


def log_t_mix(b: Basins, u):
    d = u.shape[0]
    nu = b.df

    def one(m, L, lw):
        z = jax.scipy.linalg.solve_triangular(L, u - m, lower=True)
        return (
            lw
            + jax.scipy.special.gammaln((nu + d) / 2)
            - jax.scipy.special.gammaln(nu / 2)
            - 0.5 * d * jnp.log(nu * jnp.pi)
            - jnp.sum(jnp.log(jnp.diag(L)))
            - 0.5 * (nu + d) * jnp.log1p(z @ z / nu)
        )

    return jax.scipy.special.logsumexp(jax.vmap(one)(b.means, b.chols, b.log_w))


def sample_t_mix(b: Basins, key, n):
    k1, k2, k3 = jax.random.split(key, 3)
    comp = jax.random.categorical(k1, b.log_w, shape=(n,))
    d = b.means.shape[1]
    g = jax.random.gamma(k2, b.df / 2, (n,)) / (b.df / 2)
    z = jax.random.normal(k3, (n, d)) / jnp.sqrt(g)[:, None]
    return b.means[comp] + jnp.einsum("nij,nj->ni", b.chols[comp], z)
