"""Eight posteriordb / apin posteriors without exact Gaussian leaves, ported to JAX.

Each ``PdbTarget`` holds the log density on Stan's *unconstrained* space (Jacobian
included, so it equals BridgeStan's ``log_density(jacobian=True)`` up to a constant;
``pdb_check.py`` verifies this) and ``constrain``, which maps an unconstrained point to
the reference's parameter names in order. References are the posteriordb gold draws
(10 x 1000) or apin's certified long-NUTS summaries (``models/reference/<model>.json``).

The data and references are read from the sibling ``apin`` checkout; set ``APIN_ROOT``
to point elsewhere.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
APIN = Path(os.environ.get("APIN_ROOT", HERE.parents[2] / "apin"))
PDB = APIN / "upstream" / "posteriordb" / "posterior_database"
LOG_2PI = float(np.log(2 * np.pi))


@dataclass
class Reference:
    names: list
    mean: np.ndarray
    sd: np.ndarray
    q05: np.ndarray
    q95: np.ndarray
    mcse_z: np.ndarray  # Monte Carlo s.e. of the reference mean, in posterior sds
    source: str
    draws: np.ndarray | None = None


@dataclass
class PdbTarget:
    name: str
    posterior: str  # posteriordb name
    family: str
    dim: int
    log_prob: Callable  # unconstrained u -> log density (+ log |Jacobian|)
    constrain: Callable  # unconstrained u -> constrained vector in ref.names order
    ref: Reference
    theta_init: np.ndarray
    stan_file: Path
    data: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- loading


def _data(name):
    with zipfile.ZipFile(PDB / "data" / "data" / f"{name}.json.zip") as z:
        return json.loads(z.read(z.namelist()[0]))


def _gold(posterior, names):
    with zipfile.ZipFile(PDB / "reference_posteriors" / "draws" / "draws" / f"{posterior}.json.zip") as z:
        chains = json.loads(z.read(z.namelist()[0]))
    X = np.stack([np.column_stack([np.asarray(c[n], float) for n in names]) for c in chains])  # (C, S, d)
    flat = X.reshape(-1, X.shape[-1])
    sd = flat.std(0)
    # posteriordb gold draws are thinned to be ~independent
    return Reference(
        names, flat.mean(0), sd, np.quantile(flat, 0.05, 0), np.quantile(flat, 0.95, 0),
        np.full(len(names), 1.0 / np.sqrt(len(flat))), "posteriordb", flat,
    )


def _apin_ref(model):
    r = json.loads((APIN / "models" / "reference" / f"{model}.json").read_text())
    names = r["names"]
    k = len(names)  # the first len(names) series are the parameters themselves
    loc, scale = np.asarray(r["loc"][:k]), np.asarray(r["scale"][:k])
    m1, sd1 = np.asarray(r["m1"][:k]), np.asarray(r["sd1"][:k])
    sd = scale * sd1
    return Reference(
        names, loc + scale * m1, sd, loc + scale * np.asarray(r["q05"][:k]), loc + scale * np.asarray(r["q95"][:k]),
        np.asarray(r["mcse1"][:k]) / sd1, "apin-local",
    )


def _stan(model):
    p = APIN / "models" / f"{model}.stan"
    return p if p.exists() else PDB / "models" / "stan" / f"{model}.stan"


# ----------------------------------------------------------------------------- transforms


def _lower0(u):
    return jnp.exp(u), u


def _unit(u):
    return jax.nn.sigmoid(u), jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u)


def _normal(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - jnp.log(s) - 0.5 * LOG_2PI


# ----------------------------------------------------------------------------- models


def wells_dist100_model() -> PdbTarget:
    d = _data("wells_data")
    y = jnp.asarray(d["switched"], float)
    x = jnp.asarray(d["dist"], float) / 100.0

    def lp(u):
        eta = u[0] + u[1] * x
        return jnp.sum(y * eta - jnp.logaddexp(0.0, eta))

    return PdbTarget("wells_dist100_model", "wells_data-wells_dist100_model", "logistic GLM", 2, lp, lambda u: u,
                     _apin_ref("wells_dist100_model"), np.zeros(2), _stan("wells_dist100_model"), d)


def dogs_hierarchical() -> PdbTarget:
    d = _data("dogs")
    Y = np.asarray(d["y"], float)
    J, T = Y.shape
    shock = np.zeros((J, T))
    avoid = np.zeros((J, T))
    for t in range(1, T):
        shock[:, t] = shock[:, t - 1] + Y[:, t - 1]
        avoid[:, t] = avoid[:, t - 1] + 1 - Y[:, t - 1]
    Yj, S, A = map(jnp.asarray, (Y, shock, avoid))

    def lp(u):
        a, ja = _unit(u[0])
        b, jb = _unit(u[1])
        logp = S * jnp.log(a) + A * jnp.log(b)
        log1mp = jnp.log(-jnp.expm1(jnp.minimum(logp, -1e-300)))
        return jnp.sum(Yj * logp + (1 - Yj) * log1mp) + ja + jb

    return PdbTarget("dogs_hierarchical", "dogs-dogs_hierarchical", "nonlinear Bernoulli", 2, lp,
                     lambda u: jax.nn.sigmoid(u), _apin_ref("dogs_hierarchical"), np.zeros(2), _stan("dogs_hierarchical"), d)


def hier_2pl() -> PdbTarget:
    d = _data("sat")
    I, J = d["I"], d["J"]
    ii = jnp.asarray(np.asarray(d["ii"]) - 1)
    jj = jnp.asarray(np.asarray(d["jj"]) - 1)
    y = jnp.asarray(d["y"], float)
    D = J + 2 * I + 2 + 2 + 1

    def split(u):
        th, x1, x2 = u[:J], u[J:J + I], u[J + I:J + 2 * I]
        mu, ltau, uw = u[J + 2 * I:J + 2 * I + 2], u[J + 2 * I + 2:J + 2 * I + 4], u[-1]
        return th, x1, x2, mu, ltau, uw

    def lp(u):
        th, x1, x2, mu, ltau, uw = split(u)
        tau = jnp.exp(ltau)
        w = jnp.tanh(uw)
        l22 = jnp.sqrt(1 - w**2)
        z1 = (x1 - mu[0]) / tau[0]
        z2 = ((x2 - mu[1]) / tau[1] - w * z1) / l22
        out = jnp.sum(-0.5 * (z1**2 + z2**2)) - I * (ltau[0] + ltau[1] + jnp.log(l22))
        out += jnp.sum(-0.5 * th**2)
        out += 6.0 * jnp.log(l22)  # lkj_corr_cholesky(4), K = 2
        out += -0.5 * mu[0] ** 2 - 0.5 * (mu[1] / 5) ** 2 - 0.1 * tau[0] - 0.1 * tau[1]
        eta = jnp.exp(x1[ii]) * (th[jj] - x2[ii])
        out += jnp.sum(y * eta - jnp.logaddexp(0.0, eta))
        out += ltau[0] + ltau[1] + jnp.log1p(-(w**2))  # Jacobians: exp, tanh
        return out

    def constrain(u):
        th, x1, x2, mu, ltau, uw = split(u)
        w = jnp.tanh(uw)
        return jnp.concatenate([th, x1, x2, mu, jnp.exp(ltau), jnp.stack([w, jnp.sqrt(1 - w**2)])])

    return PdbTarget("hier_2pl", "sat-hier_2pl", "hierarchical IRT", D, lp, constrain, _apin_ref("hier_2pl"),
                     np.zeros(D), _stan("hier_2pl"), d)


def gp_pois_regr() -> PdbTarget:
    d = _data("gp_pois_regr")
    x = jnp.asarray(d["x"], float)
    k = jnp.asarray(d["k"], float)
    N = len(d["x"])
    sq = (x[:, None] - x[None, :]) ** 2

    def f_of(u):
        rho, alpha = jnp.exp(u[0]), jnp.exp(u[1])
        K = alpha**2 * jnp.exp(-0.5 * sq / rho**2) + 1e-10 * jnp.eye(N)
        return jnp.linalg.cholesky(K) @ u[2:]

    def lp(u):
        rho, alpha = jnp.exp(u[0]), jnp.exp(u[1])
        f = f_of(u)
        out = 24.0 * u[0] - 4.0 * rho - 0.5 * (alpha / 2) ** 2 - 0.5 * jnp.sum(u[2:] ** 2)
        out += jnp.sum(k * f - jnp.exp(f) - gammaln(k + 1))
        return out + u[0] + u[1]

    def constrain(u):
        return jnp.concatenate([jnp.exp(u[:2]), f_of(u)])

    names = ["rho", "alpha"] + [f"f[{i}]" for i in range(1, N + 1)]
    return PdbTarget("gp_pois_regr", "gp_pois_regr-gp_pois_regr", "Poisson GP", N + 2, lp, constrain,
                     _gold("gp_pois_regr-gp_pois_regr", names), np.zeros(N + 2), _stan("gp_pois_regr"), d)


def garch11() -> PdbTarget:
    d = _data("garch")
    y = jnp.asarray(d["y"], float)
    s1 = float(d["sigma1"])

    def parts(u):
        mu = u[0]
        a0, j0 = _lower0(u[1])
        a1, j1 = _unit(u[2])
        s, js = _unit(u[3])
        return mu, a0, a1, (1 - a1) * s, j0 + j1 + js + jnp.log1p(-a1)

    def lp(u):
        mu, a0, a1, b1, jac = parts(u)

        def step(sig_prev, yprev):
            sig = jnp.sqrt(a0 + a1 * (yprev - mu) ** 2 + b1 * sig_prev**2)
            return sig, sig

        _, sig = jax.lax.scan(step, jnp.asarray(s1), y[:-1])
        sig = jnp.concatenate([jnp.asarray([s1]), sig])
        return jnp.sum(-0.5 * ((y - mu) / sig) ** 2 - jnp.log(sig)) + jac

    def constrain(u):
        mu, a0, a1, b1, _ = parts(u)
        return jnp.stack([mu, a0, a1, b1])

    return PdbTarget("garch11", "garch-garch11", "GARCH(1,1)", 4, lp, constrain,
                     _gold("garch-garch11", ["mu", "alpha0", "alpha1", "beta1"]), np.zeros(4), _stan("garch11"), d)


def arma11() -> PdbTarget:
    d = _data("arma")
    y = jnp.asarray(d["y"], float)

    def lp(u):
        mu, phi, theta = u[0], u[1], u[2]
        sigma = jnp.exp(u[3])
        err1 = y[0] - (mu + phi * mu)

        def step(e_prev, yy):
            e = yy[1] - (mu + phi * yy[0] + theta * e_prev)
            return e, e

        _, errs = jax.lax.scan(step, err1, jnp.stack([y[:-1], y[1:]], 1))
        err = jnp.concatenate([err1[None], errs])
        out = -0.5 * (mu / 10) ** 2 - 0.5 * (phi / 2) ** 2 - 0.5 * (theta / 2) ** 2 - jnp.log1p((sigma / 2.5) ** 2)
        out += jnp.sum(-0.5 * (err / sigma) ** 2) - err.size * u[3]
        return out + u[3]

    return PdbTarget("arma11", "arma-arma11", "ARMA(1,1)", 4, lp,
                     lambda u: jnp.concatenate([u[:3], jnp.exp(u[3:])]),
                     _gold("arma-arma11", ["mu", "phi", "theta", "sigma"]), np.zeros(4), _stan("arma11"), d)


def low_dim_gauss_mix() -> PdbTarget:
    d = _data("low_dim_gauss_mix")
    y = jnp.asarray(d["y"], float)

    def parts(u):
        mu = jnp.stack([u[0], u[0] + jnp.exp(u[1])])
        sig = jnp.exp(u[2:4])
        th, jt = _unit(u[4])
        return mu, sig, th, u[1] + u[2] + u[3] + jt

    def lp(u):
        mu, sig, th, jac = parts(u)
        out = jnp.sum(-0.5 * (sig / 2) ** 2) + jnp.sum(-0.5 * (mu / 2) ** 2) + 4 * jnp.log(th) + 4 * jnp.log1p(-th)
        a = jnp.log(th) + _normal(y, mu[0], sig[0])
        b = jnp.log1p(-th) + _normal(y, mu[1], sig[1])
        return out + jnp.sum(jnp.logaddexp(a, b)) + jac

    def constrain(u):
        mu, sig, th, _ = parts(u)
        return jnp.concatenate([mu, sig, th[None]])

    return PdbTarget("low_dim_gauss_mix", "low_dim_gauss_mix-low_dim_gauss_mix", "Gaussian mixture", 5, lp, constrain,
                     _gold("low_dim_gauss_mix-low_dim_gauss_mix", ["mu[1]", "mu[2]", "sigma[1]", "sigma[2]", "theta"]),
                     np.array([-1.0, 1.0, 0.0, 0.0, 0.0]), _stan("low_dim_gauss_mix"), d)


def hmm_example() -> PdbTarget:
    d = _data("hmm_example")
    y = jnp.asarray(d["y"], float)
    # simplex[2]: Stan >= 2.36 maps one free coordinate through the isometric log-ratio
    # (sum-to-zero vector (u, -u)/sqrt(2), then softmax), so theta_1 = sigmoid(sqrt(2) u).
    # pdb_check.py confirms the convention against BridgeStan.
    r2 = np.sqrt(2.0)

    def parts(u):
        t1 = jax.nn.sigmoid(r2 * u[0])
        t2 = jax.nn.sigmoid(r2 * u[1])
        m1 = jnp.exp(u[2])
        mu = jnp.stack([m1, m1 + jnp.exp(u[3])])
        # log |J| of softmax on the sum-to-zero line: log t + log(1-t) + log(sqrt(2)) (+ const)
        jac = sum(jax.nn.log_sigmoid(r2 * v) + jax.nn.log_sigmoid(-r2 * v) for v in (u[0], u[1])) + u[2] + u[3]
        theta = jnp.stack([jnp.stack([t1, 1 - t1]), jnp.stack([t2, 1 - t2])])
        return theta, mu, jac

    def lp(u):
        theta, mu, jac = parts(u)
        out = _normal(mu[0], 3.0, 1.0) + _normal(mu[1], 10.0, 1.0)
        emit = _normal(y[:, None], mu[None, :], 1.0)  # (N, K)
        logA = jnp.log(theta)

        def step(g, e):
            g = jax.nn.logsumexp(g[:, None] + logA, axis=0) + e
            return g, None

        g, _ = jax.lax.scan(step, emit[0], emit[1:])
        return out + jax.nn.logsumexp(g) + jac

    def constrain(u):
        theta, mu, _ = parts(u)
        return jnp.concatenate([theta[0], theta[1], mu])

    return PdbTarget("hmm_example", "hmm_example-hmm_example", "hidden Markov model", 4, lp, constrain,
                     _gold("hmm_example-hmm_example", ["theta1[1]", "theta1[2]", "theta2[1]", "theta2[2]", "mu[1]", "mu[2]"]),
                     np.array([0.0, 0.0, 1.0, 2.0]), _stan("hmm_example"), d)


ALL_PDB = {
    f.__name__: f
    for f in (wells_dist100_model, dogs_hierarchical, garch11, arma11, low_dim_gauss_mix, hmm_example, gp_pois_regr, hier_2pl)
}
