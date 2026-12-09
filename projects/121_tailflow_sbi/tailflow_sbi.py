"""TailFlow-SBI proof-of-concept (Project 121).

Heavy-tailed conditional rectified flow matching for simulation-based inference.

Core mechanisms implemented faithfully (see README.md "Scope of this PoC"):

1. **Heavy-tailed Student-t base flow matching.** A conditional rectified
   (continuous-time) flow ``q_psi(theta | s(y))`` whose source distribution at
   ``t = 0`` is a multivariate Student-t_nu base with ``nu > 4`` instead of a
   Gaussian base. Conditional flow matching trains the velocity field
   ``v_theta(x_t, t, c)`` on linearly interpolated pairs

       x0 ~ t_nu(0, I),   x1 ~ p(theta, y),   x_t = (1 - t) x0 + t x1,
       target velocity   u_t = x1 - x0,       loss = E ||v_theta(x_t, t, c) - u_t||^2

   and sampling integrates ``dx/dt = v_theta(x, t, c)`` from ``x(0) ~ t_nu``
   to ``t = 1``. Posterior draws are ``x(1)``. The identical architecture with
   a Gaussian source is provided as the named baseline ``GaussianBaseFlow``.

2. **Shared summary encoder.** ``s_phi(y)`` (a small MLP; not equivariant)
   maps raw observations to a context embedding shared by the posterior flow
   and the likelihood-ratio head.

3. **Coupled NPE + NLE likelihood-ratio head.** A prior-free amortized
   classifier ``r_omega(y, theta) ~ p(y | theta) / p(y)`` trained on joint
   samples (label 1) vs. shuffled product-of-marginals samples (label 0):

       log r(y, theta) = logit(D_omega(theta, s(y))),
       D_omega = sigmoid(logit) = p_joint / (p_joint + p_product),
       p_joint = p(theta) p(y | theta),  p_product = p(theta) p(y),
       r(y, theta) = p_joint / p_product = p(y | theta) / p(y).

   The head receives only ``(theta, s(y))``; no prior enters it.

4. **Self-healing bridge.** OOD diagnostics at ``y_obs`` (summary-space energy
   distance + variance of ``log r_omega(y_obs, theta)`` under
   ``theta ~ q_psi(theta | y_obs)``); a **local active sequential refinement**
   round (TSNPE/BALD-lite) triggered when an OOD diagnostic exceeds a
   threshold: sample ``theta ~ q_psi(theta | y_obs)``, simulate
   ``y ~ p(y | theta)``, and fine-tune on local samples mixed with replay.

5. **Prior shift (zero retraining).** For a shifted prior ``p_new(theta)``,
   target ``p_new(theta | y_obs) propto p_new(theta) r_omega(y_obs, theta)``
   [since p(y | theta) = p(y) r(y, theta)]. The PoC implements a warm-started
   sampling-importance-resampling bridge from ``q_psi(theta | y_obs)`` with
   weights ``p_new(theta) / p(theta)`` (exact for a calibrated proposal; no
   re-amortization); this is a simplification of the issue's TCE, not a
   verbatim re-implementation.

6. **Dataset-local calibration.** Split-conformal thresholding with order
   statistic ``k = ceil((n + 1)(1 - alpha))`` on calibration scores, marginal
   finite-sample coverage under exchangeability; Conformalized Quantile
   Regression (CQR) intervals built on per-instance posterior quantiles;
   ``LC2ST`` (Local Classifier Two-Sample Test): a held-out classifier trained
   to distinguish ``q(theta | y_obs)`` samples from reference posterior
   samples at ``y_obs``; chance accuracy 0.5 indicates local calibration.

7. **Multi-fidelity residual groundwork.** ``multifidelity_control_variate``
   verifies the coupled control-variate gradient identity

       E[g_H] = E[g_L] + E[g_H - g_L],

   variance reduction for correlated low/high fidelity gradients, and the
   optimal allocation rule

       n_{k,f} propto p_k * sigma_{k,f} / sqrt(cost_{k,f})

   (deployment mass x gradient SD / sqrt(cost)) subject to a total budget.
   Full multi-fidelity *training* of the flow is not implemented (see README).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

Array = jax.Array

LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Student-t source distribution
# ---------------------------------------------------------------------------


def sample_mv_student_t(key: Array, nu: float, d: int, n: int) -> Array:
    """Sample ``n`` draws from standard multivariate Student-t_nu in ``d`` dims.

    Scale matrix is I; marginals are scalar Student-t_nu. Construction:
    ``X = Z / sqrt(U / nu)`` with ``Z ~ N(0, I_d)``, ``U ~ chi-square_nu``.
    """
    if nu <= 0.0:
        raise ValueError(f"Student-t requires nu > 0, got nu={nu}")
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, (n, d), dtype=jnp.float64)
    u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n, 1))
    return z / jnp.sqrt(u / nu)


def sample_scalar_student_t(
    key: Array,
    nu: float,
    n: int,
    *,
    loc: float = 0.0,
    scale: float = 1.0,
) -> Array:
    """Sample ``n`` scalar Student-t_nu(loc, scale^2) draws."""
    if nu <= 0.0:
        raise ValueError(f"Student-t requires nu > 0, got nu={nu}")
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, (n,), dtype=jnp.float64)
    u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n,))
    return loc + scale * z / jnp.sqrt(u / nu)


def scalar_student_t_logpdf(z: Array | float, nu: float) -> Array:
    """Log density of standard scalar Student-t_nu evaluated at ``z``."""
    z_arr = jnp.asarray(z, dtype=jnp.float64)
    return (
        jax.scipy.special.gammaln(0.5 * (nu + 1.0))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * jnp.log(nu * jnp.pi)
        - 0.5 * (nu + 1.0) * jnp.log1p(z_arr**2 / nu)
    )


def mv_student_t_logpdf(x: Array, nu: float) -> Array:
    """Log density of standard multivariate Student-t_nu (scale I) at ``x`` (..., d)."""
    d = x.shape[-1]
    quad = jnp.sum(jnp.square(x), axis=-1)
    return (
        jax.scipy.special.gammaln(0.5 * (nu + d))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
        - 0.5 * (nu + d) * jnp.log1p(quad / nu)
    )


# ---------------------------------------------------------------------------
# Small MLP utilities (no external NN library; JAX + manual params)
# ---------------------------------------------------------------------------


def _glorot(key: Array, in_dim: int, out_dim: int) -> Array:
    lim = math.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-lim, maxval=lim, dtype=jnp.float64)


def mlp_init(key: Array, in_dim: int, hidden: tuple[int, ...], out_dim: int) -> list[tuple[Array, Array]]:
    sizes = [in_dim, *hidden, out_dim]
    keys = jax.random.split(key, len(sizes) - 1)
    params: list[tuple[Array, Array]] = []
    for k, i, o in zip(keys, sizes[:-1], sizes[1:]):
        params.append((_glorot(k, i, o), jnp.zeros((o,), dtype=jnp.float64)))
    return params


def mlp_forward(params: list[tuple[Array, Array]], x: Array, activation: Callable[[Array], Array] = jax.nn.tanh) -> Array:
    h = x
    for W, b in params[:-1]:
        h = activation(h @ W + b)
    W, b = params[-1]
    return h @ W + b


# ---------------------------------------------------------------------------
# Conditional rectified flow matching with heavy-tailed base
# ---------------------------------------------------------------------------


@dataclass
class ConditionalRectifiedFlow:
    """Conditional rectified flow matching; source p_0 is Student-t_nu or Gaussian."""

    dim: int
    cond_dim: int
    nu: float = 5.0
    base: str = "student_t"  # "student_t" | "gaussian"
    n_steps: int = 32
    hidden: tuple[int, ...] = (64, 64)

    def __post_init__(self) -> None:
        if self.base not in ("student_t", "gaussian"):
            raise ValueError(f"Unknown base distribution {self.base!r}")
        if self.base == "student_t" and not (self.nu > 4.0):
            raise ValueError(
                f"Heavy-tailed Student-t base requires nu > 4 (finite kurtosis); got nu={self.nu}"
            )

    # -- construction -------------------------------------------------------
    def init_params(self, key: Array) -> list[tuple[Array, Array]]:
        return mlp_init(key, self.dim + 1 + self.cond_dim, self.hidden, self.dim)

    # -- velocity field ------------------------------------------------------
    def vector_field(self, params: list[tuple[Array, Array]], x: Array, t: Array | float, c: Array) -> Array:
        """Batched velocity ``v_theta(x_t, t, c)``; x (n,d), c (n,cond); returns (n,d)."""
        n = x.shape[0]
        t_arr = jnp.broadcast_to(jnp.asarray(t, dtype=jnp.float64), (n,)).reshape(n, 1)
        inp = jnp.concatenate([x, t_arr, c], axis=1)
        return mlp_forward(params, inp)

    # -- source ---------------------------------------------------------------
    def sample_source(self, key: Array, n: int) -> Array:
        if self.base == "student_t":
            return sample_mv_student_t(key, self.nu, self.dim, n)
        return jax.random.normal(key, (n, self.dim), dtype=jnp.float64)

    # -- conditional flow-matching loss --------------------------------------
    def fm_loss(self, params: list[tuple[Array, Array]], x1: Array, c: Array, x0: Array, t: Array) -> Array:
        """Conditional flow matching loss on a batch; t shape (n,) in [0,1]."""
        t_col = jnp.reshape(t, (-1, 1))
        x_t = (1.0 - t_col) * x0 + t_col * x1
        target_velocity = x1 - x0
        pred = self.vector_field(params, x_t, t, c)
        return jnp.mean(jnp.square(pred - target_velocity))

    # -- sampling --------------------------------------------------------------
    def sample(
        self,
        params: list[tuple[Array, Array]],
        c: Array,
        n: int,
        key: Array,
        *,
        n_steps: int | None = None,
        c_is_shared: bool | None = None,
    ) -> Array:
        """Draw ``n`` samples conditioned on context ``c``.

        ``c`` may be shape (cond_dim,) shared across draws or (n, cond_dim).
        """
        c_arr = jnp.asarray(c, dtype=jnp.float64)
        if c_arr.ndim == 1:
            c_batch = jnp.broadcast_to(c_arr, (n, c_arr.shape[0]))
        else:
            c_batch = c_arr
            n = c_batch.shape[0]
        return _integrate_rectified(params, self, c_batch, n, key, n_steps=n_steps)

    def sample_many_conditions(
        self,
        params: list[tuple[Array, Array]],
        C: Array,
        n_per: int,
        key: Array,
        *,
        n_steps: int | None = None,
    ) -> Array:
        """Sample ``n_per`` draws for each context row in ``C`` (n_cond, cond); returns (n_cond, n_per, dim)."""
        C_arr = jnp.asarray(C, dtype=jnp.float64)
        n_cond = C_arr.shape[0]
        C_rep = jnp.repeat(C_arr, n_per, axis=0)
        total = n_cond * n_per
        out = _integrate_rectified(params, self, C_rep, total, key, n_steps=n_steps)
        return out.reshape(n_cond, n_per, self.dim)


def _integrate_rectified(
    params: list[tuple[Array, Array]],
    flow: ConditionalRectifiedFlow,
    c_batch: Array,
    n: int,
    key: Array,
    *,
    n_steps: int | None = None,
) -> Array:
    steps = int(n_steps if n_steps is not None else flow.n_steps)
    dt = 1.0 / steps
    x0 = flow.sample_source(key, n)

    def body(x: Array, k: Array) -> tuple[Array, None]:
        t = jnp.asarray(k, dtype=jnp.float64) * dt
        v = flow.vector_field(params, x, jnp.full((n,), t, dtype=jnp.float64), c_batch)
        return x + dt * v, None

    x1, _ = jax.lax.scan(body, x0, jnp.arange(steps))
    return x1


class GaussianBaseFlow(ConditionalRectifiedFlow):
    """Named baseline: identical conditional rectified flow with a Gaussian (N(0,I)) source."""

    def __init__(self, dim: int, cond_dim: int, nu: float = 5.0, n_steps: int = 32, hidden: tuple[int, ...] = (64, 64)) -> None:
        super().__init__(dim=dim, cond_dim=cond_dim, nu=nu, base="gaussian", n_steps=n_steps, hidden=hidden)


def train_flow_matching(
    key: Array,
    flow: ConditionalRectifiedFlow,
    x1_train: Array,
    c_train: Array,
    *,
    n_steps: int = 3000,
    batch_size: int = 128,
    lr: float = 1e-3,
    replay_x1: Array | None = None,
    replay_c: Array | None = None,
    replay_frac: float = 0.0,
    init_params: list[tuple[Array, Array]] | None = None,
) -> tuple[list[tuple[Array, Array]], np.ndarray]:
    """Train conditional rectified flow matching; returns (params, loss_history).

    ``replay_x1`` / ``replay_c``: optional replay data; ``replay_frac`` fraction
    of each batch is drawn from replay (used by local refinement).
    """
    import optax

    x1_train = jnp.asarray(x1_train, dtype=jnp.float64)
    c_train = jnp.asarray(c_train, dtype=jnp.float64)
    n_train = x1_train.shape[0]

    params = init_params if init_params is not None else flow.init_params(jax.random.fold_in(key, 0))
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state, k_step, bx1, bc, bx0, bt):
        loss, grads = jax.value_and_grad(flow.fm_loss)(params, bx1, bc, bx0, bt)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    key_x0, key_t, key_replay = jax.random.split(key, 3)
    rng = np.random.default_rng(12345)

    have_replay = replay_x1 is not None and replay_c is not None and replay_frac > 0.0
    if have_replay:
        replay_x1_j = jnp.asarray(replay_x1, dtype=jnp.float64)
        replay_c_j = jnp.asarray(replay_c, dtype=jnp.float64)
        n_replay = replay_x1_j.shape[0]
    n_local_batch = max(1, int(round(batch_size * (1.0 - replay_frac)))) if have_replay else batch_size
    n_rep_batch = batch_size - n_local_batch if have_replay else 0

    losses = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        key_x0, kx0 = jax.random.split(key_x0)
        key_t, kt = jax.random.split(key_t)
        idx = rng.integers(0, n_train, size=n_local_batch)
        bx1_parts = [x1_train[jnp.asarray(idx)]]
        bc_parts = [c_train[jnp.asarray(idx)]]
        if n_rep_batch > 0:
            key_replay, kr = jax.random.split(key_replay)
            ridx = jax.random.randint(kr, (n_rep_batch,), 0, n_replay)
            bx1_parts.append(replay_x1_j[ridx])
            bc_parts.append(replay_c_j[ridx])
        bx1 = jnp.concatenate(bx1_parts, axis=0)
        bc = jnp.concatenate(bc_parts, axis=0)
        bx0 = flow.sample_source(kx0, batch_size)
        bt = jax.random.uniform(kt, (batch_size,), dtype=jnp.float64)
        params, opt_state, loss = step(params, opt_state, i, bx1, bc, bx0, bt)
        losses[i] = float(loss)

    return params, losses


# ---------------------------------------------------------------------------
# Shared summary encoder s_phi(y)
# ---------------------------------------------------------------------------


@dataclass
class SummaryEncoder:
    """MLP summary encoder ``s_phi: Y -> R^embed`` shared by NPE + NLE heads."""

    in_dim: int
    embed_dim: int
    hidden: tuple[int, ...] = (32, 32)

    def init_params(self, key: Array) -> list[tuple[Array, Array]]:
        return mlp_init(key, self.in_dim, self.hidden, self.embed_dim)

    def encode(self, params: list[tuple[Array, Array]], y: Array) -> Array:
        y_arr = jnp.asarray(y, dtype=jnp.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr[None, :]
        return mlp_forward(params, y_arr)


# ---------------------------------------------------------------------------
# Prior-free amortized likelihood-ratio head r_omega(y, theta)
# ---------------------------------------------------------------------------


@dataclass
class LikelihoodRatioHead:
    """Classifier logit for r_omega(y, theta) ~ p(y | theta) / p(y).

    Inputs: theta (n, theta_dim), cond = s(y) or raw y (n, cond_dim).
    Output: scalar logit per row; log r = logit; r = exp(log r).
    """

    theta_dim: int
    cond_dim: int
    hidden: tuple[int, ...] = (32, 32)

    def init_params(self, key: Array) -> list[tuple[Array, Array]]:
        return mlp_init(key, self.theta_dim + self.cond_dim, self.hidden, 1)

    def logit(self, params: list[tuple[Array, Array]], theta: Array, cond: Array) -> Array:
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)
        cond_arr = jnp.asarray(cond, dtype=jnp.float64)
        if theta_arr.ndim == 1:
            theta_arr = theta_arr[None, :]
        if cond_arr.ndim == 1:
            cond_arr = cond_arr[None, :]
        inp = jnp.concatenate([theta_arr, cond_arr], axis=1)
        return mlp_forward(params, inp).reshape(-1)

    def log_ratio(self, params: list[tuple[Array, Array]], theta: Array, cond: Array) -> Array:
        """Estimated log r(y, theta) = log[p(y | theta) / p(y)]."""
        return self.logit(params, theta, cond)

    def ratio(self, params: list[tuple[Array, Array]], theta: Array, cond: Array) -> Array:
        return jnp.exp(self.log_ratio(params, theta, cond))

    def ratio_loss(self, params: list[tuple[Array, Array]], theta_pos: Array, cond_pos: Array, cond_neg: Array, theta_neg: Array) -> Array:
        """Binary cross-entropy: joint (label 1) vs shuffled product (label 0)."""
        logit_pos = self.logit(params, theta_pos, cond_pos)
        logit_neg = self.logit(params, theta_neg, cond_neg)
        # softplus(-x) + softplus(x) == BCE with logits; jnp.logaddexp(0, ±x)
        return jnp.mean(jnp.logaddexp(0.0, -logit_pos)) + jnp.mean(jnp.logaddexp(0.0, logit_neg))


def train_likelihood_ratio_head(
    key: Array,
    head: LikelihoodRatioHead,
    theta_train: Array,
    cond_train: Array,
    *,
    n_steps: int = 2000,
    batch_size: int = 128,
    lr: float = 1e-3,
    init_params: list[tuple[Array, Array]] | None = None,
) -> tuple[list[tuple[Array, Array]], np.ndarray]:
    """Train the NLE ratio head on joint vs shuffled product-of-marginals samples."""
    import optax

    theta_train = jnp.asarray(theta_train, dtype=jnp.float64)
    cond_train = jnp.asarray(cond_train, dtype=jnp.float64)
    n_train = theta_train.shape[0]

    params = init_params if init_params is not None else head.init_params(jax.random.fold_in(key, 0))
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state, theta_pos, cond_pos, cond_neg, theta_neg):
        loss, grads = jax.value_and_grad(head.ratio_loss)(params, theta_pos, cond_pos, cond_neg, theta_neg)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    rng = np.random.default_rng(0)
    losses = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        idx = rng.integers(0, n_train, size=batch_size)
        perm = rng.permutation(batch_size)
        theta_pos = theta_train[jnp.asarray(idx)]
        cond_pos = cond_train[jnp.asarray(idx)]
        # Negative: theta independent of y; shuffle cond within batch + permuted theta draws
        cond_neg = cond_pos[jnp.asarray(perm)]
        idx_neg = rng.integers(0, n_train, size=batch_size)
        theta_neg = theta_train[jnp.asarray(idx_neg)]
        params, opt_state, loss = step(params, opt_state, theta_pos, cond_pos, cond_neg, theta_neg)
        losses[i] = float(loss)

    return params, losses


# ---------------------------------------------------------------------------
# Synthetic conditional SBI target (heavy-tailed likelihood, tractable checks)
# ---------------------------------------------------------------------------


@dataclass
class SyntheticTarget:
    """Scalar synthetic SBI target with dense-quadrature posterior ground truth.

    theta ~ N(0, prior_scale^2);   y = theta + sigma * eps,   eps ~ t_{nu_lik}(0,1).

    The likelihood ``p(y | theta)`` is scalar Student-t; the prior is Gaussian;
    the marginal ``p(y)`` and posterior ``p(theta | y_obs)`` are computed by
    dense quadrature (independent ground truth).
    """

    nu_lik: float = 4.0
    sigma: float = 0.5
    prior_scale: float = 1.0
    name: str = "heavy_tailed_student_t_noise_1d"

    def __post_init__(self) -> None:
        if self.nu_lik <= 0.0:
            raise ValueError("nu_lik must be positive")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")

    # prior
    def prior_logpdf(self, theta: np.ndarray) -> np.ndarray:
        var = self.prior_scale**2
        return -0.5 * (theta**2 / var) - 0.5 * np.log(2.0 * np.pi * var)

    def prior_sample(self, key: Array, n: int) -> Array:
        return self.prior_scale * jax.random.normal(key, (n, 1), dtype=jnp.float64)

    # likelihood: p(y | theta);  y = theta + sigma * t_nu
    def likelihood_logpdf(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        z = (np.asarray(y) - np.asarray(theta)) / self.sigma
        scalar_lp = scalar_student_t_logpdf(jnp.asarray(z), self.nu_lik)
        return np.asarray(scalar_lp) - math.log(self.sigma)

    def simulate(self, key: Array, theta: Array) -> Array:
        """y = theta + sigma * t_nu noise; theta shape (n,1); returns (n,1)."""
        n = theta.shape[0]
        eps = sample_scalar_student_t(key, self.nu_lik, n, scale=self.sigma)
        return theta + eps[:, None]

    # shared sampling API used by training
    def sample_training_batch(self, key: Array, n: int) -> tuple[Array, Array]:
        k1, k2 = jax.random.split(key)
        theta = self.prior_sample(k1, n)
        y = self.simulate(k2, theta)
        return theta, y


# ---------------------------------------------------------------------------
# Dense-quadrature posterior ground truth (1D)
# ---------------------------------------------------------------------------


def posterior_grid_quadrature(
    y_obs: float,
    target: SyntheticTarget,
    *,
    prior_logpdf: Callable[[np.ndarray], np.ndarray] | None = None,
    lo: float = -50.0,
    hi: float = 50.0,
    n_grid: int = 100_001,
) -> dict[str, np.ndarray]:
    """Dense quadrature posterior p(theta | y_obs) on a uniform grid.

    ``prior_logpdf`` overrides the prior (e.g. shifted prior for prior-shift
    tests); defaults to target prior.
    """
    grid = np.linspace(lo, hi, n_grid, dtype=np.float64)
    lp_prior = target.prior_logpdf(grid) if prior_logpdf is None else prior_logpdf(grid)
    lp_like = target.likelihood_logpdf(np.full_like(grid, float(y_obs)), grid)
    log_unnorm = lp_prior + lp_like
    log_unnorm -= np.max(log_unnorm)
    unnorm = np.exp(log_unnorm)
    norm = np.trapezoid(unnorm, grid)
    density = unnorm / norm
    # CDF + inverse-CDF sampling table
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
    cdf /= cdf[-1]
    return {"grid": grid, "density": density, "cdf": cdf, "norm": norm}


def quadrature_samples(post: dict[str, np.ndarray], n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample ``n`` draws from the quadrature posterior by inverse-CDF.

    ``rng=None`` uses stratified quantiles; a NumPy ``Generator`` draws random U(0,1).
    """
    u = np.linspace(1e-4, 1.0 - 1e-4, n) if rng is None else rng.uniform(0.0, 1.0, n)
    grid = post["grid"]
    cdf = post["cdf"]
    # ensure strictly increasing for interp
    keep = np.concatenate([[True], np.diff(cdf) > 1e-15])
    return np.interp(u, cdf[keep], grid[keep])


def quadrature_quantiles(post: dict[str, np.ndarray], qs: list[float] | np.ndarray) -> np.ndarray:
    grid = post["grid"]
    cdf = post["cdf"]
    keep = np.concatenate([[True], np.diff(cdf) > 1e-15])
    return np.interp(np.asarray(qs), cdf[keep], grid[keep])


def marginal_logpdf(y: np.ndarray, target: SyntheticTarget, *, lo: float = -50.0, hi: float = 50.0, n_grid: int = 5001) -> np.ndarray:
    """p(y) marginal density at scalar observations ``y`` by quadrature over theta."""
    y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
    grid = np.linspace(lo, hi, n_grid, dtype=np.float64)
    lp_prior = target.prior_logpdf(grid)
    p_prior = np.exp(lp_prior - np.max(lp_prior))
    p_prior /= np.trapezoid(p_prior, grid)
    out = np.empty_like(y_arr)
    for i, yi in enumerate(y_arr):
        lp_like = target.likelihood_logpdf(np.full_like(grid, yi), grid)
        p_like = np.exp(lp_like)
        integrand = p_prior * p_like
        out[i] = np.trapezoid(integrand, grid)
    return np.log(np.maximum(out, 1e-300))


# ---------------------------------------------------------------------------
# One-dimensional Wasserstein + quantile metrics vs quadrature truth
# ---------------------------------------------------------------------------


def wasserstein1_1d(samples_a: np.ndarray, samples_b: np.ndarray, n_q: int = 2000) -> float:
    """Exact 1D Wasserstein-1 distance between two empirical samples."""
    a = np.sort(np.asarray(samples_a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(samples_b, dtype=np.float64).ravel())
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need >= 2 samples per side.")
    qs = np.linspace(1e-3, 1.0 - 1e-3, n_q)
    qa = np.quantile(a, qs)
    qb = np.quantile(b, qs)
    return float(np.mean(np.abs(qa - qb)))


def quantile_errors(samples: np.ndarray, truth_quantiles: np.ndarray, qs: list[float]) -> float:
    emp = np.quantile(np.asarray(samples, dtype=np.float64).ravel(), qs)
    return float(np.mean(np.abs(emp - truth_quantiles)))


# ---------------------------------------------------------------------------
# Split-conformal calibration (order statistic k = ceil((n + 1)(1 - alpha)))
# ---------------------------------------------------------------------------


def conformal_order_statistic_k(n: int, alpha: float) -> int:
    """k = ceil((n + 1)(1 - alpha)); threshold = k-th order statistic of calibration scores."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    return int(math.ceil((n + 1) * (1.0 - alpha)))


def split_conformal_threshold(scores_cal: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile threshold.

    Returns the k-th smallest calibration score with k = ceil((n + 1)(1 - alpha));
    +inf if k > n (no finite threshold at this calibration size); k clamped below at 1.
    """
    s = np.sort(np.asarray(scores_cal, dtype=np.float64).ravel())
    n = s.size
    k = conformal_order_statistic_k(n, alpha)
    if k > n:
        return float("inf")
    if k < 1:
        return float("-inf")
    return float(s[k - 1])


def conformalized_quantile_intervals(
    key: Array,
    flow_params: list[tuple[Array, Array]],
    flow: ConditionalRectifiedFlow,
    C_cal: np.ndarray,
    theta_cal: np.ndarray,
    C_test: np.ndarray,
    *,
    alpha: float,
    n_per: int = 300,
    n_steps: int | None = None,
) -> dict[str, np.ndarray]:
    """Conformalized Quantile Regression (CQR) intervals from per-instance posterior quantiles.

    Raw interval per instance: [q_lo(y), q_hi(y)] with q_lo=alpha/2, q_hi=1-alpha/2
    posterior quantiles of q(theta | y). Calibration scores
    E_i = max(q_lo(y_i) - theta_i, theta_i - q_hi(y_i)); conformal inflation
    Q = split_conformal_threshold(E_cal, alpha); output [q_lo - Q, q_hi + Q].
    """
    key1, key2 = jax.random.split(key)
    C_cal_arr = np.asarray(C_cal, dtype=np.float64)
    theta_cal_arr = np.asarray(theta_cal, dtype=np.float64).ravel()
    C_test_arr = np.asarray(C_test, dtype=np.float64)

    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    samples_cal = np.asarray(
        flow.sample_many_conditions(flow_params, jnp.asarray(C_cal_arr), n_per, key1, n_steps=n_steps)
    )  # (n_cal, n_per, dim)
    samples_cal = samples_cal[:, :, 0]  # scalar posterior check
    q_lo_cal = np.quantile(samples_cal, lo_q, axis=1)
    q_hi_cal = np.quantile(samples_cal, hi_q, axis=1)
    scores_cal = np.maximum(q_lo_cal - theta_cal_arr, theta_cal_arr - q_hi_cal)
    Q = split_conformal_threshold(scores_cal, alpha)

    samples_test = np.asarray(
        flow.sample_many_conditions(flow_params, jnp.asarray(C_test_arr), n_per, key2, n_steps=n_steps)
    )[:, :, 0]
    q_lo_test = np.quantile(samples_test, lo_q, axis=1)
    q_hi_test = np.quantile(samples_test, hi_q, axis=1)

    lower_raw = q_lo_test
    upper_raw = q_hi_test
    lower = lower_raw - Q
    upper = upper_raw + Q
    return {
        "lower": lower,
        "upper": upper,
        "lower_raw": lower_raw,
        "upper_raw": upper_raw,
        "Q": np.array(Q),
        "scores_cal": scores_cal,
    }


# ---------------------------------------------------------------------------
# LC2ST: Local Classifier Two-Sample Test at y_obs
# ---------------------------------------------------------------------------


def lc2st(
    key: Array,
    samples_p: np.ndarray,
    samples_q: np.ndarray,
    *,
    hidden: tuple[int, ...] = (32, 32),
    n_steps: int = 600,
    lr: float = 1e-3,
    test_frac: float = 0.3,
    batch_size: int = 128,
) -> dict[str, float]:
    """Local Classifier Two-Sample Test between two sample sets at a fixed condition.

    Both inputs shape (n, d). Trains an MLP classifier (label 1 for samples_p,
    label 0 for samples_q) on a train split; reports held-out accuracy.
    Chance level 0.5 indicates local calibration; accuracy > 0.5 indicates
    detectable discrepancy.
    """
    import optax

    samples_p = np.asarray(samples_p, dtype=np.float64)
    samples_q = np.asarray(samples_q, dtype=np.float64)
    if samples_p.ndim == 1:
        samples_p = samples_p[:, None]
    if samples_q.ndim == 1:
        samples_q = samples_q[:, None]
    n_p, d = samples_p.shape
    n_q = samples_q.shape[0]

    X = np.concatenate([samples_p, samples_q], axis=0)
    y = np.concatenate([np.ones(n_p), np.zeros(n_q)])

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]

    n_test_p = max(1, int(round(n_p * test_frac)))
    n_test_q = max(1, int(round(n_q * test_frac)))
    # stratified split
    idx_p = np.where(y == 1.0)[0]
    idx_q = np.where(y == 0.0)[0]
    test_idx = np.concatenate([idx_p[:n_test_p], idx_q[:n_test_q]])
    train_idx = np.concatenate([idx_p[n_test_p:], idx_q[n_test_q:]])

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    params = mlp_init(jax.random.fold_in(key, 0), d, hidden, 1)
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    X_train_j = jnp.asarray(X_train, dtype=jnp.float64)
    y_train_j = jnp.asarray(y_train, dtype=jnp.float64)
    n_train = X_train_j.shape[0]

    def loss_fn(params, xb, yb):
        logits = mlp_forward(params, xb).reshape(-1)
        return jnp.mean(jnp.logaddexp(0.0, logits) - yb * logits)

    @jax.jit
    def step(params, opt_state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    n_batches = max(1, n_train // batch_size)
    for _ in range(n_steps):
        i = rng.integers(0, n_batches)
        perm_b = rng.permutation(n_train)
        xb = X_train_j[perm_b[:batch_size]]
        yb = y_train_j[perm_b[:batch_size]]
        params, opt_state, _ = step(params, opt_state, xb, yb)

    X_test_j = jnp.asarray(X_test, dtype=np.float64)
    logits_test = np.asarray(mlp_forward(params, X_test_j).reshape(-1))
    probs = 1.0 / (1.0 + np.exp(-logits_test))
    pred = (probs >= 0.5).astype(np.float64)
    accuracy = float(np.mean(pred == y_test))
    return {"accuracy": accuracy, "n_test": float(len(y_test)), "n_train": float(len(X_train))}


# ---------------------------------------------------------------------------
# OOD diagnostics + local active sequential refinement ("self-healing bridge")
# ---------------------------------------------------------------------------


def summary_energy_distance(y_obs: np.ndarray, reference_summaries: np.ndarray) -> float:
    """Summary-space energy distance between {y_obs} replicated and reference summaries."""
    from shared.metrics import energy_distance

    y_obs_arr = np.asarray(y_obs, dtype=np.float64).ravel()
    ref = np.asarray(reference_summaries, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[:, None]
    d = ref.shape[1]
    query = np.repeat(y_obs_arr[None, :d], max(2, min(50, len(ref))), axis=0)
    n_ref = len(ref)
    ref_sub = ref[np.random.default_rng(0).permutation(n_ref)[: max(2, min(50, n_ref))]] if n_ref >= 2 else ref
    query = query[: len(ref_sub)]
    return float(energy_distance(query, ref_sub))


def ood_energy_score(y_obs: np.ndarray, reference_summaries: np.ndarray) -> float:
    """Scalar OOD score at y_obs: energy distance of y_obs to reference summaries.

    For scalar conditions we use E|y_obs - Y| - E|Y - Y'|/2 - E|y_obs - y_obs| ...;
    implemented as energy_distance between replicated query and reference.
    """
    return summary_energy_distance(y_obs, reference_summaries)


def log_ratio_variance(
    ratio_params: list[tuple[Array, Array]],
    ratio_head: LikelihoodRatioHead,
    theta_samples: np.ndarray,
    cond_y_obs: np.ndarray,
    cond_dim: int,
) -> float:
    """Var_theta[ log r_omega(y_obs, theta) ] under theta ~ q(theta | y_obs)."""
    theta = jnp.asarray(theta_samples, dtype=jnp.float64)
    if theta.ndim == 1:
        theta = theta[:, None]
    n = theta.shape[0]
    cond = jnp.asarray(cond_y_obs, dtype=jnp.float64).reshape(1, cond_dim)
    cond_batch = jnp.broadcast_to(cond, (n, cond_dim))
    logr = np.asarray(ratio_head.log_ratio(ratio_params, theta, cond_batch))
    return float(np.var(logr))


def local_refinement_round(
    key: Array,
    flow: ConditionalRectifiedFlow,
    flow_params: list[tuple[Array, Array]],
    target: SyntheticTarget,
    y_obs: np.ndarray,
    *,
    n_extra: int = 500,
    n_steps: int = 300,
    lr: float = 1e-4,
    replay_x1: np.ndarray | None = None,
    replay_c: np.ndarray | None = None,
    replay_frac: float = 0.5,
    y_obs_cond_dim: int = 1,
) -> list[tuple[Array, Array]]:
    """One local active sequential refinement round around ``y_obs`` (TSNPE/BALD-lite).

    1. Sample ``theta ~ q_psi(theta | y_obs)`` from the current (warm-start) flow.
    2. Simulate ``y ~ p(y | theta)`` locally.
    3. Fine-tune flow matching on local samples, mixed with replay, keeping all
       other conditions anchored by replay.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    cond = jnp.asarray(y_obs, dtype=jnp.float64).reshape(1, y_obs_cond_dim)
    theta_local = flow.sample(flow_params, cond, n_extra, k1)  # (n_extra, dim)
    # simulate local y for each sampled theta
    y_local = target.simulate(k2, theta_local)  # (n_extra, 1); target cond dim == 1 in PoC
    c_local = jnp.asarray(y_local, dtype=jnp.float64)
    x1_local = theta_local
    if replay_x1 is not None and replay_c is not None:
        rep_x1 = jnp.asarray(replay_x1, dtype=jnp.float64)
        rep_c = jnp.asarray(replay_c, dtype=jnp.float64)
    else:
        rep_x1, rep_c = None, None

    new_params, _ = train_flow_matching(
        k3,
        flow,
        x1_local,
        c_local,
        n_steps=n_steps,
        batch_size=64,
        lr=lr,
        replay_x1=rep_x1,
        replay_c=rep_c,
        replay_frac=replay_frac if rep_x1 is not None else 0.0,
        init_params=flow_params,
    )
    return new_params


# ---------------------------------------------------------------------------
# Prior shift: zero-retraining correction under p_new(theta)
# ---------------------------------------------------------------------------


def prior_shift_mcmc(
    key: Array,
    flow: ConditionalRectifiedFlow,
    flow_params: list[tuple[Array, Array]],
    cond: np.ndarray,
    *,
    n_output: int,
    ratio_params: list[tuple[Array, Array]],
    ratio_head: LikelihoodRatioHead,
    log_prior_pdf_new: Callable[[Any], Any],
    n_steps: int = 100,
    n_warmup: int = 30,
    proposal_scale: float = 0.35,
    n_steps_source: int | None = None,
    cond_dim: int = 1,
) -> tuple[np.ndarray, dict[str, float]]:
    """Warm-started Metropolis sampling of p_new(theta | y_obs); zero retraining.

    Target density (unnormalized):  pi(theta) = p_new(theta) * r_omega(y_obs, theta)
    because  p(y | theta) = p(y) * r_omega(y, theta)  =>
    p_new(theta | y_obs) propto p_new(theta) * r_omega(y_obs, theta).

    This is the PoC realization of the issue's *TCE targeting p_new(theta)
    r_omega(y_obs, theta) warm-started from q_psi*; a random-walk Metropolis
    kernel replaces TCE's exact transport step. No likelihood calls, no
    re-amortization, no re-simulation; only r_omega + p_new + warm starts.

    Warm start: ``n_output`` draws theta ~ q_psi(theta | y_obs); each runs one
    random-walk chain; final states returned (n_output, dim). Per chain,
    ``n_warmup + n_steps`` Metropolis sweeps; output collected after warmup.
    """
    cond_arr = jnp.asarray(cond, dtype=jnp.float64).reshape(1, cond_dim)
    n_chains = n_output
    c_batch = jnp.broadcast_to(cond_arr, (n_chains, cond_dim))

    x0 = _integrate_rectified(flow_params, flow, c_batch, n_chains, key, n_steps=n_steps_source)
    dim = flow.dim
    cond_full = c_batch

    def log_target(x: Array) -> Array:
        """x shape (n_chains, dim); returns (n_chains,) log pi(theta)."""
        log_prior = jnp.asarray(log_prior_pdf_new(x)).reshape(n_chains)
        log_ratio = ratio_head.log_ratio(ratio_params, x, cond_full).reshape(n_chains)
        return log_prior + log_ratio

    x_init = x0
    logp_init = log_target(x_init)

    keys_all = jax.random.split(key, n_steps + n_warmup + 1)[1:]

    def mcmc_step(carry, k):
        x, logp, n_accept = carry
        k_prop, k_accept = jax.random.split(k)
        prop = x + proposal_scale * jax.random.normal(k_prop, x.shape, dtype=jnp.float64)
        logp_prop = log_target(prop)
        log_alpha = logp_prop - logp
        log_u = jnp.log(jax.random.uniform(k_accept, (n_chains,), dtype=jnp.float64) + 1e-300)
        accept = log_u < jnp.minimum(0.0, log_alpha)
        accept_col = accept.reshape(n_chains, 1)
        x_new = jnp.where(accept_col, prop, x)
        logp_new = jnp.where(accept, logp_prop, logp)
        n_accept = n_accept + accept.astype(jnp.int64)
        return (x_new, logp_new, n_accept), None

    (x_warm, logp_warm, _n_acc_warm), _ = jax.lax.scan(
        mcmc_step, (x_init, logp_init, jnp.zeros(n_chains, dtype=jnp.int64)), keys_all[:n_warmup]
    )
    (x_out, _logp_out, n_accept_prod), _ = jax.lax.scan(
        mcmc_step, (x_warm, logp_warm, jnp.zeros(n_chains, dtype=jnp.int64)), keys_all[n_warmup:]
    )
    out = np.asarray(x_out)
    accept_rate = float(jnp.mean(n_accept_prod.astype(jnp.float64)) / max(1, n_steps))
    return out, {"n_chains": float(n_chains), "n_steps": float(n_steps), "n_warmup": float(n_warmup), "accept_rate": accept_rate}



def prior_shift_reweight(
    key: Array,
    flow: ConditionalRectifiedFlow,
    flow_params: list[tuple[Array, Array]],
    cond: np.ndarray,
    *,
    n_source: int = 50_000,
    n_output: int = 5000,
    log_prior_pdf: Callable[[np.ndarray], np.ndarray],
    log_prior_pdf_new: Callable[[np.ndarray], np.ndarray],
    n_steps: int | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Warm-started SIR bridge to p_new(theta | y_obs) propto p_new(theta) r(y_obs, theta).

    Sample theta_i ~ q_psi(theta | y_obs); weight w_i ∝ p_new(theta_i)/p(theta_i);
    resample. No re-amortization; no re-simulation. (PoC simplification of TCE.)
    """
    cond_arr = jnp.asarray(cond, dtype=jnp.float64).reshape(1, -1)
    cond_dim = cond_arr.shape[1]
    c_batch = jnp.broadcast_to(cond_arr, (n_source, cond_dim))
    samples = np.asarray(_integrate_rectified(flow_params, flow, c_batch, n_source, key, n_steps=n_steps))

    theta_1d = samples[:, 0] if samples.shape[1] == 1 else samples
    lp = np.asarray(log_prior_pdf(theta_1d if samples.shape[1] == 1 else samples)).ravel()
    lp_new = np.asarray(log_prior_pdf_new(theta_1d if samples.shape[1] == 1 else samples)).ravel()
    logw = lp_new - lp
    logw -= np.max(logw)
    w = np.exp(logw)
    w_sum = w.sum()
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        raise ValueError("Prior-shift weights degenerate.")
    w /= w_sum
    ess = float(1.0 / np.sum(w**2))

    k_resample = jax.random.fold_in(key, 1)
    idx = jax.random.choice(k_resample, n_source, shape=(n_output,), replace=True, p=jnp.asarray(w))
    out = samples[np.asarray(idx)]
    return out, {"ess": ess, "n_source": float(n_source), "n_output": float(n_output)}


# ---------------------------------------------------------------------------
# Multi-fidelity residual + control-variate verification (analytic checks)
# ---------------------------------------------------------------------------


@dataclass
class MultiFidelityControlVariate:
    """Verification of the coupled control-variate gradient identity + allocation."""

    @staticmethod
    def identity_residual(g_L: np.ndarray, g_H: np.ndarray, g_H_minus_L: np.ndarray) -> float:
        """|mean(g_H) - [mean(g_L) + mean(g_H - g_L)]| numerical check component."""
        return float(abs(np.mean(g_H) - (np.mean(g_L) + np.mean(g_H_minus_L))))

    @staticmethod
    def two_level_variance(sigma_L_sq: float, sigma_D_sq: float, n_L: int, n_H: int) -> float:
        """Var[mean_L(g_L) + mean_H(g_H - g_L)] for independent strata."""
        return sigma_L_sq / n_L + sigma_D_sq / n_H

    @staticmethod
    def optimal_allocation(
        mass: np.ndarray,
        sigma: np.ndarray,
        cost: np.ndarray,
        total_budget: float,
    ) -> np.ndarray:
        """Optimal stratum/fidelity allocation n_{k,f} ∝ p_k sigma_{k,f} / sqrt(cost_{k,f}).

        mass, sigma, cost shapes (K,) or (K, F); returns real allocation with
        sum_{k,f} n_{k,f} * cost_{k,f} = total_budget (entries need not be integers).
        """
        mass_arr = np.asarray(mass, dtype=np.float64)
        sigma_arr = np.asarray(sigma, dtype=np.float64)
        cost_arr = np.asarray(cost, dtype=np.float64)
        if mass_arr.ndim == 1 and sigma_arr.ndim == 2:
            mass_arr = mass_arr[:, None]
        if mass_arr.ndim == 1 and sigma_arr.ndim == 1:
            mass_arr = mass_arr
        numerator = mass_arr * sigma_arr / np.sqrt(cost_arr)
        # n_{k,f} = s * p_k sigma_{k,f} / sqrt(c_{k,f});  choose s s.t. sum n_{k,f} c_{k,f} = B
        #   sum s * p_k sigma_{k,f} sqrt(c_{k,f}) = B  =>  s = B / sum(p sigma sqrt(cost))
        denom = np.sum(numerator * cost_arr)  # == sum p sigma sqrt(cost)
        return total_budget * numerator / denom


def multifidelity_control_variate() -> MultiFidelityControlVariate:
    return MultiFidelityControlVariate()


__all__ = [
    "ConditionalRectifiedFlow",
    "GaussianBaseFlow",
    "LikelihoodRatioHead",
    "MultiFidelityControlVariate",
    "SummaryEncoder",
    "SyntheticTarget",
    "conformal_order_statistic_k",
    "conformalized_quantile_intervals",
    "lc2st",
    "local_refinement_round",
    "marginal_logpdf",
    "mv_student_t_logpdf",
    "ood_energy_score",
    "posterior_grid_quadrature",
    "prior_shift_mcmc",
    "prior_shift_reweight",
    "quadrature_quantiles",
    "quadrature_samples",
    "scalar_student_t_logpdf",
    "sample_mv_student_t",
    "sample_scalar_student_t",
    "split_conformal_threshold",
    "summary_energy_distance",
    "train_flow_matching",
    "train_likelihood_ratio_head",
    "wasserstein1_1d",
    "log_ratio_variance",
    "quantile_errors",
]
