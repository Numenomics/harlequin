"""TailFlow-SBI proof-of-concept (project 121, issue #19).

Mechanisms implemented here (see README.md "Scope of this PoC" for what is not):

1. Heavy-tailed conditional rectified flow matching.  Source ``x0 ~ t_nu(0, I)``
   (``nu > 4``), target ``x1 ~ p(theta | y)``, ``x_t = (1 - t) x0 + t x1``, regress
   ``v(x_t, t, y)`` onto ``x1 - x0``; sample by Euler steps of ``dx/dt = v``.  The
   log density of a draw is tracked through the Euler map
   (``log q = log p0(x0) - sum_k log|det(I + dt J_v)|``); this is the exact density of the
   discrete sampler only if every Euler step is injective, which is not enforced.  ``GaussianBaseFlow`` is
   the identical model with an ``N(0, I)`` source.
2. Multi-fidelity control-variate training.  With coupled simulator pairs
   ``(y_H, y_L)`` sharing ``theta`` and noise, the loss
   ``L_lo(low pool) + [L_hi - L_lo](coupled pairs)`` has an unbiased gradient for
   the high-fidelity flow-matching objective.
3. Prior-free likelihood-ratio head ``log r(y, theta) ~ log p(y | theta) - log p(y)``
   (classifier on joint vs shuffled pairs), used for zero-retraining prior shift
   (``p_new(theta) r(y_obs, theta)``, random-walk Metropolis warm-started from q)
   and for the NPE/NLE consistency diagnostic
   ``Var_q[log p(theta) + log r(y, theta) - log q(theta | y)]`` (zero when both
   heads are exact).
4. Truncated sequential refinement (TSNPE).  New simulations at a poorly served
   ``y_obs`` draw ``theta`` from the prior *truncated* to a wide region of
   ``q(theta | y_obs)``.  Any mixture of prior and truncated prior has density
   proportional to the prior on the region, so the refined posterior at ``y_obs``
   stays unbiased (unlike plain SNPE with ``q`` as proposal).
5. Calibration tools: split-conformal threshold (order statistic
   ``k = ceil((n + 1)(1 - alpha))``), conformalized quantile regression, and a
   classifier two-sample test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import stats

import shared  # noqa: F401  # Ensures jax_enable_x64=True

Array = jax.Array
Params = list[tuple[Array, Array]]


# ---------------------------------------------------------------------------
# Student-t source
# ---------------------------------------------------------------------------


def sample_mv_student_t(key: Array, nu: float, d: int, n: int) -> Array:
    """Standard multivariate t_nu (scale I): ``z / sqrt(U / nu)``, ``U ~ chi^2_nu``."""
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, (n, d), dtype=jnp.float64)
    u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n, 1), dtype=jnp.float64)
    return z / jnp.sqrt(u / nu)


def mv_student_t_logpdf(x: Array, nu: float) -> Array:
    d = x.shape[-1]
    return (
        jax.scipy.special.gammaln(0.5 * (nu + d))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
        - 0.5 * (nu + d) * jnp.log1p(jnp.sum(x * x, axis=-1) / nu)
    )


# ---------------------------------------------------------------------------
# MLP + training loop
# ---------------------------------------------------------------------------


def mlp_init(key: Array, in_dim: int, hidden: tuple[int, ...], out_dim: int) -> Params:
    sizes = [in_dim, *hidden, out_dim]
    params = []
    for k, i, o in zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:]):
        lim = math.sqrt(6.0 / (i + o))
        params.append((jax.random.uniform(k, (i, o), minval=-lim, maxval=lim, dtype=jnp.float64), jnp.zeros(o)))
    return params


def mlp_forward(params: Params, x: Array) -> Array:
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def _adam(loss_fn: Callable, params: Params, make_batch: Callable, n_steps: int, lr: float) -> tuple[Params, np.ndarray]:
    """Generic Adam loop; ``make_batch(i)`` returns the argument tuple for ``loss_fn``."""
    opt = optax.adam(lr)
    state = opt.init(params)

    @jax.jit
    def step(params, state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, *batch)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    losses = np.empty(n_steps)
    for i in range(n_steps):
        params, state, loss = step(params, state, make_batch(i))
        losses[i] = float(loss)
    return params, losses


def _seed(key: Array) -> int:
    return int(jax.random.randint(key, (), 0, 2**31 - 1))


# ---------------------------------------------------------------------------
# Conditional rectified flow
# ---------------------------------------------------------------------------


@dataclass
class ConditionalRectifiedFlow:
    dim: int
    cond_dim: int
    nu: float = 5.0
    base: str = "student_t"  # "student_t" | "gaussian"
    n_steps: int = 32
    hidden: tuple[int, ...] = (64, 64)

    def __post_init__(self) -> None:
        if self.base not in ("student_t", "gaussian"):
            raise ValueError(f"Unknown base distribution {self.base!r}")
        if self.base == "student_t" and not self.nu > 4.0:
            raise ValueError(f"Student-t base requires nu > 4 (finite kurtosis); got nu={self.nu}")

    def init_params(self, key: Array) -> Params:
        return mlp_init(key, self.dim + 1 + self.cond_dim, self.hidden, self.dim)

    def vector_field(self, params: Params, x: Array, t: Array, c: Array) -> Array:
        t_col = jnp.broadcast_to(jnp.asarray(t, dtype=jnp.float64), (x.shape[0],))[:, None]
        return mlp_forward(params, jnp.concatenate([x, t_col, c], axis=1))

    def sample_source(self, key: Array, n: int) -> Array:
        if self.base == "student_t":
            return sample_mv_student_t(key, self.nu, self.dim, n)
        return jax.random.normal(key, (n, self.dim), dtype=jnp.float64)

    def source_logpdf(self, x: Array) -> Array:
        if self.base == "student_t":
            return mv_student_t_logpdf(x, self.nu)
        return -0.5 * jnp.sum(x * x, axis=-1) - 0.5 * self.dim * jnp.log(2.0 * jnp.pi)

    def fm_loss(self, params: Params, x1: Array, c: Array, x0: Array, t: Array) -> Array:
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        return jnp.mean(jnp.square(self.vector_field(params, x_t, t, c) - (x1 - x0)))

    def sample(self, params: Params, c: Array, key: Array, *, with_logq: bool = False):
        """One draw per context row ``c`` (n, cond_dim); optionally the change-of-variables log q of each draw (exact if each Euler step is injective)."""
        c = jnp.asarray(c, dtype=jnp.float64)
        n = c.shape[0]
        dt = 1.0 / self.n_steps
        x0 = self.sample_source(key, n)

        def v_one(x, t, ci):
            return self.vector_field(params, x[None], t, ci[None])[0]

        jac = jax.vmap(jax.jacfwd(v_one), in_axes=(0, None, 0))
        eye = jnp.eye(self.dim)

        def body(carry, k):
            x, logq = carry
            t = k * dt
            if with_logq:  # log-det of the Euler map x -> x + dt v(x); omits other preimages if the step folds
                logq = logq - jnp.linalg.slogdet(eye + dt * jac(x, t, c))[1]
            return (x + dt * self.vector_field(params, x, jnp.full((n,), t), c), logq), None

        (x1, logq), _ = jax.lax.scan(body, (x0, self.source_logpdf(x0)), jnp.arange(self.n_steps))
        return (x1, logq) if with_logq else x1

    def sample_at(self, params: Params, y: float, n: int, key: Array, **kw):
        return self.sample(params, jnp.full((n, self.cond_dim), float(y)), key, **kw)


def GaussianBaseFlow(dim: int, cond_dim: int, n_steps: int = 32, hidden: tuple[int, ...] = (64, 64)):
    """Named baseline: identical conditional rectified flow with an N(0, I) source."""
    return ConditionalRectifiedFlow(dim=dim, cond_dim=cond_dim, base="gaussian", n_steps=n_steps, hidden=hidden)


def train_flow_matching(
    key: Array,
    flow: ConditionalRectifiedFlow,
    x1: Array,
    c: Array,
    *,
    n_steps: int = 3000,
    batch_size: int = 128,
    lr: float = 1e-3,
    replay: tuple[Array, Array] | None = None,
    replay_frac: float = 0.0,
    init_params: Params | None = None,
) -> tuple[Params, np.ndarray]:
    """Conditional flow matching; optionally a fixed fraction of each batch from ``replay``."""
    k_init, k_noise = jax.random.split(key)
    rng = np.random.default_rng(_seed(k_noise))
    x1, c = jnp.asarray(x1), jnp.asarray(c)
    n_rep = int(round(batch_size * replay_frac)) if replay is not None else 0
    n_loc = batch_size - n_rep

    def make_batch(_):
        i = rng.integers(0, x1.shape[0], n_loc)
        bx, bc = x1[i], c[i]
        if n_rep:
            j = rng.integers(0, replay[0].shape[0], n_rep)
            bx, bc = jnp.concatenate([bx, replay[0][j]]), jnp.concatenate([bc, replay[1][j]])
        x0 = flow.sample_source(jax.random.PRNGKey(rng.integers(2**31)), batch_size)
        return bx, bc, x0, jnp.asarray(rng.random(batch_size))

    params = init_params if init_params is not None else flow.init_params(k_init)
    return _adam(flow.fm_loss, params, make_batch, n_steps, lr)


def train_flow_matching_multifidelity(
    key: Array,
    flow: ConditionalRectifiedFlow,
    theta_hi: Array,
    y_hi: Array,
    y_hi_coupled_lo: Array,
    theta_lo: Array,
    y_lo: Array,
    *,
    n_steps: int = 3000,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> tuple[Params, np.ndarray]:
    """Control-variate flow matching: grad E[l_H] = grad E[l_L] + grad E[l_H - l_L].

    The low pool ``(theta_lo, y_lo)`` estimates the first term; the coupled pairs
    ``(theta_hi, y_hi, y_hi_coupled_lo)`` (same theta and noise for both fidelities,
    same x0 and t inside a pair) estimate the correction with low variance.
    """
    k_init, k_noise = jax.random.split(key)
    rng = np.random.default_rng(_seed(k_noise))
    theta_hi, y_hi, y_hl, theta_lo, y_lo = (jnp.asarray(a) for a in (theta_hi, y_hi, y_hi_coupled_lo, theta_lo, y_lo))

    def loss(params, xl, cl, x0l, tl, xh, ch, chl, x0h, th):
        return (
            flow.fm_loss(params, xl, cl, x0l, tl)
            + flow.fm_loss(params, xh, ch, x0h, th)
            - flow.fm_loss(params, xh, chl, x0h, th)
        )

    def make_batch(_):
        i = rng.integers(0, theta_lo.shape[0], batch_size)
        j = rng.integers(0, theta_hi.shape[0], batch_size)
        k1, k2 = jax.random.split(jax.random.PRNGKey(rng.integers(2**31)))
        return (
            theta_lo[i], y_lo[i], flow.sample_source(k1, batch_size), jnp.asarray(rng.random(batch_size)),
            theta_hi[j], y_hi[j], y_hl[j], flow.sample_source(k2, batch_size), jnp.asarray(rng.random(batch_size)),
        )

    return _adam(loss, flow.init_params(k_init), make_batch, n_steps, lr)


# ---------------------------------------------------------------------------
# Prior-free likelihood-ratio head r(y, theta) ~ p(y | theta) / p(y)
# ---------------------------------------------------------------------------


@dataclass
class LikelihoodRatioHead:
    theta_dim: int
    cond_dim: int
    hidden: tuple[int, ...] = (32, 32)

    def init_params(self, key: Array) -> Params:
        return mlp_init(key, self.theta_dim + self.cond_dim, self.hidden, 1)

    def log_ratio(self, params: Params, theta: Array, y: Array) -> Array:
        return mlp_forward(params, jnp.concatenate([theta, y], axis=1))[:, 0]

    def loss(self, params: Params, theta: Array, y: Array, y_shuffled: Array) -> Array:
        """BCE: joint pairs (label 1) vs product-of-marginals pairs (label 0)."""
        return jnp.mean(jax.nn.softplus(-self.log_ratio(params, theta, y))) + jnp.mean(
            jax.nn.softplus(self.log_ratio(params, theta, y_shuffled))
        )


def train_likelihood_ratio_head(key, head, theta, y, *, n_steps=2000, batch_size=128, lr=1e-3):
    k_init, k_noise = jax.random.split(key)
    rng = np.random.default_rng(_seed(k_noise))
    theta, y = jnp.asarray(theta), jnp.asarray(y)

    def make_batch(_):
        i = rng.integers(0, theta.shape[0], batch_size)
        return theta[i], y[i], y[rng.integers(0, theta.shape[0], batch_size)]

    return _adam(head.loss, head.init_params(k_init), make_batch, n_steps, lr)


# ---------------------------------------------------------------------------
# Synthetic heavy-tailed SBI target with quadrature ground truth
# ---------------------------------------------------------------------------


@dataclass
class SyntheticTarget:
    """theta ~ t_{nu_prior}(loc, scale);  y = theta + sigma * eps,  eps ~ t_{nu_lik}.

    Both factors are Student-t, so the posterior has polynomial tails
    (density ~ |theta|^-(nu_prior + nu_lik + 2)).  The low-fidelity simulator
    replaces ``eps`` by its Gaussian core ``z`` (same ``z``, coupled).
    """

    nu_prior: float = 5.0
    prior_loc: float = 0.0
    prior_scale: float = 1.0
    nu_lik: float = 4.0
    sigma: float = 0.5

    def prior_dist(self):
        return stats.t(self.nu_prior, loc=self.prior_loc, scale=self.prior_scale)

    def prior_logpdf(self, theta: np.ndarray) -> np.ndarray:
        return self.prior_dist().logpdf(theta)

    def prior_logpdf_jax(self, theta: Array) -> Array:
        z = (theta[:, 0] - self.prior_loc) / self.prior_scale
        return mv_student_t_logpdf(z[:, None], self.nu_prior) - jnp.log(self.prior_scale)

    def prior_sample(self, rng: np.random.Generator, n: int, lo: float = -np.inf, hi: float = np.inf) -> np.ndarray:
        """Prior draws, optionally truncated to [lo, hi] (inverse CDF)."""
        dist = self.prior_dist()
        u = rng.uniform(dist.cdf(lo), dist.cdf(hi), n)
        return dist.ppf(u)[:, None]

    def likelihood_logpdf(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return stats.t(self.nu_lik, loc=theta, scale=self.sigma).logpdf(y)

    def simulate_coupled(self, rng: np.random.Generator, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(high-fidelity y, low-fidelity y) with shared theta and Gaussian core."""
        z = rng.standard_normal(theta.shape)
        u = rng.chisquare(self.nu_lik, theta.shape)
        return theta + self.sigma * z / np.sqrt(u / self.nu_lik), theta + self.sigma * z

    def simulate(self, rng: np.random.Generator, theta: np.ndarray) -> np.ndarray:
        return self.simulate_coupled(rng, theta)[0]


def posterior_grid(y_obs: float, target: SyntheticTarget, prior_logpdf: Callable | None = None,
                   lo: float = -60.0, hi: float = 60.0, n_grid: int = 120_001) -> dict[str, np.ndarray]:
    """Dense-quadrature posterior density and CDF on a uniform grid."""
    grid = np.linspace(lo, hi, n_grid)
    lp = (prior_logpdf or target.prior_logpdf)(grid) + target.likelihood_logpdf(float(y_obs), grid)
    dens = np.exp(lp - lp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    dens, cdf = dens / cdf[-1], cdf / cdf[-1]
    return {"grid": grid, "density": dens, "cdf": cdf}


def posterior_quantiles(post: dict, qs) -> np.ndarray:
    keep = np.concatenate([[True], np.diff(post["cdf"]) > 1e-15])
    return np.interp(np.asarray(qs), post["cdf"][keep], post["grid"][keep])


def marginal_logpdf(y: np.ndarray, target: SyntheticTarget, n_grid: int = 12_001) -> np.ndarray:
    grid = np.linspace(-60.0, 60.0, n_grid)
    prior = np.exp(target.prior_logpdf(grid))
    return np.log([np.trapezoid(prior * np.exp(target.likelihood_logpdf(yi, grid)), grid) for yi in np.ravel(y)])


_W1_QS = np.linspace(5e-4, 1.0 - 5e-4, 2000)


def w1_to_truth(draws: np.ndarray, post: dict) -> float:
    """1-D Wasserstein-1 via quantile functions on (5e-4, 1 - 5e-4) against exact quantiles."""
    return float(np.mean(np.abs(np.quantile(np.ravel(draws), _W1_QS) - posterior_quantiles(post, _W1_QS))))


# ---------------------------------------------------------------------------
# Calibration: split conformal, CQR, classifier two-sample test
# ---------------------------------------------------------------------------


def conformal_order_statistic_k(n: int, alpha: float) -> int:
    if n < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("need n >= 1 and 0 < alpha < 1")
    return int(math.ceil((n + 1) * (1.0 - alpha)))


def split_conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """k-th smallest calibration score, k = ceil((n + 1)(1 - alpha)); +inf if k > n."""
    s = np.sort(np.ravel(scores))
    k = conformal_order_statistic_k(s.size, alpha)
    return float("inf") if k > s.size else float(s[k - 1])


def conformalized_quantile_intervals(key, flow, params, y_cal, theta_cal, y_test, *, alpha, n_per=300):
    """CQR on per-instance flow quantiles: score max(q_lo - theta, theta - q_hi), inflate by Q."""
    def raw(y, k):
        draws = np.asarray(flow.sample(params, jnp.repeat(jnp.asarray(y), n_per, axis=0), k)).reshape(-1, n_per)
        return np.quantile(draws, alpha / 2, axis=1), np.quantile(draws, 1 - alpha / 2, axis=1)

    k1, k2 = jax.random.split(key)
    lo_c, hi_c = raw(y_cal, k1)
    th = np.ravel(theta_cal)
    Q = split_conformal_threshold(np.maximum(lo_c - th, th - hi_c), alpha)
    lo_t, hi_t = raw(y_test, k2)
    return {"lower": lo_t - Q, "upper": hi_t + Q, "lower_raw": lo_t, "upper_raw": hi_t, "Q": Q}


def c2st_accuracy(key: Array, samples_p: np.ndarray, samples_q: np.ndarray, *, n_steps: int = 600) -> float:
    """Held-out accuracy of an MLP classifier separating two sample sets (0.5 = indistinguishable)."""
    X = np.concatenate([samples_p, samples_q]).reshape(-1, 1 if samples_p.ndim == 1 else samples_p.shape[1])
    lab = np.concatenate([np.ones(len(samples_p)), np.zeros(len(samples_q))])
    rng = np.random.default_rng(_seed(key))
    perm = rng.permutation(len(X))
    n_test = int(0.3 * len(X))
    te, tr = perm[:n_test], perm[n_test:]
    Xtr, ytr = jnp.asarray(X[tr]), jnp.asarray(lab[tr])

    def loss(params, xb, yb):
        logit = mlp_forward(params, xb)[:, 0]
        return jnp.mean(jax.nn.softplus(logit) - yb * logit)

    def make_batch(_):
        i = rng.integers(0, len(tr), 128)
        return Xtr[i], ytr[i]

    params, _ = _adam(loss, mlp_init(key, X.shape[1], (32, 32), 1), make_batch, n_steps, 1e-3)
    pred = np.asarray(mlp_forward(params, jnp.asarray(X[te]))[:, 0]) > 0.0
    return float(np.mean(pred == (lab[te] == 1.0)))


# ---------------------------------------------------------------------------
# Self-healing bridge: OOD diagnostics, TSNPE refinement, prior shift
# ---------------------------------------------------------------------------


def energy_ood_score(y_obs: float, reference_y: np.ndarray) -> float:
    """Energy distance between the point mass at y_obs and the prior-predictive reference."""
    ref = np.ravel(reference_y)
    pair = np.mean(np.abs(ref[:, None] - ref[None, :])) * len(ref) / (len(ref) - 1)
    return float(2.0 * np.mean(np.abs(y_obs - ref)) - pair)


def npe_nle_consistency(key, flow, flow_params, head, head_params, target: SyntheticTarget, y: float, n: int = 400) -> float:
    """Var_{theta ~ q(.|y)}[log p(theta) + log r(y, theta) - log q(theta | y)]; 0 if both heads are exact."""
    theta, logq = flow.sample_at(flow_params, y, n, key, with_logq=True)
    log_r = head.log_ratio(head_params, theta, jnp.full((n, 1), float(y)))
    return float(jnp.var(target.prior_logpdf_jax(theta) + log_r - logq))


def tsnpe_region(key, flow, params, y_obs: float, n: int = 20_000, eps: float = 1e-3, widen: float = 0.25):
    """Truncation box from the current q(theta | y_obs): central 1-eps interval, widened on both sides."""
    draws = np.asarray(flow.sample_at(params, y_obs, n, key))[:, 0]
    lo, hi = np.quantile(draws, [eps / 2, 1 - eps / 2])
    return float(lo - widen * (hi - lo)), float(hi + widen * (hi - lo))


def tsnpe_refinement_round(key, flow, params, target: SyntheticTarget, y_obs: float, replay, *,
                           n_sims: int = 500, n_steps: int = 300, lr: float = 1e-4, replay_frac: float = 0.5):
    """One truncated-prior round: simulate in the region, fine-tune with prior replay.

    The training theta-marginal is a mixture of the prior and the prior truncated to
    the region, so it is proportional to the prior inside the region; the posterior
    at y_obs (supported in the region) is therefore unchanged by the proposal.
    """
    k_reg, k_sim, k_train = jax.random.split(key, 3)
    lo, hi = tsnpe_region(k_reg, flow, params, y_obs)
    rng = np.random.default_rng(_seed(k_sim))
    theta = target.prior_sample(rng, n_sims, lo, hi)
    y = target.simulate(rng, theta)
    new_params, _ = train_flow_matching(k_train, flow, theta, y, n_steps=n_steps, batch_size=64, lr=lr,
                                        replay=replay, replay_frac=replay_frac, init_params=params)
    return new_params, (lo, hi)


def prior_shift_mcmc(key, flow, flow_params, head, head_params, y_obs: float, log_prior_new: Callable, *,
                     n_chains: int = 2000, n_warmup: int = 50, n_steps: int = 150, step: float = 0.4):
    """Random-walk Metropolis on p_new(theta) r(y_obs, theta), warm-started from q(theta | y_obs).

    No retraining, no new simulations, no likelihood calls.  Returns the final state of each chain.
    """
    k_init, k_run = jax.random.split(key)
    c = jnp.full((n_chains, 1), float(y_obs))

    def log_target(x):
        return log_prior_new(x) + head.log_ratio(head_params, x, c)

    def mh(carry, k):
        x, lp, acc = carry
        k1, k2 = jax.random.split(k)
        prop = x + step * jax.random.normal(k1, x.shape, dtype=jnp.float64)
        lp_p = log_target(prop)
        a = jnp.log(jax.random.uniform(k2, (n_chains,))) < lp_p - lp
        return (jnp.where(a[:, None], prop, x), jnp.where(a, lp_p, lp), acc + a), None

    x0 = flow.sample(flow_params, c, k_init)
    keys = jax.random.split(k_run, n_warmup + n_steps)
    (x, _, acc), _ = jax.lax.scan(mh, (x0, log_target(x0), jnp.zeros(n_chains)), keys)
    return np.asarray(x), float(jnp.mean(acc)) / (n_warmup + n_steps)
