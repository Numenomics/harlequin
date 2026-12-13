"""CAP: Compositional Amortised block Proposals with exact correction.

Proof-of-concept implementation of the mechanism in Numenomics/harlequin#17.

The irreducible factor is a 2-D person-level block theta = (mu, v=log sigma)
under a Gaussian observation model and a Gaussian hierarchical prior.  A tiny
network maps a context (data summary + hyperparameters + factor-type one-hot)
to an *analytically normalised, exactly samplable* Student-t mixture head.
Blocks are corrected against a defensive prior mixture, either by importance
sampling (unbiased evidence + weighted particles) or by Block Conditional SIR
(i-SIR, an MCMC kernel that is uniformly ergodic when weights are bounded).
Neither correction depends on network accuracy, and both compose across any
number of persons because blocks are conditionally independent given phi.

Only ``shared/*`` and already-vendored dependencies are used.  ``import shared``
enables float64 globally, as required by the Harlequin conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln

import shared  # noqa: F401  # Ensures jax_enable_x64=True

LOG_2PI = float(np.log(2.0 * np.pi))
DIM = 2
DF = 5.0
N_COMPONENTS = 3


# ---------------------------------------------------------------------------
# Synthetic hierarchical block model (the irreducible 2-D factor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockConfig:
    """Hyperparameters of one instance of the person-level factor."""

    name: str
    n_obs: int
    mu0: float
    tau_mu: float
    v0: float
    tau_v: float
    factor_type: int = 0  # 0 = training regime, 1 = contaminated / OOD regime
    contamination: float = 0.0  # surrogate for DDM rho: fraction of 3x-sigma trials


TRAIN_CFG = BlockConfig("train", 12, 0.0, 1.0, 0.0, 0.45, 0, 0.0)
SHIFT_CFG = BlockConfig("prior_shift", 12, 1.6, 1.8, -0.7, 0.8, 0, 0.0)
MISSPEC_CFG = BlockConfig("rho_0.5", 12, 0.6, 1.2, 0.4, 0.6, 1, 0.5)


def sufficient_stats(y: np.ndarray | jnp.ndarray) -> tuple[float, float]:
    """Return (sample mean, within-person sum of squares around the mean)."""
    y_np = np.asarray(y, dtype=np.float64)
    ybar = float(np.mean(y_np))
    s_within = float(np.sum((y_np - ybar) ** 2))
    return ybar, s_within


def context(cfg: BlockConfig, y: np.ndarray | jnp.ndarray) -> np.ndarray:
    """Amortizer context: data summary, hyperparameters and factor-type one-hot."""
    ybar, s_within = sufficient_stats(y)
    return np.asarray(
        [
            ybar,
            np.log(max(s_within / max(cfg.n_obs, 1), 1e-6)),
            np.log(float(cfg.n_obs)),
            cfg.mu0,
            np.log(cfg.tau_mu),
            cfg.v0,
            np.log(cfg.tau_v),
            float(cfg.factor_type == 0),
            float(cfg.factor_type == 1),
        ],
        dtype=np.float64,
    )


def simulate_dataset(cfg: BlockConfig, key: jax.Array) -> np.ndarray:
    """Draw y from the generative process (contamination applies to type-1 blocks)."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    v = cfg.v0 + cfg.tau_v * jax.random.normal(k1, ())
    mu = cfg.mu0 + cfg.tau_mu * jax.random.normal(k2, ())
    sigma = jnp.exp(v)
    flips = jax.random.uniform(k3, (cfg.n_obs,)) < cfg.contamination
    sigma_i = jnp.where(flips, 3.0 * sigma, sigma)
    return mu + sigma_i * jax.random.normal(k4, (cfg.n_obs,))


def make_log_joint(
    cfg: BlockConfig, y: np.ndarray | jnp.ndarray
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Exact unnormalised log p(y, theta) for the assumed (Gaussian) model."""
    y_j = jnp.asarray(y, dtype=jnp.float64)
    n = float(cfg.n_obs)
    ybar = jnp.mean(y_j)
    s_within = jnp.sum((y_j - ybar) ** 2)
    log_tau_mu = np.log(cfg.tau_mu)
    log_tau_v = np.log(cfg.tau_v)

    def log_prior(theta: jnp.ndarray) -> jnp.ndarray:
        mu, v = theta[..., 0], theta[..., 1]
        lp_mu = -0.5 * ((mu - cfg.mu0) / cfg.tau_mu) ** 2 - log_tau_mu - 0.5 * LOG_2PI
        lp_v = -0.5 * ((v - cfg.v0) / cfg.tau_v) ** 2 - log_tau_v - 0.5 * LOG_2PI
        return lp_mu + lp_v

    def log_likelihood(theta: jnp.ndarray) -> jnp.ndarray:
        mu, v = theta[..., 0], theta[..., 1]
        s2 = jnp.exp(2.0 * v)
        resid2 = s_within + n * (mu - ybar) ** 2
        return -0.5 * n * (2.0 * v + LOG_2PI) - 0.5 * resid2 / s2

    def log_joint(theta: jnp.ndarray) -> jnp.ndarray:
        return log_likelihood(theta) + log_prior(theta)

    return log_joint


def log_marginal_v(v: jnp.ndarray, cfg: BlockConfig, ybar: float, s_within: float) -> jnp.ndarray:
    """Exact log p(y | v) with mu integrated out analytically."""
    n = float(cfg.n_obs)
    s2 = jnp.exp(2.0 * v)
    post_var = s2 + n * cfg.tau_mu**2
    quad = s_within / s2 + n * (ybar - cfg.mu0) ** 2 / post_var
    return -0.5 * (
        n * LOG_2PI + (n - 1.0) * jnp.log(s2) + jnp.log(post_var) + quad
    )


def _normal_logpdf(x: np.ndarray, loc: float, scale: float) -> np.ndarray:
    return -0.5 * ((x - loc) / scale) ** 2 - np.log(scale) - 0.5 * LOG_2PI


def reference_ground_truth(
    cfg: BlockConfig,
    y: np.ndarray,
    n_draws: int,
    seed: int,
    grid_size: int = 8001,
) -> tuple[np.ndarray, float]:
    """Independent ground truth: 1-D quadrature + exact inverse-CDF and Gaussian conditionals.

    Returns i.i.d. exact posterior draws of (mu, v) and the exact log evidence.
    This path never touches the amortizer or its proposal family.
    """
    ybar, s_within = sufficient_stats(y)
    span = 14.0 * cfg.tau_v
    v_grid = np.linspace(cfg.v0 - span, cfg.v0 + span, grid_size)
    lp = log_marginal_v(jnp.asarray(v_grid), cfg, ybar, s_within)
    lp = np.asarray(lp, dtype=np.float64) + _normal_logpdf(v_grid, cfg.v0, cfg.tau_v)
    lp_max = float(np.max(lp))
    dens = np.exp(lp - lp_max)
    # Trapezoid CDF on the uniform grid.
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(v_grid))])
    cdf /= cdf[-1]
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    raw_integral = float(trapz(dens, v_grid))
    log_z = float(lp_max + np.log(raw_integral))

    rng = np.random.default_rng(seed)
    u = rng.random(n_draws)
    v_draws = np.interp(u, cdf, v_grid)
    s2 = np.exp(2.0 * v_draws)
    prec = 1.0 / cfg.tau_mu**2 + cfg.n_obs / s2
    var = 1.0 / prec
    mean = var * (cfg.mu0 / cfg.tau_mu**2 + cfg.n_obs * ybar / s2)
    mu_draws = mean + np.sqrt(var) * rng.standard_normal(n_draws)
    return np.column_stack([mu_draws, v_draws]), log_z


def likelihood_bound(cfg: BlockConfig, y: np.ndarray) -> float:
    """Analytic L_max >= sup_theta p(y | theta) (density bound for defensive weights)."""
    _, s_within = sufficient_stats(y)
    if s_within <= 0.0:
        return float("inf")
    n = float(cfg.n_obs)
    return float(
        np.exp(-0.5 * n * LOG_2PI) * np.exp(-0.5 * n) * (s_within / n) ** (-0.5 * n)
    )


# ---------------------------------------------------------------------------
# Exact-density proposal heads
# ---------------------------------------------------------------------------


def _log_student_t_components(theta: jnp.ndarray, loc: jnp.ndarray, log_scale: jnp.ndarray) -> jnp.ndarray:
    """Log pdf of each diagonal Student-t component; theta (...,2), loc (K,2)."""
    z = (theta[..., None, :] - loc[None, ...]) / jnp.exp(log_scale)[None, ...]
    quad = jnp.sum(z**2, axis=-1)
    return (
        gammaln(0.5 * (DF + DIM))
        - gammaln(0.5 * DF)
        - 0.5 * DIM * np.log(DF * np.pi)
        - jnp.sum(log_scale, axis=-1)[None, :]
        - 0.5 * (DF + DIM) * jnp.log1p(quad / DF)
    )


class AmortizedHead:
    """Context-conditioned Student-t mixture with exact log density and exact sampler."""

    def __init__(self, params: dict[str, jnp.ndarray]) -> None:
        self.params = params  # loc (ctx,K,2), log_scale (ctx,K,2), logit (ctx,K)

    def log_prob(self, theta: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        p = self.params
        lp = _log_student_t_components(theta, p["loc"][idx], p["log_scale"][idx])
        return jax.scipy.special.logsumexp(
            jax.nn.log_softmax(p["logit"][idx]) + lp, axis=-1
        )

    def sample(self, key: jax.Array, idx: int | jnp.ndarray, n: int) -> jnp.ndarray:
        p = self.params
        k1, k2, k3 = jax.random.split(key, 3)
        logits = p["logit"][idx]
        comp = jax.random.categorical(k1, logits, shape=(n,))
        loc = p["loc"][idx][comp]
        scale = jnp.exp(p["log_scale"][idx][comp])
        z = jax.random.normal(k2, (n, DIM))
        u = 2.0 * jax.random.gamma(k3, 0.5 * DF, shape=(n, 1))
        return loc + scale * z / jnp.sqrt(u / DF)


class LaplaceTHead:
    """Single full-covariance Student-t at the mode (the named Laplace-t baseline)."""

    def __init__(self, loc: jnp.ndarray, chol: jnp.ndarray) -> None:
        self.loc = jnp.asarray(loc, dtype=jnp.float64)
        self.chol = jnp.asarray(chol, dtype=jnp.float64)

    @classmethod
    def fit(cls, log_joint: Callable[[jnp.ndarray], jnp.ndarray], init: jnp.ndarray) -> "LaplaceTHead":
        """Bounded L-BFGS mode + exact Hessian precision (robust across datasets)."""
        from jax import hessian, jit
        from scipy import optimize

        log_joint_jit = jit(log_joint)
        hess_fn = jit(hessian(lambda t: -log_joint(t)))
        f_np = lambda x: -float(log_joint_jit(jnp.asarray(x, dtype=jnp.float64)))
        res = optimize.minimize(
            f_np,
            np.asarray(init, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(None, None), (-4.0, 4.0)],
            options={"maxiter": 200, "ftol": 1e-12},
        )
        x = jnp.asarray(res.x, dtype=jnp.float64)
        h = np.asarray(hess_fn(x), dtype=np.float64)
        # Hessian of -log p is the posterior precision; regularise if needed.
        for eps in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
            h_try = h + eps * np.eye(2)
            if np.all(np.linalg.eigvalsh(h_try) > 0):
                cov = np.linalg.inv(h_try)
                return cls(x, jnp.asarray(np.linalg.cholesky(cov), dtype=jnp.float64))
        raise ValueError("Laplace-t fit: posterior precision is not positive definite")

    def log_prob(self, theta: jnp.ndarray) -> jnp.ndarray:
        z = solve_triangular(self.chol, (theta - self.loc).T, lower=True).T
        quad = jnp.sum(z**2, axis=-1)
        log_sqrt_det = jnp.sum(jnp.log(jnp.diag(self.chol)))
        return (
            gammaln(0.5 * (DF + DIM))
            - gammaln(0.5 * DF)
            - 0.5 * DIM * np.log(DF * np.pi)
            - log_sqrt_det
            - 0.5 * (DF + DIM) * jnp.log1p(quad / DF)
        )

    def sample(self, key: jax.Array, n: int) -> jnp.ndarray:
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (n, DIM))
        u = 2.0 * jax.random.gamma(k2, 0.5 * DF, shape=(n, 1))
        return self.loc + (z @ self.chol.T) / jnp.sqrt(u / DF)


class DefensiveMixture:
    """q_def = (1-lambda) q_psi + lambda * prior, with exact density and sampler."""

    def __init__(
        self,
        head: AmortizedHead | LaplaceTHead,
        idx: int | jnp.ndarray | None,
        cfg: BlockConfig,
        lam: float,
    ) -> None:
        self.head = head
        self.idx = idx
        self.cfg = cfg
        self.lam = float(lam)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        c = self.cfg
        mu, v = theta[..., 0], theta[..., 1]
        return (
            -0.5 * ((mu - c.mu0) / c.tau_mu) ** 2
            - np.log(c.tau_mu)
            - 0.5 * LOG_2PI
            - 0.5 * ((v - c.v0) / c.tau_v) ** 2
            - np.log(c.tau_v)
            - 0.5 * LOG_2PI
        )

    def log_prob(self, theta: jnp.ndarray) -> jnp.ndarray:
        log_q = (
            self.head.log_prob(theta) if self.idx is None else self.head.log_prob(theta, self.idx)
        )
        return jnp.logaddexp(
            np.log(1.0 - self.lam) + log_q, np.log(self.lam) + self.log_prior(theta)
        )

    def sample(self, key: jax.Array, n: int) -> jnp.ndarray:
        k0, k1, k2, k3 = jax.random.split(key, 4)
        use_prior = jax.random.uniform(k0, (n, 1)) < self.lam
        if self.idx is None:
            from_head = self.head.sample(k1, n)
        else:
            from_head = self.head.sample(k1, self.idx, n)
        c = self.cfg
        prior = jnp.column_stack(
            [
                c.mu0 + c.tau_mu * jax.random.normal(k2, (n,)),
                c.v0 + c.tau_v * jax.random.normal(k3, (n,)),
            ]
        )
        return jnp.where(use_prior, prior, from_head)


# ---------------------------------------------------------------------------
# Amortizer network and training (the sampler-cost / chi^2 objective)
# ---------------------------------------------------------------------------


def _decode_head(ctx: jnp.ndarray, p: dict[str, jnp.ndarray], K: int) -> dict[str, jnp.ndarray]:
    """MLP residual + data-driven base: a well-scaled Student-t mixture head.

    The skip term uses the sufficient statistics in ``ctx`` so that an
    untrained network already sits near the data-driven mode; training then
    learns the correction.  This makes the chi^2 objective well-conditioned.
    """
    h = jnp.tanh(ctx @ p["w1"] + p["b1"])
    h = jnp.tanh(h @ p["w2"] + p["b2"])
    raw = h @ p["w3"] + p["b3"]
    loc_raw = raw[..., : K * DIM].reshape(-1, K, DIM)
    scale_raw = raw[..., K * DIM : 2 * K * DIM].reshape(-1, K, DIM)
    logit = raw[..., 2 * K * DIM : 2 * K * DIM + K].reshape(-1, K)
    base_loc = jnp.stack([ctx[..., 0], 0.5 * ctx[..., 1]], axis=-1)
    # Data-driven scales: se(mu) ~ residual_sd / sqrt(n); scale(v) ~ tau_v / 2.
    base_scale = jnp.stack(
        [0.5 * ctx[..., 1] - 0.5 * ctx[..., 2] - 0.2, ctx[..., 6] - 0.7], axis=-1
    )
    return {
        "loc": base_loc[..., None, :] + 0.6 * loc_raw,
        "log_scale": base_scale[..., None, :]
        + jnp.clip(scale_raw, -1.5, 1.5) * 0.6,
        "logit": logit - np.log(K),
    }


@lru_cache(maxsize=8)
def _cached_chi2_grad(K: int):
    """One compiled gradient of log E_pi[pi / q_psi], reused across datasets."""
    return jax.jit(
        jax.grad(
            lambda p, ctx, theta, log_pi: Amortizer._chi2_loss(p, ctx, theta, log_pi, K)
        )
    )


@dataclass
class Amortizer:
    """Tiny MLP: context -> exact Student-t mixture head parameters."""

    params: dict[str, jnp.ndarray]
    opt_state: optax.OptState
    tx: optax.GradientTransformation
    n_comp: int = N_COMPONENTS

    @classmethod
    def new(cls, key: jax.Array, n_ctx: int = 9, lr: float = 3e-3) -> "Amortizer":
        k1, k2, k3 = jax.random.split(key, 3)
        w1 = 0.25 * jax.random.normal(k1, (n_ctx, 32))
        b1 = jnp.zeros((32,))
        w2 = 0.2 * jax.random.normal(k2, (32, 32))
        b2 = jnp.zeros((32,))
        out_dim = N_COMPONENTS * (2 * DIM + 1)
        w3 = 0.1 * jax.random.normal(k3, (32, out_dim))
        b3 = jnp.zeros((out_dim,))
        raw = {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}
        tx = optax.adam(lr)
        return cls(params=raw, opt_state=tx.init(raw), tx=tx)

    def head_params(self, ctx: jnp.ndarray) -> dict[str, jnp.ndarray]:
        return _decode_head(ctx, self.params, self.n_comp)

    def head(self, ctx: np.ndarray | jnp.ndarray) -> AmortizedHead:
        ctx_j = jnp.atleast_2d(jnp.asarray(ctx, dtype=jnp.float64))
        return AmortizedHead(self.head_params(ctx_j))

    def copy(self) -> "Amortizer":
        return Amortizer(
            params=jax.tree.map(lambda x: jnp.array(x), self.params),
            opt_state=self.tx.init(self.params),
            tx=self.tx,
        )

    @staticmethod
    def _chi2_loss(
        params: dict[str, jnp.ndarray],
        ctx: jnp.ndarray,
        theta: jnp.ndarray,
        log_pi: jnp.ndarray,
        K: int,
    ) -> jnp.ndarray:
        """log E_pi[pi / q_psi] estimated on exact draws from pi.

        A reparameterised MC estimate of E_q[(p/q)^2] is severely
        downward-biased under heavy tails and can be gamed by broadening the
        head.  Evaluating pi/q on exact target draws is unbiased and has the
        correct minimiser q_psi = pi.
        """
        dec = _decode_head(ctx, params, K)
        lp = _log_student_t_components(theta, dec["loc"], dec["log_scale"])
        log_q = jax.scipy.special.logsumexp(
            jax.nn.log_softmax(dec["logit"]) + lp, axis=-1
        )
        return jax.scipy.special.logsumexp(log_pi - log_q) - np.log(theta.shape[0])

    def train_step(
        self,
        cfg: BlockConfig,
        y: np.ndarray,
        key: jax.Array,
        n_draws: int = 256,
    ) -> float:
        """One step of the sampler-cost objective on a simulated dataset.

        The defensive mixture is applied at inference time, not in the training
        objective, so the minimiser stays q_psi = pi.
        """
        theta_pi, _ = reference_ground_truth(
            cfg, y, n_draws, seed=int(jax.random.randint(key, (), 0, 2**31 - 1))
        )
        log_joint = make_log_joint(cfg, y)
        log_pi = np.asarray(jax.vmap(log_joint)(jnp.asarray(theta_pi)), dtype=np.float64)
        ctx = jnp.asarray(context(cfg, y), dtype=jnp.float64)
        grads = _cached_chi2_grad(self.n_comp)(
            self.params, ctx, jnp.asarray(theta_pi), jnp.asarray(log_pi)
        )
        updates, self.opt_state = self.tx.update(grads, self.opt_state, self.params)
        self.params = optax.apply_updates(self.params, updates)
        return float(
            self._chi2_loss(
                self.params, ctx, jnp.asarray(theta_pi), jnp.asarray(log_pi), self.n_comp
            )
        )

    def distill_step(
        self,
        contexts: list[np.ndarray],
        draws: list[np.ndarray],
        n_steps: int = 1,
    ) -> None:
        """Maximum-likelihood distillation of exact posterior draws back into q_psi."""
        ctx = np.repeat(
            np.stack(contexts), [len(d) for d in draws], axis=0
        )
        ctx = jnp.asarray(ctx, dtype=jnp.float64)
        th = jnp.asarray(np.concatenate(draws), dtype=jnp.float64)

        def loss(p: dict[str, jnp.ndarray]) -> jnp.ndarray:
            dec = _decode_head(ctx, p, self.n_comp)
            loc, log_scale, logit = dec["loc"], dec["log_scale"], dec["logit"]
            lp = _log_student_t_components(th, loc, log_scale)  # (N, K)
            log_q = jax.scipy.special.logsumexp(jax.nn.log_softmax(logit) + lp, axis=-1)
            return -jnp.mean(log_q)

        grad_fn = jax.jit(jax.grad(loss))
        for _ in range(n_steps):
            grads = grad_fn(self.params)
            updates, self.opt_state = self.tx.update(grads, self.opt_state, self.params)
            self.params = optax.apply_updates(self.params, updates)


# ---------------------------------------------------------------------------
# Exact correction: importance sampling / Block Conditional SIR
# ---------------------------------------------------------------------------


def sir_block(
    log_joint: Callable[[jnp.ndarray], jnp.ndarray],
    proposal: DefensiveMixture,
    key: jax.Array,
    n: int,
    log_z_true: float,
) -> dict[str, float | np.ndarray]:
    """One block's IS correction: unbiased log Z, chi^2 and resampled draws."""
    k_draw, k_resample = jax.random.split(key)
    theta = proposal.sample(k_draw, n)
    lw = np.asarray(jax.vmap(log_joint)(theta) - proposal.log_prob(theta), dtype=np.float64)
    m = float(np.max(lw))
    w = np.exp(lw - m)
    log_z = float(m + np.log(np.mean(w)))
    chi2 = float(np.mean(w**2) / np.mean(w) ** 2 - 1.0)
    idx = np.random.default_rng(int(jax.random.randint(k_resample, (), 0, 2**31 - 1))).choice(
        n, size=min(n, 1000), replace=True, p=w / np.sum(w)
    )
    return {
        "theta": np.asarray(theta, dtype=np.float64)[idx],
        "log_w": lw,
        "log_z": log_z,
        "log_z_err": log_z - log_z_true,
        "chi2": chi2,
    }


def k_star(chi2: float) -> int:
    """Particle count from the cost law: K* = ceil(2 (1 + chi2)) (ESS ~ K/(1+chi2) >= 2)."""
    return max(2, int(np.ceil(2.0 * (1.0 + chi2))))


def isir_minorisation(n_particles: int, w_bar: float) -> float:
    """Doeblin constant of i-SIR with sup_theta pi/q <= w_bar (Andrieu, Lee & Vihola 2018).

    P(theta, .) >= eps * pi(.) with eps = (K-1) / (2 w_bar + K - 2), hence
    ||P^n(theta, .) - pi||_TV <= (1 - eps)^n from any start.
    """
    return float((n_particles - 1) / (2.0 * w_bar + n_particles - 2))


def conditional_sir_chain(
    log_joint: Callable[[jnp.ndarray], jnp.ndarray],
    proposal: DefensiveMixture,
    key: jax.Array,
    theta0: jnp.ndarray,
    n_particles: int,
    n_iter: int,
) -> tuple[np.ndarray, float]:
    """Block Conditional SIR (i-SIR): keep the current state as particle 0, draw
    K-1 fresh particles from q_def, and move to particle j with probability
    proportional to w_j = p/q_def.  The kernel leaves pi invariant for any q_def.

    Returns the (n_iter, 2) chain and the fraction of iterations that moved.
    """

    def step(theta: jnp.ndarray, k: jax.Array) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        k_prop, k_pick = jax.random.split(k)
        cand = jnp.concatenate([theta[None, :], proposal.sample(k_prop, n_particles - 1)], axis=0)
        lw = jax.vmap(log_joint)(cand) - proposal.log_prob(cand)
        j = jax.random.categorical(k_pick, lw)
        return cand[j], (cand[j], j != 0)

    _, (chain, moved) = jax.lax.scan(step, jnp.asarray(theta0), jax.random.split(key, n_iter))
    return np.asarray(chain, dtype=np.float64), float(np.mean(np.asarray(moved)))


def block_csir(
    log_joints: list[Callable[[jnp.ndarray], jnp.ndarray]],
    proposals: list[DefensiveMixture],
    key: jax.Array,
    n_particles: list[int],
    n_iter: int,
) -> tuple[np.ndarray, list[float]]:
    """Block Conditional SIR within Gibbs over persons given phi.

    Blocks are conditionally independent given phi, so a Gibbs sweep factorises
    into one i-SIR update per block; each block keeps its own K*.  Returns the
    joint chain (n_iter, 2N) and per-block move rates.
    """
    chains, rates = [], []
    for i, (lj, prop, k) in enumerate(zip(log_joints, proposals, n_particles)):
        k_init, k_run = jax.random.split(jax.random.fold_in(key, i))
        chain, rate = conditional_sir_chain(lj, prop, k_run, prop.sample(k_init, 1)[0], k, n_iter)
        chains.append(chain)
        rates.append(rate)
    return np.concatenate(chains, axis=1), rates


def compose_blocks(
    log_joins: list[Callable[[jnp.ndarray], jnp.ndarray]],
    proposals: list[DefensiveMixture],
    keys: list[jax.Array],
    n_per_block: int,
    log_zs_true: list[float],
) -> dict[str, float | np.ndarray]:
    """Exact composition: independent per-block SIR (factorises across persons)."""
    results = [sir_block(lj, prop, k, n_per_block, lz) for lj, prop, k, lz in zip(log_joins, proposals, keys, log_zs_true)]
    # Joint draw: stack per-block resampled theta_i -> (n_draw, 2N).
    draws = np.stack([r["theta"] for r in results], axis=1).reshape(len(results[0]["theta"]), -1)
    log_z = float(sum(float(r["log_z"]) for r in results))
    return {
        "draws": draws,
        "log_z": log_z,
        "log_z_err": log_z - float(np.sum(log_zs_true)),
        "chi2": float(np.mean([float(r["chi2"]) for r in results])),
        "chi2_blocks": [float(r["chi2"]) for r in results],
    }


__all__ = [
    "BlockConfig",
    "TRAIN_CFG",
    "SHIFT_CFG",
    "MISSPEC_CFG",
    "DIM",
    "DF",
    "N_COMPONENTS",
    "sufficient_stats",
    "context",
    "simulate_dataset",
    "make_log_joint",
    "log_marginal_v",
    "reference_ground_truth",
    "likelihood_bound",
    "AmortizedHead",
    "LaplaceTHead",
    "DefensiveMixture",
    "Amortizer",
    "sir_block",
    "compose_blocks",
    "k_star",
    "isir_minorisation",
    "conditional_sir_chain",
    "block_csir",
]
