"""Extended-space Feynman-Dirichlet t-PoE score-matched proposal & tempered bridge.

Proof of concept for Numenomics/harlequin issue #23 (Proposal N5).

Core mechanism (arXiv:2510.21598, "Fisher meets Feynman"):

Let t_nu(theta; mu_k, Sigma_k) be a d-dimensional Student-t density and let

    q_poe(theta) = prod_k t_nu(theta; mu_k, Sigma_k)**w_k,   w_k >= 0, sum_k w_k = 1.

Write c_nu = Gamma((nu+d)/2) / (Gamma(nu/2) (nu pi)^(d/2)), P_k = Sigma_k^{-1},
A_k(theta) = 1 + (theta-mu_k)' P_k (theta-mu_k) / nu, and p_k = w_k * (nu+d)/2,
P = sum_k p_k = (nu+d)/2.  Then

    q_poe(theta) = prod_k (c_nu |Sigma_k|^{-1/2}) * prod_k A_k(theta)^{-p_k}.

The Feynman parametrisation identity

    prod_k A_k^{-p_k} = E_{alpha ~ Dir(p)} [ (sum_k alpha_k A_k(theta))^{-P} ]

turns the intractable marginal into an exactly normalised joint over the
extended space (theta, alpha) in R^d x Delta^{K-1}.  With

    Lambda_a = sum_k alpha_k P_k,
    h_a      = sum_k alpha_k P_k mu_k,
    m_a      = Lambda_a^{-1} h_a,
    c_a      = sum_k alpha_k mu_k' P_k mu_k - h_a' m_a  >= 0,
    Sigma_a  = (1 + c_a/nu) Lambda_a^{-1},

we get sum_k alpha_k A_k = (1+c_a/nu) [1 + (theta-m_a)' Sigma_a^{-1}
(theta-m_a)/nu], hence

    q_poe(theta) = E_{alpha ~ Dir(p)} [ g(alpha) * t_nu(theta; m_a, Sigma_a) ],

    g(alpha) = prod_k |Sigma_k|^{w_k/2} / ( |Lambda_a|^{1/2} (1+c_a/nu)^{nu/2} ).

Define the *base* r(alpha,theta) = Dir(alpha; p) * t_nu(theta; m_a, Sigma_a).
It is exactly normalised and exactly samplable.  The lifted unnormalised joint
j(alpha,theta) = g(alpha) r(alpha,theta) has theta-marginal exactly q_poe, so
the first incremental (Feynman) weight is j/r = g(alpha) -- closed form, no
Z_poe required.  The second rung uses only the closed-form unnormalised PoE
density of the target ratio pi_tilde(theta)/q_poe(theta).  The product of the
two weights gives an exactly unbiased Z estimate even though Z_poe itself is
intractable, and weighted draws are asymptotically exact posterior draws.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

import shared  # noqa: F401  # Ensures jax_enable_x64=True

LogProbFn = Callable[[jax.Array], jax.Array]

_D = 1e-8


# ---------------------------------------------------------------------------
# The structured t-PoE
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TPoe:
    """Weighted product of multivariate-t experts with diagonal + shared rank-1 precision.

    Precision of expert k is P_k = diag(tau_k) + u u'.  The rank-1 part is shared
    across experts (a diagonal + low-rank structure); set u = 0 for a purely
    diagonal PoE.  All scale determinants and lifts use the Woodbury identity.
    """

    mu: jnp.ndarray  # (K, d)
    tau: jnp.ndarray  # (K, d), positive diagonal precisions
    u: jnp.ndarray  # (d,), shared low-rank precision direction
    w: jnp.ndarray  # (K,), non-negative, sums to 1
    nu: float

    @property
    def K(self) -> int:
        return int(self.mu.shape[0])

    @property
    def d(self) -> int:
        return int(self.mu.shape[1])

    @property
    def dof(self) -> float:
        return 0.5 * (self.nu + self.d)

    def with_weights(self, w: np.ndarray | jnp.ndarray) -> "TPoe":
        w_np = np.asarray(w, dtype=np.float64)
        w_np = np.clip(w_np, 1e-8, None)
        w_np = w_np / w_np.sum()
        return TPoe(self.mu, self.tau, self.u, jnp.asarray(w_np), self.nu)

    # -- expert normalising constants ----------------------------------------

    def log_absdet_precision(self) -> jnp.ndarray:
        """log |P_k| for every expert (matrix determinant lemma)."""
        tau_inv = 1.0 / self.tau
        return jnp.sum(jnp.log(self.tau), axis=1) + jnp.log1p(
            jnp.sum(self.u[None, :] ** 2 * tau_inv, axis=1)
        )

    def log_c_nu(self) -> float:
        return float(
            gammaln(0.5 * (self.nu + self.d))
            - gammaln(0.5 * self.nu)
            - 0.5 * self.d * np.log(self.nu * np.pi)
        )

    def log_q(self, theta: jax.Array) -> jax.Array:
        """log q_poe(theta) for one point or a batch (last axis is dimension)."""
        theta = jnp.asarray(theta)
        single = theta.ndim == 1
        if single:
            theta = theta[None, :]
        diff = theta[..., None, :] - self.mu[None, ...]  # (..., K, d)
        diag_part = jnp.sum(self.tau[None, ...] * diff**2, axis=-1)
        lr_part = jnp.sum(diff * self.u[None, None, :], axis=-1) ** 2
        delta = diag_part + lr_part
        log_t = (
            self.log_c_nu()
            + 0.5 * self.log_absdet_precision()[None, :]
            - self.dof * jnp.log1p(delta / self.nu)
        )
        out = jnp.sum(self.w[None, :] * log_t, axis=-1)
        return out[0] if single else out

    # -- extended-space lift -------------------------------------------------

    @dataclass(frozen=True)
    class Lift:
        m: jnp.ndarray  # (n, d)
        scale: jnp.ndarray  # (n,)  sqrt(1+c_a/nu)
        log_det_lam: jnp.ndarray  # (n,)
        log_g: jnp.ndarray  # (n,), Feynman weight j/r in log space
        c: jnp.ndarray  # (n,)
        lam: jnp.ndarray  # (n, d, d)

    def lift(self, alpha: jax.Array) -> "TPoe.Lift":
        """Compute (m_a, Sigma_a, log g(a)) for a batch of simplex points."""
        alpha = jnp.asarray(alpha)
        # Diagonal part of Lambda_a and the linear term h_a.
        diag_lam = alpha @ self.tau  # (n, d)
        u_mu = self.u @ self.mu.T  # (K,)
        h = alpha @ (self.tau * self.mu) + (alpha @ u_mu)[:, None] * self.u[None, :]
        q_scalar = alpha @ (jnp.sum(self.tau * self.mu**2, axis=1) + u_mu**2)

        # Woodbury inverse of Lambda_a = diag(diag_lam) + u u'.
        diag_inv_u = self.u[None, :] / diag_lam
        m_w = 1.0 + jnp.sum(diag_inv_u * self.u[None, :], axis=1)
        d_inv_h = h / diag_lam
        m = d_inv_h - ((jnp.sum(d_inv_h * self.u[None, :], axis=1) / m_w)[:, None]) * diag_inv_u

        c = jnp.maximum(q_scalar - jnp.sum(m * h, axis=1), 0.0)
        log_det_lam = jnp.sum(jnp.log(diag_lam), axis=1) + jnp.log(m_w)

        log_g = (
            0.5 * jnp.sum(self.w * self.log_absdet_precision())  # = -0.5 sum_k w_k log|Sigma_k|
            - 0.5 * log_det_lam
            - 0.5 * self.nu * jnp.log1p(c / self.nu)
        )

        # Full Lambda_a for the t-density / Cholesky sampling.
        eye = jnp.eye(self.d)[None, :, :]
        lam = jnp.zeros((alpha.shape[0], self.d, self.d), dtype=alpha.dtype)
        lam = lam + jnp.where(eye != 0.0, diag_lam[:, :, None], 0.0)
        uu = self.u[None, :, None] * self.u[None, None, :]  # (1, d, d)
        lam = lam + uu

        return TPoe.Lift(m=m, scale=jnp.sqrt(1.0 + c / self.nu), log_det_lam=log_det_lam, log_g=log_g, c=c, lam=lam)

    def log_t_component(self, lift: "TPoe.Lift", theta: jax.Array) -> jax.Array:
        """log t_nu(theta_i; m_i, Sigma_i) for theta (n,d) and a lifted batch."""
        diff = theta - lift.m
        delta = jnp.einsum("ni,nij,nj->n", diff, lift.lam, diff) / (lift.scale**2)
        log_det_sig = 2.0 * self.d * jnp.log(lift.scale) - lift.log_det_lam
        return self.log_c_nu() - 0.5 * log_det_sig - self.dof * jnp.log1p(delta / self.nu)

    def sample_lift(
        self, key: jax.Array, n: int
    ) -> tuple[jnp.ndarray, jnp.ndarray, "TPoe.Lift"]:
        """Draw (alpha, theta) exactly from the normalised base r(alpha,theta)."""
        k1, k2, k3 = jax.random.split(key, 3)
        p = self.w * self.dof
        alpha = jax.random.dirichlet(k1, p, shape=(n,))
        lift = self.lift(alpha)
        z = jax.random.normal(k2, (n, self.d), dtype=jnp.float64)
        # Gamma(nu/2, rate=1/2) == chi^2_nu.
        chi = 2.0 * jax.random.gamma(k3, 0.5 * self.nu, shape=(n, 1))
        L = jnp.linalg.cholesky(lift.lam + _D * jnp.eye(self.d)[None, :, :])
        z_solved = jnp.linalg.solve(jnp.swapaxes(L, -1, -2), z[..., None])[..., 0]
        theta = lift.m + lift.scale[:, None] * z_solved / jnp.sqrt(chi / self.nu)
        return alpha, theta, lift


# ---------------------------------------------------------------------------
# Fitting: weighted k-means init + score-matching refinement
# ---------------------------------------------------------------------------


def _kmeans_init(pilot: np.ndarray, K: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(pilot)
    # k-means++ style spread.
    centers = [pilot[rng.integers(n)]]
    for _ in range(1, K):
        dist2 = np.min(((pilot[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        probs = dist2 / max(dist2.sum(), 1e-12)
        centers.append(pilot[rng.choice(n, p=probs)])
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(25):
        d2 = ((pilot[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(axis=1)
        for k in range(K):
            pts = pilot[labels == k]
            if len(pts):
                centers[k] = pts.mean(axis=0)
    w = np.array([np.mean(labels == k) for k in range(K)], dtype=np.float64)
    return centers, labels, w


def fit_t_poe(
    pilot: np.ndarray,
    target_grad: LogProbFn | None = None,
    K: int = 4,
    nu: float = 5.0,
    low_rank: bool = True,
    w_min: float = 0.04,
    ref_steps: int = 6,
    step_size: float = 0.08,
    seed: int = 0,
) -> TPoe:
    """Fit a diagonal + rank-1 t-PoE from pilot draws.

    Weighted k-means supplies locations, cluster masses and diagonal precisions;
    a shared rank-1 direction is taken from the pooled residual covariance.
    If ``target_grad`` is supplied, a few score-matching gradient steps refine
    the expert locations using the target's own gradients (zero density calls
    beyond the pilot gradient evaluations).
    """
    pilot = np.asarray(pilot, dtype=np.float64)
    dim = pilot.shape[1]
    centers, labels, w = _kmeans_init(pilot, K, seed)
    w = np.clip(w, w_min, None)
    w = w / w.sum()

    tau = np.empty((K, dim), dtype=np.float64)
    pooled = np.zeros((dim, dim), dtype=np.float64)
    for k in range(K):
        pts = pilot[labels == k]
        if len(pts) < 3:
            pts = pilot
        cov = np.cov(pts, rowvar=False)
        cov = np.atleast_2d(cov)
        var = np.maximum(np.diag(cov), 1e-3)
        tau[k] = 1.0 / var
        resid = pts - pts.mean(axis=0)
        pooled += resid.T @ resid / max(len(pts), 1)
    pooled /= K

    u_vec = np.zeros(dim, dtype=np.float64)
    if low_rank and dim >= 2:
        vals, vecs = np.linalg.eigh(pooled)
        eig = max(vals[-1] - np.median(vals), 0.0)
        # Modest rank-1 strength: captures leading correlation without overfitting.
        strength = np.sqrt(eig) / (1.0 + np.sqrt(eig))
        u_vec = strength * vecs[:, -1]

    mu_j = jnp.asarray(centers)
    if target_grad is not None and ref_steps > 0:
        grads = np.asarray(
            [np.asarray(target_grad(jnp.asarray(x)), dtype=np.float64) for x in pilot]
        )
        mu_j = _score_refine(mu_j, jnp.asarray(1.0 / tau), jnp.asarray(u_vec), jnp.asarray(w), jnp.asarray(pilot), jnp.asarray(grads), nu, ref_steps, step_size)
        centers = np.asarray(mu_j, dtype=np.float64)

    return TPoe(mu=mu_j, tau=jnp.asarray(tau), u=jnp.asarray(u_vec), w=jnp.asarray(w), nu=float(nu))


def _score_poe(
    mu: jax.Array, tau: jax.Array, u: jax.Array, w: jax.Array, theta: jax.Array, nu: float
) -> jax.Array:
    """Score of the t-PoE with fixed precisions, differentiated wrt mu."""
    diff = theta[None, :, :] - mu[:, None, :]  # (K, n, d)
    diag = jnp.sum(tau[:, None, :] * diff**2, axis=-1)
    lr = jnp.sum(diff * u[None, None, :], axis=-1) ** 2
    delta = diag + lr
    pref = -(nu + theta.shape[-1]) / (nu + delta)
    pmu = tau[:, None, :] * diff + u[None, None, :] * jnp.sum(diff * u[None, None, :], axis=-1)[..., None]
    return jnp.sum(w[:, None, None] * pref[..., None] * pmu, axis=0)


def _score_refine(
    mu: jax.Array,
    tau_inv: jax.Array,
    u: jax.Array,
    w: jax.Array,
    pilot: jax.Array,
    grads: jax.Array,
    nu: float,
    steps: int,
    step_size: float,
) -> jax.Array:
    def loss(m: jax.Array) -> jax.Array:
        s_poe = _score_poe(m, tau_inv, u, w, pilot, nu)
        return jnp.mean(jnp.sum((s_poe - grads) ** 2, axis=-1))

    grad_fn = jax.jit(jax.grad(loss))
    cur = mu
    for _ in range(steps):
        g = grad_fn(cur)
        g = jnp.clip(g, -5.0, 5.0)
        cur = cur - step_size * g
    return cur


# ---------------------------------------------------------------------------
# The two-rung bridge and the frozen finite-simplex comparator
# ---------------------------------------------------------------------------


def bridge_run(
    key: jax.Array,
    poe: TPoe,
    log_pi: LogProbFn,
    n: int,
    metered: object | None = None,
) -> dict[str, jnp.ndarray]:
    """Sample r -> j -> pi via the exact Feynman weight and PoE ratio."""
    alpha, theta, lift = poe.sample_lift(key, n)
    log_w1 = lift.log_g  # rung 1: j/r
    log_q = poe.log_q(theta)  # closed-form unnormalised PoE marginal of j
    if metered is not None:
        log_pi_vals = jnp.asarray([metered.log_prob(jnp.asarray(x)) for x in np.asarray(theta)])
    else:
        log_pi_vals = jax.vmap(log_pi)(theta)
    log_w2 = log_pi_vals - log_q  # rung 2
    log_w = log_w1 + log_w2
    log_z = jax.scipy.special.logsumexp(log_w) - np.log(n)
    return {"alpha": alpha, "theta": theta, "log_w1": log_w1, "log_w2": log_w2, "log_w": log_w, "log_z": log_z}


def frozen_simplex_bank(poe: TPoe, key: jax.Array, n_bank: int = 64) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Freeze a pilot bank of simplex points with positive Feynman weights."""
    p = poe.w * poe.dof
    bank = jax.random.dirichlet(key, p, shape=(n_bank,))
    log_rho = poe.lift(bank).log_g
    log_rho = log_rho - jax.scipy.special.logsumexp(log_rho)
    return bank, log_rho


def frozen_simplex_run(
    key: jax.Array,
    poe: TPoe,
    bank: jnp.ndarray,
    log_rho: jnp.ndarray,
    log_pi: LogProbFn,
    n: int,
    metered: object | None = None,
) -> dict[str, jnp.ndarray]:
    """Direct closed-form marginal mixture of conditional t densities (control)."""
    k1, k2, k3 = jax.random.split(key, 3)
    idx = jax.random.categorical(k1, log_rho, shape=(n,))
    alpha = bank[idx]
    lift = poe.lift(alpha)
    z = jax.random.normal(k2, (n, poe.d), dtype=jnp.float64)
    chi = 2.0 * jax.random.gamma(k3, 0.5 * poe.nu, shape=(n, 1))
    L = jnp.linalg.cholesky(lift.lam + _D * jnp.eye(poe.d)[None, :, :])
    z_solved = jnp.linalg.solve(jnp.swapaxes(L, -1, -2), z[..., None])[..., 0]
    theta = lift.m + lift.scale[:, None] * z_solved / jnp.sqrt(chi / poe.nu)

    # Mixture density: log q_fs(theta) = logsumexp_m [log rho_m + log t_m(theta)].
    log_rho_b = log_rho[None, :]
    # Evaluate every bank component at every drawn theta with a batched helper.
    log_comp = _bank_log_t(poe, bank, theta)
    log_q_fs = jax.scipy.special.logsumexp(log_rho_b + log_comp, axis=1)

    if metered is not None:
        log_pi_vals = jnp.asarray([metered.log_prob(jnp.asarray(x)) for x in np.asarray(theta)])
    else:
        log_pi_vals = jax.vmap(log_pi)(theta)
    log_w = log_pi_vals - log_q_fs
    log_z = jax.scipy.special.logsumexp(log_w) - np.log(n)
    return {"theta": theta, "log_w": log_w, "log_z": log_z}


def _bank_log_t(poe: TPoe, bank: jnp.ndarray, theta: jnp.ndarray) -> jax.Array:
    """log t_nu(theta; m_alpha, Sigma_alpha) for bank components x theta."""
    lift = poe.lift(bank)  # (M, ...)
    diff = theta[:, None, :] - lift.m[None, :, :]  # (n, M, d)
    delta = jnp.einsum("nmi,mij,nmj->nm", diff, lift.lam, diff) / (lift.scale[None, :] ** 2)
    log_det_sig = 2.0 * poe.d * jnp.log(lift.scale) - lift.log_det_lam
    return poe.log_c_nu() - 0.5 * log_det_sig[None, :] - poe.dof * jnp.log1p(delta / poe.nu)


def direct_poe_run(
    key: jax.Array,
    poe: TPoe,
    log_pi: LogProbFn,
    n: int,
    metered: object | None = None,
) -> dict[str, jnp.ndarray]:
    """Unpolished PoE VI: IS directly from the finite-simplex PoE sampler, no outer bridge.

    This is the 'score matching alone' control: the weighted sample mass follows
    the fitted expert weights and therefore inherits mode-weight blindness.
    """
    bank, log_rho = frozen_simplex_bank(poe, key, n_bank=96)
    k1, k2, k3 = jax.random.split(key, 3)
    idx = jax.random.categorical(k1, log_rho, shape=(n,))
    alpha = bank[idx]
    lift = poe.lift(alpha)
    z = jax.random.normal(k2, (n, poe.d), dtype=jnp.float64)
    chi = 2.0 * jax.random.gamma(k3, 0.5 * poe.nu, shape=(n, 1))
    L = jnp.linalg.cholesky(lift.lam + _D * jnp.eye(poe.d)[None, :, :])
    z_solved = jnp.linalg.solve(jnp.swapaxes(L, -1, -2), z[..., None])[..., 0]
    theta = lift.m + lift.scale[:, None] * z_solved / jnp.sqrt(chi / poe.nu)
    if metered is not None:
        log_pi_vals = jnp.asarray([metered.log_prob(jnp.asarray(x)) for x in np.asarray(theta)])
    else:
        log_pi_vals = jax.vmap(log_pi)(theta)
    # Only target density, no PoE correction: weighted mass tracks fitted PoE weights.
    log_w = log_pi_vals
    return {"theta": theta, "log_w": log_w}


__all__ = [
    "TPoe",
    "fit_t_poe",
    "bridge_run",
    "frozen_simplex_bank",
    "frozen_simplex_run",
    "direct_poe_run",
]
