"""Project 69: Continuous-Space Suwa-Todo Lifting (`suwa_todo_cont.py`).

Implements a target-exact, non-reversible continuous-space Suwa-Todo MCMC kernel
(Suwa & Todo 2010, arXiv:1106.3562 Eq. 10) using an importance-weighted auxiliary
candidate pool (Tjelmeland 2004 / generalized Multiple-Try with Suwa-Todo
geometric allocation):

1. Burn-in (frozen before sampling):
   Find the MAP mu via L-BFGS-B and estimate the local precision H = -grad^2 log p(mu)
   by central differences of grad log p. Form a frozen, normalized defensive
   proposal q(x) = (1 - eps_t) N(x; mu, Sigma) + eps_t StudentT_nu(x; mu, Sigma).

2. Exact continuous Suwa-Todo transition (zero Metropolis-Hastings step):
   Given current state x_0 with known log_p(x_0), draw K - 1 i.i.d. auxiliary
   candidates x_1, ..., x_{K-1} ~ q. Evaluate log_p(x_m) for m = 1..K-1 via
   target.log_prob_batch and compute exact importance weights
     log w_m = log p(x_m) - log q(x_m),   w = softmax(log w).
   Randomly permute the pool to break ties symmetrically, build the exact
   Suwa-Todo transition matrix P = suwa_todo_allocation(w) satisfying global
   balance sum_i w_i P[i, j] = w_j with minimal self-transition probability
   sum_i w_i P[i, i] = max(0, 2 max(w) - 1), and sample the next state from
   P[current_slot, :].

Because the joint stationary distribution of (x_current, auxiliary pool) is
p(x_current) prod_{m != current} q(x_m), conditional on the unordered pool the
current state has exact distribution w_m proportional to p(x_m) / q(x_m). Applying
suwa_todo_allocation(w) therefore preserves p(x) EXACTLY (T2 global balance) for
ANY continuous target p (Gaussian or non-Gaussian), with every transition governed
by target.log_prob.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

__all__ = ["sample_suwa_todo_cont", "suwa_todo_allocation"]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_DEFENSIVE_WEIGHT = 0.15
_DEFENSIVE_NU = 5.0
_DEFENSIVE_SCALE = 1.5


# --------------------------------------------------------------------------- #
# Exact Suwa-Todo geometric allocation (Eq. 10 of Suwa & Todo 2010)            #
# --------------------------------------------------------------------------- #
def suwa_todo_allocation(weights: np.ndarray) -> np.ndarray:
    """Return the exact Suwa-Todo transition matrix for ``weights``.

    Implements the weight-landfill of Suwa & Todo, "Geometric allocation
    approach for transition kernel of Markov chain" (arXiv:1106.3562, Eq. 10).
    After sorting so that ``w_1`` is maximal, with
    ``S_i = sum_{k<=i} w_k`` and ``S_0 = S_n``,

        v_ij = max(0, min(Delta_ij, w_i + w_j - Delta_ij, w_i, w_j))
        Delta_ij = S_i - S_{j-1} + w_1

    and ``P[i, j] = v_ij / w_i``. The matrix is row-stochastic and satisfies
    exact global balance ``sum_i w_i P[i, j] = w_j`` while minimizing the
    self-transition probability ``sum_i v_ii = max(0, 2 w_max - sum(w))``.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    n = w.size
    P = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return P
    if n == 1:
        P[0, 0] = 1.0
        return P
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full((n, n), 1.0 / n)

    order = np.argsort(-w, kind="stable")
    ws = w[order]
    S = np.concatenate([[total], np.cumsum(ws)])
    w1 = ws[0]
    for i in range(1, n + 1):
        wi = ws[i - 1]
        for j in range(1, n + 1):
            delta = S[i] - S[j - 1] + w1
            wj = ws[j - 1]
            P[i - 1, j - 1] = max(0.0, min(delta, wi + wj - delta, wi, wj))

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    P = P[np.ix_(inv, inv)]
    row = P.sum(axis=1)
    P /= np.where(row > 0.0, row, 1.0)[:, None]
    return P


# --------------------------------------------------------------------------- #
# Frozen burn-in preconditioner (MAP + full Hessian + defensive Student-t)     #
# --------------------------------------------------------------------------- #
def _fit_preconditioner(target) -> tuple[np.ndarray, np.ndarray]:
    """Find MAP mu and local covariance Cholesky L via value_and_grad."""
    dim = int(target.dim)

    def nll_and_grad(x: np.ndarray):
        lp, g = target.value_and_grad(x)
        return -float(lp), -np.asarray(g, dtype=np.float64)

    res = minimize(
        nll_and_grad,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 30, "ftol": 1e-8, "gtol": 1e-5},
    )
    mu = np.asarray(res.x, dtype=np.float64)

    eps = 1e-3
    hess = np.empty((dim, dim), dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        hess[:, d] = -(np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps)
    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals = np.clip(eigvals, 1e-3, 1e6)
    cov = (eigvecs / eigvals) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov + 1e-10 * np.eye(dim))
    return mu, chol


class _DefensiveProposal:
    """Frozen mixture (1 - w_t) N(mu, L L^T) + w_t StudentT_nu(mu, (s L)(s L)^T)."""

    def __init__(
        self,
        mu: np.ndarray,
        chol: np.ndarray,
        w_t: float = _DEFENSIVE_WEIGHT,
        nu: float = _DEFENSIVE_NU,
        t_scale: float = _DEFENSIVE_SCALE,
    ):
        self.mu = np.asarray(mu, dtype=np.float64)
        self.dim = self.mu.size
        self.chol = np.asarray(chol, dtype=np.float64)
        self.chol_inv_t = np.linalg.inv(self.chol).T
        self.log_det = float(np.sum(np.log(np.diag(self.chol))))
        self.w_t = float(w_t)
        self.nu = float(nu)
        self.t_scale = float(t_scale)
        self._log_w_g = math.log(1.0 - self.w_t)
        self._log_w_t = math.log(self.w_t)
        self._gauss_const = -0.5 * self.dim * _LOG_TWO_PI - self.log_det
        self._t_const = (
            math.lgamma(0.5 * (self.nu + self.dim))
            - math.lgamma(0.5 * self.nu)
            - 0.5 * self.dim * math.log(self.nu * math.pi)
            - self.log_det
            - self.dim * math.log(self.t_scale)
        )

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((n, self.dim))
        is_t = rng.uniform(size=n) < self.w_t
        if np.any(is_t):
            g = np.clip(rng.gamma(0.5 * self.nu, 2.0, size=int(np.sum(is_t))), 1e-12, None)
            z[is_t] *= (self.t_scale * np.sqrt(self.nu / g))[:, None]
        return self.mu[None, :] + z @ self.chol.T

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = (arr - self.mu[None, :]) @ self.chol_inv_t
        quad = np.einsum("ij,ij->i", z, z)
        lg = self._log_w_g + self._gauss_const - 0.5 * quad
        lt = (
            self._log_w_t
            + self._t_const
            - 0.5 * (self.nu + self.dim) * np.log1p(quad / (self.nu * self.t_scale * self.t_scale))
        )
        return np.logaddexp(lg, lt)


# --------------------------------------------------------------------------- #
# Target-exact continuous Suwa-Todo sampler                                    #
# --------------------------------------------------------------------------- #
def sample_suwa_todo_cont(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 400,
    pool_size: int = 3,
    burn_in: int = 20,
) -> dict[str, np.ndarray | float]:
    """Run exact continuous-space Suwa-Todo MCMC and return chains + reject_rate.

    Parameters
    ----------
    target : object
        Must provide ``dim``, ``value_and_grad``, and ``log_prob_batch``.
    seed : int
        RNG seed.
    n_chains : int
        Number of independent chains.
    n_steps : int
        Number of post-burn-in samples per chain.
    pool_size : int
        Total candidate pool size K >= 2 (1 current state + K - 1 new draws).
    burn_in : int
        Number of initial Suwa-Todo steps discarded per chain.
    """
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    k_pool = max(int(pool_size), 2)
    n_aux = k_pool - 1

    # 1. Learn and freeze preconditioner before any chain starts.
    mu, chol = _fit_preconditioner(target)
    proposal = _DefensiveProposal(mu, chol)

    # 2. Pre-draw all auxiliary candidates for all chains/steps and evaluate
    #    target.log_prob_batch in one vectorized call (exact i.i.d. from q).
    total_steps = burn_in + n_steps
    n_init = n_chains
    n_cand_total = n_chains * total_steps * n_aux

    x_init = proposal.sample(n_init, rng)
    lp_init = np.asarray(target.log_prob_batch(x_init), dtype=np.float64).ravel()
    lq_init = proposal.log_prob(x_init)

    x_cands = proposal.sample(n_cand_total, rng)
    lp_cands = np.asarray(target.log_prob_batch(x_cands), dtype=np.float64).ravel()
    lq_cands = proposal.log_prob(x_cands)

    x_cands = x_cands.reshape(n_chains, total_steps, n_aux, dim)
    lw_cands = (lp_cands - lq_cands).reshape(n_chains, total_steps, n_aux)

    chains = np.empty((n_chains, n_steps, dim), dtype=np.float64)
    rejects = 0
    proposals = 0

    for c in range(n_chains):
        cur_x = x_init[c]
        cur_lw = float(lp_init[c] - lq_init[c])

        for t in range(total_steps):
            # Build K-element pool: slot 0 = current state, slots 1..K-1 = aux draws.
            pool_lw = np.empty(k_pool, dtype=np.float64)
            pool_lw[0] = cur_lw
            pool_lw[1:] = lw_cands[c, t]

            # Random permutation breaks equal-weight ties symmetrically.
            perm = rng.permutation(k_pool)
            inv_perm = np.empty(k_pool, dtype=np.int64)
            inv_perm[perm] = np.arange(k_pool)
            cur_slot = int(inv_perm[0])

            perm_lw = pool_lw[perm]
            max_lw = float(np.max(perm_lw))
            if not math.isfinite(max_lw):
                w = np.full(k_pool, 1.0 / k_pool)
            else:
                w = np.exp(np.clip(perm_lw - max_lw, -700.0, 0.0))
                w_sum = float(w.sum())
                w = w / w_sum if w_sum > 0.0 else np.full(k_pool, 1.0 / k_pool)

            P = suwa_todo_allocation(w)
            nxt_slot = int(rng.choice(k_pool, p=P[cur_slot]))
            nxt_orig = int(perm[nxt_slot])

            if t >= burn_in:
                proposals += 1
                if nxt_orig == 0:
                    rejects += 1

            if nxt_orig != 0:
                cur_x = x_cands[c, t, nxt_orig - 1]
                cur_lw = float(lw_cands[c, t, nxt_orig - 1])

            if t >= burn_in:
                chains[c, t - burn_in] = cur_x

    return {
        "chains": chains,
        "reject_rate": float(rejects / max(proposals, 1)),
    }
