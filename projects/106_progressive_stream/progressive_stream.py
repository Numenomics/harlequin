"""[MUTABLE] Anytime progressive posterior streaming solver for 106_progressive_stream.

Progressive-JPEG posterior streaming: every target evaluation is retained and
folded into the next snapshot through balance-heuristic multiple importance
sampling (MIS).  The proposal is adapted from the accumulated weighted particle
cloud and sampled with nested, scrambled Sobol point sets, so each checkpoint
refines all earlier ones with zero wasted evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import chi2, qmc

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat


@dataclass
class _Mixture:
    """A mixture of full-covariance Student-t components."""

    means: list[np.ndarray]
    covs: list[np.ndarray]
    pi: np.ndarray
    df: float

    def __post_init__(self) -> None:
        self.dim = self.means[0].shape[0]
        self.k = len(self.means)
        w = np.clip(np.asarray(self.pi, dtype=np.float64), 1e-8, None)
        self.pi = w / w.sum()
        self.log_pi = np.log(self.pi)
        self.chols: list[np.ndarray] = []
        self.log_norm: np.ndarray = np.zeros(self.k)
        for j, cov in enumerate(self.covs):
            c = 0.5 * (np.asarray(cov) + np.asarray(cov).T)
            L = np.linalg.cholesky(c + 1e-9 * np.eye(self.dim))
            self.chols.append(L)
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            self.log_norm[j] = (
                gammaln(0.5 * (self.df + self.dim))
                - gammaln(0.5 * self.df)
                - 0.5 * self.dim * np.log(self.df * np.pi)
                - logdet
            )

    def sample(self, u: np.ndarray) -> np.ndarray:
        """Map a (n, dim+2) block of nested Sobol uniforms to Student-t draws."""
        n = len(u)
        comp = np.searchsorted(np.cumsum(self.pi), u[:, 0], side="right")
        comp = np.clip(comp, 0, self.k - 1)
        z = ndtri(np.clip(u[:, 1 : 1 + self.dim], 1e-9, 1.0 - 1e-9))
        # Bound the scale-mixing variable: a low-discrepancy point can land
        # extremely close to 0, producing a pathological scale factor.
        q = chi2.ppf(np.clip(u[:, 1 + self.dim], 0.005, 0.995), self.df)
        scale = np.sqrt(self.df / np.maximum(q, 1e-12))
        out = np.empty((n, self.dim), dtype=np.float64)
        for j in range(self.k):
            mask = comp == j
            if np.any(mask):
                y = self.chols[j] @ z[mask].T
                out[mask] = self.means[j][None, :] + y.T * scale[mask, None]
        return out

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        lp = np.empty((len(x), self.k), dtype=np.float64)
        for j in range(self.k):
            diff = x - self.means[j][None, :]
            y = solve_triangular(self.chols[j], diff.T, lower=True).T
            q2 = np.sum(y * y, axis=1)
            lp[:, j] = (
                self.log_pi[j]
                + self.log_norm[j]
                - 0.5 * (self.df + self.dim) * np.log1p(q2 / self.df)
            )
        return logsumexp(lp, axis=1)


def _log_gauss_density(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    L = np.linalg.cholesky(cov + 1e-9 * np.eye(d))
    y = solve_triangular(L, (x - mu[None, :]).T, lower=True).T
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (logdet + np.sum(y * y, axis=1) + d * np.log(2.0 * np.pi))


def _weighted_em(
    x: np.ndarray,
    w: np.ndarray,
    means: list[np.ndarray],
    covs: list[np.ndarray],
    global_cov: np.ndarray,
    n_iter: int = 10,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Shrinkage-regularised weighted EM for a full-covariance Gaussian mixture."""
    n, d = x.shape
    k = len(means)
    means = [np.asarray(m, dtype=np.float64).copy() for m in means]
    covs = [np.asarray(c, dtype=np.float64).copy() for c in covs]
    pi = np.full(k, 1.0 / k)
    for _ in range(n_iter):
        lr = np.empty((n, k))
        for j in range(k):
            lr[:, j] = np.log(pi[j] + 1e-12) + _log_gauss_density(x, means[j], covs[j])
        lr -= logsumexp(lr, axis=1, keepdims=True)
        r = np.exp(lr) * w[:, None]
        nk = r.sum(axis=0) + 1e-8
        pi = np.clip(nk / nk.sum(), 0.02, None)
        pi /= pi.sum()
        for j in range(k):
            new_mean = (r[:, j] @ x) / nk[j]
            means[j] = 0.6 * means[j] + 0.4 * new_mean
            diff = x - means[j][None, :]
            emp = (diff.T * r[:, j]) @ diff / nk[j]
            covs[j] = 0.80 * emp + 0.20 * global_cov
            covs[j] += 1e-4 * np.eye(d)
    return means, covs, pi


def _adam_ascent(
    ct: CountedTarget,
    thetas: np.ndarray,
    n_steps: int,
    lr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """In-place Adam ascent on the log target for a bank of starting points."""
    m = np.zeros_like(thetas)
    v = np.zeros_like(thetas)
    vals = np.zeros(len(thetas))
    for step in range(1, n_steps + 1):
        for i in range(len(thetas)):
            val_j, g_j = ct.value_and_grad(jnp.asarray(thetas[i]))
            g = np.clip(np.asarray(g_j, dtype=np.float64), -1e3, 1e3)
            vals[i] = float(np.asarray(val_j, dtype=np.float64))
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.99 * v[i] + 0.01 * g * g
            mh = m[i] / (1.0 - 0.9**step)
            vh = v[i] / (1.0 - 0.99**step)
            thetas[i] += lr * mh / (np.sqrt(vh) + 1e-7)
    return thetas, vals


def _cluster(points: np.ndarray, vals: np.ndarray, thresh: float = 2.5):
    order = np.argsort(-vals)
    centers: list[np.ndarray] = []
    counts: list[int] = []
    best: list[float] = []
    for i in order:
        x = points[i]
        if not centers:
            centers.append(x.copy())
            counts.append(1)
            best.append(float(vals[i]))
            continue
        dists = [float(np.linalg.norm(x - c)) for c in centers]
        j = int(np.argmin(dists))
        if dists[j] <= thresh:
            centers[j] = (counts[j] * centers[j] + x) / (counts[j] + 1)
            counts[j] += 1
            best[j] = max(best[j], float(vals[i]))
        else:
            centers.append(x.copy())
            counts.append(1)
            best.append(float(vals[i]))
    return centers, np.asarray(counts, dtype=np.float64), np.asarray(best, dtype=np.float64)


def _curvature_scale(
    ct: CountedTarget,
    dim: int,
    mu: np.ndarray,
    rng: np.random.Generator,
    n_hutch: int = 3,
    eps: float = 1e-2,
    inflate: float = 1.7,
) -> np.ndarray:
    _, g0_j = ct.value_and_grad(jnp.asarray(mu))
    g0 = np.asarray(g0_j, dtype=np.float64)
    diag = np.zeros(dim)
    for _ in range(n_hutch):
        z = rng.choice([-1.0, 1.0], size=dim)
        _, gp_j = ct.value_and_grad(jnp.asarray(mu + eps * z))
        gp = np.asarray(gp_j, dtype=np.float64)
        diag += z * (gp - g0) / eps / n_hutch
    prec = np.clip(-diag, 1e-2, 1e4)
    return np.minimum(4.0, inflate / np.sqrt(prec))


def _initial_proposal(
    ct: CountedTarget, dim: int, rng: np.random.Generator, df: float
) -> _Mixture:
    """Locate modes with a warm Laplace fit plus exploratory restarts."""
    warm = np.zeros((1, dim), dtype=np.float64)
    warm, wvals = _adam_ascent(ct, warm, n_steps=25, lr=0.12)
    # Space-filling restarts cover distinct basins more reliably than iid draws.
    n_explore = 4
    cube = qmc.Sobol(d=dim, scramble=True, seed=int(rng.integers(0, 2**31))).random_base2(
        m=int(np.ceil(np.log2(n_explore)))
    )[:n_explore]
    explore = -6.0 + 12.0 * cube
    explore, evals = _adam_ascent(ct, explore, n_steps=12, lr=0.4)

    points = np.concatenate([warm, explore])
    vals = np.concatenate([wvals, evals])
    centers, counts, best = _cluster(points, vals)
    scale = _curvature_scale(ct, dim, warm[0], rng)
    # Keep the warm fit first; exploratory centres only when clearly distinct
    # and at least as probable as the warm mode (rejects unconverged starts).
    warm_lp = float(np.max(wvals))
    keep_centers = [warm[0]]
    keep_counts = [max(1.0, counts[0])]
    for c, cnt, lp in zip(centers, counts, best):
        if np.linalg.norm(c - warm[0]) > 2.5 and lp >= warm_lp - 2.0:
            keep_centers.append(c)
            keep_counts.append(float(cnt))
    pi = np.asarray(keep_counts, dtype=np.float64)
    pi = 0.7 * pi / pi.sum() + 0.3 / len(pi)
    covs = [np.diag(scale * scale) for _ in keep_centers]
    return _Mixture(keep_centers, covs, pi, df)


def _adapt_proposal(
    x: np.ndarray, w: np.ndarray, prev: _Mixture, df: float, rng: np.random.Generator
) -> _Mixture:
    """Refine mode covariances on the accumulated cloud, keeping modes fixed.

    Fixed mode locations make the refinement monotone: a mode discovered at an
    early checkpoint can never be forgotten, and covariance updates cannot drift
    the proposal away from the posterior mass it was built from.
    """
    wt = np.clip(w, 0.0, None)
    wt /= wt.sum()
    wt = 0.85 * wt + 0.15 / len(wt)
    mu = np.average(x, axis=0, weights=wt)
    diff = x - mu
    sd = np.sqrt(np.maximum(np.average(diff * diff, axis=0, weights=wt), 1e-8))
    xc = mu[None, :] + np.clip(diff, -3.0 * sd, 3.0 * sd)
    d = xc - np.average(xc, axis=0, weights=wt)
    global_cov = (d.T * wt) @ d + 1e-4 * np.eye(x.shape[1])

    means, covs, pi = _weighted_em(xc, wt, prev.means, prev.covs, global_cov, n_iter=10)
    shrink = 0.5 + 0.5 * (df - 2.0) / df
    covs = [shrink * c for c in covs]
    return _Mixture(means, covs, pi, df)


def run_progressive_stream(
    counted_target: CountedTarget,
    dim: int,
    checkpoints: tuple[int, ...] = (250, 1000, 3000, 8000),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Emit progressively refined, MIS-calibrated posterior snapshots.

    Every evaluation is retained.  At each checkpoint the accumulated cloud is
    re-weighted with balance-heuristic MIS over the sequence of proposals, the
    mixture is adapted from that cloud, and fresh nested-Sobol particles are
    drawn from the adapted proposal.  Earlier evaluations therefore compound
    directly into every later snapshot.
    """
    rng = np.random.default_rng(seed)
    # One scrambled Sobol sequence for the whole stream.  Each checkpoint takes
    # a power-of-two aligned block: Sobol blocks starting at 2^k are balanced,
    # whereas arbitrary offsets have poor low-discrepancy properties.
    n_uniform = int(checkpoints[-1])
    m = int(np.ceil(np.log2(max(n_uniform, 2)))) + 2
    U = qmc.Sobol(d=dim + 1, scramble=True, seed=seed + 1237).random_base2(m=m)
    # A 1-D scale-mixing variate gains little from QMC but suffers badly from
    # the extreme quantiles of low-discrepancy points, so randomise it iid.
    rng_chi = np.random.default_rng(seed + 4561)
    uptr = 0

    df = 4.0
    particle_blocks: list[np.ndarray] = []
    logp_blocks: list[np.ndarray] = []
    proposals: list[_Mixture] = []
    current_logw: np.ndarray | None = None
    snapshots: list[dict[str, Any]] = []

    for cp_idx, budget in enumerate(checkpoints):
        budget = int(budget)
        if cp_idx == 0:
            proposal = _initial_proposal(counted_target, dim, rng, df)
        else:
            assert current_logw is not None
            x = np.concatenate(particle_blocks)
            w = np.exp(current_logw - logsumexp(current_logw))
            proposal = _adapt_proposal(x, w, proposals[-1], df, rng)
        proposals.append(proposal)

        n_new = budget - counted_target.total_calls
        if n_new < 20:
            raise ValueError(f"Insufficient remaining budget ({n_new}) at checkpoint {budget}")
        block = 1 << (n_new - 1).bit_length()
        if uptr:
            uptr = 1 << (uptr - 1).bit_length()
        u = np.concatenate(
            [
                U[uptr : uptr + block][:n_new],
                rng_chi.random(n_new)[:, None],
            ],
            axis=1,
        )
        uptr += block
        fresh = proposal.sample(u)
        # Batch the same jitted target call, accounting for every evaluation
        # explicitly so the metered budget remains exact.
        counted_target._record_eval(len(fresh))
        fresh_logp = np.asarray(
            jax.vmap(counted_target._log_prob_fn)(jnp.asarray(fresh)), dtype=np.float64
        )
        particle_blocks.append(fresh)
        logp_blocks.append(fresh_logp)

        x = np.concatenate(particle_blocks)
        logp = np.concatenate(logp_blocks)
        sizes = np.asarray([len(b) for b in particle_blocks], dtype=np.float64)
        logq = np.empty((len(x), len(proposals)), dtype=np.float64)
        for j, prop in enumerate(proposals):
            logq[:, j] = prop.log_prob(x)
        log_qmix = logsumexp(logq + np.log(sizes / sizes.sum())[None, :], axis=1)
        log_w = logp - log_qmix
        current_logw = log_w - logsumexp(log_w)

        k_hat = float(pareto_khat(log_w)) if len(log_w) >= 20 else float("inf")
        ess = float(is_ess(current_logw))
        snapshots.append(
            {
                "evals_used": int(counted_target.total_calls),
                "particles": x,
                "log_weights": current_logw,
                "k_hat": k_hat,
                "ess": ess,
            }
        )

    return snapshots
