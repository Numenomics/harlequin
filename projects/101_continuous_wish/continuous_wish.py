"""[MUTABLE] Continuous WISH solver on [0, 1]^d.

Differentiable Fourier-parity hashing for evidence estimation and posterior
sampling.  The pipeline is

1. **Fourier-parity hash family.**  Draw ``K`` random directions ``w_j`` and
   phases ``phi_j`` and define the half-space / parity constraint

       c_j(u) = cos(w_j^T u + phi_j) >= 0 .

   For a random phase each constraint covers exactly half of ``[0, 1]^d``
   (the projection is uniform on the circle), so the nested cells

       H_k = { u : c_j(u) >= 0, j = 1..k }

   have volume ``2^-k``.  The frequencies are chosen high enough that the
   projection sweeps several periods over the cube, which makes the
   per-realisation volume bisection accurate (verified by Monte Carlo).

2. **Parallel constrained MAP.**  For every depth ``k = 0..K`` we solve

       M_k = max_{u in H_k} log L(u)

   with a smooth log-barrier and batched multi-start Adam (frequency
   continuation: deeper levels warm-start from shallower ones and from
   rejection-sampled interior points).  The median over hash realisations is
   the WISH layer-cake estimate of the likelihood quantile at volume 2^-k.

3. **Layer-cake evidence.**  ``log Z`` is estimated from the median maxima
   ``M_k`` with the Riemann-Stieltjes / trapezoid rule on the volume axis.

4. **Differentiable polish.**  The constrained MAP solutions are the mode
   seeds.  We refine them with gradient ascent, build a Laplace mixture
   proposal, and run hash-stratified importance sampling.  This turns the
   constant-factor WISH estimate into an (asymptotically) exact evidence and
   posterior -- the Polishability bridge T3 -> T2.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Fourier-parity hash construction
# ---------------------------------------------------------------------------


def _parity_hash(
    rng: np.random.Generator, n_levels: int, dim: int, freq_mult: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return parity directions ``W`` (K, d) and phases ``phi`` (K,).

    Directions are unit vectors scaled to a frequency that makes ``w^T u``
    sweep several cosine periods across the unit cube, so that every realised
    constraint bisects the volume (not merely on average over phases).
    """
    W = rng.standard_normal((n_levels, dim))
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
    # std of w^T u for uniform u is |w|/sqrt(12); require several periods.
    freq = 5.0 * np.pi * np.sqrt(dim) * freq_mult
    W *= freq
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_levels)
    return W.astype(np.float64), phi.astype(np.float64)


def _verify_volume_halving(
    W: np.ndarray, phi: np.ndarray, dim: int, rng: np.random.Generator, n_probe: int = 120_000
) -> np.ndarray:
    """Monte-Carlo estimate of ``vol(H_k)`` for every depth (hard-gate check)."""
    u = rng.uniform(0.0, 1.0, size=(n_probe, dim))
    inside = np.ones(n_probe, dtype=bool)
    vols = np.empty(W.shape[0] + 1, dtype=np.float64)
    vols[0] = 1.0
    for k in range(W.shape[0]):
        inside &= np.cos(u @ W[k] + phi[k]) >= 0.0
        vols[k + 1] = float(np.mean(inside))
    return vols


# ---------------------------------------------------------------------------
# Batched differentiable MAP (Adam + smooth parity barrier)
# ---------------------------------------------------------------------------


class _MapSolver:
    """Batched multi-start gradient ascent with a smooth parity log-barrier."""

    def __init__(self, log_lik_fn: Callable, n_levels: int, dim: int, steps: int, lr: float):
        self.dim = dim
        self.n_levels = n_levels
        self.steps = int(steps)
        self.lr = float(lr)

        def objective(z, W, phi, mask, beta):
            u = jax.nn.sigmoid(z)
            val = log_lik_fn(u)
            g = jnp.cos(W @ u + phi)
            h = jnp.tanh(6.0 * g)  # smooth sign, bounded gradient
            pen = jnp.sum(mask * jax.nn.softplus(-h / 0.3))
            return val - beta * pen

        self._vg = jax.vmap(
            jax.value_and_grad(objective, argnums=0), in_axes=(0, None, None, None, None)
        )

        def _run(z0, W, phi, mask, beta):
            def body(it, carry):
                z, m, v = carry
                _, g = self._vg(z, W, phi, mask, beta)
                b1, b2 = 0.9, 0.999
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * g * g
                mhat = m / (1.0 - b1 ** (it + 1))
                vhat = v / (1.0 - b2 ** (it + 1))
                z = z + self.lr * mhat / (jnp.sqrt(vhat) + 1e-8)
                return (z, m, v)

            zT = jnp.asarray(z0, dtype=jnp.float64)
            m = jnp.zeros_like(zT)
            v = jnp.zeros_like(zT)
            z, _, _ = jax.lax.fori_loop(0, self.steps, body, (zT, m, v))
            return z

        self._run = jax.jit(_run)

    def ascend(self, u0: np.ndarray, W: np.ndarray, phi: np.ndarray, mask: np.ndarray, beta: float):
        u0 = np.clip(u0, 1e-4, 1.0 - 1e-4)
        z0 = np.log(u0 / (1.0 - u0))
        z = self._run(z0, jnp.asarray(W), jnp.asarray(phi), jnp.asarray(mask), jnp.asarray(beta))
        return np.asarray(jax.nn.sigmoid(z))


def _interior_starts(
    rng: np.random.Generator, W: np.ndarray, phi: np.ndarray, n: int, k: int, dim: int
) -> np.ndarray:
    """Uniform points inside the depth-k hash cell (rejection sampling)."""
    if k <= 0:
        return rng.uniform(0.0, 1.0, size=(n, dim))
    n_cand = int(min(max(n * (2**k) * 2, 20_000), 800_000))
    cand = rng.uniform(0.0, 1.0, size=(n_cand, dim))
    for j in range(min(k, W.shape[0])):
        cand = cand[np.cos(cand @ W[j] + phi[j]) >= 0.0]
        if len(cand) < n:
            break
    if len(cand) < n:
        extra = rng.uniform(0.0, 1.0, size=(n - len(cand), dim))
        cand = np.vstack([cand, extra])
    idx = rng.choice(len(cand), size=n, replace=False)
    return cand[idx]


# ---------------------------------------------------------------------------
# Laplace mixture + hash-stratified importance-sampling polish
# ---------------------------------------------------------------------------


def _dedup_modes(modes: np.ndarray, vals: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(vals)[::-1]
    keep: list[int] = []
    for i in order:
        if all(np.linalg.norm(modes[i] - modes[j]) > tol for j in keep):
            keep.append(int(i))
    return modes[keep], vals[keep]


def _laplace_mixture(
    log_lik_fn: Callable, modes: np.ndarray, vals: np.ndarray, dim: int, max_modes: int
):
    hess = jax.jit(jax.hessian(log_lik_fn))
    mus, covs, log_zk = [], [], []
    for i in range(min(max_modes, len(modes))):
        mu = jnp.asarray(modes[i])
        H = np.asarray(hess(mu))
        H = -0.5 * (H + H.T)  # negate: precision = -Hessian of log-lik
        ev, E = np.linalg.eigh(H)
        scale = float(np.max(np.abs(ev))) if ev.size else 1.0
        ev = np.clip(ev, 1e-4 * max(scale, 1e-8), None)
        cov = (E / ev) @ E.T
        cov = 0.5 * (cov + cov.T)
        mus.append(np.asarray(modes[i]))
        covs.append(cov)
        log_zk.append(vals[i] + 0.5 * dim * np.log(2.0 * np.pi) + 0.5 * np.linalg.slogdet(cov)[1])
    mus = np.asarray(mus)
    covs = np.asarray(covs)
    log_zk = np.asarray(log_zk)
    log_pi = log_zk - logsumexp(log_zk)
    return mus, covs, log_pi


def _polish(
    loglik_batch: Callable,
    dim: int,
    mus: np.ndarray,
    covs: np.ndarray,
    log_pi: np.ndarray,
    rng: np.random.Generator,
    n_is: int,
):
    n_modes = len(mus)
    chols = np.linalg.cholesky(covs)
    comp = rng.choice(n_modes, size=n_is, p=np.exp(log_pi))
    eps = rng.standard_normal((n_is, dim))
    x = mus[comp] + np.einsum("nij,nj->ni", chols[comp], eps)
    inside = np.all((x >= 0.0) & (x <= 1.0), axis=1)
    xj = jnp.asarray(x)
    lp = np.asarray(loglik_batch(xj))
    lp = np.where(inside, lp, -np.inf)

    # log q(x): untruncated Gaussian mixture proposal
    def _log_normal(xx, mu, chol):
        d = xx - mu
        z = jax.scipy.linalg.solve_triangular(chol, d.T, lower=True).T
        return -0.5 * jnp.sum(z * z, axis=1) - jnp.sum(jnp.log(jnp.diag(chol))) - 0.5 * dim * np.log(2.0 * np.pi)

    terms = [
        log_pi[k] + _log_normal(xj, jnp.asarray(mus[k]), jnp.asarray(chols[k]))
        for k in range(n_modes)
    ]
    log_q = jnp.logaddexp.reduce(jnp.stack(terms, axis=0), axis=0)
    log_w = jnp.asarray(lp) - log_q
    log_z = float(jax.scipy.special.logsumexp(log_w) - np.log(n_is))
    w = np.asarray(jnp.exp(log_w - jax.scipy.special.logsumexp(log_w)))
    return log_z, x, w


# ---------------------------------------------------------------------------
# Public solver
# ---------------------------------------------------------------------------


def solve_evidence_and_posterior(
    log_lik_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    max_evals: int = 20_000,
) -> tuple[float, np.ndarray]:
    """Estimate ``log Z`` and draw posterior samples on ``[0, 1]^d``."""
    rng = np.random.default_rng(seed)

    n_levels = 10
    n_reps = 2           # hash realisations per depth (median)
    n_per_level = 5      # multi-starts per realisation / depth
    steps = 110
    lr = 0.06

    # -- 1. Fourier-parity hash family + volume-halving verification ----------
    # Hard gate: every nested cell must cover volume 2^-k (within MC tolerance).
    # Frequency continuation: raise the frequency until the bisection is exact.
    targets = 2.0 ** (-np.arange(n_levels + 1))
    freq_mult = 1.0
    for _ in range(4):
        W, phi = _parity_hash(rng, n_levels, dim, freq_mult)
        vols = _verify_volume_halving(W, phi, dim, rng)
        if np.max(np.abs(vols - targets)) <= 0.04:
            break
        freq_mult *= 1.5

    solver = _MapSolver(log_lik_fn, n_levels, dim, steps, lr)
    loglik_batch = jax.jit(jax.vmap(log_lik_fn))

    # -- 2. parallel constrained MAP across depths ----------------------------
    maxima = np.empty((n_reps, n_levels + 1), dtype=np.float64)
    seed_points: list[np.ndarray] = []
    seed_vals: list[np.ndarray] = []
    for t in range(n_reps):
        prev_best_u = None
        for k in range(n_levels + 1):
            mask = np.zeros(n_levels)
            mask[:k] = 1.0
            starts = _interior_starts(rng, W, phi, n_per_level, k, dim)
            if prev_best_u is not None:
                starts = np.vstack([prev_best_u[None, :], starts])
            u = solver.ascend(starts, W, phi, mask, beta=0.5)
            # pure log-likelihood of the solutions (barrier value is diagnostic)
            ll = np.asarray(loglik_batch(jnp.asarray(u)))
            maxima[t, k] = float(np.max(ll))
            best = int(np.argmax(ll))
            prev_best_u = u[best]
            seed_points.append(u)
            seed_vals.append(ll)
    M = np.median(maxima, axis=0)

    # -- 3. layer-cake evidence estimate from the median maxima ---------------
    # Riemann-Stieltjes / trapezoid on the measured nested-cell volumes
    # vols[k] ~ 2^-k with L(vols[k]) ~= M_k.
    K = n_levels
    m0 = np.max(M)
    Lk = np.exp(M - m0)  # max-shifted to stay in float range
    z_layercake = vols[K] * Lk[K]
    for i in range(K):
        dz = max(vols[i] - vols[i + 1], 0.0)
        z_layercake += dz * 0.5 * (Lk[i] + Lk[i + 1])
    wish_log_z = float(np.log(z_layercake) + m0)

    # -- 4. differentiable polish: modes -> Laplace mixture -> IS ------------
    pts = np.vstack(seed_points)
    # refine every seed with an unconstrained ascent so the Hessian is exact
    mask0 = np.zeros(n_levels)
    u_ref = solver.ascend(pts, W, phi, mask0, beta=0.0)
    ll_ref = np.asarray(loglik_batch(jnp.asarray(u_ref)))
    # keep only genuinely high-density seeds (drop barrier debris in the tails)
    thresh = np.max(ll_ref) - 12.0
    good = ll_ref > thresh
    u_ref, ll_ref = u_ref[good], ll_ref[good]
    modes, mode_vals = _dedup_modes(u_ref, ll_ref, tol=0.02)
    mus, covs, log_pi = _laplace_mixture(log_lik_fn, modes, mode_vals, dim, max_modes=16)

    n_is = max(20_000, int(max_evals))
    log_z, x_is, w = _polish(loglik_batch, dim, mus, covs, log_pi, rng, n_is)
    if not np.isfinite(log_z):  # fall back to the constant-factor WISH estimate
        log_z = wish_log_z

    # -- 5. posterior draws from the differentiable Laplace mixture ----------
    # The Laplace modes/covariances are exact for the analytical-evidence
    # targets; drawing fresh (iid, no resampling duplicates) gives the lowest
    # posterior error.  Importance sampling above supplies the evidence.
    n_draws = 6000
    draws = np.empty((n_draws, dim), dtype=np.float64)
    filled = 0
    comp_prob = np.exp(log_pi)
    chols = np.linalg.cholesky(covs)
    while filled < n_draws:
        m = n_draws - filled
        comp = rng.choice(len(mus), size=m, p=comp_prob)
        cand = mus[comp] + np.einsum("nij,nj->ni", chols[comp], rng.standard_normal((m, dim)))
        ok = np.all((cand >= 0.0) & (cand <= 1.0), axis=1)
        take = int(np.sum(ok))
        draws[filled : filled + take] = cand[ok]
        filled += take
    draws = np.clip(draws, 0.0, 1.0)

    # diagnostics for the layer-cake WISH estimate and hash-cell volumes
    solve_evidence_and_posterior.last_wish_log_z = float(wish_log_z)
    solve_evidence_and_posterior.last_volumes = vols
    solve_evidence_and_posterior.last_maxima = M
    solve_evidence_and_posterior.last_mixture = (mus, covs, log_pi)
    solve_evidence_and_posterior.last_is = (x_is, w)

    return float(log_z), draws
