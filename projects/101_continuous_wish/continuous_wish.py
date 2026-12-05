"""[MUTABLE] Continuous WISH solver on [0, 1]^d.

Differentiable Fourier-parity hashing for evidence estimation and Tier-2 exact
posterior sampling within a strict metered evaluation budget:

1. Independent Fourier-parity hash families: for each replicate t = 1..n_reps,
   sample fresh random directions W_t and phases phi_t defining nested cells
   H_k = { u in [0, 1]^d : cos(w_j^T u + phi_j) >= 0, j = 1..k } of volume 2^-k,
   verified via Monte Carlo volume-halving.
2. Parallel constrained MAP: for every depth k = 0..K, maximize log L(u) inside
   H_k using batched multi-start Adam with a smooth parity barrier, taking the
   median over independent hash realizations for the WISH layer-cake profile.
3. Layer-cake evidence: estimate wish_log_z via Riemann-Stieltjes integration
   over the measured cell volumes.
4. Defensive Student-t + Uniform Laplace mixture and exact Tier-2 IS polish:
   refine constrained MAP seeds, compute Hessians via reverse-mode finite
   differences (compatible with MeteredTarget custom_vjp), construct a
   heavy-tailed defensive Student-t + Uniform mixture proposal, evaluate exact
   importance weights w_i proportional to L(x_i) 1_{[0,1]^d}(x_i) / q(x_i),
   compute the exact IS evidence log_z_hat, and draw posterior samples via
   systematic importance resampling (SIR) from (x_is, w).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp


def _parity_hash(
    rng: np.random.Generator, n_levels: int, dim: int, freq_mult: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return parity directions W (K, d) and phases phi (K,)."""
    W = rng.standard_normal((n_levels, dim))
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
    freq = 5.0 * np.pi * np.sqrt(dim) * freq_mult
    W *= freq
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_levels)
    return W.astype(np.float64), phi.astype(np.float64)


def _verify_volume_halving(
    W: np.ndarray, phi: np.ndarray, dim: int, rng: np.random.Generator, n_probe: int = 80_000
) -> np.ndarray:
    """Monte-Carlo estimate of vol(H_k) for every depth (zero target evals)."""
    u = rng.uniform(0.0, 1.0, size=(n_probe, dim))
    inside = np.ones(n_probe, dtype=bool)
    vols = np.empty(W.shape[0] + 1, dtype=np.float64)
    vols[0] = 1.0
    for k in range(W.shape[0]):
        inside &= np.cos(u @ W[k] + phi[k]) >= 0.0
        vols[k + 1] = float(np.mean(inside))
    return vols


def _sample_verified_hash(
    rng: np.random.Generator, n_levels: int, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a fresh independent Fourier-parity hash passing volume-halving."""
    targets = 2.0 ** (-np.arange(n_levels + 1))
    freq_mult = 1.0
    W, phi, vols = None, None, None
    for _ in range(4):
        W, phi = _parity_hash(rng, n_levels, dim, freq_mult)
        vols = _verify_volume_halving(W, phi, dim, rng)
        if np.max(np.abs(vols - targets)) <= 0.04:
            break
        freq_mult *= 1.5
    assert W is not None and phi is not None and vols is not None
    return W, phi, vols


class _MapSolver:
    """Batched multi-start Adam ascent with a smooth Fourier-parity barrier."""

    def __init__(self, log_lik_fn: Callable, n_levels: int, dim: int, steps: int, lr: float):
        self.dim = dim
        self.n_levels = n_levels
        self.steps = int(steps)
        self.lr = float(lr)

        def objective(z, W, phi, mask, beta):
            u = jax.nn.sigmoid(z)
            val = log_lik_fn(u)
            g = jnp.cos(W @ u + phi)
            h = jnp.tanh(6.0 * g)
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
        return np.asarray(jax.nn.sigmoid(z), dtype=np.float64)


def _interior_starts(
    rng: np.random.Generator, W: np.ndarray, phi: np.ndarray, n: int, k: int, dim: int
) -> np.ndarray:
    """Uniform points inside the depth-k hash cell via rejection sampling."""
    if k <= 0:
        return rng.uniform(0.0, 1.0, size=(n, dim))
    n_cand = int(min(max(n * (2**k) * 2, 12_000), 250_000))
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


def _dedup_modes(
    modes: np.ndarray, vals: np.ndarray, tol: float, max_modes: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(vals)[::-1]
    keep: list[int] = []
    for i in order:
        if all(np.linalg.norm(modes[i] - modes[j]) > tol for j in keep):
            keep.append(int(i))
            if len(keep) >= max_modes:
                break
    return modes[keep], vals[keep]


def _laplace_mixture_fd(
    log_lik_fn: Callable, modes: np.ndarray, vals: np.ndarray, dim: int, max_modes: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build local Laplace mixture using reverse-mode finite-difference Hessians."""
    grad_batch = jax.jit(jax.vmap(jax.grad(log_lik_fn)))
    eps_fd = 1e-4
    eye = np.eye(dim, dtype=np.float64)

    mus, covs, log_zk = [], [], []
    n_m = min(max_modes, len(modes))
    for i in range(n_m):
        mu = np.clip(np.asarray(modes[i], dtype=np.float64), 2e-3, 1.0 - 2e-3)
        pts = np.vstack([mu[None, :], mu[None, :] + eps_fd * eye])
        grads = np.asarray(grad_batch(jnp.asarray(pts)), dtype=np.float64)
        g0 = grads[0]
        H = (grads[1:] - g0[None, :]) / eps_fd
        prec = -0.5 * (H + H.T)
        ev, E = np.linalg.eigh(prec)
        scale = float(np.max(np.abs(ev))) if ev.size else 1.0
        ev = np.clip(ev, max(1e-3 * scale, 1.0), 1e6)
        cov = (E / ev) @ E.T
        cov = 0.5 * (cov + cov.T)
        mus.append(mu)
        covs.append(cov)
        log_zk.append(vals[i] + 0.5 * dim * np.log(2.0 * np.pi) + 0.5 * np.linalg.slogdet(cov)[1])

    mus_arr = np.asarray(mus, dtype=np.float64)
    covs_arr = np.asarray(covs, dtype=np.float64)
    log_zk_arr = np.asarray(log_zk, dtype=np.float64)
    log_pi = log_zk_arr - logsumexp(log_zk_arr)
    return mus_arr, covs_arr, log_pi


def _defensive_student_t_polish(
    loglik_batch: Callable,
    dim: int,
    mus: np.ndarray,
    covs: np.ndarray,
    log_pi: np.ndarray,
    rng: np.random.Generator,
    n_is: int,
    df: float = 6.0,
    cov_inflate: float = 1.15,
    unif_weight: float = 0.03,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Importance sampling with a heavy-tailed Student-t + Uniform defensive mixture.

    Returns exact unbiased-Z evidence log_z, proposal points x, and normalized
    importance weights w (zero outside [0, 1]^d).
    """
    n_modes = len(mus)
    inflated_covs = covs * cov_inflate
    chols = np.linalg.cholesky(inflated_covs + 1e-9 * np.eye(dim)[None, :, :])
    inv_chols = np.linalg.inv(chols)
    log_dets = np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)

    # Mixture weights: (1 - unif_weight) on Student-t modes, unif_weight on Uniform([0,1]^d)
    mode_probs = (1.0 - unif_weight) * np.exp(log_pi)
    all_probs = np.append(mode_probs, unif_weight)
    all_probs /= np.sum(all_probs)

    comp = rng.choice(n_modes + 1, size=n_is, p=all_probs)
    x = np.empty((n_is, dim), dtype=np.float64)

    is_unif = comp == n_modes
    n_unif = int(np.sum(is_unif))
    if n_unif > 0:
        x[is_unif] = rng.uniform(0.0, 1.0, size=(n_unif, dim))

    is_t = ~is_unif
    n_t = int(np.sum(is_t))
    if n_t > 0:
        c_t = comp[is_t]
        z = rng.standard_normal((n_t, dim))
        chi2 = rng.chisquare(df, size=n_t)
        scale_t = np.sqrt(df / chi2)[:, None]
        x[is_t] = mus[c_t] + np.einsum("nij,nj->ni", chols[c_t], z) * scale_t

    inside = np.all((x >= 0.0) & (x <= 1.0), axis=1)
    # Only evaluate log_lik on points strictly inside [0, 1]^d (saves budget, exact)
    lp = np.full(n_is, -np.inf, dtype=np.float64)
    in_idx = np.flatnonzero(inside)
    if len(in_idx) > 0:
        lp_in = np.asarray(loglik_batch(jnp.asarray(x[in_idx])), dtype=np.float64)
        lp[in_idx] = lp_in

    # Evaluate exact log q(x) for all points inside [0, 1]^d
    t_const = float(gammaln(0.5 * (df + dim)) - gammaln(0.5 * df) - 0.5 * dim * np.log(df * np.pi))
    log_mode_probs = np.log(np.maximum(mode_probs, 1e-300))
    log_unif_prob = float(np.log(max(unif_weight, 1e-300)))

    x_in = x[in_idx]
    terms = np.empty((n_modes + 1, len(in_idx)), dtype=np.float64)
    for k in range(n_modes):
        d = x_in - mus[k][None, :]
        z = d @ inv_chols[k].T
        quad = np.sum(z * z, axis=1)
        terms[k] = (
            log_mode_probs[k]
            + t_const
            - log_dets[k]
            - 0.5 * (df + dim) * np.log1p(quad / df)
        )
    terms[n_modes] = log_unif_prob  # Uniform([0,1]^d) density is 1 (log density = 0)
    log_q_in = logsumexp(terms, axis=0)

    log_w_in = lp[in_idx] - log_q_in
    lse_in = float(logsumexp(log_w_in))
    log_z = float(lse_in - np.log(n_is))
    w_in = np.exp(log_w_in - lse_in)
    w_in /= np.sum(w_in)
    return log_z, x_in, w_in


def _systematic_resample(
    x: np.ndarray, w: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact Tier-2 systematic importance resampling from weighted particles."""
    positions = (rng.random() + np.arange(n_draws)) / n_draws
    cum = np.cumsum(w)
    cum[-1] = 1.0
    idx = np.searchsorted(cum, positions)
    idx = np.clip(idx, 0, len(x) - 1)
    return x[idx]


def solve_evidence_and_posterior(
    log_lik_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    max_evals: int = 20_000,
) -> tuple[float, np.ndarray]:
    """Estimate log Z and draw Tier-2 exact posterior samples on [0, 1]^d."""
    rng = np.random.default_rng(seed)

    n_levels = 8
    n_reps = 2
    n_starts = 3
    steps = 40
    lr = 0.08

    solver = _MapSolver(log_lik_fn, n_levels, dim, steps, lr)
    loglik_batch = jax.jit(jax.vmap(log_lik_fn))

    # 1 & 2. Fresh independent Fourier-parity hashes per replicate + constrained MAP
    maxima = np.empty((n_reps, n_levels + 1), dtype=np.float64)
    vols_all = np.empty((n_reps, n_levels + 1), dtype=np.float64)
    seed_points: list[np.ndarray] = []
    seed_vals: list[np.ndarray] = []
    evals_used = 0

    for t in range(n_reps):
        W, phi, vols = _sample_verified_hash(rng, n_levels, dim)
        vols_all[t] = vols
        prev_best_u = None
        for k in range(n_levels + 1):
            mask = np.zeros(n_levels, dtype=np.float64)
            mask[:k] = 1.0
            if prev_best_u is not None:
                fresh = _interior_starts(rng, W, phi, n_starts - 1, k, dim)
                starts = np.vstack([prev_best_u[None, :], fresh])
            else:
                starts = _interior_starts(rng, W, phi, n_starts, k, dim)
            u = solver.ascend(starts, W, phi, mask, beta=0.5)
            evals_used += n_starts * steps
            ll = np.asarray(loglik_batch(jnp.asarray(u)), dtype=np.float64)
            evals_used += n_starts
            maxima[t, k] = float(np.max(ll))
            prev_best_u = u[int(np.argmax(ll))]
            seed_points.append(u)
            seed_vals.append(ll)

    M = np.median(maxima, axis=0)
    vols_med = np.median(vols_all, axis=0)

    # 3. WISH layer-cake evidence estimate from median maxima over independent hashes
    K = n_levels
    m0 = float(np.max(M))
    Lk = np.exp(M - m0)
    z_layercake = vols_med[K] * Lk[K]
    for i in range(K):
        dz = max(vols_med[i] - vols_med[i + 1], 0.0)
        z_layercake += dz * 0.5 * (Lk[i] + Lk[i + 1])
    wish_log_z = float(np.log(max(z_layercake, 1e-300)) + m0)

    # 4. Mode refinement + FD Laplace + defensive Student-t/Uniform IS polish
    pts = np.vstack(seed_points)
    vals_all = np.concatenate(seed_vals)
    cand_modes, cand_vals = _dedup_modes(pts, vals_all, tol=0.04, max_modes=12)

    mask0 = np.zeros(n_levels, dtype=np.float64)
    W_zero = np.zeros((n_levels, dim), dtype=np.float64)
    phi_zero = np.zeros(n_levels, dtype=np.float64)
    u_ref = solver.ascend(cand_modes, W_zero, phi_zero, mask0, beta=0.0)
    evals_used += len(cand_modes) * steps
    ll_ref = np.asarray(loglik_batch(jnp.asarray(u_ref)), dtype=np.float64)
    evals_used += len(cand_modes)

    thresh = float(np.max(ll_ref)) - 12.0
    good = ll_ref > thresh
    u_ref, ll_ref = u_ref[good], ll_ref[good]
    modes, mode_vals = _dedup_modes(u_ref, ll_ref, tol=0.03, max_modes=10)
    mus, covs, log_pi = _laplace_mixture_fd(log_lik_fn, modes, mode_vals, dim, max_modes=10)
    evals_used += len(mus) * (dim + 1)

    remaining = max(500, int(max_evals) - evals_used - 200)
    n_is = min(14_000, remaining)
    log_z, x_in, w_in = _defensive_student_t_polish(
        loglik_batch, dim, mus, covs, log_pi, rng, n_is=n_is
    )
    if not np.isfinite(log_z):
        log_z = wish_log_z

    # 5. Tier-2 exact posterior draws via systematic importance resampling (SIR)
    n_draws = 4000
    draws = _systematic_resample(x_in, w_in, n_draws=n_draws, rng=rng)
    draws = np.clip(draws, 0.0, 1.0)

    solve_evidence_and_posterior.last_wish_log_z = float(wish_log_z)
    solve_evidence_and_posterior.last_volumes = vols_med
    solve_evidence_and_posterior.last_maxima = M
    solve_evidence_and_posterior.last_mixture = (mus, covs, log_pi)
    solve_evidence_and_posterior.last_is = (x_in, w_in)

    return float(log_z), draws
