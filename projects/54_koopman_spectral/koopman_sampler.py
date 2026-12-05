"""[MUTABLE] Koopman-Operator Spectral Sampler via EDMD.

Implements Extended Dynamic Mode Decomposition (EDMD) Koopman spectral
projection:
  1. Run a short burst of 8 dispersed MALA chains (<= 1,000 gradient evals via
     CountedTarget), adapting step size during burn-in and freezing it for
     time-homogeneous transition pairs (x_t, x_{t+1}).
  2. Lift transitions into an observable dictionary Psi(x) (constant, scaled
     coordinates, farthest-point RBFs, random Fourier features, and bounded
     score features) and fit the ridge-regularized Koopman matrix K.
  3. Extract the EDMD Perron-Frobenius stationary density-ratio weights
     u(x) = psi(x)^T G^{-1} v from the leading left eigenvector v (lambda ~ 1)
     and empirical Gram matrix G = (1/N) Psi(X)^T Psi(X).
  4. Cluster metastable modes using the top real right Koopman eigenfunctions
     (spectral gap selection) and construct an exact normalized GMM + Student-t
     mixture proposal with a single shared mix_g constant for unbiased Tier 2 IS.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget

MIX_G = 0.50


# ---------------------------------------------------------------------------
# Log-density helpers
# ---------------------------------------------------------------------------


def _log_mv_gaussian(x: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    diff = (x - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)


def _log_mv_student_t(x: np.ndarray, mean: np.ndarray, chol: np.ndarray, df: float) -> np.ndarray:
    d = x.shape[1]
    diff = (x - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * log_det
    )
    return log_c - 0.5 * (df + d) * np.log1p(quad / df)


def _safe_chol(cov: np.ndarray) -> np.ndarray:
    d = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    jitter = 1e-6
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    diag = np.maximum(np.diag(cov), 1e-3)
    return np.linalg.cholesky(np.diag(diag))


# ---------------------------------------------------------------------------
# MALA short-burst transition collection
# ---------------------------------------------------------------------------


def _collect_transitions(
    target: CountedTarget,
    dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect time-homogeneous post-burnin (x_t, x_{t+1}) MALA transitions.

    Budget: 8 chains * (1 init + 115 steps) = 928 grad evals (<= 1,000).
    """
    n_chains = 8
    n_steps = 115
    n_burn = 40
    target_acc = 0.574
    base_step = 0.15 / (max(dim, 1) ** (1.0 / 3.0))

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gx: list[np.ndarray] = []
    gy: list[np.ndarray] = []
    lps: list[np.ndarray] = []

    for c in range(n_chains):
        scale = 0.8 if c < 4 else 2.5
        x = rng.normal(0.0, scale, size=dim)
        lp_x, grad_x = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        lp_x_f = float(lp_x)
        g_x = np.asarray(grad_x, dtype=np.float64)
        if not (np.isfinite(lp_x_f) and np.all(np.isfinite(g_x))):
            x = rng.normal(0.0, 0.5, size=dim)
            lp_x, grad_x = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
            lp_x_f = float(lp_x)
            g_x = np.asarray(grad_x, dtype=np.float64)
            if not np.isfinite(lp_x_f):
                lp_x_f = -1e30
            g_x = np.where(np.isfinite(g_x), g_x, 0.0)

        log_step = float(np.log(base_step))
        grad_sq_ema = np.ones(dim, dtype=np.float64)
        diag_mass = np.ones(dim, dtype=np.float64)
        sqrt_mass = np.ones(dim, dtype=np.float64)
        inv_mass = np.ones(dim, dtype=np.float64)

        for step in range(n_steps):
            step_size = float(np.exp(log_step))
            g_norm = float(np.linalg.norm(g_x))
            g_clipped = g_x * min(1.0, 40.0 / max(g_norm, 1e-12))
            drift_f = x + 0.5 * step_size * (diag_mass * g_clipped)
            noise = rng.standard_normal(dim)
            x_prop = drift_f + np.sqrt(step_size) * (sqrt_mass * noise)

            lp_p, grad_p = target.value_and_grad(jnp.asarray(x_prop, dtype=jnp.float64))
            lp_p_f = float(lp_p)
            g_p = np.asarray(grad_p, dtype=np.float64)

            accepted = False
            acc_prob = 0.0
            if np.isfinite(lp_p_f) and np.all(np.isfinite(g_p)):
                gp_norm = float(np.linalg.norm(g_p))
                gp_clipped = g_p * min(1.0, 40.0 / max(gp_norm, 1e-12))
                drift_b = x_prop + 0.5 * step_size * (diag_mass * gp_clipped)
                log_q_f = -0.5 * float(np.sum(((x_prop - drift_f) ** 2) * inv_mass)) / step_size
                log_q_b = -0.5 * float(np.sum(((x - drift_b) ** 2) * inv_mass)) / step_size
                log_alpha = (lp_p_f + log_q_b) - (lp_x_f + log_q_f)
                acc_prob = float(np.exp(min(0.0, log_alpha)))
                if np.log(rng.uniform()) < min(0.0, log_alpha):
                    accepted = True

            x_next = x_prop if accepted else x.copy()
            lp_next = lp_p_f if accepted else lp_x_f
            g_next = g_p if accepted else g_x.copy()

            # Adapt step size and diagonal preconditioner during burn-in only; freeze afterward
            if step < n_burn:
                eta = 0.35 / ((step + 2.0) ** 0.6)
                log_step = float(np.clip(log_step + eta * (acc_prob - target_acc), np.log(1e-4), np.log(2.5)))
                g_safe = np.clip(g_next, -50.0, 50.0)
                grad_sq_ema = 0.85 * grad_sq_ema + 0.15 * (g_safe * g_safe)
                raw_m = 1.0 / (np.sqrt(grad_sq_ema) + 0.5)
                # Normalize geometric mean to 1 and clip for stability
                raw_m = raw_m / np.exp(float(np.mean(np.log(raw_m))))
                diag_mass = np.clip(raw_m, 0.1, 10.0)
                sqrt_mass = np.sqrt(diag_mass)
                inv_mass = 1.0 / diag_mass

            if step >= n_burn:
                xs.append(x.copy())
                ys.append(x_next.copy())
                gx.append(g_x.copy())
                gy.append(g_next.copy())
                lps.append(lp_x_f)

            x, lp_x_f, g_x = x_next, lp_next, g_next

    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    GX = np.asarray(gx, dtype=np.float64)
    GY = np.asarray(gy, dtype=np.float64)
    LPS = np.asarray(lps, dtype=np.float64)
    if X.shape[0] < 20:
        X = rng.normal(0.0, 1.0, size=(20, dim))
        Y = X + 0.01 * rng.standard_normal((20, dim))
        GX = np.zeros_like(X)
        GY = np.zeros_like(X)
        LPS = np.full(20, -1e6)
    return X, Y, GX, GY, LPS


# ---------------------------------------------------------------------------
# EDMD dictionary and Koopman operator
# ---------------------------------------------------------------------------


def _build_dictionary(
    X: np.ndarray,
    GX: np.ndarray,
    centers: np.ndarray,
    scale: np.ndarray,
    rff_w: np.ndarray,
    rff_b: np.ndarray,
    ref_mean: np.ndarray,
) -> np.ndarray:
    """Observable dictionary Psi(x): constant, linear, RBF, RFF, and score features."""
    Xs = (X - ref_mean[None, :]) / scale[None, :]
    n = Xs.shape[0]

    C = (centers - ref_mean[None, :]) / scale[None, :]
    d2 = np.sum((Xs[:, None, :] - C[None, :, :]) ** 2, axis=2)
    med_d2 = float(np.median(d2)) if d2.size > 0 else 1.0
    bw = max(med_d2, 1e-3)
    rbf = np.exp(-d2 / (2.0 * bw))

    proj = Xs @ rff_w.T + rff_b[None, :]
    rff = np.cos(proj) * np.sqrt(2.0 / max(rff_w.shape[0], 1))

    gnorm = np.linalg.norm(GX, axis=1, keepdims=True)
    gscaled = GX / (gnorm + 1.0)
    score_feats = gscaled @ rff_w[: min(8, rff_w.shape[0]), :].T

    const = np.ones((n, 1), dtype=np.float64)
    psi = np.concatenate([const, Xs, rbf, rff, score_feats], axis=1)
    return np.where(np.isfinite(psi), psi, 0.0)


def _fit_koopman(PsiX: np.ndarray, PsiY: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Fit finite-dimensional Koopman matrix K via ridge-regularized EDMD."""
    col_scale = np.std(PsiX, axis=0)
    col_scale = np.where(col_scale > 1e-8, col_scale, 1.0)
    Px = PsiX / col_scale[None, :]
    Py = PsiY / col_scale[None, :]

    n_feat = Px.shape[1]
    gram = Px.T @ Px
    gram += reg * n_feat / max(Px.shape[0], 1) * np.eye(n_feat)
    rhs = Px.T @ Py
    try:
        K_norm = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        K_norm = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    K = (K_norm / col_scale[:, None]) * col_scale[None, :]
    return np.where(np.isfinite(K), K, 0.0)


def _stationary_weights_from_koopman(
    K: np.ndarray, PsiX: np.ndarray, reg: float = 1e-2
) -> tuple[np.ndarray, np.ndarray]:
    """Compute EDMD Perron-Frobenius stationary density-ratio weights u = PsiX @ G^{-1} v.

    For left eigenvector v of K (K^T v = lambda v, lambda ~ 1), the Perron-Frobenius
    density ratio pi(x) / mu(x) in the Psi basis satisfies G u_coeff = v where
    G = (1/N) Psi(X)^T Psi(X) is the empirical Gram matrix.
    """
    n, n_feat = PsiX.shape
    try:
        eigvals, eigvecs = np.linalg.eig(K.T)
    except np.linalg.LinAlgError:
        return np.full(n, 1.0 / n), np.array([1.0])

    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    v = np.real(eigvecs[:, idx])

    # Empirical Gram matrix G = (1/N) PsiX^T PsiX + reg * I
    G = (PsiX.T @ PsiX) / max(n, 1)
    G_reg = G + reg * (float(np.trace(G)) / max(n_feat, 1) + 1e-6) * np.eye(n_feat)
    try:
        u_coeff = np.linalg.solve(G_reg, v)
    except np.linalg.LinAlgError:
        u_coeff = np.linalg.lstsq(G_reg, v, rcond=None)[0]

    u = PsiX @ u_coeff
    u = np.where(np.isfinite(u), u, 0.0)
    if float(np.sum(u)) < 0.0:
        u = -u

    # Clip non-positive density-ratio estimates and normalize
    u_pos = np.maximum(u, 0.0)
    u_sum = float(np.sum(u_pos))
    if u_sum <= 1e-12 or not np.isfinite(u_sum):
        w = np.full(n, 1.0 / n)
    else:
        w = u_pos / u_sum
        # Mild floor so finite-sample EDMD noise does not zero out valid snapshots
        w = 0.85 * w + 0.15 * (1.0 / n)
        w = w / float(np.sum(w))

    eigvals_real = np.sort(np.real(eigvals))[::-1]
    return w, eigvals_real


def _spectral_cluster_labels(PsiX: np.ndarray, K: np.ndarray, max_clusters: int = 8) -> np.ndarray:
    """Cluster snapshots using leading real Koopman eigenfunctions (PCCA+-like)."""
    n = PsiX.shape[0]
    try:
        eigvals, eigvecs = np.linalg.eig(K)
    except np.linalg.LinAlgError:
        return np.zeros(n, dtype=int)

    order = np.argsort(-np.real(eigvals))
    sel = []
    for i in order:
        ev = eigvals[i]
        if abs(np.imag(ev)) > 0.15 or np.real(ev) < 0.70:
            continue
        vec = np.real(eigvecs[:, i])
        if not np.all(np.isfinite(vec)):
            continue
        # Skip near-constant trivial eigenfunction
        vals = PsiX @ vec
        if float(np.std(vals)) < 1e-6:
            continue
        sel.append(i)
        if len(sel) >= max_clusters:
            break

    if len(sel) < 1:
        return np.zeros(n, dtype=int)

    # Number of metastable clusters from slow eigenmodes
    n_clusters = min(max_clusters, max(2, len(sel) + 1))
    feats = np.real(PsiX @ eigvecs[:, sel])
    feats = np.where(np.isfinite(feats), feats, 0.0)
    mu = np.mean(feats, axis=0)
    sd = np.std(feats, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    feats = (feats - mu) / sd

    rng_local = np.random.default_rng(0)
    centers_idx = [int(rng_local.integers(0, n))]
    for _ in range(1, n_clusters):
        d2 = np.min(
            np.sum((feats[:, None, :] - feats[np.array(centers_idx)][None, :, :]) ** 2, axis=2),
            axis=1,
        )
        probs = d2 + 1e-12
        probs = probs / probs.sum()
        centers_idx.append(int(rng_local.choice(n, p=probs)))
    centers_f = feats[np.array(centers_idx)].copy()

    labels = np.zeros(n, dtype=int)
    for _ in range(25):
        d2 = np.sum((feats[:, None, :] - centers_f[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                centers_f[k] = feats[mask].mean(axis=0)
            else:
                centers_f[k] = feats[rng_local.integers(0, n)]
    return labels


# ---------------------------------------------------------------------------
# Proposal builder and exact mixture sampler / evaluator
# ---------------------------------------------------------------------------


def _build_proposal(
    X: np.ndarray,
    sample_w: np.ndarray,
    labels: np.ndarray,
    dim: int,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray]], list[tuple[float, np.ndarray, np.ndarray, float]]]:
    """Build exact normalized GMM + Student-t mixture components from spectral clusters."""
    unique = np.unique(labels)
    comps_g: list[tuple[float, np.ndarray, np.ndarray]] = []
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]] = []

    global_mean = np.average(X, axis=0, weights=sample_w)
    diff = X - global_mean[None, :]
    global_cov = (diff * sample_w[:, None]).T @ diff
    global_cov = 0.5 * (global_cov + global_cov.T)
    global_diag = np.maximum(np.diag(global_cov), 0.1)
    global_cov_reg = 0.85 * global_cov + 0.15 * np.diag(global_diag) + 0.05 * np.eye(dim)
    global_chol = _safe_chol(global_cov_reg)

    min_cluster_size = max(4, dim // 3)
    for k in unique:
        idx_k = np.where(labels == k)[0]
        if idx_k.size < min_cluster_size:
            continue
        w_k = sample_w[idx_k]
        w_k_sum = float(np.sum(w_k))
        if w_k_sum <= 1e-12:
            w_k = np.full(idx_k.size, 1.0 / idx_k.size)
            w_k_sum = float(idx_k.size) / float(X.shape[0])
        else:
            w_k = w_k / w_k_sum

        Xk = X[idx_k]
        mu = np.average(Xk, axis=0, weights=w_k)
        dk = Xk - mu[None, :]
        cov = (dk * w_k[:, None]).T @ dk
        cov = 0.5 * (cov + cov.T)

        # Adaptive shrinkage toward local diagonal (preserves separated modes without cross-mode inflation)
        n_eff = 1.0 / max(float(np.sum(w_k * w_k)), 1e-12)
        shrink = float(np.clip(0.5 * dim / (n_eff + dim), 0.08, 0.55))
        local_diag = np.maximum(np.diag(cov), 0.05 * global_diag)
        cov_reg = ((1.0 - shrink) * cov + shrink * np.diag(local_diag)) * 1.15 + 1e-2 * np.eye(dim)
        chol = _safe_chol(cov_reg)
        comps_g.append((max(w_k_sum, 1e-6), mu, chol))

    if not comps_g:
        comps_g = [(1.0, global_mean, global_chol)]
    total_g = sum(c[0] for c in comps_g)
    comps_g = [(c[0] / total_g, c[1], c[2]) for c in comps_g]

    # Add a small global Gaussian component for coverage
    comps_g = [(0.88 * w, mu, chol) for (w, mu, chol) in comps_g]
    comps_g.append((0.12, global_mean, global_chol))
    total_g = sum(c[0] for c in comps_g)
    comps_g = [(c[0] / total_g, c[1], c[2]) for c in comps_g]

    # Heavy-tailed Student-t mirror of every local component + broad global defensive Student-t
    for w, mu, chol in comps_g[:-1]:
        comps_t.append((0.82 * w, mu, chol, 5.0))
    comps_t.append((0.18, global_mean, _safe_chol(global_cov_reg * 1.4), 4.0))
    total_t = sum(c[0] for c in comps_t)
    comps_t = [(c[0] / total_t, c[1], c[2], c[3]) for c in comps_t]

    return comps_g, comps_t


def _sample_mixture(
    comps_g: list[tuple[float, np.ndarray, np.ndarray]],
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]],
    dim: int,
    n_samples: int,
    rng: np.random.Generator,
    mix_g: float = MIX_G,
) -> np.ndarray:
    """Exact i.i.d. ancestral sampling from the GMM + Student-t mixture."""
    n_g = int(rng.binomial(n_samples, mix_g))
    n_t = n_samples - n_g

    samples = np.empty((n_samples, dim), dtype=np.float64)

    if n_g > 0:
        g_weights = np.array([c[0] for c in comps_g], dtype=np.float64)
        g_weights = g_weights / g_weights.sum()
        g_idx = rng.choice(len(comps_g), size=n_g, p=g_weights)
        z_g = rng.standard_normal((n_g, dim))
        for k, (_, mu, chol) in enumerate(comps_g):
            mask = g_idx == k
            if np.any(mask):
                samples[:n_g][mask] = mu[None, :] + z_g[mask] @ chol.T

    if n_t > 0:
        t_weights = np.array([c[0] for c in comps_t], dtype=np.float64)
        t_weights = t_weights / t_weights.sum()
        t_idx = rng.choice(len(comps_t), size=n_t, p=t_weights)
        z_t = rng.standard_normal((n_t, dim))
        for k, (_, mu, chol, df) in enumerate(comps_t):
            mask = t_idx == k
            cnt = int(np.sum(mask))
            if cnt > 0:
                chi2 = rng.chisquare(df, size=cnt)
                scale = np.sqrt(df / np.maximum(chi2, 1e-12))
                samples[n_g:][mask] = mu[None, :] + (z_t[mask] @ chol.T) * scale[:, None]

    perm = rng.permutation(n_samples)
    return samples[perm]


def _make_log_q_fn(
    comps_g: list[tuple[float, np.ndarray, np.ndarray]],
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]],
    mix_g: float = MIX_G,
) -> Callable[[np.ndarray], np.ndarray]:
    mix_t = 1.0 - mix_g

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]

        g_terms = [
            _log_mv_gaussian(x_arr, mu, chol) + np.log(max(w, 1e-300))
            for w, mu, chol in comps_g
        ]
        log_g_mix = logsumexp(np.column_stack(g_terms), axis=1)

        t_terms = [
            _log_mv_student_t(x_arr, mu, chol, df) + np.log(max(w, 1e-300))
            for w, mu, chol, df in comps_t
        ]
        log_t_mix = logsumexp(np.column_stack(t_terms), axis=1)

        return logsumexp(
            np.column_stack([log_g_mix + np.log(mix_g), log_t_mix + np.log(mix_t)]),
            axis=1,
        )

    return log_q_fn


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def koopman_importance_sample(
    target: CountedTarget,
    dim: int,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit EDMD Koopman spectral proposal and return ``(samples, log_q, log_q_fn)``."""
    rng = np.random.default_rng(seed)

    # 1) Collect short-burst MALA transitions (<= 1000 grad evals)
    X, Y, GX, GY, LPS = _collect_transitions(target, dim, rng)

    # 2) Build observable dictionary
    ref_mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)

    n_centers = min(35, max(12, X.shape[0] // 18))
    lp_for_centers = np.where(np.isfinite(LPS), LPS, -1e30)
    first = int(np.argmax(lp_for_centers))
    chosen = [first]
    dmin = np.sum((X - X[first]) ** 2, axis=1)
    for _ in range(1, n_centers):
        probs = dmin + 1e-12
        probs = probs / probs.sum()
        cand = int(rng.choice(X.shape[0], p=probs))
        chosen.append(cand)
        dmin = np.minimum(dmin, np.sum((X - X[cand]) ** 2, axis=1))
    centers = X[np.array(chosen, dtype=int)]

    n_rff = min(24, 2 * dim + 8)
    rff_w = rng.standard_normal((n_rff, dim)) / np.sqrt(max(dim, 1))
    rff_b = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)

    PsiX = _build_dictionary(X, GX, centers, scale, rff_w, rff_b, ref_mean)
    PsiY = _build_dictionary(Y, GY, centers, scale, rff_w, rff_b, ref_mean)

    # 3) Fit Koopman operator K via regularized EDMD
    K = _fit_koopman(PsiX, PsiY, reg=1e-3)

    # 4) Extract EDMD Perron-Frobenius stationary density-ratio weights
    sample_w, _eigvals = _stationary_weights_from_koopman(K, PsiX)

    # 5) Spectral clustering on Koopman eigenfunctions (metastable mode discovery)
    labels = _spectral_cluster_labels(PsiX, K, max_clusters=8)

    # 6) Build exact normalized mixture proposal with shared MIX_G
    comps_g, comps_t = _build_proposal(X, sample_w, labels, dim)
    log_q_fn = _make_log_q_fn(comps_g, comps_t, mix_g=MIX_G)

    samples = _sample_mixture(comps_g, comps_t, dim, n_samples, rng, mix_g=MIX_G)
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
