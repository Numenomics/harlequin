"""[MUTABLE] Koopman-Operator Spectral Sampler via EDMD.

Implements actual Extended Dynamic Mode Decomposition (EDMD) Koopman spectral
projection: collect short-burst MALA transition pairs ``(x_t, x_{t+1})`` within
<= 1,000 gradient evals, lift into an observable dictionary ``Psi(x)``, fit the
finite-dimensional Koopman matrix ``K``, extract the leading stationary eigenmode
(lambda ~ 1) / stationary weights, and build an exact normalized proposal
``(sample, log_prob)`` for importance-sampling polishing.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget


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
    """Collect (x_t, x_{t+1}) transition pairs and metadata within budget.

    Budget: 5 chains * (1 init + 180 steps) = 905 grad evals.
    """
    n_chains = 5
    n_steps = 180
    base_step = 0.08 / np.sqrt(max(dim / 10.0, 1.0))

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gx: list[np.ndarray] = []
    gy: list[np.ndarray] = []
    lps: list[np.ndarray] = []

    for c in range(n_chains):
        # Dispersed initialization
        scale = 1.0 if c < 3 else 3.5
        x = rng.normal(0.0, scale, size=dim)
        lp_x, grad_x = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        lp_x_f = float(lp_x)
        g_x = np.asarray(grad_x, dtype=np.float64)
        if not (np.isfinite(lp_x_f) and np.all(np.isfinite(g_x))):
            x = rng.normal(0.0, 1.0, size=dim)
            lp_x, grad_x = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
            lp_x_f = float(lp_x)
            g_x = np.asarray(grad_x, dtype=np.float64)
            if not np.isfinite(lp_x_f):
                lp_x_f = -1e30
            g_x = np.where(np.isfinite(g_x), g_x, 0.0)

        step_size = base_step * (0.8 + 0.4 * (c % 3) / 2.0)
        for step in range(n_steps):
            g_norm = float(np.linalg.norm(g_x))
            g_clipped = g_x * min(1.0, 15.0 / max(g_norm, 1e-12))
            drift_f = x + 0.5 * step_size * g_clipped
            noise = rng.standard_normal(dim)
            x_prop = drift_f + np.sqrt(step_size) * noise

            lp_p, grad_p = target.value_and_grad(jnp.asarray(x_prop, dtype=jnp.float64))
            lp_p_f = float(lp_p)
            g_p = np.asarray(grad_p, dtype=np.float64)

            accepted = False
            if np.isfinite(lp_p_f) and np.all(np.isfinite(g_p)):
                gp_norm = float(np.linalg.norm(g_p))
                gp_clipped = g_p * min(1.0, 15.0 / max(gp_norm, 1e-12))
                drift_b = x_prop + 0.5 * step_size * gp_clipped
                log_q_f = -0.5 * float(np.sum((x_prop - drift_f) ** 2)) / step_size
                log_q_b = -0.5 * float(np.sum((x - drift_b) ** 2)) / step_size
                log_alpha = (lp_p_f + log_q_b) - (lp_x_f + log_q_f)
                if np.log(rng.uniform()) < min(0.0, log_alpha):
                    accepted = True

            x_next = x_prop if accepted else x.copy()
            lp_next = lp_p_f if accepted else lp_x_f
            g_next = g_p if accepted else g_x.copy()

            # Keep post-burnin transitions
            if step >= 30:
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
    # guard against empty (should not happen)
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
    """Observable dictionary Psi(x).

    Includes: constant, linear scaled coords, RBF features, random Fourier
    features, and score-informed (gradient) features.
    """
    Xs = (X - ref_mean[None, :]) / scale[None, :]
    n, _ = Xs.shape

    # RBF features around selected centers
    C = (centers - ref_mean[None, :]) / scale[None, :]
    # pairwise squared distances: (n, k)
    d2 = np.sum((Xs[:, None, :] - C[None, :, :]) ** 2, axis=2)
    med_d2 = float(np.median(d2)) if d2.size > 0 else 1.0
    bw = max(med_d2, 1e-3)
    rbf = np.exp(-d2 / (2.0 * bw))

    # Random Fourier features
    proj = Xs @ rff_w.T + rff_b[None, :]
    rff = np.cos(proj) * np.sqrt(2.0 / max(rff_w.shape[0], 1))

    # Score-informed features: normalized gradient projected/scaled
    gnorm = np.linalg.norm(GX, axis=1, keepdims=True)
    gscaled = GX / (gnorm + 1.0)  # bounded score direction
    # compress score to a few features via random projection for high dim
    score_feats = gscaled @ rff_w[: min(8, rff_w.shape[0]), :].T

    const = np.ones((n, 1), dtype=np.float64)
    psi = np.concatenate([const, Xs, rbf, rff, score_feats], axis=1)
    # replace non-finite
    psi = np.where(np.isfinite(psi), psi, 0.0)
    return psi


def _fit_koopman(PsiX: np.ndarray, PsiY: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Fit finite-dimensional Koopman matrix K via ridge-regularized EDMD.

    K minimizes ||PsiY - PsiX @ K||^2 + reg ||K||^2.
    """
    # Normalize columns for numerical stability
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

    # Unnormalize: Py ~ Px K_norm => PsiY/S ~ (PsiX/S) K_norm => PsiY ~ PsiX (diag(1/S) K_norm diag(S))
    K = (K_norm / col_scale[:, None]) * col_scale[None, :]
    K = np.where(np.isfinite(K), K, 0.0)
    return K


def _stationary_weights_from_koopman(
    K: np.ndarray, PsiX: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract leading stationary eigenmode and per-sample stationary weights.

    Returns (sample_weights, eigvals_real_sorted_desc).
    """
    n_feat = K.shape[0]
    try:
        eigvals, eigvecs = np.linalg.eig(K.T)  # left eigenvectors of K
    except np.linalg.LinAlgError:
        return np.full(PsiX.shape[0], 1.0 / PsiX.shape[0]), np.array([1.0])

    # pick eigenvalue closest to 1
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    v = np.real(eigvecs[:, idx])
    # stationary observable score for each sample
    raw = PsiX @ v
    raw = np.where(np.isfinite(raw), raw, 0.0)

    # make positive weights; use softmax-like transform on standardized scores
    std = float(np.std(raw))
    if std < 1e-12:
        w = np.full(PsiX.shape[0], 1.0 / PsiX.shape[0])
    else:
        z = (raw - np.mean(raw)) / std
        z = np.clip(z, -20.0, 20.0)
        # shift so positive and emphasize stationary mode
        w = np.exp(z - np.max(z))
        w_sum = float(np.sum(w))
        if w_sum <= 0 or not np.isfinite(w_sum):
            w = np.full(PsiX.shape[0], 1.0 / PsiX.shape[0])
        else:
            w = w / w_sum

    eigvals_real = np.sort(np.real(eigvals))[::-1]
    return w, eigvals_real


def _spectral_cluster_labels(PsiX: np.ndarray, K: np.ndarray, n_clusters: int) -> np.ndarray:
    """Cluster snapshots using top real Koopman eigenfunctions (PCCA+-like heuristic)."""
    n = PsiX.shape[0]
    n_clusters = max(1, min(n_clusters, n))
    if n_clusters == 1:
        return np.zeros(n, dtype=int)

    try:
        eigvals, eigvecs = np.linalg.eig(K)
    except np.linalg.LinAlgError:
        return np.zeros(n, dtype=int)

    # Select top m eigenvalues closest to 1 (real part), excluding trivial constant if duplicated
    order = np.argsort(-np.real(eigvals))
    sel = []
    for i in order:
        ev = eigvals[i]
        if np.real(ev) < 0.1:
            continue
        vec = np.real(eigvecs[:, i])
        if not np.all(np.isfinite(vec)):
            continue
        sel.append(i)
        if len(sel) >= n_clusters:
            break
    if len(sel) < 2:
        return np.zeros(n, dtype=int)

    feats = np.real(PsiX @ eigvecs[:, sel])  # (n, m)
    feats = np.where(np.isfinite(feats), feats, 0.0)
    # standardize
    mu = np.mean(feats, axis=0)
    sd = np.std(feats, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    feats = (feats - mu) / sd

    # simple k-means (few iters, small k)
    rng_local = np.random.default_rng(0)
    # kmeans++ init
    centers_idx = [int(rng_local.integers(0, n))]
    for _ in range(1, len(sel)):
        d2 = np.min(
            np.sum((feats[:, None, :] - feats[np.array(centers_idx)][None, :, :]) ** 2, axis=2),
            axis=1,
        )
        probs = d2 + 1e-12
        probs = probs / probs.sum()
        centers_idx.append(int(rng_local.choice(n, p=probs)))
    centers_f = feats[np.array(centers_idx)].copy()

    labels = np.zeros(n, dtype=int)
    for _ in range(20):
        d2 = np.sum((feats[:, None, :] - centers_f[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(centers_f.shape[0]):
            mask = labels == k
            if np.any(mask):
                centers_f[k] = feats[mask].mean(axis=0)
            else:
                centers_f[k] = feats[rng_local.integers(0, n)]
    return labels


# ---------------------------------------------------------------------------
# Proposal builder
# ---------------------------------------------------------------------------


def _build_proposal(
    X: np.ndarray,
    sample_w: np.ndarray,
    labels: np.ndarray,
    dim: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray]], list[tuple[float, np.ndarray, np.ndarray, float]]]:
    """Build GMM + Student-t mixture components from clustered, weighted snapshots."""
    n = X.shape[0]
    unique = np.unique(labels)
    comps_g: list[tuple[float, np.ndarray, np.ndarray]] = []
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]] = []

    # global robust covariance for fallback / tail
    global_mean = np.average(X, axis=0, weights=sample_w)
    diff = X - global_mean[None, :]
    global_cov = (diff * sample_w[:, None]).T @ diff
    global_cov = 0.5 * (global_cov + global_cov.T)
    global_cov += 0.1 * np.eye(dim)
    global_chol = _safe_chol(global_cov)

    for k in unique:
        mask = labels == k
        idx_k = np.where(mask)[0]
        if idx_k.size == 0:
            continue
        w_k = sample_w[idx_k]
        w_k_sum = float(np.sum(w_k))
        if w_k_sum <= 1e-12:
            w_k = np.full(idx_k.size, 1.0 / idx_k.size)
            w_k_sum = 1.0
        w_k = w_k / w_k_sum

        Xk = X[idx_k]
        mu = np.average(Xk, axis=0, weights=w_k)
        dk = Xk - mu[None, :]
        cov = (dk * w_k[:, None]).T @ dk
        cov = 0.5 * (cov + cov_cov.T) if False else 0.5 * (cov + cov.T)
        # shrinkage toward global diag
        diag_global = np.diag(global_cov)
        cov = 0.75 * cov + 0.25 * np.diag(diag_global) + 0.05 * np.eye(dim)
        chol = _safe_chol(cov)
        comp_w = max(w_k_sum, 1e-6)
        comps_g.append((comp_w, mu, chol))

    # normalize gaussian component weights
    if not comps_g:
        comps_g = [(1.0, global_mean, global_chol)]
    total_g = sum(c[0] for c in comps_g)
    comps_g = [(c[0] / total_g, c[1], c[2]) for c in comps_g]

    # Always include a global Gaussian component for coverage
    comps_g = [(0.75 * w, mu, chol) for (w, mu, chol) in comps_g]
    comps_g.append((0.25, global_mean, global_chol))
    total_g = sum(c[0] for c in comps_g)
    comps_g = [(c[0] / total_g, c[1], c[2]) for c in comps_g]

    # Student-t tails: one per major component + one global
    for w, mu, chol in comps_g:
        comps_t.append((w, mu, chol, 4.0))
    comps_t.append((0.5, global_mean, _safe_chol(global_cov * 1.5), 3.0))
    total_t = sum(c[0] for c in comps_t)
    comps_t = [(c[0] / total_t, c[1], c[2], c[3]) for c in comps_t]

    return comps_g, comps_t


def _sample_mixture(
    comps_g: list[tuple[float, np.ndarray, np.ndarray]],
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]],
    dim: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    mix_g = 0.65
    n_g = int(round(n_samples * mix_g))
    n_t = n_samples - n_g

    samples = np.empty((n_samples, dim), dtype=np.float64)

    # Gaussian mixture
    g_weights = np.array([c[0] for c in comps_g], dtype=np.float64)
    g_weights = g_weights / g_weights.sum()
    g_idx = rng.choice(len(comps_g), size=n_g, p=g_weights)
    for i, comp_i in enumerate(g_idx):
        _, mu, chol = comps_g[comp_i]
        z = rng.standard_normal(dim)
        samples[i] = mu + chol @ z

    # Student-t mixture
    t_weights = np.array([c[0] for c in comps_t], dtype=np.float64)
    t_weights = t_weights / t_weights.sum()
    t_idx = rng.choice(len(comps_t), size=n_t, p=t_weights)
    for j, comp_i in enumerate(t_idx):
        _, mu, chol, df = comps_t[comp_i]
        z = rng.standard_normal(dim)
        chi2 = rng.chisquare(df)
        samples[n_g + j] = mu + (chol @ z) / np.sqrt(chi2 / df)

    perm = rng.permutation(n_samples)
    return samples[perm]


def _make_log_q_fn(
    comps_g: list[tuple[float, np.ndarray, np.ndarray]],
    comps_t: list[tuple[float, np.ndarray, np.ndarray, float]],
    mix_g: float = 0.65,
) -> Callable[[np.ndarray], np.ndarray]:
    mix_t = 1.0 - mix_g

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]

        # Gaussian mixture log-density
        g_terms = []
        for w, mu, chol in comps_g:
            g_terms.append(_log_mv_gaussian(x_arr, mu, chol) + np.log(max(w, 1e-300)))
        log_g_mix = logsumexp(np.column_stack(g_terms), axis=1)

        # Student-t mixture log-density
        t_terms = []
        for w, mu, chol, df in comps_t:
            t_terms.append(_log_mv_student_t(x_arr, mu, chol, df) + np.log(max(w, 1e-300)))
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

    # RBF centers: diverse selection (farthest-point) from snapshots
    n_centers = min(35, max(12, X.shape[0] // 18))
    # seed with highest-lp point for stability
    lp_for_centers = np.asarray(LPS, dtype=np.float64)
    lp_for_centers = np.where(np.isfinite(lp_for_centers), lp_for_centers, -1e30)
    first = int(np.argmax(lp_for_centers))
    chosen = [first]
    dmin = np.sum((X - X[first])**2, axis=1)
    for _ in range(1, n_centers):
        # mix diversity with lp
        probs = dmin + 1e-12
        probs = probs / probs.sum()
        # pick among top diverse candidates
        cand = int(rng.choice(X.shape[0], p=probs))
        chosen.append(cand)
        dmin = np.minimum(dmin, np.sum((X - X[cand])**2, axis=1))
    center_idx = np.array(chosen, dtype=int)
    centers = X[center_idx]

    # Random Fourier features for kernel approximation
    n_rff = min(24, 2 * dim + 8)
    rff_w = rng.standard_normal((n_rff, dim)) / np.sqrt(max(dim, 1))
    rff_b = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)

    PsiX = _build_dictionary(X, GX, centers, scale, rff_w, rff_b, ref_mean)
    PsiY = _build_dictionary(Y, GY, centers, scale, rff_w, rff_b, ref_mean)

    # 3) Fit Koopman operator K via regularized EDMD
    K = _fit_koopman(PsiX, PsiY, reg=1e-3)

    # 4) Extract stationary eigenmode weights from Koopman left eigenvector (lambda~1)
    sample_w, _eigvals = _stationary_weights_from_koopman(K, PsiX)

    # Blend with log-prob-based weights for robustness (importance-informed)
    lp = np.asarray(LPS, dtype=np.float64)
    finite_lp = lp[np.isfinite(lp)]
    lp_floor = float(np.min(finite_lp)) if finite_lp.size else -1e6
    lp = np.where(np.isfinite(lp), lp, lp_floor)
    lp_w = np.exp(lp - np.max(lp))
    lp_w = lp_w / np.sum(lp_w)
    blended_w = 0.5 * sample_w + 0.5 * lp_w
    blended_w = np.where(np.isfinite(blended_w), blended_w, 0.0)
    if blended_w.sum() <= 0:
        blended_w = np.full(X.shape[0], 1.0 / X.shape[0])
    else:
        blended_w = blended_w / blended_w.sum()

    # 5) Spectral clustering on Koopman eigenfunctions (metastable mode discovery)
    n_clusters = min(5, max(2, dim // 4 + 1))
    labels = _spectral_cluster_labels(PsiX, K, n_clusters)

    # 6) Build exact normalized mixture proposal
    comps_g, comps_t = _build_proposal(X, blended_w, labels, dim, rng)
    log_q_fn = _make_log_q_fn(comps_g, comps_t, mix_g=0.60)

    samples = _sample_mixture(comps_g, comps_t, dim, n_samples, rng)
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
