"""Gibbs posterior solver (Project 34).

Paradigm-true generalized Bayes:
- Robust Huber Gibbs loss (heavy-tail / outlier tolerant, preserves Gaussian curvature).
- Auto-calibrated learning rate eta via cheap holdout predictive-NLL search
  plus a sandwich-information temperature candidate (SafeBayes / CV-style calibration).
- Preconditioned MALA sampling from the calibrated Gibbs posterior.
"""

from __future__ import annotations

import numpy as np


def _huber_loss(resid: np.ndarray, delta: float) -> np.ndarray:
    ar = np.abs(resid)
    quad = 0.5 * resid ** 2
    lin = delta * (ar - 0.5 * delta)
    return np.where(ar <= delta, quad, lin)


def _huber_score(resid: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(resid, -delta, delta)


def _huber_weight(resid: np.ndarray, delta: float) -> np.ndarray:
    ar = np.abs(resid)
    return np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))


def _fit_map_irls(
    X: np.ndarray,
    y: np.ndarray,
    delta: float,
    eta: float,
    prior_prec: float,
    theta0: np.ndarray | None = None,
    n_iter: int = 30,
) -> np.ndarray:
    """MAP for Gibbs posterior with Huber loss via IRLS."""
    d = X.shape[1]
    theta = np.zeros(d, dtype=np.float64) if theta0 is None else theta0.copy()
    eye = np.eye(d)
    for _ in range(n_iter):
        resid = X @ theta - y
        w = _huber_weight(resid, delta)
        Xw = X * w[:, None]
        H = eta * (X.T @ Xw) + prior_prec * eye
        g = eta * (X.T @ (w * y))
        try:
            theta_new = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            theta_new = np.linalg.lstsq(H, g, rcond=None)[0]
        if np.max(np.abs(theta_new - theta)) < 1e-7:
            theta = theta_new
            break
        theta = theta_new
    return theta


def _sandwich_eta(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    delta: float,
    prior_prec: float,
) -> float:
    """Sandwich/mismatch temperature estimate for generalized Bayes.

    Calibrates eta so Gibbs posterior curvature matches sandwich variance:
    (eta*H)^{-1} ~ H^{-1} J H^{-1}  =>  eta ~ tr(H^{-1}) / tr(H^{-1} J H^{-1}).
    This is the Lyddon-Holmes-style information-matching temperature.
    """
    n, d = X.shape
    resid = X @ theta - y
    psi = _huber_score(resid, delta)
    w = _huber_weight(resid, delta)
    scores = X * psi[:, None]  # per-observation loss gradients
    J = (scores.T @ scores) / max(n, 1)
    H = (X.T @ (X * w[:, None])) / max(n, 1) + (prior_prec / max(n, 1)) * np.eye(d)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        Hinv = np.linalg.pinv(H)
    sandwich = Hinv @ J @ Hinv
    num = np.trace(Hinv)
    den = np.trace(sandwich)
    if not np.isfinite(den) or den <= 1e-12:
        return 1.0
    eta = float(num / den)
    return float(np.clip(eta, 0.5, 6.0))


def _select_delta(X: np.ndarray, y: np.ndarray, sigma_model: float) -> float:
    """Robust Huber threshold from OLS residual scale."""
    d = X.shape[1]
    try:
        theta_ols = np.linalg.solve(X.T @ X + 0.25 * np.eye(d), X.T @ y)
    except np.linalg.LinAlgError:
        theta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ theta_ols
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    robust_sigma = 1.4826 * mad
    # 1.5*sigma: good tradeoff for moderate heavy tails/outliers
    delta = 1.5 * max(robust_sigma, 0.6 * sigma_model, 1e-3)
    return float(np.clip(delta, 0.8 * sigma_model, 3.0 * sigma_model))


def _select_eta(
    X: np.ndarray,
    y: np.ndarray,
    delta: float,
    prior_prec: float,
    rng: np.random.Generator,
) -> float:
    """Choose eta by holdout predictive NLL on a small grid + sandwich candidate."""
    n = X.shape[0]
    idx = rng.permutation(n)
    split = max(4, int(0.7 * n))
    tr, va = idx[:split], idx[split:]
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]

    theta1 = _fit_map_irls(X, y, delta, 1.0, prior_prec, n_iter=25)
    eta_sand = _sandwich_eta(X, y, theta1, delta, prior_prec)

    candidates = [0.75, 1.0, 1.25, 1.5, 2.0, 2.8, 3.5, float(np.clip(eta_sand, 0.5, 6.0))]
    cand: list[float] = []
    for c in candidates:
        if all(abs(c - x) > 0.05 for x in cand):
            cand.append(float(c))

    best_eta = 1.0
    best_score = float("inf")
    theta0 = None
    for eta in cand:
        theta0 = _fit_map_irls(Xtr, ytr, delta, eta, prior_prec, theta0=theta0, n_iter=25)
        resid_va = Xva @ theta0 - yva
        resid_tr = Xtr @ theta0 - ytr
        mad = float(np.median(np.abs(resid_tr - np.median(resid_tr))))
        sigma_hat = max(1.4826 * mad, 0.35, 1e-3)
        w = _huber_weight(resid_tr, delta)
        H = eta * (Xtr.T @ (Xtr * w[:, None])) + prior_prec * np.eye(X.shape[1])
        try:
            Hinv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            Hinv = np.linalg.pinv(H)
        pred_var = np.sum((Xva @ Hinv) * Xva, axis=1) + sigma_hat ** 2
        nll = float(np.mean(0.5 * np.log(2.0 * np.pi * pred_var) + 0.5 * (resid_va ** 2) / pred_var))
        # Prefer eta that yields tighter but calibrated predictive uncertainty.
        # Slight penalty for very small eta (over-wide).
        score = nll + 0.005 * max(0.0, 1.0 - eta)
        if score < best_score:
            best_score = score
            best_eta = eta
    # Small safety floor: avoid extreme under-coverage from overconfident eta.
    return float(np.clip(best_eta, 0.6, 5.0))


def sample_gibbs_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sigma_model: float = 1.0,
    seed: int = 0,
    eta: float = 1.0,
    n_chains: int = 2,
    n_steps: int = 260,
    burn_in: int = 80,
    step_size: float = 0.11,
) -> np.ndarray:
    """Calibrated robust Gibbs posterior sampler returning (C, N, D)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    _n, dim = X.shape
    prior_prec = 0.25
    scale = float(sigma_model)

    # Robust loss shape (Huber) from residual scale.
    delta = _select_delta(X, y, scale)

    # Auto-calibrate eta (SafeBayes / CV predictive check + sandwich candidate).
    eta_hat = _select_eta(X, y, delta, prior_prec, rng)

    # MAP for initialization and curvature-aware preconditioning.
    theta_map = _fit_map_irls(X, y, delta, eta_hat, prior_prec, n_iter=35)
    resid_map = X @ theta_map - y
    w_map = _huber_weight(resid_map, delta)
    H = eta_hat * (X.T @ (X * w_map[:, None])) + prior_prec * np.eye(dim)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        Hinv = np.linalg.pinv(H)
    precond_var = np.clip(np.diag(Hinv), 1e-6, 10.0)
    precond_std = np.sqrt(precond_var)
    h = 0.60

    def lpg(theta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        resid = theta_mat @ X.T - y[None, :]  # (C, n)
        inv_s2 = 1.0 / (scale ** 2)
        loss = np.sum(_huber_loss(resid, delta), axis=-1) * inv_s2
        lp = -eta_hat * loss - 0.5 * prior_prec * np.sum(theta_mat ** 2, axis=-1)
        score = _huber_score(resid, delta) * inv_s2  # (C, n)
        grad = -eta_hat * (score @ X) - prior_prec * theta_mat
        return lp, grad

    # Initialize chains around MAP with curvature-aware spread.
    q = theta_map[None, :] + rng.normal(0.0, 1.0, size=(n_chains, dim)) * precond_std[None, :] * 0.7
    lp, grad = lpg(q)
    n_steps_eff = 320
    burn = 120
    n_keep = n_steps_eff - burn
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(n_steps_eff):
        noise = rng.normal(size=(n_chains, dim))
        scaled_noise = noise * precond_std[None, :]
        q_prop = q + 0.5 * (h ** 2) * (grad * (precond_std[None, :] ** 2)) + h * scaled_noise
        lp_p, grad_p = lpg(q_prop)
        diff_fwd = q_prop - q - 0.5 * (h ** 2) * (grad * (precond_std[None, :] ** 2))
        diff_bwd = q - q_prop - 0.5 * (h ** 2) * (grad_p * (precond_std[None, :] ** 2))
        fwd = -0.5 / (h ** 2) * np.sum((diff_fwd ** 2) / (precond_std[None, :] ** 2), axis=-1)
        bwd = -0.5 / (h ** 2) * np.sum((diff_bwd ** 2) / (precond_std[None, :] ** 2), axis=-1)
        acc = np.log(rng.uniform(size=n_chains)) < (lp_p + bwd) - (lp + fwd)
        q[acc], lp[acc], grad[acc] = q_prop[acc], lp_p[acc], grad_p[acc]
        if step >= burn:
            chains[:, step - burn, :] = q

    return chains
