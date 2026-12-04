"""Cross-Dimensional RJMCMC: Laplace-coupled full-refresh birth/death kernels.

Paradigm-true reversible trans-dimensional sampler (Green 1995 ratio; Laplace /
empirical-moment guided switching in the spirit of Brooks, Giudici & Roberts 2003):

1. One-time per-model Laplace fits: mode ``m_k`` and covariance
   ``S_k = (-Hessian log p)^{-1}`` (Cholesky ``L_k``) via guarded damped Newton
   with central finite differences (a few hundred budgeted log-joint calls).
2. Within-model preconditioned RWM: ``theta + (rw_scale/sqrt(k)) * L_k xi``.
3. Birth/death diffeomorphism between neighboring models M_k <-> M_{k+1}
   (invertible, Jacobian-tractable, moment matched):
     birth k -> k+1:  xi = L_k^{-1}(theta - m_k);  w = [xi; z],  z ~ N(0,1);
                      theta' = m_{k+1} + L_{k+1} w
     death k+1 -> k:  w = L_{k+1}^{-1}(theta' - m_{k+1});  z = w[k];
                      theta_new = m_k + L_k w[:k]
   The forward Jacobian is exactly ``|J| = det L_{k+1} / det L_k`` (block
   factorization), and it enters the Green ratio, so cross-dimensional
   detailed balance holds exactly for ANY (m_k, L_k); matching them to the
   posterior makes the switch acceptance ~1.
4. Boundary-aware direction selection: at ``k = 1`` always propose birth, at
   ``k = max_k`` always propose death; the interior birth probability ``q_up``
   is estimated from pooled burn-in model visits (``v_{k+1}/v_k``, clipped)
   and then FROZEN, so the kept sampling phase runs one fixed, exactly
   reversible kernel with stationary law p(M_k, beta_k | D).  Tuning
   ``q_up ~ p(M_{k+1})/p(M_k)`` equalizes the Green ratio in both directions
   of each model-switch edge, which saturates the flux (max switch rate)
   achievable under exact detailed balance.
"""

from __future__ import annotations

import numpy as np

_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _phi0_log(z: float) -> float:
    """Log density of N(0, 1) at ``z``."""
    return -0.5 * z * z - _LOG_SQRT_2PI


def _num_grad(f, x: np.ndarray, h: float) -> np.ndarray:
    g = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2.0 * h)
    return g


def _num_hess(f, x: np.ndarray, h: float) -> np.ndarray:
    k = x.size
    H = np.empty((k, k))
    f0 = f(x)
    for i in range(k):
        e = np.zeros_like(x)
        e[i] = h
        H[i, i] = (f(x + e) - 2.0 * f0 + f(x - e)) / (h * h)
    for i in range(k):
        for j in range(i + 1, k):
            ei = np.zeros_like(x)
            ei[i] = h
            ej = np.zeros_like(x)
            ej[j] = h
            H[i, j] = H[j, i] = (
                f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            ) / (4.0 * h * h)
    return H


def _laplace_fit(log_joint_fn, k: int, prior_std: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Laplace fit for model ``k``: returns ``(mode, chol(S), 0.5*logdet(S))``.

    Falls back to the prior N(0, prior_std^2) if linear algebra fails, which
    keeps every downstream kernel exact (only less efficient).
    """
    def f(t: np.ndarray) -> float:
        v = float(log_joint_fn(k, t))
        return v if np.isfinite(v) else -1e300

    x = np.zeros(k)
    h = 1e-4 * max(float(prior_std), 1.0)
    H = _num_hess(f, x, h)
    for it in range(12):
        g = _num_grad(f, x, h)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        f0 = f(x)
        t = 1.0
        moved = False
        for _ in range(6):
            xn = x + t * step
            if f(xn) > f0:
                x = xn
                moved = True
                break
            t *= 0.5
        if not moved or t * float(np.max(np.abs(step))) < 1e-11:
            break
        if it % 4 == 3:
            H = _num_hess(f, x, h)
    H = _num_hess(f, x, h)
    prec = -0.5 * (H + H.T)  # posterior precision (pos. def. at an interior mode)
    eye = np.eye(k)
    scale = max(float(prior_std), 1.0)
    for j in range(6):
        try:
            cov = np.linalg.solve(prec + (10.0**j) * 1e-10 / scale**2 * eye, eye)
            cov = 0.5 * (cov + cov.T)
            chol = np.linalg.cholesky(cov)
            return x, chol, 0.5 * float(np.linalg.slogdet(cov)[1])
        except np.linalg.LinAlgError:
            continue
    return np.zeros(k), scale * eye, k * float(np.log(scale))


def run_rjmcmc(
    log_joint_fn,
    prior_std: float,
    max_k: int = 3,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 5500,
    burn_in: int = 700,
    rw_scale: float = 2.4,
    adapt_start: int = 150,
    adapt_end: int = 700,) -> tuple[np.ndarray, np.ndarray]:
    """Run Laplace-coupled RJMCMC across nested models k in {1, ..., max_k}.

    Args:
        log_joint_fn: Callable ``(k, beta_k) -> log p(D, beta_k, M_k)``.
        prior_std: Prior standard deviation ``sigma_b`` (fallback proposal scale).
        max_k: Maximum model dimension (default 3).
        seed: RNG seed.
        n_chains: Number of independent chains.
        n_steps: Steps per chain (first ``burn_in`` discarded).
        burn_in: Discarded warm-in steps per chain.
        rw_scale: RWM scaling factor (proposal covariance is chol(S_k) scaled).
        adapt_start/adapt_end: Burn-in window used to estimate interior birth
            probabilities ``q_up``; frozen afterwards.

    Returns:
        k_chains: Integer array ``(n_chains, n_kept)`` of visited model indices.
        beta_chains: Float array ``(n_chains, n_kept, max_k)`` zero-padded for
            inactive dims.
    """
    rng = np.random.default_rng(seed)
    n_kept = n_steps - burn_in
    k_chains = np.zeros((n_chains, n_kept), dtype=np.int64)
    beta_chains = np.zeros((n_chains, n_kept, max_k), dtype=np.float64)

    # ---------- one-time Laplace fits (shared across chains) ----------
    fits: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for k in range(1, max_k + 1):
        fits[k] = _laplace_fit(log_joint_fn, k, prior_std)

    # direction-selection probabilities; interior q_up adapted from burn-in visits
    q_up: dict[int, float] = {k: 0.5 for k in range(2, max_k)}

    def q_birth(k: int) -> float:
        return 1.0 if k == 1 else q_up.get(k, 0.5)

    def q_death(k: int) -> float:
        return 1.0 if k == max_k else 1.0 - q_up.get(k, 0.5)

    def rwm_update(k: int, theta: np.ndarray, lj: float) -> tuple[np.ndarray, float]:
        chol = fits[k][1]
        prop = theta + (rw_scale / np.sqrt(k)) * (chol @ rng.standard_normal(k))
        lj_prop = float(log_joint_fn(k, prop))
        if np.isfinite(lj_prop) and np.log(rng.uniform()) < lj_prop - lj:
            return prop, lj_prop
        return theta, lj

    def birth_move(k: int, theta: np.ndarray, lj: float) -> tuple[int, np.ndarray, float]:
        m_lo, chol_lo, _ = fits[k]
        m_hi, chol_hi, logdet_hi = fits[k + 1]
        xi = np.linalg.solve(chol_lo, theta - m_lo)  # L_lo^{-1} (theta - m_lo)
        z = float(rng.standard_normal())
        w = np.empty(k + 1)
        w[:k] = xi
        w[k] = z
        theta_prop = m_hi + chol_hi @ w
        lj_prop = float(log_joint_fn(k + 1, theta_prop))
        if not (np.isfinite(lj_prop) and np.all(np.isfinite(theta_prop))):
            return k, theta, lj
        log_r = (
            (lj_prop - lj)
            + (logdet_hi - fits[k][2])  # |J| = det L_{k+1} / det L_k
            - _phi0_log(z)
            + float(np.log(q_death(k + 1) / q_birth(k)))
        )
        if np.log(rng.uniform()) < log_r:
            return k + 1, theta_prop, lj_prop
        return k, theta, lj

    def death_move(k: int, theta: np.ndarray, lj: float) -> tuple[int, np.ndarray, float]:
        m_hi, chol_hi, logdet_hi = fits[k]
        m_lo, chol_lo, logdet_lo = fits[k - 1]
        w = np.linalg.solve(chol_hi, theta - m_hi)  # L_hi^{-1} (theta - m_hi)
        z = float(w[k - 1])
        theta_new = m_lo + chol_lo @ w[: k - 1]
        lj_new = float(log_joint_fn(k - 1, theta_new))
        if not (np.isfinite(lj_new) and np.all(np.isfinite(theta_new))):
            return k, theta, lj
        log_r = (
            (lj_new - lj)
            + _phi0_log(z)
            + (logdet_lo - logdet_hi)
            + float(np.log(q_birth(k - 1) / q_death(k)))
        )
        if np.log(rng.uniform()) < log_r:
            return k - 1, theta_new, lj_new
        return k, theta, lj

    def init_chain() -> tuple[int, np.ndarray, float]:
        k = int(rng.integers(1, max_k + 1))
        m_k, chol_k, _ = fits[k]
        theta = m_k + 0.25 * (chol_k @ rng.standard_normal(k))
        lj = float(log_joint_fn(k, theta))
        return k, theta, lj

    # ---------- phase A: short adaptation run (discarded) to tune q_up ----------
    visits_a = np.zeros(max_k + 1, dtype=np.float64)
    visits_b = np.zeros(max_k + 1, dtype=np.float64)
    mid = (adapt_start + adapt_end) // 2
    for c in range(n_chains):
        k, theta, lj = init_chain()
        for t in range(adapt_end):
            theta, lj = rwm_update(k, theta, lj)
            if k < max_k and (k == 1 or rng.uniform() < q_up.get(k, 0.5)):
                k, theta, lj = birth_move(k, theta, lj)
            elif k > 1:
                k, theta, lj = death_move(k, theta, lj)
            if adapt_start <= t < mid:
                visits_a[k] += 1.0
            elif mid <= t < adapt_end:
                visits_b[k] += 1.0

    visits = visits_a + visits_b
    for k in range(2, max_k):
        # equalize Green ratio in both directions: q_up ~ p(M_{k+1})/p(M_k).
        # max of two independent half-window ratios biases slightly high, which
        # is the safe side: the switch rate is flat in q_up above the optimum
        # (p(M_{k+1})/p(M_k)) but decays linearly below it.
        r_a = visits_a[k + 1] / max(visits_a[k], 1.0)
        r_b = visits_b[k + 1] / max(visits_b[k], 1.0)
        # cap keeps q_death(k) bounded away from 0 when p(M_1) is non-negligible
        cap = min(0.999, 1.0 - 0.25 * visits[1] / max(visits[2], 1.0))
        q_up[k] = float(np.clip(max(r_a, r_b), 0.05, cap))

    # ---------- phase B: production run with frozen, exactly reversible kernels ----------
    for c in range(n_chains):
        k, theta, lj = init_chain()
        for t in range(n_steps):
            theta, lj = rwm_update(k, theta, lj)
            if k == 1:
                k, theta, lj = birth_move(k, theta, lj)
            elif k == max_k:
                k, theta, lj = death_move(k, theta, lj)
            elif rng.uniform() < q_up[k]:
                k, theta, lj = birth_move(k, theta, lj)
            else:
                k, theta, lj = death_move(k, theta, lj)
            if t >= burn_in:
                k_chains[c, t - burn_in] = k
                beta_chains[c, t - burn_in, :k] = theta

    return k_chains, beta_chains
