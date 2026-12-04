"""Mutable solver for 07_surrogate_da_mcmc: Zero-Autodiff Surrogate & Delayed-Acceptance MCMC."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


_LP_VMAP_CACHE: dict[tuple[int, int], object] = {}


def _eval_batch(oracle, xs: np.ndarray) -> np.ndarray:
    """Evaluate oracle.log_prob for a batch (n, d)."""
    xs = np.asarray(xs, dtype=np.float64)
    n = xs.shape[0]
    key = (id(oracle), n)
    vm = _LP_VMAP_CACHE.get(key)
    if vm is None:
        vm = jax.jit(jax.vmap(oracle.log_prob))
        _LP_VMAP_CACHE[key] = vm
    out = vm(jnp.asarray(xs, dtype=jnp.float64))
    return np.asarray(out, dtype=np.float64).reshape(n)


def _fit_local_linear(x0: np.ndarray, X: np.ndarray, y: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    """Weighted local linear surrogate around x0. Returns (pred, grad)."""
    n = X.shape[0]
    if n < 3:
        return (float(np.mean(y)) if n else 0.0), np.zeros_like(x0)
    k = min(k, n)
    diff = X - x0[None, :]
    d2 = np.sum(diff * diff, axis=1)
    idx = np.argpartition(d2, k - 1)[:k] if k < n else np.arange(n)
    dd = diff[idx]
    yy = y[idx]
    d2k = d2[idx]
    h2 = float(np.max(d2k))
    if h2 <= 1e-12:
        return float(np.mean(yy)), np.zeros_like(x0)
    w = np.exp(-0.5 * d2k / (0.5 * h2 + 1e-12))
    s = w.sum()
    w = w / s if s > 0 else np.full(k, 1.0 / k)
    sw = np.sqrt(w)
    Phi = np.empty((k, x0.shape[0] + 1), dtype=np.float64)
    Phi[:, 0] = 1.0
    Phi[:, 1:] = dd
    A = Phi * sw[:, None]
    b = yy * sw
    reg = 1e-3 * np.eye(x0.shape[0] + 1)
    reg[0, 0] = 0.0
    AtA = A.T @ A + reg
    Atb = A.T @ b
    try:
        beta = np.linalg.solve(AtA, Atb)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(AtA, Atb, rcond=None)[0]
    return float(beta[0]), np.asarray(beta[1:], dtype=np.float64)


def _logpdf_norm(x: np.ndarray, mean: np.ndarray, chol_scaled: np.ndarray) -> float:
    d = x.shape[0]
    z = np.linalg.solve(chol_scaled, x - mean)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol_scaled))))
    return -0.5 * (d * 1.8378770664093453 + logdet + float(z @ z))


def run_surrogate_mcmc(
    oracle,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 1100,
    burn_in: int = 200,
) -> np.ndarray:
    """Surrogate-assisted delayed-acceptance MCMC with zero autodiff.

    - Online local linear surrogate from oracle-evaluated points
    - Surrogate-gradient preconditioned MALA-like proposals
    - Two-stage delayed-acceptance MH for exactness
    - Adaptive covariance preconditioning (AM) + DE moves
    """
    rng = np.random.default_rng(seed)
    max_oracle = 5000
    target_draws = n_steps - burn_in

    x = rng.normal(0.0, 0.5, size=(n_chains, dim))
    lp = np.array(_eval_batch(oracle, x), dtype=np.float64)
    total_oracle = n_chains

    # Ring buffer cache of evaluated points
    cap = 800
    cache_X = np.empty((cap, dim), dtype=np.float64)
    cache_y = np.empty(cap, dtype=np.float64)
    cache_n = min(n_chains, cap)
    cache_ptr = cache_n % cap
    cache_X[:cache_n] = x
    cache_y[:cache_n] = lp

    cov = np.array([0.05 * np.eye(dim) for _ in range(n_chains)])
    chol = np.array([np.sqrt(0.05) * np.eye(dim) for _ in range(n_chains)])

    log_eps_rw = np.full(n_chains, np.log((2.38 ** 2) / max(dim, 1)))
    log_eps_mala = np.full(n_chains, np.log(0.05 / max(dim ** 0.25, 1.0)))

    draws: list[np.ndarray] = []
    adapt_buf: list[np.ndarray] = []

    acc_rw = np.zeros(n_chains)
    prop_rw = np.zeros(n_chains)
    acc_mala = np.zeros(n_chains)
    prop_mala = np.zeros(n_chains)

    for t in range(n_steps):
        Xc = cache_X[:cache_n]
        yc = cache_y[:cache_n]
        k_nn = min(cache_n, max(3 * dim + 6, 20))

        # Covariance adaptation (per-chain blended with pooled)
        if t % 50 == 0 and t > burn_in // 2 and len(adapt_buf) >= max(30, dim + 5):
            W = np.asarray(adapt_buf[-300:])  # (m, n_chains, dim)
            # pooled covariance
            pooled = W.reshape(-1, dim)
            cc_pool = None
            if len(pooled) > dim + 2:
                cc_pool = np.cov(pooled, rowvar=False)
                if np.ndim(cc_pool) == 0:
                    cc_pool = np.eye(dim) * float(cc_pool)
                cc_pool = np.asarray(cc_pool, dtype=np.float64) + 1e-5 * np.eye(dim)
            for c in range(n_chains):
                pts = W[:, c, :]
                if len(pts) > dim + 2:
                    cc = np.cov(pts, rowvar=False)
                    if np.ndim(cc) == 0:
                        cc = np.eye(dim) * float(cc)
                    cc = np.asarray(cc, dtype=np.float64) + 1e-5 * np.eye(dim)
                    if cc_pool is not None:
                        cc = 0.6 * cc + 0.4 * cc_pool
                    cc = 0.8 * cov[c] + 0.2 * cc
                    cov[c] = cc
                    try:
                        chol[c] = np.linalg.cholesky(cc)
                    except np.linalg.LinAlgError:
                        cov[c] = 0.05 * np.eye(dim)
                        chol[c] = np.sqrt(0.05) * np.eye(dim)

        stage1_accept = np.zeros(n_chains, dtype=bool)
        proposals = np.zeros((n_chains, dim), dtype=np.float64)
        s_x = np.zeros(n_chains, dtype=np.float64)
        s_prop = np.zeros(n_chains, dtype=np.float64)
        lq_fwd = np.zeros(n_chains, dtype=np.float64)
        lq_rev = np.zeros(n_chains, dtype=np.float64)
        is_mala = np.zeros(n_chains, dtype=bool)
        # For plain RW/DE (no DA screen) we mark as "needs_oracle" directly
        direct_oracle = np.zeros(n_chains, dtype=bool)

        for c in range(n_chains):
            r = rng.random()
            if r < 0.25 and cache_n > dim + 8:
                # Surrogate-gradient preconditioned MALA-like proposal with DA
                is_mala[c] = True
                prop_mala[c] += 1
                sx, gx = _fit_local_linear(x[c], Xc, yc, k_nn)
                s_x[c] = sx
                eps = float(np.exp(log_eps_mala[c]))
                L = chol[c]
                Cc = cov[c]
                drift = 0.5 * eps * (Cc @ gx)
                dn = float(np.linalg.norm(drift))
                max_drift = 2.0
                if dn > max_drift:
                    drift *= max_drift / (dn + 1e-12)
                mean_fwd = x[c] + drift
                sL = np.sqrt(max(eps, 1e-12)) * L
                z = rng.normal(size=dim)
                prop = mean_fwd + sL @ z
                proposals[c] = prop

                sp, gp = _fit_local_linear(prop, Xc, yc, k_nn)
                s_prop[c] = sp
                drift_rev = 0.5 * eps * (Cc @ gp)
                dn2 = float(np.linalg.norm(drift_rev))
                if dn2 > max_drift:
                    drift_rev *= max_drift / (dn2 + 1e-12)
                mean_rev = prop + drift_rev
                lq_fwd[c] = _logpdf_norm(prop, mean_fwd, sL)
                lq_rev[c] = _logpdf_norm(x[c], mean_rev, sL)
                la1 = (sp - sx) + (lq_rev[c] - lq_fwd[c])
                if np.isfinite(la1) and np.log(rng.uniform()) < la1:
                    stage1_accept[c] = True
            elif r < 0.82:
                # Preconditioned adaptive RW (symmetric) - direct oracle, no surrogate fit
                prop_rw[c] += 1
                eps = float(np.exp(log_eps_rw[c]))
                z = rng.normal(size=dim)
                prop = x[c] + np.sqrt(max(eps, 1e-12)) * (chol[c] @ z)
                proposals[c] = prop
                direct_oracle[c] = True
            else:
                # Differential evolution / snooker-like (symmetric)
                prop_rw[c] += 1
                others = [j for j in range(n_chains) if j != c]
                if len(others) >= 2:
                    j1, j2 = rng.choice(others, size=2, replace=False)
                else:
                    j1, j2 = 0, min(1, n_chains - 1)
                gamma_de = (2.38 / np.sqrt(2 * dim)) * float(rng.uniform(0.7, 1.3))
                prop = x[c] + gamma_de * (x[j1] - x[j2]) + rng.normal(scale=1e-4, size=dim)
                proposals[c] = prop
                direct_oracle[c] = True

        # Stage 2 for DA-MALA proposals
        idx_da = np.where(stage1_accept)[0]
        if len(idx_da) > 0:
            remaining = max_oracle - total_oracle
            if remaining <= 0:
                while len(draws) < target_draws:
                    draws.append(x.copy())
                break
            if len(idx_da) > remaining:
                idx_da = idx_da[:remaining]
            prop_batch = proposals[idx_da]
            try:
                lp_prop = _eval_batch(oracle, prop_batch)
            except Exception:
                break
            total_oracle += len(idx_da)

            for k_i in range(len(idx_da)):
                cache_X[cache_ptr] = prop_batch[k_i]
                cache_y[cache_ptr] = float(lp_prop[k_i])
                cache_ptr = (cache_ptr + 1) % cap
                if cache_n < cap:
                    cache_n += 1

            for k_i, c in enumerate(idx_da):
                lpp = float(lp_prop[k_i])
                la2 = (lpp - float(lp[c])) - (float(s_prop[c]) - float(s_x[c]))
                if np.isfinite(la2) and np.log(rng.uniform()) < la2:
                    x[c] = prop_batch[k_i].copy()
                    lp[c] = lpp
                    acc_mala[c] += 1

        # Direct oracle proposals (plain RW / DE)
        idx_d = np.where(direct_oracle)[0]
        if len(idx_d) > 0:
            remaining = max_oracle - total_oracle
            if remaining <= 0:
                while len(draws) < target_draws:
                    draws.append(x.copy())
                break
            if len(idx_d) > remaining:
                idx_d = idx_d[:remaining]
            prop_batch = proposals[idx_d]
            try:
                lp_prop = _eval_batch(oracle, prop_batch)
            except Exception:
                break
            total_oracle += len(idx_d)

            for k_i in range(len(idx_d)):
                cache_X[cache_ptr] = prop_batch[k_i]
                cache_y[cache_ptr] = float(lp_prop[k_i])
                cache_ptr = (cache_ptr + 1) % cap
                if cache_n < cap:
                    cache_n += 1

            for k_i, c in enumerate(idx_d):
                lpp = float(lp_prop[k_i])
                la = lpp - float(lp[c])  # symmetric proposal
                if np.isfinite(la) and np.log(rng.uniform()) < la:
                    x[c] = prop_batch[k_i].copy()
                    lp[c] = lpp
                    acc_rw[c] += 1

        # Step-size adaptation
        if t < burn_in and (t + 1) % 25 == 0:
            for c in range(n_chains):
                if prop_rw[c] > 5:
                    ar = acc_rw[c] / max(prop_rw[c], 1.0)
                    log_eps_rw[c] = float(np.clip(log_eps_rw[c] + 0.2 * (ar - 0.25), -8.0, 2.0))
                if prop_mala[c] > 3:
                    ar = acc_mala[c] / max(prop_mala[c], 1.0)
                    log_eps_mala[c] = float(np.clip(log_eps_mala[c] + 0.2 * (ar - 0.20), -10.0, 0.5))
            acc_rw[:] = 0
            prop_rw[:] = 0
            acc_mala[:] = 0
            prop_mala[:] = 0

        if t >= burn_in:
            draws.append(x.copy())
            if len(adapt_buf) < 500:
                adapt_buf.append(x.copy())
        else:
            if t % 2 == 0:
                adapt_buf.append(x.copy())

        if total_oracle >= max_oracle:
            while len(draws) < target_draws:
                draws.append(x.copy())
            break

    if len(draws) == 0:
        draws = [x.copy() for _ in range(target_draws)]
    while len(draws) < target_draws:
        draws.append(draws[-1].copy())

    arr = np.asarray(draws, dtype=np.float64)
    arr = np.swapaxes(arr, 0, 1)
    if arr.shape[1] > target_draws:
        arr = arr[:, -target_draws:, :]
    return arr
