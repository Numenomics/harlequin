"""Mutable solver for 10_coalescence_mcmc: exact coupled HMC + two-scale reflection MALA.

Implements the unbiased coupled MCMC estimator of Jacob, O'Leary & Atchade
(2020) and Heng & Jacob (2019):

*  A short adaptive HMC pilot fits a frozen initial law pi_0 = N(mu_0, 0.5*Sigma_0),
   a frozen preconditioner L = chol(Sigma_0), and a frozen HMC step size.
   Conditioning on the pilot preserves exact T0 unbiasedness by the law of
   total expectation.
*  X_0 and Y_0 are drawn independently from the exact same initial law pi_0.
   X is advanced one step under the exact MH-adjusted marginal kernel P.
*  The frozen coupled kernel is a fixed mixture of:
     1. Synchronously coupled preconditioned HMC (shared whitened momentum and
        common uniform for MH) to contract the gap ||L^{-1}(x - y)|| rapidly.
     2. Two-scale maximal-reflection coupled preconditioned MALA in whitened
        space using the exact whitened mean gap
        beta = (L^{-1}(x - y) + d_x - d_y) / sigma, so both proposal marginals
        are exact and chains coalesce across both narrow and wide separations.
*  The loop runs until both met (X_tau == Y_{tau-1}) and t >= m, with no
   pair-rescue teleports and no bias-correction truncation.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget

_G_CLIP = 100.0
_DRIFT_KAPPA = 1.5


def _value_and_grad(
    metered_target: MeteredTarget,
    x: np.ndarray,
) -> tuple[float, np.ndarray]:
    lp_j, g_j = metered_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
    lp = float(lp_j)
    if not np.isfinite(lp):
        lp = -np.inf
    g = np.asarray(g_j, dtype=np.float64)
    if not np.all(np.isfinite(g)):
        g = np.zeros_like(g)
    return lp, np.clip(g, -_G_CLIP, _G_CLIP)


def _pilot_warmup(
    metered_target: MeteredTarget,
    dim: int,
    rng: np.random.Generator,
    n_steps: int = 55,
    n_collect_from: int = 15,
    n_leapfrog: int = 4,
    target_acc: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Short adaptive diagonal HMC pilot to fit frozen (mu_0, cov_0, hmc_eps)."""
    x = rng.standard_normal(dim)
    lp, g = _value_and_grad(metered_target, x)
    log_eps = np.log(0.18)
    scale = np.ones(dim, dtype=np.float64)
    samples: list[np.ndarray] = []

    for t in range(1, n_steps + 1):
        eps = float(np.exp(log_eps))
        p0 = rng.standard_normal(dim)
        q = x.copy()
        p = p0.copy()
        g_cur = g.copy()

        p = p + 0.5 * eps * (scale * g_cur)
        lp_cur = -np.inf
        ok = True
        for s in range(n_leapfrog):
            q = q + eps * (scale * p)
            lp_cur, g_cur = _value_and_grad(metered_target, q)
            if not np.isfinite(lp_cur):
                ok = False
                break
            if s < n_leapfrog - 1:
                p = p + eps * (scale * g_cur)
        if ok:
            p = p + 0.5 * eps * (scale * g_cur)
            log_acc = (lp_cur - 0.5 * float(np.sum(p**2))) - (lp - 0.5 * float(np.sum(p0**2)))
            acc = float(np.exp(min(0.0, log_acc)))
        else:
            log_acc = -np.inf
            acc = 0.0

        if np.log(rng.uniform()) < log_acc:
            x, lp, g = q, lp_cur, g_cur

        gamma = 0.45 / (t**0.65 + 3.0)
        log_eps = float(np.clip(log_eps + gamma * (acc - target_acc), np.log(0.02), np.log(0.8)))

        if t >= n_collect_from:
            samples.append(x.copy())
            if t == n_collect_from + 18:
                arr = np.asarray(samples, dtype=np.float64)
                var_est = np.var(arr, axis=0)
                scale = np.sqrt(np.clip(var_est, 1e-2, 25.0))

    arr = np.asarray(samples, dtype=np.float64)
    if arr.shape[0] >= 5:
        mu_0 = np.mean(arr, axis=0)
        cov_emp = np.cov(arr, rowvar=False)
        if cov_emp.ndim == 0:
            cov_emp = np.array([[float(cov_emp)]], dtype=np.float64)
        diag = np.clip(np.diag(cov_emp), 1e-2, 36.0)
        cov_0 = 0.5 * cov_emp + 0.5 * np.diag(diag) + 1e-3 * np.eye(dim)
    else:
        mu_0 = x.copy()
        cov_0 = np.eye(dim, dtype=np.float64)

    hmc_eps = float(np.clip(np.exp(log_eps), 0.08, 0.45))
    return mu_0, cov_0, hmc_eps


class _FrozenKernel:
    """Frozen preconditioned mixture kernel: synchronous HMC + two-scale reflection MALA."""

    def __init__(
        self,
        cov: np.ndarray,
        mala_sigmas: tuple[float, float] = (0.6, 1.8),
        hmc_eps: float = 0.25,
        hmc_steps: int = 4,
        p_hmc: float = 0.60,
        p_big_mala: float = 0.35,
        kappa: float = _DRIFT_KAPPA,
    ) -> None:
        dim = cov.shape[0]
        jitter = 0.0
        for _ in range(6):
            try:
                self.chol = np.linalg.cholesky(cov + jitter * np.eye(dim))
                break
            except np.linalg.LinAlgError:
                jitter = max(jitter * 10.0, 1e-8)
        else:
            self.chol = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-6, None)))
        self.chol_inv = np.linalg.inv(self.chol)
        self.mala_sigmas = (float(mala_sigmas[0]), float(mala_sigmas[1]))
        self.hmc_eps = float(hmc_eps)
        self.hmc_steps = int(hmc_steps)
        self.p_hmc = float(p_hmc)
        self.p_big_mala = float(p_big_mala)
        self.kappa = float(kappa)

    def drift(self, g: np.ndarray, sigma: float) -> np.ndarray:
        d = 0.5 * (sigma**2) * (self.chol.T @ g)
        cap = self.kappa * sigma
        return np.clip(d, -cap, cap)

    def propose_mala(self, x: np.ndarray, d: np.ndarray, z: np.ndarray, sigma: float) -> np.ndarray:
        return x + self.chol @ (d + sigma * z)

    def log_q_mala(self, x_from: np.ndarray, x_to: np.ndarray, d_from: np.ndarray, sigma: float) -> float:
        z = (self.chol_inv @ (x_to - x_from) - d_from) / sigma
        return float(-0.5 * np.sum(z**2))

    def _leapfrog(
        self,
        metered_target: MeteredTarget,
        x: np.ndarray,
        g: np.ndarray,
        p_w: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Whitened-coordinate leapfrog with mass matrix Sigma^{-1}."""
        eps = self.hmc_eps
        q = x.copy()
        p = p_w.copy()
        g_cur = g.copy()

        p = p + 0.5 * eps * (self.chol.T @ g_cur)
        lp_cur = -np.inf
        for step in range(self.hmc_steps):
            q = q + eps * (self.chol @ p)
            lp_cur, g_cur = _value_and_grad(metered_target, q)
            if not np.isfinite(lp_cur):
                return q, -np.inf, g_cur, p
            if step < self.hmc_steps - 1:
                p = p + eps * (self.chol.T @ g_cur)
        p = p + 0.5 * eps * (self.chol.T @ g_cur)
        return q, lp_cur, g_cur, p

    def _select_move(self, rng: np.random.Generator) -> tuple[str, float]:
        u = rng.uniform()
        if u < self.p_hmc:
            return "hmc", 0.0
        if u < self.p_hmc + (1.0 - self.p_hmc) * self.p_big_mala:
            return "mala", self.mala_sigmas[1]
        return "mala", self.mala_sigmas[0]

    def step_single(
        self,
        metered_target: MeteredTarget,
        rng: np.random.Generator,
        x: np.ndarray,
        lp: float,
        g: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Exact marginal transition P(x, .) of the mixture kernel."""
        dim = x.shape[0]
        kind, sig = self._select_move(rng)
        if kind == "hmc":
            p0 = rng.standard_normal(dim)
            q_p, lp_p, g_p, p_p = self._leapfrog(metered_target, x, g, p0)
            u_log = float(np.log(rng.uniform()))
            if np.isfinite(lp_p):
                log_acc = (lp_p - 0.5 * float(np.sum(p_p**2))) - (lp - 0.5 * float(np.sum(p0**2)))
                if u_log < log_acc:
                    return q_p, lp_p, g_p
            return x, lp, g

        d = self.drift(g, sig)
        u = rng.standard_normal(dim)
        x_prop = self.propose_mala(x, d, u, sig)
        lp_p, g_p = _value_and_grad(metered_target, x_prop)
        u_log = float(np.log(rng.uniform()))
        if np.isfinite(lp_p):
            d_p = self.drift(g_p, sig)
            log_acc = lp_p + self.log_q_mala(x_prop, x, d_p, sig) - lp - self.log_q_mala(x, x_prop, d, sig)
            if u_log < log_acc:
                return x_prop, lp_p, g_p
        return x, lp, g

    def step_coupled(
        self,
        metered_target: MeteredTarget,
        rng: np.random.Generator,
        x: np.ndarray,
        lp_x: float,
        g_x: np.ndarray,
        y: np.ndarray,
        lp_y: float,
        g_y: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float, np.ndarray]:
        """Exact coupled transition P_bar((x, y), .) preserving both marginals."""
        dim = x.shape[0]
        kind, sig = self._select_move(rng)

        if kind == "hmc":
            p0 = rng.standard_normal(dim)
            qx_p, lpx_p, gx_p, px_p = self._leapfrog(metered_target, x, g_x, p0)
            qy_p, lpy_p, gy_p, py_p = self._leapfrog(metered_target, y, g_y, p0)
            u_log = float(np.log(rng.uniform()))
            ke0 = 0.5 * float(np.sum(p0**2))
            if np.isfinite(lpx_p):
                if u_log < (lpx_p - 0.5 * float(np.sum(px_p**2))) - (lp_x - ke0):
                    x, lp_x, g_x = qx_p, lpx_p, gx_p
            if np.isfinite(lpy_p):
                if u_log < (lpy_p - 0.5 * float(np.sum(py_p**2))) - (lp_y - ke0):
                    y, lp_y, g_y = qy_p, lpy_p, gy_p
            return x, lp_x, g_x, y, lp_y, g_y

        # Maximal reflection coupling for preconditioned MALA in whitened space
        d_x = self.drift(g_x, sig)
        d_y = self.drift(g_y, sig)
        beta = (self.chol_inv @ (x - y) + (d_x - d_y)) / sig
        beta_norm = float(np.linalg.norm(beta))

        u = rng.standard_normal(dim)
        x_prop = self.propose_mala(x, d_x, u, sig)

        coupled_prop = False
        if beta_norm < 1e-12:
            y_prop = x_prop.copy()
            coupled_prop = True
        else:
            log_ratio = -0.5 * float(np.sum((u + beta) ** 2)) + 0.5 * float(np.sum(u**2))
            if np.log(rng.uniform()) < log_ratio:
                y_prop = x_prop.copy()
                coupled_prop = True
            else:
                e = beta / beta_norm
                u_ref = u - 2.0 * float(np.dot(e, u)) * e
                y_prop = self.propose_mala(y, d_y, u_ref, sig)

        lp_xp, g_xp = _value_and_grad(metered_target, x_prop)
        d_xp = self.drift(g_xp, sig)
        u_log = float(np.log(rng.uniform()))

        acc_x = np.isfinite(lp_xp) and (
            u_log < lp_xp + self.log_q_mala(x_prop, x, d_xp, sig) - lp_x - self.log_q_mala(x, x_prop, d_x, sig)
        )
        if coupled_prop:
            acc_y = np.isfinite(lp_xp) and (
                u_log < lp_xp + self.log_q_mala(x_prop, y, d_xp, sig) - lp_y - self.log_q_mala(y, x_prop, d_y, sig)
            )
            if acc_x:
                x, lp_x, g_x = x_prop, lp_xp, g_xp
            if acc_y:
                y, lp_y, g_y = x_prop, lp_xp, g_xp
        else:
            if acc_x:
                x, lp_x, g_x = x_prop, lp_xp, g_xp
            lp_yp, g_yp = _value_and_grad(metered_target, y_prop)
            d_yp = self.drift(g_yp, sig)
            acc_y = np.isfinite(lp_yp) and (
                u_log < lp_yp + self.log_q_mala(y_prop, y, d_yp, sig) - lp_y - self.log_q_mala(y, y_prop, d_y, sig)
            )
            if acc_y:
                y, lp_y, g_y = y_prop, lp_yp, g_yp

        return x, lp_x, g_x, y, lp_y, g_y


def coupled_mala_estimator(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    k: int = 50,
    m: int = 180,
    max_steps: int = 2000,
) -> tuple[np.ndarray, int]:
    """Exact T0 unbiased Glynn-Rhee estimator via coupled HMC + two-scale reflection MALA.

    Returns (unbiased estimate of E_pi[X], meeting time tau).
    """
    rng = np.random.default_rng(seed)

    # 1. Pilot warmup to construct frozen initial law pi_0 and frozen kernel P
    mu_0, cov_0, hmc_eps = _pilot_warmup(metered_target, dim, rng)
    mala_small = float(np.clip(1.0 * hmc_eps, 0.08, 0.60))
    mala_big = float(np.clip(2.8 * hmc_eps, 0.25, 1.50))
    kernel = _FrozenKernel(
        cov_0,
        mala_sigmas=(mala_small, mala_big),
        hmc_eps=hmc_eps,
        hmc_steps=5,
        p_hmc=0.50,
        p_big_mala=0.35,
    )

    # 2. Draw X_0 and Y_0 independently from the exact same initial law pi_0 = N(mu_0, 0.05^2 * L L^T)
    init_scale = 0.05
    x = mu_0 + init_scale * (kernel.chol @ rng.standard_normal(dim))
    y = mu_0 + init_scale * (kernel.chol @ rng.standard_normal(dim))
    lp_x, g_x = _value_and_grad(metered_target, x)
    lp_y, g_y = _value_and_grad(metered_target, y)

    xs: list[np.ndarray] = [x.copy()]
    ys: list[np.ndarray] = [y.copy()]

    # 3. Advance X by lag L = 1 using the exact frozen marginal kernel P
    x, lp_x, g_x = kernel.step_single(metered_target, rng, x, lp_x, g_x)
    xs.append(x.copy())

    met = bool(np.array_equal(x, y))
    tau = 1 if met else -1

    # 4. Coupled loop: at iteration t >= 1 we hold (X_t, Y_{t-1}) and produce (X_{t+1}, Y_t)
    t = 1
    while (not met) or (t < m):
        if t >= max_steps:
            raise ValueError(f"Coupled chains failed to meet within max_steps={max_steps}")
        if met:
            x, lp_x, g_x = kernel.step_single(metered_target, rng, x, lp_x, g_x)
            y, lp_y, g_y = x, lp_x, g_x
        else:
            x, lp_x, g_x, y, lp_y, g_y = kernel.step_coupled(
                metered_target, rng, x, lp_x, g_x, y, lp_y, g_y
            )
            if np.array_equal(x, y):
                met = True
                tau = t + 1
        xs.append(x.copy())
        ys.append(y.copy())
        t += 1

    # 5. Exact untruncated Glynn-Rhee estimator:
    #    H_{k:m} = mean_{t=k..m} X_t + sum_{t=k+1}^{tau-1} min(1, (t-k)/(m-k+1)) * (X_t - Y_{t-1})
    mcmc_avg = np.mean(xs[k : m + 1], axis=0)
    bc = np.zeros(dim, dtype=np.float64)
    denom = float(m - k + 1)
    for s in range(k + 1, tau):
        weight = min(1.0, (s - k) / denom)
        bc += weight * (xs[s] - ys[s - 1])

    est_mean = mcmc_avg + bc
    return est_mean, int(tau)
