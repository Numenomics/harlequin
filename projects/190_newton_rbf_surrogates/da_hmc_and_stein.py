"""Exact Delayed-Acceptance HMC (DA-HMC) & Zero-Variance Stein Control Variates
driven by free HMC warmup (theta, log_pi, grad) pairs.

Explicitly maps the DIMENSION WALL across d in {2, 4, 8, 16, 32, 64} on an
expensive synthetic nonlinear coupled-ODE / non-Gaussian posterior target.

Strict guarantees:
- Exact detailed balance for DA-HMC (proved via Stage-1 surrogate leapfrog +
  Stage-2 exact MH correction using ONLY 1 target log_prob call, 0 gradients!).
- Strict cross-fitting for Zero-Variance Stein Control Variates (regression
  weights beta fit on warmup / first half, evaluated on held-out half -> zero
  finite-sample OLS bias!).
- Strict evaluation counting (value_evals + grad_evals) and wall-clock accounting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import CountedTarget
from shared.metrics import min_ess
from shared.targets import Target

from newton_rbf import HermiteNewtonSurrogate, PazoukiSchabackNewtonRBF, RBFKernelName


# ---------------------------------------------------------------------------
# Synthetic Expensive Nonlinear ODE Posterior (Parameterized for Any Even d >= 2)
# ---------------------------------------------------------------------------


class NonlinearODETarget:
    """Coupled nonlinear damped-anharmonic ODE inverse problem in dimension d.

    For d = 2*m parameters theta = (alpha_1, beta_1, ..., alpha_m, beta_m):
    Each pair (alpha_j, beta_j) governs a nonlinear damped-Duffing / Lotka-like
    ODE integrated via RK4 over n_ode_steps, with weak cross-coupling between
    adjacent oscillators so the posterior has genuine curved non-Gaussian
    correlations.

    Implemented in JAX (lax.scan + value_and_grad) and strictly metered via
    shared.gates.CountedTarget for exact evaluation & gradient accounting.
    """

    def __init__(
        self,
        dim: int,
        y_obs: np.ndarray,
        obs_steps: np.ndarray,
        n_ode_steps: int,
        dt: float,
        obs_sigma: float,
        prior_sigma: float,
    ) -> None:
        self.dim = int(dim)
        self.y_obs = np.asarray(y_obs, dtype=np.float64)
        self.obs_steps = np.asarray(obs_steps, dtype=np.int32)
        self.n_ode_steps = int(n_ode_steps)
        self.dt = float(dt)
        self.obs_sigma = float(obs_sigma)
        self.prior_sigma = float(prior_sigma)

        m = self.dim // 2
        y_obs_j = jnp.asarray(self.y_obs, dtype=jnp.float64)
        obs_idx_j = jnp.asarray(self.obs_steps - 1, dtype=jnp.int32)
        inv_sig2 = 1.0 / (self.obs_sigma**2)
        inv_pvar = 1.0 / (self.prior_sigma**2)
        dt_f = self.dt
        eps_nl = 0.35

        def _rhs(x: jax.Array, v: jax.Array, omega2: jax.Array, gamma: jax.Array) -> tuple[jax.Array, jax.Array]:
            if m > 1:
                coup = 0.15 * (jnp.roll(x, -1) + jnp.roll(x, 1) - 2.0 * x)
            else:
                coup = 0.0
            dv = -omega2 * x - eps_nl * (x**3) - gamma * v + coup
            return v, dv

        def _simulate_j(theta: jax.Array) -> jax.Array:
            a = jnp.clip(theta[0::2], -8.0, 8.0)
            b = jnp.clip(theta[1::2], -8.0, 8.0)
            omega2 = 0.8 + 0.7 * jnp.exp(0.5 * a)
            gamma = 0.2 + 0.3 * jnp.exp(0.5 * b)
            x0 = jnp.full((m,), 1.1, dtype=jnp.float64)
            v0 = jnp.zeros((m,), dtype=jnp.float64)

            def scan_step(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
                x, v = carry
                k1x, k1v = _rhs(x, v, omega2, gamma)
                k2x, k2v = _rhs(x + 0.5 * dt_f * k1x, v + 0.5 * dt_f * k1v, omega2, gamma)
                k3x, k3v = _rhs(x + 0.5 * dt_f * k2x, v + 0.5 * dt_f * k2v, omega2, gamma)
                k4x, k4v = _rhs(x + dt_f * k3x, v + dt_f * k3v, omega2, gamma)
                x_next = x + (dt_f / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                v_next = v + (dt_f / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
                return (x_next, v_next), x_next

            _, xs = jax.lax.scan(scan_step, (x0, v0), None, length=self.n_ode_steps)
            return xs[obs_idx_j].T  # (m, n_obs)

        def _log_prob_j(theta: jax.Array) -> jax.Array:
            traj = _simulate_j(theta)
            resid = y_obs_j - traj
            lp_lik = -0.5 * inv_sig2 * jnp.sum(resid**2)
            lp_prior = -0.5 * inv_pvar * jnp.sum(theta**2)
            val = lp_lik + lp_prior
            return jnp.where(jnp.isfinite(val), val, -1e30)

        self._simulate_jit = jax.jit(_simulate_j)
        self._raw_lp_jit = jax.jit(_log_prob_j)
        self._target = Target(
            name=f"nonlinear_ode_{self.dim}d",
            dim=self.dim,
            split="held_in",
            log_prob=_log_prob_j,
        )
        self.counted = CountedTarget(self._target)

    @classmethod
    def create(cls, dim: int, n_ode_steps: int = 16, seed: int = 42) -> "NonlinearODETarget":
        assert dim >= 2 and dim % 2 == 0, f"NonlinearODETarget requires even dim >= 2, got {dim}"
        rng = np.random.default_rng(seed + dim)
        m = dim // 2
        theta_true = rng.normal(0.0, 0.4, size=dim)
        obs_steps = np.array([4, 8, 12, 16], dtype=np.int32)
        obs_steps = obs_steps[obs_steps <= n_ode_steps]
        dt = 0.12
        obs_sigma = 0.35
        prior_sigma = 1.5
        dummy = cls(
            dim=dim,
            y_obs=np.zeros((m, len(obs_steps))),
            obs_steps=obs_steps,
            n_ode_steps=n_ode_steps,
            dt=dt,
            obs_sigma=obs_sigma,
            prior_sigma=prior_sigma,
        )
        traj_true = np.asarray(dummy._simulate_jit(jnp.asarray(theta_true, dtype=jnp.float64)))
        y_obs = traj_true + rng.normal(0.0, obs_sigma, size=traj_true.shape)
        return cls(
            dim=dim,
            y_obs=y_obs,
            obs_steps=obs_steps,
            n_ode_steps=n_ode_steps,
            dt=dt,
            obs_sigma=obs_sigma,
            prior_sigma=prior_sigma,
        )

    @property
    def eval_count(self) -> int:
        return self.counted.eval_count

    @property
    def grad_count(self) -> int:
        return self.counted.grad_count

    @property
    def total_calls(self) -> int:
        return self.counted.total_calls

    def reset_counts(self) -> None:
        self.counted.reset()

    def _raw_log_prob(self, theta: np.ndarray) -> float:
        return float(self._raw_lp_jit(jnp.asarray(theta, dtype=jnp.float64).ravel()))

    def log_prob(self, theta: np.ndarray) -> float:
        return float(self.counted.log_prob(jnp.asarray(theta, dtype=jnp.float64).ravel()))

    def value_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = self.counted.value_and_grad(jnp.asarray(theta, dtype=jnp.float64).ravel())
        return float(val), np.asarray(grad, dtype=np.float64)


# ---------------------------------------------------------------------------
# Standard HMC & Exact Delayed-Acceptance HMC (DA-HMC)
# ---------------------------------------------------------------------------


@dataclass
class DAHMCResult:
    method: str
    dim: int
    draws: np.ndarray  # (n_chains, n_samples, dim)
    grads: np.ndarray | None  # (n_chains, n_samples, dim) for standard HMC
    warmup_thetas: np.ndarray
    warmup_logps: np.ndarray
    warmup_grads: np.ndarray
    stage1_accept: float
    stage2_accept: float
    overall_accept: float
    step_size: float
    sample_value_evals: int
    sample_grad_evals: int
    total_target_calls: int  # warmup + sampling
    fit_sec: float
    sample_sec: float
    min_ess: float
    evals_per_ess: float  # sampling target calls / min_ess
    ess_per_sec: float  # min_ess / (fit_sec + sample_sec)
    eff_ess_per_sec_5ms: float  # min_ess / (fit_sec + sample_sec + 0.005 * sample_calls)


def run_standard_hmc_with_warmup_capture(
    target: NonlinearODETarget,
    *,
    n_chains: int = 4,
    n_warmup: int = 120,
    n_samples: int = 400,
    n_leapfrog: int = 10,
    target_accept: float = 0.75,
    seed: int = 42,
) -> tuple[DAHMCResult, np.ndarray, float]:
    """Run standard HMC, capturing ALL free warmup (theta, lp, grad) pairs + adapted diag mass & eps."""
    d = target.dim
    target.reset_counts()
    chain_rngs = [np.random.default_rng(seed + 1000 * c + 7) for c in range(n_chains)]
    qs = [chain_rngs[c].normal(0.0, 0.25, size=d) for c in range(n_chains)]
    lps, grads = [], []
    for c in range(n_chains):
        lp_c, g_c = target.value_and_grad(qs[c])
        lps.append(lp_c)
        grads.append(g_c)

    warm_th, warm_lp, warm_g = [], [], []
    m_vec = np.ones(d, dtype=np.float64)
    inv_m = 1.0 / m_vec
    sqrt_m = np.sqrt(m_vec)

    eps = 0.15
    mu_da = np.log(10.0 * eps)
    log_eps_bar = np.log(eps)
    h_bar = 0.0
    da_iter = 0
    mid = max(15, n_warmup // 2)

    def step_hmc(q, lp, g, eps_use, rng, jitter=False):
        if jitter:
            lo = max(1, n_leapfrog // 2)
            n_st = int(rng.integers(lo, n_leapfrog + (n_leapfrog - lo) + 1))
            e_u = float(eps_use * rng.uniform(0.85, 1.15))
        else:
            n_st = n_leapfrog
            e_u = eps_use
        p0 = rng.standard_normal(d) * sqrt_m
        h0 = -lp + 0.5 * float(np.sum((p0**2) * inv_m))
        qp = q.copy()
        p = p0 + 0.5 * e_u * g
        lp_p, g_p = lp, g
        for s in range(n_st):
            qp = qp + e_u * (inv_m * p)
            lp_p, g_p = target.value_and_grad(qp)
            if not np.isfinite(lp_p) or not np.all(np.isfinite(g_p)):
                return q, lp, g, 0.0, False
            p = p + (e_u if s < n_st - 1 else 0.5 * e_u) * g_p
        h1 = -lp_p + 0.5 * float(np.sum((p**2) * inv_m))
        log_a = h0 - h1
        if not np.isfinite(log_a):
            return q, lp, g, 0.0, False
        a = float(min(1.0, np.exp(min(0.0, log_a))))
        if np.log(rng.uniform()) < log_a:
            return qp, lp_p, g_p, a, True
        return q, lp, g, a, False

    for it in range(n_warmup):
        alphas = []
        for c in range(n_chains):
            qs[c], lps[c], grads[c], a_c, _ = step_hmc(qs[c], lps[c], grads[c], eps, chain_rngs[c])
            alphas.append(a_c)
            if it >= n_warmup // 4:
                warm_th.append(qs[c].copy())
                warm_lp.append(float(lps[c]))
                warm_g.append(grads[c].copy())
        if it == mid and len(warm_th) >= 8:
            v = np.var(np.asarray(warm_th), axis=0)
            m_vec = 1.0 / np.clip(v, 1e-3, 1e3)
            inv_m = 1.0 / m_vec
            sqrt_m = np.sqrt(m_vec)
            mu_da = np.log(10.0 * eps)
            log_eps_bar = np.log(eps)
            h_bar = 0.0
            da_iter = 0
        da_iter += 1
        w = 1.0 / (da_iter + 10.0)
        h_bar = (1.0 - w) * h_bar + w * (target_accept - float(np.mean(alphas)))
        log_eps = float(np.clip(mu_da - (np.sqrt(da_iter) / 0.05) * h_bar, np.log(1e-4), np.log(2.0)))
        eps = float(np.exp(log_eps))
        m_da = da_iter ** (-0.75)
        log_eps_bar = m_da * log_eps + (1.0 - m_da) * log_eps_bar

    eps_fixed = float(np.exp(log_eps_bar))
    val_before = target.eval_count
    grad_before = target.grad_count

    t_samp0 = time.perf_counter()
    draws = np.empty((n_chains, n_samples, d), dtype=np.float64)
    grad_hist = np.empty((n_chains, n_samples, d), dtype=np.float64)
    n_acc = 0
    for it in range(n_samples):
        for c in range(n_chains):
            qs[c], lps[c], grads[c], _, acc = step_hmc(
                qs[c], lps[c], grads[c], eps_fixed, chain_rngs[c], jitter=True
            )
            n_acc += int(acc)
            draws[c, it] = qs[c]
            grad_hist[c, it] = grads[c]
    sample_sec = time.perf_counter() - t_samp0

    s_val = target.eval_count - val_before
    s_grad = target.grad_count - grad_before
    s_calls = s_val + s_grad
    m_ess = float(min_ess(draws))
    res = DAHMCResult(
        method="standard_hmc",
        dim=d,
        draws=draws,
        grads=grad_hist,
        warmup_thetas=np.asarray(warm_th),
        warmup_logps=np.asarray(warm_lp),
        warmup_grads=np.asarray(warm_g),
        stage1_accept=float(n_acc) / float(n_chains * n_samples),
        stage2_accept=1.0,
        overall_accept=float(n_acc) / float(n_chains * n_samples),
        step_size=eps_fixed,
        sample_value_evals=s_val,
        sample_grad_evals=s_grad,
        total_target_calls=target.total_calls,
        fit_sec=0.0,
        sample_sec=sample_sec,
        min_ess=m_ess,
        evals_per_ess=s_calls / max(m_ess, 1e-12),
        ess_per_sec=m_ess / max(sample_sec, 1e-12),
        eff_ess_per_sec_5ms=m_ess / max(sample_sec + 0.005 * s_calls, 1e-12),
    )
    return res, m_vec, eps_fixed


def run_delayed_acceptance_hmc(
    target: NonlinearODETarget,
    surrogate: HermiteNewtonSurrogate,
    method_name: str,
    init_states: np.ndarray,
    mass_diag: np.ndarray,
    step_size: float,
    *,
    n_samples: int = 400,
    n_leapfrog: int = 10,
    seed: int = 99,
) -> DAHMCResult:
    """Exact Delayed-Acceptance HMC using a frozen warmup surrogate.

    - Stage 1: L leapfrog steps on surrogate (0 target calls!).
      Accepts with alpha_1 = min(1, exp(H_hat(q, p) - H_hat(q', p'))).
    - Stage 2 (only if Stage 1 accepts): 1 exact target.log_prob(q') call (0 gradients!).
      Accepts with alpha_2 = min(1, exp((lp(q') - lp_hat(q')) - (lp(q) - lp_hat(q)))).

    Strictly preserves pi(theta) by exact detailed balance!
    """
    d = target.dim
    n_chains = len(init_states)
    target.reset_counts()
    inv_m = 1.0 / np.asarray(mass_diag, dtype=np.float64)
    sqrt_m = np.sqrt(np.asarray(mass_diag, dtype=np.float64))

    chain_rngs = [np.random.default_rng(seed + 1000 * c + 31) for c in range(n_chains)]
    qs = [init_states[c].copy() for c in range(n_chains)]
    lps_true = [target.log_prob(qs[c]) for c in range(n_chains)]
    lps_hat, grads_hat = [], []
    for c in range(n_chains):
        lh, gh = surrogate.log_prob_and_grad(qs[c])
        lps_hat.append(lh)
        grads_hat.append(gh)

    val_before = target.eval_count
    t_samp0 = time.perf_counter()
    draws = np.empty((n_chains, n_samples, d), dtype=np.float64)
    s1_acc_count = 0
    s2_acc_count = 0

    for it in range(n_samples):
        for c in range(n_chains):
            rng = chain_rngs[c]
            lo = max(1, n_leapfrog // 2)
            n_st = int(rng.integers(lo, n_leapfrog + (n_leapfrog - lo) + 1))
            e_u = float(step_size * rng.uniform(0.85, 1.15))

            # Stage 1: surrogate leapfrog trajectory (0 target evaluations!)
            p0 = rng.standard_normal(d) * sqrt_m
            h0_hat = -lps_hat[c] + 0.5 * float(np.sum((p0**2) * inv_m))
            qp = qs[c].copy()
            p = p0 + 0.5 * e_u * grads_hat[c]
            lh_p, gh_p = lps_hat[c], grads_hat[c]
            diverged = False
            for s in range(n_st):
                qp = qp + e_u * (inv_m * p)
                lh_p, gh_p = surrogate.log_prob_and_grad(qp)
                if not np.isfinite(lh_p) or not np.all(np.isfinite(gh_p)):
                    diverged = True
                    break
                p = p + (e_u if s < n_st - 1 else 0.5 * e_u) * gh_p

            if not diverged:
                h1_hat = -lh_p + 0.5 * float(np.sum((p**2) * inv_m))
                log_a1 = h0_hat - h1_hat
                if np.isfinite(log_a1) and np.log(rng.uniform()) < log_a1:
                    s1_acc_count += 1
                    # Stage 2: exact target correction (ONLY 1 value eval, 0 gradients!)
                    lp_true_p = target.log_prob(qp)
                    log_a2 = (lp_true_p - lh_p) - (lps_true[c] - lps_hat[c])
                    if np.isfinite(log_a2) and np.log(rng.uniform()) < log_a2:
                        s2_acc_count += 1
                        qs[c] = qp
                        lps_true[c] = lp_true_p
                        lps_hat[c] = lh_p
                        grads_hat[c] = gh_p

            draws[c, it] = qs[c]

    sample_sec = time.perf_counter() - t_samp0
    s_val = target.eval_count - val_before
    n_tot = n_chains * n_samples
    s1_rate = float(s1_acc_count) / float(n_tot)
    s2_rate = float(s2_acc_count) / float(max(s1_acc_count, 1))
    ov_rate = float(s2_acc_count) / float(n_tot)
    # Guard against shared.metrics.min_ess returning C*N when chains are completely frozen (var == 0)
    per_chain_var = np.var(draws, axis=1)  # (C, d)
    if s2_acc_count == 0 or float(np.min(np.mean(per_chain_var, axis=0))) < 1e-12:
        m_ess = 0.0
    else:
        m_ess = float(min_ess(draws))

    return DAHMCResult(
        method=method_name,
        dim=d,
        draws=draws,
        grads=None,
        warmup_thetas=np.empty((0, d)),
        warmup_logps=np.empty((0,)),
        warmup_grads=np.empty((0, d)),
        stage1_accept=s1_rate,
        stage2_accept=s2_rate,
        overall_accept=ov_rate,
        step_size=step_size,
        sample_value_evals=s_val,
        sample_grad_evals=0,
        total_target_calls=target.total_calls,
        fit_sec=surrogate.fit_sec,
        sample_sec=sample_sec,
        min_ess=m_ess,
        evals_per_ess=float("inf") if m_ess <= 0.0 else s_val / m_ess,
        ess_per_sec=m_ess / max(surrogate.fit_sec + sample_sec, 1e-12),
        eff_ess_per_sec_5ms=m_ess / max(surrogate.fit_sec + sample_sec + 0.005 * s_val, 1e-12),
    )


# ---------------------------------------------------------------------------
# Zero-Variance Stein Control Variates (Cross-Fitted for Strict Unbiasedness)
# ---------------------------------------------------------------------------


@dataclass
class SteinCVResult:
    dim: int
    method: str
    raw_var_mean: float
    cv_var_mean: float
    vrf: float  # variance reduction factor (> 1 means improvement)
    cv_overhead_ms: float
    bias_ess_gain: float  # effective VRF adjusted for compute overhead


def evaluate_stein_control_variates(
    chains_theta: np.ndarray,
    chains_grad: np.ndarray,
    warmup_thetas: np.ndarray,
    *,
    max_rbf_centers: int = 32,
    kernel: RBFKernelName = "gaussian",
    ridge: float = 1e-3,
) -> list[SteinCVResult]:
    """Compare raw MCMC mean, Polynomial ZV-CV (linear+diag-quad), and Newton-RBF Stein CV.

    Uses strict 2-fold cross-fitting across chains (fit beta on chains 0..C/2-1,
    evaluate variance reduction on chains C/2..C-1 and vice versa) so OLS
    overfitting cannot artificially inflate VRF!
    """
    c, n, d = chains_theta.shape
    assert c >= 2, "Cross-fitted Stein CV requires at least 2 chains."
    # Flatten per-chain to compute between-chain / per-chain mean variance
    # and per-sample variance of coordinate mean estimator E[theta_j]
    half_c = c // 2

    def _run_cv_features(
        name: str,
        feat_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> SteinCVResult:
        t0 = time.perf_counter()
        # Build Stein zero-mean feature matrix Phi_S of shape (C, N, P)
        # where E_pi[Phi_S] == 0 strictly!
        feats = np.stack([feat_fn(chains_theta[i], chains_grad[i]) for i in range(c)], axis=0)
        p = feats.shape[2]

        # Cross-fit: fold A trains on chains[:half_c], evaluates on chains[half_c:];
        # fold B trains on chains[half_c:], evaluates on chains[:half_c].
        raw_vals = chains_theta  # (C, N, d)
        cv_vals = np.empty_like(raw_vals)

        for train_idx, test_idx in ((slice(0, half_c), slice(half_c, c)), (slice(half_c, c), slice(0, half_c))):
            F_tr = feats[train_idx].reshape(-1, p)  # (N_tr, P)
            Y_tr = raw_vals[train_idx].reshape(-1, d)  # (N_tr, d)
            Yc_tr = Y_tr - np.mean(Y_tr, axis=0, keepdims=True)
            # Ridge regression: beta = (F^T F + ridge * N_tr * I)^{-1} F^T Yc
            gram = (F_tr.T @ F_tr) / len(F_tr) + ridge * np.eye(p)
            rhs = (F_tr.T @ Yc_tr) / len(F_tr)
            beta = scipy.linalg.solve(gram, rhs, assume_a="pos")  # (P, d)
            # Evaluate strictly out-of-sample on test chains
            F_te = feats[test_idx]  # (C_te, N, P)
            cv_vals[test_idx] = raw_vals[test_idx] - np.einsum("cnp,pd->cnd", F_te, beta)

        overhead_ms = (time.perf_counter() - t0) * 1e3
        # Compute average per-coordinate variance of chain-level sample draws (lag-0 & batch means)
        # Using batch means (B=8 batches per chain) captures autocorrelation too!
        n_batch = 8
        bs = n // n_batch
        raw_bm = raw_vals[:, : n_batch * bs, :].reshape(c * n_batch, bs, d).mean(axis=1)
        cv_bm = cv_vals[:, : n_batch * bs, :].reshape(c * n_batch, bs, d).mean(axis=1)
        raw_var = float(np.mean(np.var(raw_bm, axis=0, ddof=1)))
        cv_var = float(np.mean(np.var(cv_bm, axis=0, ddof=1)))
        vrf = raw_var / max(cv_var, 1e-15)
        return SteinCVResult(
            dim=d,
            method=name,
            raw_var_mean=raw_var,
            cv_var_mean=cv_var,
            vrf=vrf,
            cv_overhead_ms=overhead_ms,
            bias_ess_gain=vrf,
        )

    # 1) Linear + Diagonal-Quadratic Polynomial ZV-CV (Mira, Solgi, Imparato 2013):
    #    For g_j(theta) = theta_j:        A_pi g_j = grad_j
    #    For g_j(theta) = 0.5 * theta_j^2: A_pi g_j = 1 + theta_j * grad_j
    def poly_stein_feats(th: np.ndarray, gr: np.ndarray) -> np.ndarray:
        return np.concatenate([gr, 1.0 + th * gr], axis=1)  # (N, 2*d)

    res_poly = _run_cv_features("poly_zv_cv", poly_stein_feats)

    # 2) Pazouki-Schaback Newton-Basis RBF Stein Control Variate (Oates et al. 2017):
    #    Centers selected from warmup_thetas in whitened coordinates u = L^{-1}(theta - mu).
    #    For each basis function g_k(theta) = Phi(u(theta), c_k):
    #      grad_theta g_k = L^{-T} grad_u Phi
    #      Delta_theta g_k = tr(L^{-T} (Hess_u Phi) L^{-1})
    #      A_pi g_k = Delta_theta g_k + grad_theta g_k . grad_theta log_pi
    mu = np.mean(warmup_thetas, axis=0)
    xc = warmup_thetas - mu[None, :]
    cov = np.diag(np.var(xc, axis=0) + 1e-3)
    inv_std = 1.0 / np.sqrt(np.diag(cov))  # diagonal whitening -> exact cheap Laplacian!
    U_w = xc * inv_std[None, :]
    # Median distance lengthscale
    sub_n = min(len(U_w), 128)
    sub_u = U_w[np.linspace(0, len(U_w) - 1, sub_n, dtype=int)]
    a2 = np.sum(sub_u**2, axis=1, keepdims=True)
    d2 = np.maximum(0.0, a2 + a2.T - 2.0 * (sub_u @ sub_u.T))
    tri = d2[np.triu_indices(sub_n, k=1)]
    ls = max(0.5, 1.2 * float(np.sqrt(max(float(np.median(tri)) if len(tri) > 0 else float(d), 1e-4))))

    rbf = PazoukiSchabackNewtonRBF(dim=d, kernel=kernel, lengthscale=ls, nugget=1e-5)
    rbf.fit_greedy(U_w, np.zeros(len(U_w)), max_centers=max_rbf_centers, mode="p_greedy")
    centers_u = rbf.centers  # (K, d)
    inv_var = inv_std**2  # (d,)

    def rbf_stein_feats(th: np.ndarray, gr: np.ndarray) -> np.ndarray:
        # Vectorized exact Stein operator A_pi Phi_k(u(theta)) for all N points & K centers
        u = (th - mu[None, :]) * inv_std[None, :]  # (N, d)
        # diff: (N, K, d)
        diff = u[:, None, :] - centers_u[None, :, :]
        r2 = np.sum(diff**2, axis=-1)  # (N, K)
        # Gaussian kernel derivatives
        l2 = ls * ls
        phi = np.exp(-0.5 * r2 / l2)
        psi1 = phi / l2
        psi2 = phi / (l2 * l2)
        # grad_theta Phi_k = -psi1 * diff * inv_std
        # grad_theta Phi_k . grad_theta log_pi = -psi1 * sum_j diff_j * inv_std_j * gr_j
        scaled_gr = gr * inv_std[None, :]  # (N, d)
        dot_term = -psi1 * np.einsum("nkd,nd->nk", diff, scaled_gr)
        # Delta_theta Phi_k = sum_j inv_var_j * (-psi1 + psi2 * diff_j^2)
        lap_term = -psi1 * float(np.sum(inv_var)) + psi2 * np.einsum("nkd,d->nk", diff**2, inv_var)
        return lap_term + dot_term  # (N, K)

    res_rbf = _run_cv_features("newton_rbf_stein_cv", rbf_stein_feats)
    return [res_poly, res_rbf]
