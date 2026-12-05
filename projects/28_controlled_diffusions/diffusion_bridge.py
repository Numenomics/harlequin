"""Controlled Non-Equilibrium Diffusions (CMCD) solver (Project 28).

Implements Controlled Monte Carlo Diffusions (Vargas et al., 2024) over a
geometric annealing path pi_k(x) proportional to p_0(x)^(1-beta_k) p(x)^beta_k:

- Forward controlled Euler-Maruyama SDE:
    x_k = x_{k-1} + dt * (s_{k-1}(x_{k-1}) + u_k(x_{k-1})) + sqrt(2 * dt) * xi_k
- Paired backward reference SDE with opposite control drift:
    p_bwd(x_{k-1} | x_k) = N(x_{k-1}; x_k + dt * (s_k(x_k) - u_k(x_k)), 2 * dt * I)
- Exact discrete-time path-space Radon-Nikodym / Girsanov-Jarzynski log-weights:
    log w = log p(x_K) - log p_0(x_0)
            + sum_{k=1}^K [log p_bwd(x_{k-1} | x_k) - log q_fwd(x_k | x_{k-1})]
  This estimator is strictly unbiased for Z for any finite K, any dt > 0, and
  any fixed control u_k(x).
- Parametric control u_k(x) is fitted on an independent warmup batch by
  minimizing the off-policy log-variance divergence Var(log w) + reg, then
  frozen before the final unbiased evaluation pass.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _prior_log_prob_and_grad(x: np.ndarray, scale: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    inv_var = 1.0 / (scale ** 2)
    lp = -0.5 * inv_var * np.sum(x ** 2, axis=-1) - x.shape[-1] * np.log(scale * np.sqrt(2.0 * np.pi))
    grad = -inv_var * x
    return lp, grad


def _time_basis(beta: float) -> np.ndarray:
    """Smooth 4-element time basis in beta in [0, 1]."""
    return np.array([1.0, beta, beta * beta, beta * (1.0 - beta)], dtype=np.float64)


def _unpack_theta(theta: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack control parameters into time-basis weights (4,) for 3 scalar fields and (4, dim) for shift."""
    w_diff = theta[0:4]
    w_score = theta[4:8]
    w_pos = theta[8:12]
    w_shift = theta[12:12 + 4 * dim].reshape(4, dim)
    return w_diff, w_score, w_pos, w_shift


def _eval_control(
    theta: np.ndarray,
    beta_mid: float,
    x: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Evaluate parametric control drift u_k(x) of shape (M, D)."""
    dim = x.shape[-1]
    w_diff, w_score, w_pos, w_shift = _unpack_theta(theta, dim)
    tb = _time_basis(beta_mid)
    c_diff = float(np.dot(w_diff, tb))
    c_score = float(np.dot(w_score, tb))
    c_pos = float(np.dot(w_pos, tb))
    c_shift = tb @ w_shift  # (D,)
    return c_diff * (g1 - g0) + c_score * s + c_pos * x + c_shift[None, :]


def _simulate_cmcd(
    target,
    dim: int,
    n_particles: int,
    betas: np.ndarray,
    dts: np.ndarray,
    theta: np.ndarray,
    prior_scale: float,
    rng: np.random.Generator,
    store_traj: bool = False,
):
    """Run forward controlled Euler-Maruyama SDE and accumulate exact path-space log-weights."""
    n_sde = len(betas) - 1
    x = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    lp0, g0 = _prior_log_prob_and_grad(x, prior_scale)
    lp1, g1 = target.log_prob_and_grad_batch(x)

    log_w = -lp0.copy()

    if store_traj:
        xs = np.empty((n_sde + 1, n_particles, dim), dtype=np.float64)
        g0s = np.empty((n_sde + 1, n_particles, dim), dtype=np.float64)
        g1s = np.empty((n_sde + 1, n_particles, dim), dtype=np.float64)
        xs[0] = x
        g0s[0] = g0
        g1s[0] = g1
        lp0_init = lp0.copy()
    else:
        xs = g0s = g1s = lp0_init = None

    for k in range(1, n_sde + 1):
        b_prev = float(betas[k - 1])
        b_curr = float(betas[k])
        b_mid = 0.5 * (b_prev + b_curr)
        dt = float(dts[k - 1])
        std = np.sqrt(2.0 * dt)

        s_prev = (1.0 - b_prev) * g0 + b_prev * g1
        u_prev = _eval_control(theta, b_mid, x, g0, g1, s_prev)
        mean_fwd = x + dt * (s_prev + u_prev)

        x_next = mean_fwd + std * rng.normal(size=x.shape)
        lp0_next, g0_next = _prior_log_prob_and_grad(x_next, prior_scale)
        lp1_next, g1_next = target.log_prob_and_grad_batch(x_next)

        s_next = (1.0 - b_curr) * g0_next + b_curr * g1_next
        u_next = _eval_control(theta, b_mid, x_next, g0_next, g1_next, s_next)
        mean_bwd = x_next + dt * (s_next - u_next)

        # Exact Gaussian transition log-density ratio (normalizing constants cancel since variance = 2*dt*I)
        inv_2var = 1.0 / (4.0 * dt)
        log_q_fwd = -inv_2var * np.sum((x_next - mean_fwd) ** 2, axis=-1)
        log_p_bwd = -inv_2var * np.sum((x - mean_bwd) ** 2, axis=-1)
        log_w += log_p_bwd - log_q_fwd

        x, lp0, g0, lp1, g1 = x_next, lp0_next, g0_next, lp1_next, g1_next
        if store_traj:
            xs[k] = x
            g0s[k] = g0
            g1s[k] = g1

    log_w += lp1
    if store_traj:
        return x, log_w, (xs, g0s, g1s, lp0_init, lp1.copy())
    return x, log_w, None


def _fit_control_off_policy(
    traj: tuple,
    betas: np.ndarray,
    dts: np.ndarray,
    theta_init: np.ndarray,
    reg: float = 1e-2,
) -> np.ndarray:
    """Fit control parameters theta by minimizing off-policy Var(log w) on cached trajectories."""
    xs, g0s, g1s, lp0_init, lp1_final = traj
    n_sde, n_particles, dim = xs.shape[0] - 1, xs.shape[1], xs.shape[2]
    n_params = len(theta_init)

    # Precompute base terms independent of theta for each step k
    b_mids = 0.5 * (betas[:-1] + betas[1:])
    tbs = np.stack([_time_basis(float(bm)) for bm in b_mids], axis=0)  # (K, 4)

    dx = xs[1:] - xs[:-1]  # (K, M, D)
    b_prev = betas[:-1, None, None]
    b_curr = betas[1:, None, None]
    s_prev = (1.0 - b_prev) * g0s[:-1] + b_prev * g1s[:-1]
    s_next = (1.0 - b_curr) * g0s[1:] + b_curr * g1s[1:]
    diff_prev = g1s[:-1] - g0s[:-1]
    diff_next = g1s[1:] - g0s[1:]

    # Base residuals without control:
    # r_fwd = x_k - x_{k-1} - dt * s_prev - dt * u_prev = r0_fwd - dt * u_prev
    # r_bwd = x_{k-1} - x_k - dt * s_next + dt * u_next = r0_bwd + dt * u_next
    dt_arr = dts[:, None, None]  # (K, 1, 1)
    r0_fwd = dx - dt_arr * s_prev
    r0_bwd = -dx - dt_arr * s_next
    inv_2var = 1.0 / (4.0 * dts)  # (K,)

    base_lw = lp1_final - lp0_init + np.sum(
        inv_2var[:, None] * (np.sum(r0_fwd ** 2, axis=-1) - np.sum(r0_bwd ** 2, axis=-1)),
        axis=0,
    )

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w_diff, w_score, w_pos, w_shift = _unpack_theta(theta, dim)
        c_diff = tbs @ w_diff  # (K,)
        c_score = tbs @ w_score  # (K,)
        c_pos = tbs @ w_pos  # (K,)
        c_shift = tbs @ w_shift  # (K, D)

        u_prev = (
            c_diff[:, None, None] * diff_prev
            + c_score[:, None, None] * s_prev
            + c_pos[:, None, None] * xs[:-1]
            + c_shift[:, None, :]
        )
        u_next = (
            c_diff[:, None, None] * diff_next
            + c_score[:, None, None] * s_next
            + c_pos[:, None, None] * xs[1:]
            + c_shift[:, None, :]
        )

        # log_w = base_lw + sum_k inv_2var[k] * [ (||r0_fwd - dt u_prev||^2 - ||r0_fwd||^2)
        #                                        - (||r0_bwd + dt u_next||^2 - ||r0_bwd||^2) ]
        # Simplify:
        # delta_fwd = -2 dt <r0_fwd, u_prev> + dt^2 ||u_prev||^2
        # delta_bwd = +2 dt <r0_bwd, u_next> + dt^2 ||u_next||^2
        # inv_2var = 1/(4 dt) =>
        # step_delta = -0.5 * (<r0_fwd, u_prev> + <r0_bwd, u_next>) + 0.25 * dt * (||u_prev||^2 - ||u_next||^2)
        step_delta = (
            -0.5 * (np.sum(r0_fwd * u_prev, axis=-1) + np.sum(r0_bwd * u_next, axis=-1))
            + 0.25 * dts[:, None] * (np.sum(u_prev ** 2, axis=-1) - np.sum(u_next ** 2, axis=-1))
        )
        lw = base_lw + np.sum(step_delta, axis=0)
        centered = lw - np.mean(lw)
        var_lw = float(np.mean(centered ** 2))
        loss = var_lw + reg * float(np.dot(theta, theta))

        # Gradient w.r.t. lw: dL/dlw_i = (2 / M) * centered_i
        dlw = (2.0 / n_particles) * centered  # (M,)
        # d(step_delta)/d(u_prev) = -0.5 * r0_fwd + 0.5 * dt * u_prev
        # d(step_delta)/d(u_next) = -0.5 * r0_bwd - 0.5 * dt * u_next
        du_prev = dlw[None, :, None] * (-0.5 * r0_fwd + 0.5 * dt_arr * u_prev)
        du_next = dlw[None, :, None] * (-0.5 * r0_bwd - 0.5 * dt_arr * u_next)

        dc_diff = np.sum(du_prev * diff_prev + du_next * diff_next, axis=(1, 2))  # (K,)
        dc_score = np.sum(du_prev * s_prev + du_next * s_next, axis=(1, 2))
        dc_pos = np.sum(du_prev * xs[:-1] + du_next * xs[1:], axis=(1, 2))
        dc_shift = np.sum(du_prev + du_next, axis=1)  # (K, D)

        grad = np.empty(n_params, dtype=np.float64)
        grad[0:4] = tbs.T @ dc_diff
        grad[4:8] = tbs.T @ dc_score
        grad[8:12] = tbs.T @ dc_pos
        grad[12:] = (tbs.T @ dc_shift).ravel()
        grad += 2.0 * reg * theta
        return loss, grad

    res = minimize(
        loss_and_grad,
        theta_init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 40},
    )
    return res.x


def run_controlled_ais(
    target,
    dim: int,
    n_particles: int = 128,
    n_steps: int = 32,
    seed: int = 0,
    step_size: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Controlled Monte Carlo Diffusion (CMCD) with learned drift control and exact path weights."""
    rng = np.random.default_rng(seed)
    prior_scale = 1.5

    # Use 2 Euler-Maruyama substeps per annealing level (64 SDE steps total)
    n_sde = 2 * n_steps
    t = np.linspace(0.0, 1.0, n_sde + 1)
    betas = t ** 1.3
    dts = np.full(n_sde, float(step_size), dtype=np.float64)

    # Fit parametric control drift u_k(x) on independent warmup trajectories
    n_params = 12 + 4 * dim
    theta = np.zeros(n_params, dtype=np.float64)
    n_warm = 48
    for _ in range(2):
        _, _, traj = _simulate_cmcd(
            target, dim, n_warm, betas, dts, theta, prior_scale, rng, store_traj=True
        )
        theta = _fit_control_off_policy(traj, betas, dts, theta, reg=2e-2)

    # Freeze control u_k(x) and run final independent evaluation pass for strictly unbiased Z
    x, log_w, _ = _simulate_cmcd(
        target, dim, n_particles, betas, dts, theta, prior_scale, rng, store_traj=False
    )

    log_z_hat = float(logsumexp(log_w) - np.log(n_particles))
    log_weights = log_w - logsumexp(log_w)
    return x, log_weights, log_z_hat
