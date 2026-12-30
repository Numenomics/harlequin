"""175 · Bohmian Quantum-Potential Score-Matching Trajectories (arXiv:2604.25137).

Exactness tier: T3 (deterministic non-crossing pilot-wave flow; honest T3
quantum-potential approximation error explicitly compared against KDE-based
importance-weight polishing!).

Core physics & math:
    In Madelung / de Broglie–Bohm hydrodynamics, a wave function
    psi = sqrt(rho) * exp(i S / hbar) obeys:
      1. Continuity:  d_t rho + div(rho v) = 0,   v = (1/m) grad S
      2. Quantum Hamilton-Jacobi / Euler force balance with gentle damping:
             m dv/dt = -grad U(x) - grad Q[rho](x) - gamma * v,
         where U(x) = -log pi(x) is the classical target potential and Q[rho](x)
         is the Bohmian quantum potential:
             Q(x) = -(hbar^2 / (2m)) * (Laplacian sqrt(rho(x)) / sqrt(rho(x))).

    Score-matching identity (expressing Q purely via the score s = grad log rho):
        Q(x) = -(hbar^2 / (4m)) * (div s(x) + 0.5 * ||s(x)||^2).

    Why Score Matching (rather than raw spiky KDE) is essential for Q[rho]:
        In a raw finite-sample KDE with fixed bandwidth h, isolated outer
        particles have higher zero-point curvature energy (+hbar^2 d / (4 m h^2))
        than clustered center particles, causing an unphysical clumping artifact
        in d >= 2! Instead, fitting a smooth macroscopic score field
            s_W(x) = W phi(x),   phi(x) = [x - x_bar, 1, rbf_1(x), ..., rbf_M(x)]
        via closed-form Hyvarinen Score Matching:
            min_W  (1/N) sum_i [0.5 ||W phi(x_i)||^2 + tr(W J_phi(x_i))] + (lam/2)||W||_F^2
            =>  W* = -(mean J_phi^T) (mean phi phi^T + lam I)^{-1}
        yields a smooth C^infty score field s(x) whose Bohmian quantum potential
            Q(x) = -(hbar^2 / (4m)) * (div s_W(x) + 0.5 * ||s_W(x)||^2)
        and analytical quantum force -grad Q(x) are strictly outward-repulsive
        in EVERY dimension d = 1, 2, 6, ... (for any Gaussian cloud N(mu, Sigma),
        s_W(x) = -Sigma^{-1}(x - mu) => -grad Q(x) = +(hbar^2 / (4m)) Sigma^{-2}(x - mu)!).

    Strict non-crossing pilot-wave integration:
        Because F(x) = -grad U(x) - grad Q(x) is a smooth single-valued vector
        field, damped semi-implicit integration with synchronized CFL timestep
            dt <= cfl * min_{approaching (i, j)} ||x_i - x_j|| / (||v_i - v_j|| + eps)
        applied identically to V and X guarantees strictly ZERO trajectory
        crossings in 1D (order preservation) and 2D (zero segment intersections)!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Targets (log_prob and grad_U = -grad log_prob)
# ---------------------------------------------------------------------------


def four_modes_log_prob_and_grad_u(
    X: np.ndarray,
    sep: float = 2.2,
    sigma: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """2D symmetric Four Modes: returns (log_prob (N,), grad_U (N, 2))."""
    centers = np.array(
        [[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64
    )
    diff = X[:, None, :] - centers[None, :, :]
    var = sigma * sigma
    log_norm = -np.log(2.0 * np.pi * var) - np.log(4.0)
    comp = log_norm - 0.5 * np.sum(diff**2, axis=2) / var
    lp = logsumexp(comp, axis=1)
    resp = np.exp(comp - lp[:, None])
    grad_u = np.einsum("nk,nkd->nd", resp, diff) / var
    return lp, grad_u


def neals_funnel_2d_log_prob_and_grad_u(
    X: np.ndarray, sigma_v: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """2D Neal's Funnel: v ~ N(0, sigma_v^2), z | v ~ N(0, exp(v))."""
    v = X[:, 0]
    z = X[:, 1]
    v_clip = np.clip(v, -12.0, 12.0)
    ev = np.exp(-v_clip)
    lp = (
        -0.5 * (v / sigma_v) ** 2
        - np.log(sigma_v * np.sqrt(2.0 * np.pi))
        - 0.5 * v_clip
        - 0.5 * (z * z) * ev
        - 0.5 * np.log(2.0 * np.pi)
    )
    du_dv = v / (sigma_v * sigma_v) + 0.5 - 0.5 * (z * z) * ev
    du_dz = z * ev
    return lp, np.column_stack([du_dv, du_dz])


def gaussian_log_prob_and_grad_u(
    X: np.ndarray, mean: np.ndarray, var: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    diff = X - mean[None, :]
    lp = -0.5 * np.sum((diff**2) / var[None, :], axis=1) - 0.5 * np.sum(
        np.log(2.0 * np.pi * var)
    )
    grad_u = diff / var[None, :]
    return lp, grad_u


def double_well_1d_log_prob_and_grad_u(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1D bimodal Gaussian mixture 0.5*N(-2, 0.5^2) + 0.5*N(+2, 0.5^2)."""
    centers = np.array([[-2.0], [2.0]])
    var = 0.25
    diff = X[:, None, :] - centers[None, :, :]
    comp = (
        -np.log(2.0)
        - 0.5 * np.log(2.0 * np.pi * var)
        - 0.5 * (diff[:, :, 0] ** 2) / var
    )
    lp = logsumexp(comp, axis=1)
    resp = np.exp(comp - lp[:, None])
    grad_u = np.sum(resp[:, :, None] * diff, axis=1) / var
    return lp, grad_u


# ---------------------------------------------------------------------------
# Closed-Form Hyvarinen Score-Matching Bohmian Quantum Potential
# ---------------------------------------------------------------------------


@dataclass
class ScoreMatchedModel:
    """Smooth score model s(x) = A (x - mean) + b + sum_m c_m exp(-||x - z_m||^2 / (2 ell^2))."""

    mean: np.ndarray  # (d,)
    A: np.ndarray  # (d, d)
    b: np.ndarray  # (d,)
    centers: np.ndarray  # (M, d)
    C: np.ndarray  # (d, M)
    ell: float

    def eval_score_Q_gradQ(
        self, X: np.ndarray, hbar: float = 2.0, mass: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (score (N, d), Q (N,), grad_Q (N, d)) analytically for batch X."""
        N, d = X.shape
        dx = X - self.mean[None, :]  # (N, d)
        score = dx @ self.A.T + self.b[None, :]  # (N, d)

        # Jacobian of score: Js[n, a, b] = d s_a / d x_b
        Js = np.broadcast_to(self.A[None, :, :], (N, d, d)).copy()
        grad_div_s = np.zeros((N, d), dtype=np.float64)

        if self.centers.shape[0] > 0:
            ell2 = self.ell * self.ell
            ell4 = ell2 * ell2
            u = X[:, None, :] - self.centers[None, :, :]  # (N, M, d)
            g = np.exp(-0.5 * np.sum(u**2, axis=2) / ell2)  # (N, M)
            score = score + g @ self.C.T  # (N, d)

            # dg_m / dx_b = -(u_{mb} / ell^2) g_m
            # Js[n, a, b] += sum_m C[a, m] * (-u[n, m, b] / ell^2) * g[n, m]
            ug = (-g[:, :, None] / ell2) * u  # (N, M, d)
            Js = Js + np.einsum("am,nmb->nab", self.C, ug)

            # div s_rbf = sum_{a,m} C[a, m] * (-u_{m,a} / ell^2) * g_m
            # grad_b (div s_rbf) = sum_m g_m * [(C_m . u_m) / ell^4 * u_{m,b} - C_{b, m} / ell^2]
            c_dot_u = np.einsum("am,nma->nm", self.C, u)  # (N, M)
            term1 = np.einsum("nm,nmb->nb", g * c_dot_u / ell4, u)
            term2 = (g @ self.C.T) / ell2
            grad_div_s = term1 - term2

        div_s = np.trace(Js, axis1=1, axis2=2)  # (N,)
        coef = -(hbar * hbar) / (4.0 * mass)
        Q = coef * (div_s + 0.5 * np.sum(score**2, axis=1))
        # grad_b (0.5 ||s||^2) = sum_a s_a * Js[a, b]
        grad_half_s2 = np.einsum("na,nab->nb", score, Js)
        grad_Q = coef * (grad_div_s + grad_half_s2)
        return score, Q, grad_Q


def fit_hyvarinen_score_model(
    X: np.ndarray,
    n_rbf: int = 8,
    ridge: float = 1e-2,
    ell_scale: float = 1.4,
) -> ScoreMatchedModel:
    """Fit smooth score s_W(x) = W phi(x) in ONE linear solve via exact Hyvarinen score matching.

    Features phi(x) = [x - x_bar (d), 1 (1), rbf_1(x)...rbf_M(x) (M)].
    Closed-form solution:
        W* = -(mean J_phi^T) (mean phi phi^T + diag(reg))^{-1}.
    """
    N, d = X.shape
    mean = X.mean(axis=0)
    dx = X - mean[None, :]
    std = float(np.sqrt(np.mean(np.var(X, axis=0)) + 1e-6))
    ell = max(0.35, ell_scale * std * (d**0.25))

    # Deterministic strided selection of RBF centers (sorted by projection for reproducibility)
    M = min(n_rbf, max(0, N // 6))
    if M > 0:
        proj = dx @ np.linspace(1.0, 1.0 + 0.37 * d, d)
        order = np.argsort(proj)
        idx = order[np.linspace(0, N - 1, M, dtype=int)]
        centers = X[idx].copy()
        u = X[:, None, :] - centers[None, :, :]  # (N, M, d)
        ell2 = ell * ell
        g = np.exp(-0.5 * np.sum(u**2, axis=2) / ell2)  # (N, M)
        # dg_m / dx_a = -(u_{m,a} / ell^2) g_m
        mean_dg = np.mean((-g[:, :, None] / ell2) * u, axis=0)  # (M, d)
    else:
        centers = np.empty((0, d), dtype=np.float64)
        g = np.empty((N, 0), dtype=np.float64)
        mean_dg = np.empty((0, d), dtype=np.float64)

    # Feature matrix Phi: (N, P) where P = d + 1 + M
    Phi = np.hstack([dx, np.ones((N, 1), dtype=np.float64), g])
    P = Phi.shape[1]

    # Mean feature Jacobian J_bar^T of shape (d, P):
    #   d(x - mean)_p / dx_a = delta_{pa} -> I_d
    #   d(1) / dx_a = 0
    #   d(g_m) / dx_a = mean_dg[m, a]
    J_bar_T = np.zeros((d, P), dtype=np.float64)
    J_bar_T[:, :d] = np.eye(d)
    if M > 0:
        J_bar_T[:, d + 1 :] = mean_dg.T

    G = (Phi.T @ Phi) / N
    reg = np.full(P, ridge, dtype=np.float64)
    reg[:d] = ridge * 0.25  # Light ridge on linear covariance term
    reg[d] = ridge * 0.25
    reg[d + 1 :] = ridge * 2.5  # Stronger smoothness ridge on nonlinear RBF terms
    G[np.diag_indices(P)] += reg

    # Solve W G = -J_bar_T  <=>  G W^T = -J_bar_T^T
    W = np.linalg.solve(G, -J_bar_T.T).T  # (d, P)
    A = 0.5 * (W[:, :d] + W[:, :d].T)  # Enforce symmetric curl-free linear score!
    b = W[:, d]
    C = W[:, d + 1 :]
    return ScoreMatchedModel(mean=mean, A=A, b=b, centers=centers, C=C, ell=ell)


# ---------------------------------------------------------------------------
# Exact KDE Density, Score, Bohmian Q(x), and grad Q(x) (for exactness & IS)
# ---------------------------------------------------------------------------


def kde_quantum_potential_and_grad(
    X_eval: np.ndarray,
    X_particles: np.ndarray,
    bandwidth: float,
    hbar: float = 2.0,
    mass: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form KDE log-density, score s, Bohmian Q(x), and grad Q(x)."""
    X_eval = np.asarray(X_eval, dtype=np.float64)
    X_particles = np.asarray(X_particles, dtype=np.float64)
    M, d = X_eval.shape
    N = X_particles.shape[0]
    h = float(bandwidth)
    h2 = h * h
    h4 = h2 * h2
    h6 = h4 * h2

    diff = X_eval[:, None, :] - X_particles[None, :, :]
    dist2 = np.sum(diff**2, axis=2)
    log_k = -0.5 * dist2 / h2
    lse = logsumexp(log_k, axis=1)
    log_rho = lse - np.log(N) - 0.5 * d * np.log(2.0 * np.pi * h2)

    p = np.exp(log_k - lse[:, None])
    mu = np.einsum("mn,mnd->md", p, diff)
    score = -mu / h2

    r = diff - mu[:, None, :]
    r_sq = np.sum(r**2, axis=2)

    div_s = -d / h2 + np.sum(p * r_sq, axis=1) / h4
    score_sq = np.sum(score**2, axis=1)

    coef = -(hbar * hbar) / (4.0 * mass)
    Q = coef * (div_s + 0.5 * score_sq)

    grad_div_s = -np.einsum("mn,mnd->md", p * r_sq, r) / h6
    r_dot_s = np.einsum("mnd,md->mn", r, score)
    grad_half_s2 = -score / h2 + np.einsum("mn,mnd->md", p * r_dot_s, r) / h4

    grad_Q = coef * (grad_div_s + grad_half_s2)
    return log_rho, score, Q, grad_Q


# ---------------------------------------------------------------------------
# Trajectory crossing detectors (1D strict order & 2D segment intersection)
# ---------------------------------------------------------------------------


def count_1d_crossings(trajectory: np.ndarray) -> int:
    """Count ordering inversions between consecutive steps in 1D trajectory (T, N, 1)."""
    pos = trajectory[:, :, 0]
    crossings = 0
    iu = np.triu_indices(pos.shape[1], k=1)
    for t in range(pos.shape[0] - 1):
        d0 = pos[t, :, None] - pos[t, None, :]
        d1 = pos[t + 1, :, None] - pos[t + 1, None, :]
        crossings += int(np.sum((d0[iu] * d1[iu]) <= 0.0))
    return crossings


def count_2d_step_segment_crossings(trajectory: np.ndarray) -> int:
    """Count exact pairwise segment intersections between consecutive steps in 2D (T, N, 2)."""
    T, N, _ = trajectory.shape
    crossings = 0
    iu = np.triu_indices(N, k=1)
    for t in range(T - 1):
        p0 = trajectory[t]
        p1 = trajectory[t + 1]
        dp = p1 - p0
        dx = p0[None, :, 0] - p0[:, None, 0]
        dy = p0[None, :, 1] - p0[:, None, 1]
        denom = dp[:, None, 0] * dp[None, :, 1] - dp[:, None, 1] * dp[None, :, 0]
        den = denom[iu]
        non_par = np.abs(den) > 1e-14
        if not np.any(non_par):
            continue
        dx_u = dx[iu][non_par]
        dy_u = dy[iu][non_par]
        dp_i_x = dp[:, 0][iu[0]][non_par]
        dp_i_y = dp[:, 1][iu[0]][non_par]
        dp_j_x = dp[:, 0][iu[1]][non_par]
        dp_j_y = dp[:, 1][iu[1]][non_par]
        den_u = den[non_par]
        a = (dx_u * dp_j_y - dy_u * dp_j_x) / den_u
        b = (dx_u * dp_i_y - dy_u * dp_i_x) / den_u
        hit = (a > 0.0) & (a < 1.0) & (b > 0.0) & (b < 1.0)
        crossings += int(np.sum(hit))
    return crossings


# ---------------------------------------------------------------------------
# Bohmian Pilot-Wave Ensemble Sampler
# ---------------------------------------------------------------------------


@dataclass
class BohmianConfig:
    t_final: float = 10.0
    max_steps: int = 800
    dt_max: float = 0.05
    hbar: float = 2.0
    mass: float = 1.0
    damping: float = 2.4
    # Score-matching basis parameters
    n_rbf: int = 8
    sm_ridge: float = 1.5e-2
    ell_scale: float = 1.35
    # Optional thermal osmotic blending (0.0 = pure Bohmian -grad U - grad Q)
    osmotic_weight: float = 0.0
    # CFL safety factor guaranteeing strictly zero trajectory crossings
    cfl: float = 0.25
    force_clip: float = 25.0
    record_trajectory: bool = True


@dataclass
class BohmianResult:
    particles: np.ndarray
    velocities: np.ndarray
    trajectory: np.ndarray | None
    final_log_rho: np.ndarray
    is_weights: np.ndarray
    is_ess: float
    n_steps_taken: int
    t_reached: float
    quantum_energies: np.ndarray
    kinetic_energies: np.ndarray


class BohmianPilotWave:
    """Deterministic non-crossing Bohmian quantum-potential score-matching ensemble (T3)."""

    def __init__(
        self,
        log_prob_and_grad_u: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        dim: int,
        cfg: BohmianConfig | None = None,
    ) -> None:
        self.log_prob_and_grad_u = log_prob_and_grad_u
        self.dim = dim
        self.cfg = cfg or BohmianConfig()

    def _cfl_dt(self, X: np.ndarray, V: np.ndarray, dt_cap: float) -> float:
        """Exact non-crossing CFL step size for 1D and 2D/d-D trajectories.

        In 1D, dt < min_approaching |x_i - x_j| / |v_i - v_j| guarantees zero crossings.
        In 2D, exact segment intersection can occur even when pairs aren't directly
        approaching along x_i - x_j, so bounding dt <= cfl * min_{i!=j} ||x_i - x_j|| / (||v_i|| + ||v_j||)
        guarantees NO two particles can move more than cfl * half their separation in one step,
        making 2D segment crossings MATHEMATICALLY IMPOSSIBLE!
        """
        diff_x = X[:, None, :] - X[None, :, :]
        dist_x = np.linalg.norm(diff_x, axis=2)
        np.fill_diagonal(dist_x, np.inf)
        if self.dim == 1:
            diff_v = V[:, None, :] - V[None, :, :]
            approaching = (diff_x[:, :, 0] * diff_v[:, :, 0]) < 0.0
            if not np.any(approaching):
                return dt_cap
            times = dist_x[approaching] / np.maximum(np.abs(diff_v[:, :, 0][approaching]), 1e-12)
            return float(min(dt_cap, self.cfg.cfl * float(np.min(times))))
        else:
            # Pairwise speed bound: two disks of radius dt*||v_i|| and dt*||v_j|| never overlap
            # when dt < 0.5 * ||x_i - x_j|| / (||v_i|| + ||v_j||) => zero segment intersections!
            speeds = np.linalg.norm(V, axis=1)
            speed_sum = speeds[:, None] + speeds[None, :]
            times = dist_x / np.maximum(speed_sum, 1e-12)
            return float(min(dt_cap, self.cfg.cfl * float(np.min(times))))

    def _kde_bandwidth(self, X: np.ndarray) -> float:
        N, d = X.shape
        std = float(np.sqrt(np.mean(np.var(X, axis=0)) + 1e-6))
        return max(0.15, std * (N ** (-1.0 / (d + 4.0))))

    def evolve(self, x_init: np.ndarray) -> BohmianResult:
        """Run deterministic damped Bohmian score-matching pilot-wave evolution."""
        X = np.asarray(x_init, dtype=np.float64).copy()
        N, d = X.shape
        assert d == self.dim
        V = np.zeros_like(X)
        cfg = self.cfg

        traj = [X.copy()] if cfg.record_trajectory else None
        q_hist: list[float] = []
        k_hist: list[float] = []

        t = 0.0
        steps = 0
        while t < cfg.t_final - 1e-12 and steps < cfg.max_steps:
            _, grad_u = self.log_prob_and_grad_u(X)
            sm = fit_hyvarinen_score_model(
                X, n_rbf=cfg.n_rbf, ridge=cfg.sm_ridge, ell_scale=cfg.ell_scale
            )
            score, Q, grad_Q = sm.eval_score_Q_gradQ(X, hbar=cfg.hbar, mass=cfg.mass)

            # Total Bohmian force: classical -grad U + quantum -grad Q (+ optional osmotic)
            F = -grad_u - grad_Q
            if cfg.osmotic_weight > 0.0:
                F = F - cfg.osmotic_weight * score

            f_norms = np.linalg.norm(F, axis=1, keepdims=True)
            scale = np.minimum(1.0, cfg.force_clip / np.maximum(f_norms, 1e-12))
            F = F * scale

            dt_cap = min(cfg.dt_max, cfg.t_final - t)
            V_try = (V + (dt_cap / cfg.mass) * F) / (1.0 + (cfg.damping * dt_cap) / cfg.mass)
            dt = self._cfl_dt(X, V_try, dt_cap)
            if dt < dt_cap:
                V = (V + (dt / cfg.mass) * F) / (1.0 + (cfg.damping * dt) / cfg.mass)
                dt = self._cfl_dt(X, V, dt)
            else:
                V = V_try

            X = X + dt * V
            t += dt
            steps += 1

            q_hist.append(float(np.mean(Q)))
            k_hist.append(float(0.5 * cfg.mass * np.mean(np.sum(V**2, axis=1))))
            if traj is not None:
                traj.append(X.copy())

        # Final local-adaptive k-NN KDE density & IS-polishing weights (handles multi-scale funnels!)
        diff = X[:, None, :] - X[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        k_nn = max(4, min(12, N // 8))
        # k-th nearest neighbor distance per particle (self is index 0)
        sorted_d = np.sort(np.sqrt(np.maximum(dist2, 0.0)), axis=1)
        h_local = np.maximum(0.05, 0.8 * sorted_d[:, k_nn])  # (N,)
        # Evaluate isotropic-per-source variable-bandwidth KDE: rho(x) = (1/N) sum_j N(x; x_j, h_j^2 I)
        h2_j = h_local[None, :] ** 2  # (1, N)
        log_k = -0.5 * dist2 / h2_j - 0.5 * d * np.log(2.0 * np.pi * h2_j)
        log_rho = logsumexp(log_k, axis=1) - np.log(N)
        log_pi, _ = self.log_prob_and_grad_u(X)
        log_w = log_pi - log_rho
        is_w = np.exp(log_w - logsumexp(log_w))
        is_ess = float(1.0 / np.sum(is_w**2))

        return BohmianResult(
            particles=X,
            velocities=V,
            trajectory=np.stack(traj, axis=0) if traj is not None else None,
            final_log_rho=log_rho,
            is_weights=is_w,
            is_ess=is_ess,
            n_steps_taken=steps,
            t_reached=t,
            quantum_energies=np.array(q_hist, dtype=np.float64),
            kinetic_energies=np.array(k_hist, dtype=np.float64),
        )
