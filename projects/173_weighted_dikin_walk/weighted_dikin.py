"""173 · Weighted Dikin / Lee–Sidford Interior-Point Walk (arXiv:2608.25273).

Exactness tier: T2 (exact determinant-canceling Metropolis-Hastings targeting pi on K).

Core idea:
    Given a target pi(x) proportional to exp(-f(x)) constrained to an open
    polytope K = {x in R^d : A x < b} (A in R^{m x d}, b in R^m):

    Let s(x) = b - A x > 0 be the slacks and A_x = diag(s(x))^{-1} A.
    The l_p-Lewis weights w(x) in R_{>0}^m solve the fixed-point equation
        w_i = sigma_i(W^{1/2 - 1/p} A_x)
            = w_i^{1 - 2/p} * a_{x,i}^T (A_x^T W^{1 - 2/p} A_x)^{-1} a_{x,i},
    with sum_i w_i = d. The iteration w <- sigma(W^{1/2 - 1/p} A_x) is globally
    contractive in the multiplicative metric with rate <= 1 - 2/p for all p >= 2.

    The Lee–Sidford barrier metric is
        H_B(x) = A_x^T diag(w(x)) A_x,
    and for a general target potential f(x) = -log pi(x), we add the
    barrier-whitened positive-definite part of Hess f(x):
        H(x) = gamma * H_B(x) + H_f^+(x),
    where H_f^+(x) clips the generalized eigenvalues of (Hess f(x), H_B(x)) at 0.
    This guarantees H(x) is strictly SPD everywhere in K AND strictly
    affine-covariant: under y = T x + c, H_tilde(y) = T^{-T} H(x) T^{-1}, and
    it is invariant to duplicating constraints (unlike the log-barrier A_x^T A_x).

    Both Gaussian Dikin proposals y ~ N(x, (r^2 / d) H(x)^{-1}) and Uniform
    Dikin-ellipsoid proposals y ~ Unif({y : (y-x)^T H(x) (y-x) <= r^2}) reject
    immediately outside K (zero boundary violations) and use the exact MH ratio:
        alpha(x -> y) = min(1, [pi(y) sqrt(det H(y)) / (pi(x) sqrt(det H(x)))]
                               * [q_ker(x | y) / q_ker(y | x)]),
    which is affine-invariant and strictly pi-invariant (T2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass(frozen=True)
class Polytope:
    """Open convex polytope K = {x in R^d : A x < b}."""

    A: np.ndarray  # (m, d)
    b: np.ndarray  # (m,)

    @property
    def dim(self) -> int:
        return int(self.A.shape[1])

    @property
    def n_constraints(self) -> int:
        return int(self.A.shape[0])

    def slacks(self, x: np.ndarray) -> np.ndarray:
        return self.b - self.A @ x

    def contains(self, x: np.ndarray, tol: float = 0.0) -> bool:
        return bool(np.all(self.slacks(x) > tol))

    def affine_transform(self, T: np.ndarray, c: np.ndarray) -> Polytope:
        """Return image polytope {T x + c : A x < b} = {y : A T^{-1} y < b + A T^{-1} c}."""
        T_inv = np.linalg.inv(T)
        A_new = self.A @ T_inv
        b_new = self.b + A_new @ c
        return Polytope(A=A_new, b=b_new)


def make_box_polytope(lo: np.ndarray, hi: np.ndarray) -> Polytope:
    """Box polytope {x : lo_i < x_i < hi_i}."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    d = lo.shape[0]
    A = np.vstack([np.eye(d), -np.eye(d)])
    b = np.concatenate([hi, -lo])
    return Polytope(A=A, b=b)


def make_simplex_polytope(dim: int, scales: np.ndarray | None = None) -> Polytope:
    """Anisotropic simplex {x : x_i > 0, sum_i (x_i / scales_i) < 1}."""
    if scales is None:
        scales = np.ones(dim, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    A = np.vstack([-np.eye(dim), (1.0 / scales)[None, :]])
    b = np.concatenate([np.zeros(dim), [1.0]])
    return Polytope(A=A, b=b)


# ---------------------------------------------------------------------------
# Lewis weights & affine-covariant barrier metric
# ---------------------------------------------------------------------------


def compute_lewis_weights(
    A_x: np.ndarray,
    p: float = 4.0,
    max_iter: int = 100,
    tol: float = 1e-13,
) -> np.ndarray:
    """Compute exact l_p-Lewis weights of A_x (m x d) for p >= 2 using QR (no kappa^2 squaring!).

    Solves w_i = sigma_i(W^{1/2 - 1/p} A_x) where sigma_i(M) = ||Q_{i,:}||^2
    for the thin QR factorization M = Q R.
    Global contraction rate <= 1 - 2/p in multiplicative metric; sum(w) = d.
    """
    m, d = A_x.shape
    if p <= 2.0 + 1e-12:
        Q, _ = np.linalg.qr(A_x, mode="reduced")
        return np.sum(Q * Q, axis=1)

    half_alpha = 0.5 - 1.0 / p  # exponent for W^{1/2 - 1/p}
    w = np.full(m, d / m, dtype=np.float64)
    for _ in range(max_iter):
        scale = np.maximum(w, 1e-300) ** half_alpha
        Q, _ = np.linalg.qr(A_x * scale[:, None], mode="reduced")
        w_new = np.maximum(np.sum(Q * Q, axis=1), 1e-300)
        rel = float(np.max(np.abs(w_new - w) / np.maximum(w, 1e-15)))
        w = w_new
        if rel < tol:
            break
    return w


def _canonical_qr_upper(M: np.ndarray) -> np.ndarray:
    """Return upper-triangular R with strictly positive diagonal such that R^T R = M^T M."""
    _, R = np.linalg.qr(M, mode="reduced")
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return R * signs[:, None]


def barrier_factor_and_weights(
    polytope: Polytope,
    x: np.ndarray,
    mode: Literal["lewis", "log"] = "lewis",
    lewis_p: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical upper-triangular R_B (H_B = R_B^T R_B) and weights w via QR."""
    s = polytope.slacks(x)
    if np.any(s <= 0.0):
        raise ValueError("Point x is not strictly inside polytope K")
    A_x = polytope.A / s[:, None]
    if mode == "log":
        w = np.ones(polytope.n_constraints, dtype=np.float64)
    elif mode == "lewis":
        w = compute_lewis_weights(A_x, p=lewis_p)
    else:
        raise ValueError(f"Unknown barrier mode '{mode}'")
    R_B = _canonical_qr_upper(A_x * np.sqrt(w)[:, None])
    return R_B, w


def barrier_hessian(
    polytope: Polytope,
    x: np.ndarray,
    mode: Literal["lewis", "log"] = "lewis",
    lewis_p: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (H_B(x), weights) for the polytope barrier at interior point x."""
    R_B, w = barrier_factor_and_weights(polytope, x, mode=mode, lewis_p=lewis_p)
    H_B = R_B.T @ R_B
    return 0.5 * (H_B + H_B.T), w


def combined_metric_factor(
    polytope: Polytope,
    x: np.ndarray,
    neg_log_prob_hess: Callable[[np.ndarray], np.ndarray] | None = None,
    mode: Literal["lewis", "log"] = "lewis",
    lewis_p: float = 4.0,
    barrier_weight: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Return canonical upper-triangular R (H = R^T R) and 0.5 * log det H without squaring kappa."""
    R_B, _ = barrier_factor_and_weights(polytope, x, mode=mode, lewis_p=lewis_p)
    if neg_log_prob_hess is None:
        R = np.sqrt(barrier_weight) * R_B
        half_logdet = float(np.sum(np.log(np.diag(R))))
        return R, half_logdet

    # H_B = R_B^T R_B, so L_B = R_B^T (lower triangular)!
    # Whitened target Hessian: S = R_B^{-T} H_f R_B^{-1}
    H_f = np.asarray(neg_log_prob_hess(x), dtype=np.float64)
    H_f = 0.5 * (H_f + H_f.T)
    Y = np.linalg.solve(R_B.T, H_f)
    S = np.linalg.solve(R_B.T, Y.T).T
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals_tot = barrier_weight + np.maximum(eigvals, 0.0)
    # H = R_B^T (V diag(eigvals_tot) V^T) R_B = M^T M where M = diag(sqrt(eigvals_tot)) V^T R_B
    M = (np.sqrt(eigvals_tot)[:, None] * eigvecs.T) @ R_B
    R = _canonical_qr_upper(M)
    half_logdet = float(np.sum(np.log(np.diag(R))))
    return R, half_logdet


def combined_metric(
    polytope: Polytope,
    x: np.ndarray,
    neg_log_prob_hess: Callable[[np.ndarray], np.ndarray] | None = None,
    mode: Literal["lewis", "log"] = "lewis",
    lewis_p: float = 4.0,
    barrier_weight: float = 1.0,
) -> np.ndarray:
    """Affine-covariant SPD metric H(x) = barrier_weight * H_B(x) + H_f^+(x)."""
    R, _ = combined_metric_factor(
        polytope,
        x,
        neg_log_prob_hess=neg_log_prob_hess,
        mode=mode,
        lewis_p=lewis_p,
        barrier_weight=barrier_weight,
    )
    H = R.T @ R
    return 0.5 * (H + H.T)


# ---------------------------------------------------------------------------
# Weighted Dikin Walk Sampler (Gaussian and Uniform ellipsoid proposals)
# ---------------------------------------------------------------------------


@dataclass
class DikinConfig:
    radius: float = 0.65
    proposal: Literal["gaussian", "uniform"] = "gaussian"
    barrier_mode: Literal["lewis", "log"] = "lewis"
    lewis_p: float = 4.0
    barrier_weight: float = 1.0


@dataclass
class DikinResult:
    samples: np.ndarray
    accept_rate: float
    boundary_reject_rate: float
    n_boundary_violations: int


class WeightedDikinWalk:
    """Weighted Dikin / Lee–Sidford Interior-Point Walk (T2 MH-exact)."""

    def __init__(
        self,
        polytope: Polytope,
        log_prob: Callable[[np.ndarray], float] | None = None,
        neg_log_prob_hess: Callable[[np.ndarray], np.ndarray] | None = None,
        cfg: DikinConfig | None = None,
    ) -> None:
        self.polytope = polytope
        self.dim = polytope.dim
        self.log_prob = (lambda x: 0.0) if log_prob is None else log_prob
        self.neg_log_prob_hess = neg_log_prob_hess
        self.cfg = cfg or DikinConfig()

    def _metric_factor(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        return combined_metric_factor(
            self.polytope,
            x,
            neg_log_prob_hess=self.neg_log_prob_hess,
            mode=self.cfg.barrier_mode,
            lewis_p=self.cfg.lewis_p,
            barrier_weight=self.cfg.barrier_weight,
        )

    def _propose_unit_vector(self, rng: np.random.Generator) -> np.ndarray:
        """Draw z from either N(0, (r^2 / d) I) or Unif(B_d(0, r))."""
        r = self.cfg.radius
        d = self.dim
        if self.cfg.proposal == "gaussian":
            return (r / np.sqrt(d)) * rng.standard_normal(d)
        # Uniform in d-dimensional ball of radius r
        g = rng.standard_normal(d)
        u = rng.random() ** (1.0 / d)
        return r * u * (g / np.linalg.norm(g))

    def step(
        self,
        x: np.ndarray,
        lp_x: float,
        R_x: np.ndarray,
        hld_x: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, np.ndarray, float, bool, bool]:
        """Single exact MH step using QR factor R (H = R^T R). Returns (x, lp, R, hld, acc, oob)."""
        z = self._propose_unit_vector(rng)
        u_acc = rng.random()
        # Solve R_x delta = z  =>  ||R_x delta||^2 = delta^T H_x delta = ||z||^2
        delta = np.linalg.solve(R_x, z)
        y = x + delta

        if not self.polytope.contains(y, tol=0.0):
            return x, lp_x, R_x, hld_x, False, True

        lp_y = float(self.log_prob(y))
        if not np.isfinite(lp_y):
            return x, lp_x, R_x, hld_x, False, False

        R_y, hld_y = self._metric_factor(y)
        r = self.cfg.radius
        d = self.dim

        # quad_y = (x - y)^T H_y (x - y) = ||R_y delta||^2  (zero kappa^2 squaring!)
        ry_delta = R_y @ delta
        quad_y = float(np.dot(ry_delta, ry_delta))

        if self.cfg.proposal == "uniform":
            if quad_y > r * r:
                return x, lp_x, R_x, hld_x, False, False
            log_alpha = (lp_y - lp_x) + (hld_y - hld_x)
        else:
            quad_x = float(np.dot(z, z))
            log_alpha = (lp_y - lp_x) + (hld_y - hld_x) - (0.5 * d / (r * r)) * (
                quad_y - quad_x
            )

        if np.log(u_acc) < min(0.0, log_alpha):
            return y, lp_y, R_y, hld_y, True, False
        return x, lp_x, R_x, hld_x, False, False

    def sample(
        self,
        n_samples: int,
        x_init: np.ndarray,
        burn_in: int = 300,
        thin: int = 1,
        seed: int = 0,
    ) -> DikinResult:
        x = np.asarray(x_init, dtype=np.float64).copy()
        if not self.polytope.contains(x, tol=1e-12):
            raise ValueError("x_init must lie strictly inside polytope K")

        rng = np.random.default_rng(seed)
        lp_x = float(self.log_prob(x))
        R_x, hld_x = self._metric_factor(x)

        total_steps = burn_in + n_samples * thin
        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        n_acc = 0
        n_oob = 0
        n_recorded_steps = 0
        n_violations = 0

        for step_idx in range(total_steps):
            x, lp_x, R_x, hld_x, acc, oob = self.step(x, lp_x, R_x, hld_x, rng)
            if not self.polytope.contains(x, tol=0.0):
                n_violations += 1
            if step_idx >= burn_in:
                n_recorded_steps += 1
                n_acc += int(acc)
                n_oob += int(oob)
                rel = step_idx - burn_in
                if rel % thin == 0:
                    samples[rel // thin] = x

        return DikinResult(
            samples=samples,
            accept_rate=n_acc / max(n_recorded_steps, 1),
            boundary_reject_rate=n_oob / max(n_recorded_steps, 1),
            n_boundary_violations=n_violations,
        )


# ---------------------------------------------------------------------------
# Bounded 2D Neal's Funnel target (exact log_prob and Hessian)
# ---------------------------------------------------------------------------


def funnel_2d_log_prob(x: np.ndarray, sigma_v: float = 1.5) -> float:
    """2D Neal's Funnel: v ~ N(0, sigma_v^2), z | v ~ N(0, exp(v))."""
    v, z = float(x[0]), float(x[1])
    ev = np.exp(-v)
    return float(-0.5 * (v / sigma_v) ** 2 - 0.5 * v - 0.5 * z * z * ev)


def funnel_2d_neg_hess(x: np.ndarray, sigma_v: float = 1.5) -> np.ndarray:
    """Exact Hessian of U(v, z) = -log pi(v, z) for 2D Neal's Funnel."""
    v, z = float(x[0]), float(x[1])
    ev = np.exp(-v)
    h_vv = 1.0 / (sigma_v * sigma_v) + 0.5 * z * z * ev
    h_vz = -z * ev
    h_zz = ev
    return np.array([[h_vv, h_vz], [h_vz, h_zz]], dtype=np.float64)


if __name__ == "__main__":
    # Quick affine invariance demonstration on 100:1 skinny 2D simplex
    p_iso = make_simplex_polytope(2)
    T = np.array([[100.0, 25.0], [0.0, 0.5]])
    c = np.array([3.0, -2.0])
    p_str = p_iso.affine_transform(T, c)

    x0 = np.array([0.25, 0.25])
    cfg = DikinConfig(radius=0.8, proposal="gaussian", barrier_mode="lewis", lewis_p=4.0)
    r1 = WeightedDikinWalk(p_iso, cfg=cfg).sample(3000, x0, burn_in=300, seed=7)
    r2 = WeightedDikinWalk(p_str, cfg=cfg).sample(3000, T @ x0 + c, burn_in=300, seed=7)

    mapped = r1.samples @ T.T + c[None, :]
    print(
        f"Affine invariance max trajectory error (100:1 stretch): "
        f"{np.max(np.abs(mapped - r2.samples)):.2e}"
    )
    print(
        f"Simplex 2D mean={np.round(r1.samples.mean(0), 4)} (true [0.3333, 0.3333]), "
        f"acc={r1.accept_rate:.3f}, violations={r1.n_boundary_violations}"
    )
