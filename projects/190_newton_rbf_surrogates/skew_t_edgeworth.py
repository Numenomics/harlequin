"""Student-t-Dominated 3rd-Order Skewness Taylor/Edgeworth Proposal for Exact IS & IMH.

Mathematical construction (Exact Wang-Boyer-Genton Skew-Symmetric Cubic-Jet Student-t):
Given MAP mode theta_hat, negative Hessian H = -nabla^2 log_pi(theta_hat) = L^{-T} L^{-1},
and the full multivariate 3rd-order Taylor cubic tensor in whitened coordinates
u = L^{-1}(theta - theta_hat):
    c_3(u) = (1/6) sum_{i,j,k} T_{ijk} u_i u_j u_k   (EXACTLY ODD: c_3(-u) = -c_3(u))

Define the damped odd cubic tilt:
    g(u) = c_3(u) / (1 + gamma * ||u||^2)            (EXACTLY ODD, matches c_3(u) + O(||u||^5))

And the defensive Student-t-dominated density:
    q(u) = t_nu(u; Sigma_t) * [ delta + 2 * (1 - delta) * sigmoid(2 * tau * g(u)) ]
where tau = 1 / (1 - delta) and Sigma_t = ((nu + d) / nu) * I_d (exact 2nd-order curvature match).

Exact properties proved & verified:
1. Exact normalization == 1 in ALL dimensions d (by odd symmetry of g(u) and even symmetry of t_nu!).
2. Exact O(1) rejection-free sampling: draw u ~ t_nu(0, Sigma_t); flip u -> -u with
   probability 1 - [delta/2 + (1 - delta) * sigmoid(2 * tau * g(u))].
3. Exact 1st, 2nd, AND 3rd-order Taylor match to log_pi(theta) at the mode (including
   curved cross-terms like T_{112} on Rosenbrock!).
4. Provable heavy-tailed lower & upper dominance everywhere in R^d:
       delta * t_nu(u) <= q(u) <= (2 - delta) * t_nu(u)
   eliminating the negative-tail & infinite-IS-variance blowup of Gaussian Edgeworth!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special
import scipy.stats

from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance


# ---------------------------------------------------------------------------
# Multivariate Student-t & Exact Skew-Symmetric Cubic-Jet Student-t Proposal
# ---------------------------------------------------------------------------


def _mv_student_t_logpdf(u: np.ndarray, nu: float, scale_sq: float) -> np.ndarray:
    """Log density of isotropic multivariate Student-t(0, scale_sq * I_d, nu)."""
    d = u.shape[-1]
    quad = np.sum(u**2, axis=-1) / scale_sq
    log_norm = (
        scipy.special.gammaln(0.5 * (nu + d))
        - scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi * scale_sq)
    )
    return log_norm - 0.5 * (nu + d) * np.log1p(quad / nu)


def _mv_gaussian_logpdf(u: np.ndarray) -> np.ndarray:
    d = u.shape[-1]
    return -0.5 * d * np.log(2.0 * np.pi) - 0.5 * np.sum(u**2, axis=-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return np.where(x_clip >= 0.0, 1.0 / (1.0 + np.exp(-x_clip)), np.exp(x_clip) / (1.0 + np.exp(x_clip)))


def _log_two_w(g: np.ndarray, delta: float, tau: float) -> np.ndarray:
    """Numerically stable log(delta + 2*(1 - delta)*sigmoid(2*tau*g))."""
    z = 2.0 * tau * g
    # log(2*(1-delta)*sigmoid(z)) = log(2*(1-delta)) - logaddexp(0, -z)
    log_sig_term = np.log(2.0 * (1.0 - delta)) - np.logaddexp(0.0, -z)
    if delta <= 0.0:
        return log_sig_term
    return np.logaddexp(np.log(delta), log_sig_term)


def _numerical_hessian(fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of scalar fn at x."""
    d = len(x)
    H = np.zeros((d, d), dtype=np.float64)
    f0 = float(fn(x))
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps
        H[i, i] = (fn(x + ei) - 2.0 * f0 + fn(x - ei)) / (eps * eps)
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = eps
            val = (fn(x + ei + ej) - fn(x + ei - ej) - fn(x - ei + ej) + fn(x - ei - ej)) / (4.0 * eps * eps)
            H[i, j] = val
            H[j, i] = val
    return H


def _numerical_cubic_tensor(fn_u: Callable[[np.ndarray], float], d: int, eps: float = 1e-3) -> np.ndarray:
    """Exact 3rd-order partial derivatives T_{ijk} = d^3 fn_u / (du_i du_j du_k) at u = 0."""
    T = np.zeros((d, d, d), dtype=np.float64)
    # Use central-difference of Hessian along each coordinate k -> O(d^3) evals (tiny for d <= 8)
    for k in range(d):
        ek = np.zeros(d)
        ek[k] = eps
        H_p = _numerical_hessian(fn_u, ek, eps=eps)
        H_m = _numerical_hessian(fn_u, -ek, eps=eps)
        T[:, :, k] = (H_p - H_m) / (2.0 * eps)
    # Symmetrize exact Schwarz tensor
    T = (T + T.transpose(0, 2, 1) + T.transpose(1, 0, 2) + T.transpose(1, 2, 0) + T.transpose(2, 0, 1) + T.transpose(2, 1, 0)) / 6.0
    return T


@dataclass
class LaplaceProposal:
    """Unified proposal family: Gaussian Laplace, Student-t Laplace, or Skew-t 3rd-Order Edgeworth."""

    kind: Literal["gaussian_laplace", "student_t_laplace", "skew_t_edgeworth", "naive_gaussian_edgeworth"]
    dim: int
    mode: np.ndarray  # (d,)
    L: np.ndarray  # (d, d) lower Cholesky of covariance H^{-1}
    L_inv: np.ndarray  # (d, d)
    log_abs_det_L: float
    nu: float = 5.0
    delta: float = 0.08
    gamma_damp: float = 0.25
    T_cubic: np.ndarray | None = None  # (d, d, d) in whitened coordinates u

    def __post_init__(self) -> None:
        if not np.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError(f"nu must be positive and finite, got {self.nu}")
        if not np.isfinite(self.delta) or not (0.0 <= self.delta < 1.0):
            raise ValueError(f"delta must lie in [0, 1), got {self.delta}")
        if not np.isfinite(self.gamma_damp) or self.gamma_damp < 0.0:
            raise ValueError(f"gamma_damp must be non-negative and finite, got {self.gamma_damp}")

    @classmethod
    def fit(
        cls,
        log_prob: Callable[[np.ndarray], float],
        dim: int,
        kind: Literal["gaussian_laplace", "student_t_laplace", "skew_t_edgeworth", "naive_gaussian_edgeworth"],
        *,
        init: np.ndarray | None = None,
        nu: float = 5.0,
        delta: float = 0.08,
        gamma_damp: float = 0.25,
    ) -> "LaplaceProposal":
        x0 = np.zeros(dim, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64).copy()
        res = scipy.optimize.minimize(lambda x: -float(log_prob(x)), x0, method="BFGS", options={"gtol": 1e-7})
        mode = res.x.astype(np.float64)
        # Negative Hessian at mode
        neg_H = -_numerical_hessian(log_prob, mode, eps=1e-4)
        # Ensure strict positive definiteness via eigenvalue floor
        eigvals, eigvecs = scipy.linalg.eigh(neg_H)
        eigvals = np.maximum(eigvals, 1e-3)
        cov = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
        L = scipy.linalg.cholesky(cov, lower=True)
        L_inv = scipy.linalg.solve_triangular(L, np.eye(dim), lower=True)
        log_det_L = float(np.sum(np.log(np.diag(L))))

        T_cubic = None
        if kind in ("skew_t_edgeworth", "naive_gaussian_edgeworth"):
            fn_u = lambda u: float(log_prob(mode + L @ u))
            T_cubic = _numerical_cubic_tensor(fn_u, dim, eps=2e-3)

        return cls(
            kind=kind,
            dim=dim,
            mode=mode,
            L=L,
            L_inv=L_inv,
            log_abs_det_L=log_det_L,
            nu=float(nu),
            delta=float(delta),
            gamma_damp=float(gamma_damp),
            T_cubic=T_cubic,
        )

    def _cubic_c3(self, u: np.ndarray) -> np.ndarray:
        """Evaluate c_3(u) = (1/6) sum_{i,j,k} T_{ijk} u_i u_j u_k for u (N, d)."""
        assert self.T_cubic is not None
        return (1.0 / 6.0) * np.einsum("ijk,ni,nj,nk->n", self.T_cubic, u, u, u)

    def _damped_g(self, u: np.ndarray) -> np.ndarray:
        c3 = self._cubic_c3(u)
        r2 = np.sum(u**2, axis=-1)
        return c3 / (1.0 + self.gamma_damp * r2)

    @property
    def _scale_sq_t(self) -> float:
        # Match 2nd-order mode curvature: -((nu + d)/2) * log(1 + ||u||^2 / (nu * s^2))
        # has curvature (nu + d) / (nu * s^2) at u = 0 -> s^2 = (nu + d) / nu gives unit curvature!
        return (self.nu + self.dim) / self.nu

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw exact i.i.d. samples theta of shape (n, dim) (O(1), rejection-free!)."""
        if self.kind == "gaussian_laplace":
            u = rng.standard_normal((n, self.dim))
            return self.mode[None, :] + u @ self.L.T

        if self.kind == "student_t_laplace":
            z = rng.standard_normal((n, self.dim)) * np.sqrt(self._scale_sq_t)
            w_chi = rng.chisquare(self.nu, size=(n, 1))
            u = z / np.sqrt(w_chi / self.nu)
            return self.mode[None, :] + u @ self.L.T

        if self.kind == "skew_t_edgeworth":
            # Exact O(1) Wang-Boyer-Genton sign-flip sampling!
            z = rng.standard_normal((n, self.dim)) * np.sqrt(self._scale_sq_t)
            w_chi = rng.chisquare(self.nu, size=(n, 1))
            u = z / np.sqrt(w_chi / self.nu)
            g = self._damped_g(u)
            tau = 1.0 / (1.0 - self.delta)
            prob_keep = 0.5 * self.delta + (1.0 - self.delta) * _sigmoid(2.0 * tau * g)
            flips = rng.uniform(size=n) > prob_keep
            u[flips] = -u[flips]
            return self.mode[None, :] + u @ self.L.T

        raise ValueError(f"Sampling not valid for negative-density '{self.kind}'.")

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate exact normalized log q(theta) for theta of shape (N, dim) or (dim,)."""
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        if single:
            th = th[None, :]
        u = (th - self.mode[None, :]) @ self.L_inv.T

        if self.kind == "gaussian_laplace":
            lp = _mv_gaussian_logpdf(u) - self.log_abs_det_L
        elif self.kind == "student_t_laplace":
            lp = _mv_student_t_logpdf(u, self.nu, self._scale_sq_t) - self.log_abs_det_L
        elif self.kind == "skew_t_edgeworth":
            g = self._damped_g(u)
            tau = 1.0 / (1.0 - self.delta)
            lp = _mv_student_t_logpdf(u, self.nu, self._scale_sq_t) + _log_two_w(g, self.delta, tau) - self.log_abs_det_L
        elif self.kind == "naive_gaussian_edgeworth":
            # Raw Gaussian Edgeworth factor: 1 + c3(u) - (1/2) * sum_i T_{ijj} u_i (goes negative!)
            c3 = self._cubic_c3(u)
            t_trace = np.einsum("ijj->i", self.T_cubic)  # (d,)
            factor = 1.0 + c3 - 0.5 * (u @ t_trace)
            lp = np.where(factor > 0.0, _mv_gaussian_logpdf(u) + np.log(np.maximum(factor, 1e-300)) - self.log_abs_det_L, -np.inf)
        else:
            raise ValueError(f"Unknown proposal kind '{self.kind}'.")

        return lp[0] if single else lp

    def negative_density_fraction(self, rng: np.random.Generator, n: int = 10000) -> float:
        """Diagnostic: fraction of standard-normal draws where naive Gaussian Edgeworth goes <= 0."""
        assert self.T_cubic is not None
        u = rng.standard_normal((n, self.dim))
        c3 = self._cubic_c3(u)
        t_trace = np.einsum("ijj->i", self.T_cubic)
        factor = 1.0 + c3 - 0.5 * (u @ t_trace)
        return float(np.mean(factor <= 0.0))


# ---------------------------------------------------------------------------
# Skewed & Curved Benchmark Targets (Exact Analytical Samplers & log_Z = 0)
# ---------------------------------------------------------------------------


@dataclass
class SkewTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    exact_sample: Callable[[np.random.Generator, int], np.ndarray]
    true_log_z: float = 0.0
    init_point: np.ndarray | None = None


def make_skew_targets() -> list[SkewTarget]:
    """Build skewed & curved targets with exact analytical references (true_log_z = 0)."""
    targets: list[SkewTarget] = []

    # 1. Skew-Normal 1D & 4D (Azzalini alpha = 6.0)
    for d in (1, 4):
        alpha = 6.0

        def _make_sn(dim: int, a: float) -> SkewTarget:
            log_2_over_sqrt2pi = float(np.log(2.0) - 0.5 * np.log(2.0 * np.pi))

            def lp(th: np.ndarray) -> float:
                x = np.asarray(th, dtype=np.float64).ravel()
                return float(np.sum(log_2_over_sqrt2pi - 0.5 * (x**2) + scipy.special.log_ndtr(a * x)))

            def samp(rng: np.random.Generator, n: int) -> np.ndarray:
                delta_sn = a / np.sqrt(1.0 + a * a)
                z0 = rng.standard_normal((n, dim))
                z1 = rng.standard_normal((n, dim))
                return delta_sn * np.abs(z0) + np.sqrt(1.0 - delta_sn**2) * z1

            return SkewTarget(f"skew_normal_{dim}d", dim, lp, samp, 0.0, np.full(dim, 0.5))

        targets.append(_make_sn(d, alpha))

    # 2. Log-Gamma 1D & 4D (x = log G, G ~ Gamma(shape=1.5, rate=1.0))
    for d in (1, 4):
        shape = 1.5

        def _make_lg(dim: int, sh: float) -> SkewTarget:
            log_g = float(scipy.special.gammaln(sh))

            def lp(th: np.ndarray) -> float:
                x = np.asarray(th, dtype=np.float64).ravel()
                x_safe = np.clip(x, -50.0, 50.0)
                return float(np.sum(sh * x_safe - np.exp(x_safe) - log_g))

            def samp(rng: np.random.Generator, n: int) -> np.ndarray:
                return np.log(rng.gamma(shape=sh, scale=1.0, size=(n, dim)))

            return SkewTarget(f"log_gamma_{dim}d", dim, lp, samp, 0.0, np.full(dim, np.log(sh)))

        targets.append(_make_lg(d, shape))

    # 3. Rosenbrock 2D & 4D (b = 25.0, exact normalized)
    for d in (2, 4):
        b = 25.0

        def _make_rosen(dim: int, b_val: float) -> SkewTarget:
            sqrt_b = np.sqrt(b_val)
            log_norm = -0.5 * np.log(2.0 * np.pi) + 0.5 * np.log(b_val) - 0.5 * np.log(2.0 * np.pi)

            def lp(th: np.ndarray) -> float:
                x = np.asarray(th, dtype=np.float64).ravel()
                xe = x[0::2]
                xo = x[1::2]
                return float(np.sum(-0.5 * (xe - 1.0) ** 2 - 0.5 * b_val * (xo - xe**2) ** 2 + log_norm))

            def samp(rng: np.random.Generator, n: int) -> np.ndarray:
                pairs = dim // 2
                xe = 1.0 + rng.standard_normal((n, pairs))
                xo = xe**2 + rng.standard_normal((n, pairs)) / sqrt_b
                out = np.empty((n, dim), dtype=np.float64)
                out[:, 0::2] = xe
                out[:, 1::2] = xo
                return out

            return SkewTarget(f"rosenbrock_{dim}d", dim, lp, samp, 0.0, np.ones(dim))

        targets.append(_make_rosen(d, b))

    # 4. Hierarchical Funnel 2D & 4D (moderate funnel sigma_v = 1.5 so MAP exists cleanly)
    for d in (2, 4):
        sig_v = 1.5

        def _make_funnel(dim: int, sv: float) -> SkewTarget:
            log_2pi = np.log(2.0 * np.pi)

            def lp(th: np.ndarray) -> float:
                x = np.asarray(th, dtype=np.float64).ravel()
                v = float(np.clip(x[0], -20.0, 20.0))
                z = x[1:]
                lp_v = -0.5 * (v / sv) ** 2 - np.log(sv) - 0.5 * log_2pi
                lp_z = float(np.sum(-0.5 * (z**2) * np.exp(-v) - 0.5 * v - 0.5 * log_2pi))
                return lp_v + lp_z

            def samp(rng: np.random.Generator, n: int) -> np.ndarray:
                v = sv * rng.standard_normal((n, 1))
                z = np.exp(0.5 * v) * rng.standard_normal((n, dim - 1))
                return np.concatenate([v, z], axis=1)

            init = np.zeros(dim, dtype=np.float64)
            init[0] = -0.5
            return SkewTarget(f"hier_funnel_{dim}d", dim, lp, samp, 0.0, init)

        targets.append(_make_funnel(d, sig_v))

    return targets


# ---------------------------------------------------------------------------
# Exact Importance Sampling & Independent Metropolis-Hastings Evaluator
# ---------------------------------------------------------------------------


@dataclass
class ProposalBenchRow:
    target: str
    dim: int
    proposal: str
    pareto_khat: float
    is_ess_frac: float  # IS-ESS / N
    imh_accept: float
    log_z_err: float
    swd: float
    notes: str = ""


def evaluate_proposal_is_imh(
    target: SkewTarget,
    prop: LaplaceProposal,
    *,
    n_is: int = 8000,
    n_imh: int = 4000,
    seed: int = 42,
) -> ProposalBenchRow:
    """Evaluate proposal on Exact IS (Pareto k-hat, IS-ESS, log-Z err, SWD) and Exact IMH."""
    rng = np.random.default_rng(seed)
    draws = prop.sample(rng, n_is)
    log_q = prop.log_prob(draws)
    log_p = np.array([target.log_prob(x) for x in draws], dtype=np.float64)
    lw = log_p - log_q

    # Filter non-finite if extreme
    finite_mask = np.isfinite(lw)
    if not np.all(finite_mask):
        lw = np.where(finite_mask, lw, -1e30)

    khat = float(pareto_khat(lw))
    ess = float(is_ess(lw))
    ess_frac = ess / float(n_is)
    log_z_hat = float(scipy.special.logsumexp(lw) - np.log(n_is))
    log_z_err = abs(log_z_hat - target.true_log_z)

    # Independent Metropolis-Hastings (strictly exact T2!)
    imh_draws = np.empty((n_imh, target.dim), dtype=np.float64)
    # Start from highest-weight draw (or mode)
    cur_idx = int(np.argmax(lw[: min(200, n_is)]))
    cur_x = draws[cur_idx].copy()
    cur_lw = float(lw[cur_idx])

    prop_imh = prop.sample(rng, n_imh)
    lq_imh = prop.log_prob(prop_imh)
    lp_imh = np.array([target.log_prob(x) for x in prop_imh], dtype=np.float64)
    lw_imh = lp_imh - lq_imh

    n_acc = 0
    for t in range(n_imh):
        log_a = lw_imh[t] - cur_lw
        if np.isfinite(log_a) and np.log(rng.uniform()) < log_a:
            cur_x = prop_imh[t]
            cur_lw = float(lw_imh[t])
            n_acc += 1
        imh_draws[t] = cur_x
    imh_acc = float(n_acc) / float(n_imh)

    # SWD against exact analytical samples (using IMH chain after 20% burn-in)
    ref_draws = target.exact_sample(np.random.default_rng(seed + 777), 3000)
    swd = float(sliced_wasserstein_distance(imh_draws[n_imh // 5 :], ref_draws, seed=0))

    return ProposalBenchRow(
        target=target.name,
        dim=target.dim,
        proposal=prop.kind,
        pareto_khat=khat,
        is_ess_frac=ess_frac,
        imh_accept=imh_acc,
        log_z_err=log_z_err,
        swd=swd,
    )
