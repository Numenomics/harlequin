"""Lorentz-Magnetic Symplectic HMC (Wild DNA #169, T2 MH-exact).

Integrates non-canonical magnetic Hamiltonian dynamics with an antisymmetric
magnetic field matrix G = -G^T:

    dq/dt = p
    dp/dt = grad log pi(q) + G p

Because G^T = -G, the Lorentz force G p is always orthogonal to momentum p
(zero work: p^T G p = 0), so the continuous flow exactly conserves the canonical
Hamiltonian H(q, p) = -log pi(q) + 0.5 * ||p||^2 and phase-space volume (tr(G) = 0).

Discretization uses a symmetric 2nd-order volume-preserving splitting with an exact
O(d) orthogonal momentum rotation p -> exp(eps * G) p via 2x2 block Givens rotations
or orthonormal rank-2 Rodrigues planes:

    Psi_eps^{(G)} = Phi_K(eps/2) o Phi_D(eps/2) o Phi_M(eps; G) o Phi_D(eps/2) o Phi_K(eps/2)

(as well as an exact circular-arc splitting Phi_K(eps/2) o Phi_MD(eps; G) o Phi_K(eps/2)).

Under the generalized momentum-and-field involution F(q, p, G) = (q, -p, -G), the
integrator is EXACTLY reversible: F o Psi_eps^L o F o Psi_eps^L = id. Drawing a
uniform random sign sigma in {-1, +1} (setting G_eff = sigma * G) before each
trajectory yields exact T2 Metropolis-Hastings detailed balance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


class MagneticField:
    """Antisymmetric magnetic field G = -G^T with O(d) exact orthogonal rotation exp(eps * G)."""

    def __init__(
        self,
        dim: int,
        pairs: list[tuple[int, int]] | None = None,
        omegas: np.ndarray | list[float] | None = None,
        planes: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
    ) -> None:
        """Construct an antisymmetric field from either:
          - disjoint coordinate pairs `(i, j)` with frequencies `omegas` (2x2 Givens blocks), or
          - orthonormal rank-2 planes `(u, v, omega)` (Rodrigues formula: G = sum omega*(v u^T - u v^T)).
        """
        self.dim = int(dim)
        self.pairs: list[tuple[int, int]] = []
        self.omegas: np.ndarray = np.zeros(0, dtype=np.float64)
        self.planes: list[tuple[np.ndarray, np.ndarray, float]] = []

        if planes is not None and pairs is not None:
            raise ValueError("Specify either `pairs` or `planes`, not both.")

        if planes is not None:
            for idx, (u, v, w) in enumerate(planes):
                u_arr = np.asarray(u, dtype=np.float64)
                v_arr = np.asarray(v, dtype=np.float64)
                if u_arr.shape != (self.dim,) or v_arr.shape != (self.dim,):
                    raise ValueError(
                        f"Plane {idx} vectors must have shape ({self.dim},), got {u_arr.shape}, {v_arr.shape}"
                    )
                if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr)) and np.isfinite(w)):
                    raise ValueError(f"Plane {idx} contains non-finite values.")
                u_norm = float(np.linalg.norm(u_arr))
                if u_norm <= 1e-12:
                    raise ValueError(f"Plane {idx} vector u is zero/degenerate (||u||={u_norm}).")
                u_hat = u_arr / u_norm

                v_perp = v_arr - float(np.dot(v_arr, u_hat)) * u_hat
                v_norm = float(np.linalg.norm(v_arr))
                v_perp_norm = float(np.linalg.norm(v_perp))
                if v_norm <= 1e-12 or v_perp_norm <= 1e-12 * max(1.0, v_norm):
                    raise ValueError(
                        f"Plane {idx} vectors u and v are collinear or degenerate."
                    )
                v_hat = v_perp / v_perp_norm

                # Verify pairwise mutual orthogonality with all previously added planes
                # so individual plane rotations commute and preserve generalized reversibility.
                for prev_idx, (u_prev, v_prev, _) in enumerate(self.planes):
                    max_overlap = max(
                        abs(float(np.dot(u_hat, u_prev))),
                        abs(float(np.dot(u_hat, v_prev))),
                        abs(float(np.dot(v_hat, u_prev))),
                        abs(float(np.dot(v_hat, v_prev))),
                    )
                    if max_overlap > 1e-10:
                        raise ValueError(
                            f"Rodrigues planes {prev_idx} and {idx} overlap (max |dot|={max_overlap:.3e}); "
                            "planes must be pairwise mutually orthogonal."
                        )

                self.planes.append((u_hat, v_hat, float(w)))
        elif pairs is not None:
            assert omegas is not None and len(pairs) == len(omegas)
            used: set[int] = set()
            for i, j in pairs:
                if i == j or i in used or j in used:
                    raise ValueError(f"Givens pairs must be disjoint, got {pairs}")
                used.add(i)
                used.add(j)
            self.pairs = [(int(i), int(j)) for i, j in pairs]
            self.omegas = np.asarray(omegas, dtype=np.float64)
        else:
            # Default: adjacent disjoint pairs (0,1), (2,3), ... with omega = 1.0
            n_pairs = self.dim // 2
            self.pairs = [(2 * k, 2 * k + 1) for k in range(n_pairs)]
            self.omegas = np.ones(n_pairs, dtype=np.float64)

    @classmethod
    def block_givens(cls, dim: int, omega: float | np.ndarray) -> "MagneticField":
        """Canonical 2x2 block-diagonal Givens magnetic field on pairs (2k, 2k+1)."""
        n_pairs = dim // 2
        pairs = [(2 * k, 2 * k + 1) for k in range(n_pairs)]
        if np.ndim(omega) == 0:
            omegas = np.full(n_pairs, float(omega), dtype=np.float64)
        else:
            omegas = np.asarray(omega, dtype=np.float64)
        return cls(dim=dim, pairs=pairs, omegas=omegas)

    @classmethod
    def rodrigues_rank2(cls, u: np.ndarray, v: np.ndarray, omega: float) -> "MagneticField":
        """Single rank-2 Rodrigues magnetic plane G = omega * (v u^T - u v^T)."""
        dim = len(u)
        return cls(dim=dim, planes=[(u, v, omega)])

    def to_dense(self, sign: float = 1.0) -> np.ndarray:
        """Materialize dense skew-symmetric matrix sign * G (for verification/diagnostics)."""
        G = np.zeros((self.dim, self.dim), dtype=np.float64)
        for (i, j), w in zip(self.pairs, self.omegas):
            sw = sign * w
            G[i, j] = -sw
            G[j, i] = sw
        for u, v, w in self.planes:
            sw = sign * w
            G += sw * (np.outer(v, u) - np.outer(u, v))
        return G

    def apply(self, p: np.ndarray, sign: float = 1.0) -> np.ndarray:
        """Compute (sign * G) @ p in O(d)."""
        out = np.zeros_like(p)
        for (i, j), w in zip(self.pairs, self.omegas):
            sw = sign * w
            out[i] = -sw * p[j]
            out[j] = sw * p[i]
        for u, v, w in self.planes:
            sw = sign * w
            alpha = float(np.dot(u, p))
            beta = float(np.dot(v, p))
            out += sw * (alpha * v - beta * u)
        return out

    def rotate_p(self, p: np.ndarray, eps: float, sign: float = 1.0) -> np.ndarray:
        """Exact orthogonal rotation exp(eps * sign * G) p in O(d)."""
        out = p.copy()
        for (i, j), w in zip(self.pairs, self.omegas):
            theta = eps * sign * w
            c = np.cos(theta)
            s = np.sin(theta)
            pi, pj = out[i], out[j]
            out[i] = c * pi - s * pj
            out[j] = s * pi + c * pj
        for u, v, w in self.planes:
            theta = eps * sign * w
            c = np.cos(theta)
            s = np.sin(theta)
            alpha = float(np.dot(u, out))
            beta = float(np.dot(v, out))
            # Rodrigues exact rotation in span(u, v)
            out += ((c - 1.0) * alpha - s * beta) * u + (s * alpha + (c - 1.0) * beta) * v
        return out

    def exact_arc_step(
        self,
        q: np.ndarray,
        p: np.ndarray,
        eps: float,
        sign: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact combined magnetic-drift flow dq/dt = p, dp/dt = sign * G p in O(d)."""
        q_new = q + eps * p
        p_new = p.copy()

        for (i, j), w in zip(self.pairs, self.omegas):
            sw = sign * w
            if abs(sw) < 1e-14:
                continue
            theta = eps * sw
            c = np.cos(theta)
            s = np.sin(theta)
            a = s / sw
            b = (1.0 - c) / sw
            pi, pj = p[i], p[j]
            q_new[i] = q[i] + a * pi - b * pj
            q_new[j] = q[j] + b * pi + a * pj
            p_new[i] = c * pi - s * pj
            p_new[j] = s * pi + c * pj

        for u, v, w in self.planes:
            sw = sign * w
            if abs(sw) < 1e-14:
                continue
            theta = eps * sw
            c = np.cos(theta)
            s = np.sin(theta)
            a = s / sw
            b = (1.0 - c) / sw
            alpha = float(np.dot(u, p_new))
            beta = float(np.dot(v, p_new))
            # Replace linear drift eps*(alpha*u + beta*v) with exact circular arc in span(u, v)
            q_new += ((a - eps) * alpha - b * beta) * u + (b * alpha + (a - eps) * beta) * v
            p_new += ((c - 1.0) * alpha - s * beta) * u + (s * alpha + (c - 1.0) * beta) * v

        return q_new, p_new


@dataclass
class MagneticHMCConfig:
    """Configuration for Lorentz-Magnetic Symplectic HMC."""

    step_size: float = 0.12
    n_steps: int = 20
    integrator: str = "split3"  # "split3" (K-D-M-D-K) or "exact_arc" (K-MD-K)
    jitter_steps: bool = False


@dataclass
class MagneticHMCResult:
    """Samples and diagnostics from Lorentz-Magnetic HMC."""

    samples: np.ndarray
    accept_rate: float
    mean_grad_sign_flips: float
    n_grad_evals: int


class LorentzMagneticHMC:
    """T2 MH-exact Lorentz-Magnetic Symplectic HMC sampler."""

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        grad_log_prob: Callable[[np.ndarray], np.ndarray],
        dim: int,
        field: MagneticField,
        config: MagneticHMCConfig | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.grad_log_prob = grad_log_prob
        self.dim = int(dim)
        self.field = field
        self.config = config or MagneticHMCConfig()

    def integrate_step(
        self,
        q: np.ndarray,
        p: np.ndarray,
        eps: float,
        sign: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Single symmetric magnetic leapfrog step returning (q1, p1, grad_at_q1, ok)."""
        g0 = np.asarray(self.grad_log_prob(q), dtype=np.float64)
        if not np.all(np.isfinite(g0)):
            return q, p, g0, False

        # Phi_K(eps/2)
        p = p + 0.5 * eps * g0

        if self.config.integrator == "exact_arc":
            q, p = self.field.exact_arc_step(q, p, eps, sign=sign)
        else:
            # 3-way symmetric split: D(e/2) o M(e; sign*G) o D(e/2)
            q = q + 0.5 * eps * p
            p = self.field.rotate_p(p, eps, sign=sign)
            q = q + 0.5 * eps * p

        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p))):
            return q, p, g0, False

        g1 = np.asarray(self.grad_log_prob(q), dtype=np.float64)
        if not np.all(np.isfinite(g1)):
            return q, p, g1, False

        # Phi_K(eps/2)
        p = p + 0.5 * eps * g1
        return q, p, g1, True

    def integrate(
        self,
        q0: np.ndarray,
        p0: np.ndarray,
        eps: float | None = None,
        n_steps: int | None = None,
        sign: float = 1.0,
        record_trace: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        """Integrate L steps of Lorentz-Magnetic HMC (fuses adjacent half-kicks)."""
        h = self.config.step_size if eps is None else float(eps)
        L = self.config.n_steps if n_steps is None else int(n_steps)
        q = np.array(q0, dtype=np.float64, copy=True)
        p = np.array(p0, dtype=np.float64, copy=True)

        g = np.asarray(self.grad_log_prob(q), dtype=np.float64)
        if not np.all(np.isfinite(g)):
            return q, p, False, {"grad_evals": 1, "grad_sign_flips": 0, "q_trace": None}

        grad_evals = 1
        grad_sign_flips = 0
        q_trace = [q.copy()] if record_trace else None

        # Opening half-kick
        p = p + 0.5 * h * g
        prev_g = g

        for step_i in range(L):
            if self.config.integrator == "exact_arc":
                q, p = self.field.exact_arc_step(q, p, h, sign=sign)
            else:
                q = q + 0.5 * h * p
                p = self.field.rotate_p(p, h, sign=sign)
                q = q + 0.5 * h * p

            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p))):
                return q, p, False, {
                    "grad_evals": grad_evals,
                    "grad_sign_flips": grad_sign_flips,
                    "q_trace": np.asarray(q_trace) if q_trace is not None else None,
                }

            g = np.asarray(self.grad_log_prob(q), dtype=np.float64)
            grad_evals += 1
            if not np.all(np.isfinite(g)):
                return q, p, False, {
                    "grad_evals": grad_evals,
                    "grad_sign_flips": grad_sign_flips,
                    "q_trace": np.asarray(q_trace) if q_trace is not None else None,
                }

            # Wall-chatter diagnostic: count sharp gradient direction reversals (wall bounces)
            if float(np.dot(g, prev_g)) < 0.0:
                grad_sign_flips += 1
            prev_g = g

            if step_i < L - 1:
                p = p + h * g
            else:
                p = p + 0.5 * h * g

            if q_trace is not None:
                q_trace.append(q.copy())

        return q, p, True, {
            "grad_evals": grad_evals,
            "grad_sign_flips": grad_sign_flips,
            "q_trace": np.asarray(q_trace) if q_trace is not None else None,
        }

    def sample(
        self,
        q_init: np.ndarray,
        n_samples: int,
        burn_in: int = 300,
        seed: int = 0,
    ) -> MagneticHMCResult:
        """Run T2 MH-exact Lorentz-Magnetic HMC with random G -> -G sign flips."""
        rng = np.random.default_rng(seed)
        q = np.array(q_init, dtype=np.float64, copy=True)
        u_q = -float(self.log_prob(q))

        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        n_accept = 0
        tot_flips = 0
        n_grad_evals = 0

        for step_idx in range(burn_in + n_samples):
            p0 = rng.standard_normal(self.dim)
            # Random sign flip sigma in {-1, +1} ensures exact generalized reversibility
            sign = 1.0 if rng.random() < 0.5 else -1.0
            n_steps = (
                int(rng.integers(max(2, self.config.n_steps // 2), self.config.n_steps + 1))
                if self.config.jitter_steps
                else self.config.n_steps
            )
            h0 = u_q + 0.5 * float(np.dot(p0, p0))
            q1, p1, ok, info = self.integrate(q, p0, n_steps=n_steps, sign=sign)
            n_grad_evals += info["grad_evals"]

            accepted = False
            if ok:
                u_q1 = -float(self.log_prob(q1))
                if np.isfinite(u_q1):
                    h1 = u_q1 + 0.5 * float(np.dot(p1, p1))
                    dh = h1 - h0
                    if dh <= 0.0 or np.log(rng.random()) < -dh:
                        q, u_q = q1, u_q1
                        accepted = True

            if step_idx >= burn_in:
                samples[step_idx - burn_in] = q
                n_accept += int(accepted)
                tot_flips += info["grad_sign_flips"]

        return MagneticHMCResult(
            samples=samples,
            accept_rate=n_accept / max(1, n_samples),
            mean_grad_sign_flips=tot_flips / max(1, n_samples),
            n_grad_evals=n_grad_evals,
        )


def compute_lag1_autocorr(x: np.ndarray) -> float:
    """Compute lag-1 autocorrelation for a 1D chain."""
    xc = x - np.mean(x)
    v = float(np.dot(xc, xc))
    if v <= 1e-18:
        return 0.0
    return float(np.dot(xc[:-1], xc[1:]) / v)


def compute_ess_1d(x: np.ndarray, max_lag: int = 200) -> float:
    """Initial positive sequence ESS estimator for a 1D chain."""
    n = len(x)
    xc = x - np.mean(x)
    v = float(np.dot(xc, xc)) / n
    if v <= 1e-18:
        return float(n)
    max_lag = min(max_lag, n // 4)
    acf = np.array([float(np.dot(xc[: n - k], xc[k:])) / (n * v) for k in range(1, max_lag + 1)])
    tau = 1.0
    for k in range(0, len(acf) - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(n / max(tau, 1.0))


# ---------------------------------------------------------------------------
# Standard test targets
# ---------------------------------------------------------------------------


def log_prob_banana_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    return -0.5 * (x / 1.6) ** 2 - 0.5 * (u / 0.35) ** 2


def grad_log_prob_banana_2d(q: np.ndarray) -> np.ndarray:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    is2 = 1.0 / (0.35 * 0.35)
    return np.array([-x / (1.6 * 1.6) + u * is2 * 0.9 * x, -u * is2], dtype=np.float64)


def make_anisotropic_gaussian(scales: np.ndarray):
    inv_var = 1.0 / (scales**2)

    def lp(q: np.ndarray) -> float:
        return -0.5 * float(np.sum((q**2) * inv_var))

    def glp(q: np.ndarray) -> np.ndarray:
        return -q * inv_var

    return lp, glp
