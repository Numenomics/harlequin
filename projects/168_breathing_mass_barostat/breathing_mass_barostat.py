"""Canonical Breathing-Mass NPT Barostat HMC (Wild DNA #168, T2 MH-exact).

Augments the target position q in R^d with per-coordinate breathing log-scales
s in R^d and conjugate momenta (p, p_s) in R^{2d} under the canonical Hamiltonian:

    H(q, s, p, p_s) = U(q) + sum_{i=1}^d [
        0.5 * exp(2 s_i) * p_i^2 - s_i - log p_0(s_i) + 0.5 / m_s * p_{s,i}^2
    ]

Integrating out p_i gives sqrt(2*pi) * exp(-s_i), which cancels the exp(+s_i) factor
from the `-s_i` term identically. Therefore the canonical Boltzmann density factorizes:

    pi(q, s, p, p_s) propto exp(-U(q)) * prod_i [ p_0(s_i) N(p_i; 0, e^{-2 s_i}) N(p_{s,i}; 0, m_s) ]

preserving the EXACT marginal target pi(q) propto exp(-U(q)) regardless of the
barostat mass m_s or scale prior p_0(s) = N(s_0, sigma_s^2 I).

Hamilton's equations feature a Hessian-free O(d) virial shock absorber:

    dq_i/dt   =  exp(2 s_i) p_i
    dp_i/dt   = -dU/dq_i
    ds_i/dt   =  p_{s,i} / m_s
    dp_{s,i}/dt = -exp(2 s_i) p_i^2 + 1 + d/ds_i log p_0(s_i)

When a trajectory hits a stiff wall (e.g., Neal's Funnel throat), the gradient impulse
spikes p_i^2, driving dp_{s,i}/dt = -exp(2 s_i) p_i^2 << 0, which compresses s_i and
dynamically shrinks the effective velocity/step-scale exp(s_i) in O(d) without any
Hessians.

Integrated via explicit 3-way symmetric symplectic Strang splitting:

    Psi_eps = Phi_C(eps/2) o Phi_A(eps/2) o Phi_B(eps) o Phi_A(eps/2) o Phi_C(eps/2)

using only 1 gradient evaluation per full step, with exact volume preservation
(det D Psi_eps = 1), exact time-reversibility under (p, p_s) -> (-p, -p_s), and exact
Metropolis-Hastings correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import truncnorm


@dataclass
class BarostatConfig:
    """Configuration for Canonical Breathing-Mass NPT Barostat HMC."""

    step_size: float = 0.12
    n_steps: int = 16
    m_s: float = 1.0
    s0: float = 0.0
    sigma_s: float = 1.0
    refresh_s_prob: float = 0.25  # Probability of exact Gibbs refresh of s ~ p_0(s) each step
    max_abs_s: float = 25.0


@dataclass
class BarostatResult:
    """Samples and diagnostics from Breathing-Mass Barostat HMC."""

    samples: np.ndarray
    s_samples: np.ndarray
    accept_rate: float
    divergence_rate: float
    mean_abs_dh: float
    min_exp_s_seen: float
    n_grad_evals: int


class BreathingMassBarostatHMC:
    """T2 MH-exact Canonical Breathing-Mass NPT Barostat HMC sampler."""

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        grad_log_prob: Callable[[np.ndarray], np.ndarray],
        dim: int,
        config: BarostatConfig | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.grad_log_prob = grad_log_prob
        self.dim = int(dim)
        self.config = config or BarostatConfig()

    def _neg_log_p0(self, s: np.ndarray) -> float:
        diff = (s - self.config.s0) / self.config.sigma_s
        return 0.5 * float(np.dot(diff, diff))

    def _grad_log_p0(self, s: np.ndarray) -> np.ndarray:
        return -(s - self.config.s0) / (self.config.sigma_s**2)

    def sample_prior_s(self, rng: np.random.Generator) -> np.ndarray:
        """Draw s from the exact truncated Gaussian p_0(s) on [-max_abs_s, max_abs_s]^d."""
        a = (-self.config.max_abs_s - self.config.s0) / self.config.sigma_s
        b = (self.config.max_abs_s - self.config.s0) / self.config.sigma_s
        s = truncnorm.rvs(
            a,
            b,
            loc=self.config.s0,
            scale=self.config.sigma_s,
            size=self.dim,
            random_state=rng,
        )
        return np.clip(np.asarray(s, dtype=np.float64), -self.config.max_abs_s, self.config.max_abs_s)

    def hamiltonian(
        self,
        q: np.ndarray,
        s: np.ndarray,
        p: np.ndarray,
        p_s: np.ndarray,
        u_q: float | None = None,
    ) -> float:
        """Evaluate canonical Hamiltonian H(q, s, p, p_s)."""
        if np.any(np.abs(s) > self.config.max_abs_s):
            return float("inf")
        u = -float(self.log_prob(q)) if u_q is None else float(u_q)
        if not np.isfinite(u):
            return float("inf")
        e2s = np.exp(2.0 * s)
        kin_q = 0.5 * float(np.sum(e2s * (p**2)))
        log_det_term = -float(np.sum(s))
        prior_s = self._neg_log_p0(s)
        kin_s = 0.5 * float(np.dot(p_s, p_s)) / self.config.m_s
        return u + kin_q + log_det_term + prior_s + kin_s

    def integrate_step(
        self,
        q: np.ndarray,
        s: np.ndarray,
        p: np.ndarray,
        p_s: np.ndarray,
        eps: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Single explicit 3-way symmetric Strang step: C(e/2) A(e/2) B(e) A(e/2) C(e/2).

        Each sub-flow is the exact Hamiltonian flow of H_C, H_A, or H_B:
          - H_C(p_s) = sum p_{s,i}^2 / (2 m_s)
          - H_A(s, p) = sum 0.5 * exp(2 s_i) * p_i^2
          - H_B(q, s) = U(q) + sum [-s_i - log p_0(s_i)]
        """
        half = 0.5 * eps
        inv_ms = 1.0 / self.config.m_s
        max_s = self.config.max_abs_s

        # Phi_C(eps/2)
        s = s + half * inv_ms * p_s
        if not np.all(np.isfinite(s)) or np.any(np.abs(s) > max_s):
            return q, s, p, p_s, False

        # Phi_A(eps/2)
        e2s = np.exp(2.0 * s)
        q = q + half * e2s * p
        p_s = p_s - half * e2s * (p * p)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p_s))):
            return q, s, p, p_s, False

        # Phi_B(eps)  [single gradient evaluation per step]
        grad_lp = np.asarray(self.grad_log_prob(q), dtype=np.float64)
        if not np.all(np.isfinite(grad_lp)):
            return q, s, p, p_s, False
        p = p + eps * grad_lp
        p_s = p_s + eps * (1.0 + self._grad_log_p0(s))

        # Phi_A(eps/2)
        q = q + half * e2s * p
        p_s = p_s - half * e2s * (p * p)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p_s))):
            return q, s, p, p_s, False

        # Phi_C(eps/2)
        s = s + half * inv_ms * p_s
        if not np.all(np.isfinite(s)) or np.any(np.abs(s) > max_s):
            return q, s, p, p_s, False

        return q, s, p, p_s, True

    def integrate(
        self,
        q0: np.ndarray,
        s0: np.ndarray,
        p0: np.ndarray,
        p_s0: np.ndarray,
        eps: float | None = None,
        n_steps: int | None = None,
        record_trace: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict]:
        """Integrate L steps of the symmetric 3-way Strang barostat integrator."""
        h = self.config.step_size if eps is None else float(eps)
        L = self.config.n_steps if n_steps is None else int(n_steps)
        q = np.array(q0, dtype=np.float64, copy=True)
        s = np.array(s0, dtype=np.float64, copy=True)
        p = np.array(p0, dtype=np.float64, copy=True)
        p_s = np.array(p_s0, dtype=np.float64, copy=True)

        q_trace = [q.copy()] if record_trace else None
        s_trace = [s.copy()] if record_trace else None
        min_exp_s = float(np.min(np.exp(s)))
        grad_evals = 0
        ok = True

        for _ in range(L):
            q, s, p, p_s, ok = self.integrate_step(q, s, p, p_s, h)
            grad_evals += 1
            if not ok:
                break
            min_exp_s = min(min_exp_s, float(np.min(np.exp(s))))
            if q_trace is not None and s_trace is not None:
                q_trace.append(q.copy())
                s_trace.append(s.copy())

        info = {
            "grad_evals": grad_evals,
            "min_exp_s": min_exp_s,
            "q_trace": np.asarray(q_trace) if q_trace is not None else None,
            "s_trace": np.asarray(s_trace) if s_trace is not None else None,
        }
        return q, s, p, p_s, ok, info

    def sample(
        self,
        q_init: np.ndarray,
        n_samples: int,
        burn_in: int = 300,
        seed: int = 0,
    ) -> BarostatResult:
        """Run Breathing-Mass Barostat HMC."""
        rng = np.random.default_rng(seed)
        q = np.array(q_init, dtype=np.float64, copy=True)
        s = np.clip(
            np.full(self.dim, self.config.s0, dtype=np.float64),
            -self.config.max_abs_s,
            self.config.max_abs_s,
        )
        u_q = -float(self.log_prob(q))

        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        s_samples = np.empty((n_samples, self.dim), dtype=np.float64)
        n_accept = 0
        n_div = 0
        dh_sum = 0.0
        dh_count = 0
        min_exp_s_seen = float("inf")
        n_grad_evals = 0

        for step_idx in range(burn_in + n_samples):
            # Exact Gibbs refresh of s ~ p_0(s) truncated to [-max_abs_s, max_abs_s]^d
            if rng.random() < self.config.refresh_s_prob:
                s = self.sample_prior_s(rng)

            # Exact conditional momentum draw: p_i | s_i ~ N(0, e^{-2 s_i}), p_s ~ N(0, m_s I)
            p0 = np.exp(-s) * rng.standard_normal(self.dim)
            p_s0 = np.sqrt(self.config.m_s) * rng.standard_normal(self.dim)

            h0 = self.hamiltonian(q, s, p0, p_s0, u_q=u_q)
            q1, s1, p1, p_s1, ok, info = self.integrate(q, s, p0, p_s0)
            n_grad_evals += info["grad_evals"]

            accepted = False
            diverged = False
            if ok:
                u_q1 = -float(self.log_prob(q1))
                h1 = self.hamiltonian(q1, s1, p1, p_s1, u_q=u_q1)
                if np.isfinite(h1):
                    dh = h1 - h0
                    if abs(dh) > 100.0:
                        diverged = True
                    if step_idx >= burn_in:
                        dh_sum += min(abs(dh), 1e3)
                        dh_count += 1
                    if dh <= 0.0 or np.log(rng.random()) < -dh:
                        q, s, u_q = q1, s1, u_q1
                        accepted = True
                else:
                    diverged = True
            else:
                diverged = True

            if step_idx >= burn_in:
                samples[step_idx - burn_in] = q
                s_samples[step_idx - burn_in] = s
                n_accept += int(accepted)
                n_div += int(diverged)
                min_exp_s_seen = min(min_exp_s_seen, info["min_exp_s"])

        return BarostatResult(
            samples=samples,
            s_samples=s_samples,
            accept_rate=n_accept / max(1, n_samples),
            divergence_rate=n_div / max(1, n_samples),
            mean_abs_dh=dh_sum / max(1, dh_count),
            min_exp_s_seen=min_exp_s_seen,
            n_grad_evals=n_grad_evals,
        )


def run_fixed_mass_hmc(
    log_prob: Callable[[np.ndarray], float],
    grad_log_prob: Callable[[np.ndarray], np.ndarray],
    q_init: np.ndarray,
    n_samples: int,
    burn_in: int = 300,
    step_size: float = 0.12,
    n_steps: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Standard fixed-mass (M = I) leapfrog HMC baseline for direct comparison."""
    rng = np.random.default_rng(seed)
    q = np.array(q_init, dtype=np.float64, copy=True)
    dim = q.shape[0]
    u_q = -float(log_prob(q))
    samples = np.empty((n_samples, dim), dtype=np.float64)
    n_acc = 0
    n_div = 0

    for step_idx in range(burn_in + n_samples):
        p0 = rng.standard_normal(dim)
        h0 = u_q + 0.5 * float(np.dot(p0, p0))
        q1 = q.copy()
        p1 = p0.copy()
        ok = True
        g = np.asarray(grad_log_prob(q1), dtype=np.float64)
        p1 = p1 + 0.5 * step_size * g
        for i in range(n_steps):
            q1 = q1 + step_size * p1
            if not np.all(np.isfinite(q1)) or np.max(np.abs(q1)) > 1e6:
                ok = False
                break
            g = np.asarray(grad_log_prob(q1), dtype=np.float64)
            if not np.all(np.isfinite(g)):
                ok = False
                break
            if i < n_steps - 1:
                p1 = p1 + step_size * g
        if ok:
            p1 = p1 + 0.5 * step_size * g
            u_q1 = -float(log_prob(q1))
            h1 = u_q1 + 0.5 * float(np.dot(p1, p1))
            if np.isfinite(h1):
                dh = h1 - h0
                if abs(dh) > 100.0:
                    if step_idx >= burn_in:
                        n_div += 1
                if dh <= 0.0 or np.log(rng.random()) < -dh:
                    q, u_q = q1, u_q1
                    if step_idx >= burn_in:
                        n_acc += 1
            else:
                if step_idx >= burn_in:
                    n_div += 1
        else:
            if step_idx >= burn_in:
                n_div += 1

        if step_idx >= burn_in:
            samples[step_idx - burn_in] = q

    return samples, n_acc / max(1, n_samples), n_div / max(1, n_samples)


# ---------------------------------------------------------------------------
# Standard targets with exact analytical gradients
# ---------------------------------------------------------------------------


def make_funnel_nd(dim: int, sig_y: float = 1.35):
    """Neal's Funnel in R^dim with last coordinate q[-1] = log-scale y."""

    def log_prob(q: np.ndarray) -> float:
        y = float(q[-1])
        if y < -30.0 or y > 30.0:
            return -np.inf
        x = q[:-1]
        return float(-0.5 * (y / sig_y) ** 2 - 0.5 * (dim - 1) * y - 0.5 * np.dot(x, x) * np.exp(-y))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        y = float(q[-1])
        if y < -30.0 or y > 30.0:
            return np.full(dim, np.nan)
        x = q[:-1]
        iv = float(np.exp(-y))
        gx = -x * iv
        gy = -y / (sig_y * sig_y) - 0.5 * (dim - 1) + 0.5 * float(np.dot(x, x)) * iv
        return np.append(gx, gy)

    return log_prob, grad_log_prob


def log_prob_banana_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    return -0.5 * (x / 1.6) ** 2 - 0.5 * (u / 0.35) ** 2


def grad_log_prob_banana_2d(q: np.ndarray) -> np.ndarray:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    is2 = 1.0 / (0.35 * 0.35)
    return np.array([-x / (1.6 * 1.6) + u * is2 * 0.9 * x, -u * is2], dtype=np.float64)
