"""Parallel Depth-2 Chebyshev-Lobatto Picard HMC with Exact Pathwise Seed-Covariance Reduction.

Implements four research mechanisms from Numenomics/harlequin#85 plus exact MCMC baselines:
1. Variant 1A (Tier T3): Parallel Depth-2 Chebyshev-Lobatto Smoothed Picard HMC
   (Chen, Chewi, Lu, Zhang, arXiv:2609.06906 Alg. 1) with 0-step, 1-step, and k-step
   proximal fixed-point shifts.
2. Variant 1B (Tier T2): Deterministic Symplectic Gauss-Legendre & Lobatto IIIA-IIIB
   Picard Collocation with exact Metropolis-Hastings acceptance and explicit forward +
   reverse-trajectory reversibility guard (zero silent bias on non-converged steps).
3. Exact Pathwise Seed-Covariance Reduction (openai/math Family 139, Lemma
   lem:compiler-absorption): O(md) rank-1 covariance downdate P = (I_m - v v^T / (4 D_s^2))^{1/2}
   absorbing Gaussian center noise into m-probe smoothed gradient seeds with zero bias.
4. Recursive Variance-Halving RGO De-Smoothing (Family 139 eq:conditional-descent &
   arXiv:2609.06906 Alg. 3.3): precision-doubling conditional descent terminating at an
   exact mode-centered rejection or MH-RGO step, alongside direct RGO rejection and
   short MH-HMC cleanup baselines.
5. Exact Leapfrog HMC and Multinomial NUTS baselines strictly metered through the same
   OracleAdapter / CountedTarget interface.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import BudgetExceededError, CountedTarget, MeteredTarget


# ---------------------------------------------------------------------------
# 1. Exact Quadrature & Symplectic Collocation Tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChebyshevLobattoRule:
    """Chebyshev-Lobatto nodes and exact Lagrange integration weights on [0, h]."""

    J: int
    h: float
    nodes: np.ndarray  # (J,) t_j in [0, h]
    omega: np.ndarray  # (J,) omega_j = int_0^h ell_j(t) dt
    omega_mat: np.ndarray  # (J, J) omega_{i,j} = int_0^{t_i} (t_i - t) ell_j(t) dt


@dataclass(frozen=True)
class SymplecticCollocationRule:
    """Implicit symplectic collocation rule for separable Hamiltonians H(q,p)=||p||^2/2+V(q)."""

    name: str
    J: int
    order: int
    c: np.ndarray  # (J,) canonical nodes in [0, 1]
    b: np.ndarray  # (J,) momentum quadrature weights
    A: np.ndarray  # (J, J) position RK matrix
    A_hat: np.ndarray  # (J, J) momentum RK matrix (== A for Gauss-Legendre)
    M: np.ndarray  # (J, J) second-order position stage matrix A @ A_hat
    d: np.ndarray  # (J,) endpoint position weights b^T @ A_hat
    spectral_radius_M: float
    first_node_is_zero: bool


def _barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    """Compute barycentric interpolation weights for distinct 1D nodes."""
    n = len(nodes)
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    return 1.0 / np.prod(diff, axis=1)


def _eval_lagrange_basis(nodes: np.ndarray, bary_w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate Lagrange basis polynomials ell_j(x_q) -> shape (len(x), len(nodes))."""
    x_arr = np.asarray(x, dtype=np.float64)
    diff = x_arr[:, None] - nodes[None, :]  # (Q, J)
    exact_mask = np.abs(diff) < 1e-14
    safe_diff = np.where(exact_mask, 1.0, diff)
    terms = bary_w[None, :] / safe_diff
    vals = terms / np.sum(terms, axis=1, keepdims=True)
    # Replace exact node hits cleanly with Kronecker delta
    hit_rows = np.any(exact_mask, axis=1)
    if np.any(hit_rows):
        vals[hit_rows] = exact_mask[hit_rows].astype(np.float64)
    return vals


@lru_cache(maxsize=32)
def _canonical_chebyshev_lobatto(J: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute canonical [0, 1] Chebyshev-Lobatto nodes and exact integration weights."""
    if J < 2:
        raise ValueError(f"Chebyshev-Lobatto requires J >= 2, got {J}")
    idx = np.arange(J, dtype=np.float64)
    u = 0.5 * (1.0 - np.cos(idx * np.pi / (J - 1)))
    # Analytical Chebyshev-Lobatto barycentric weights (scaled cleanly, zero ill-conditioning)
    bary_w = (-1.0) ** idx
    bary_w[0] *= 0.5
    bary_w[-1] *= 0.5

    # Q = J + 4 Gauss-Legendre points integrate polynomials up to degree 2J + 7 EXACTLY
    # (our integrands have degree at most J).
    q_nodes_m11, q_weights_m11 = np.polynomial.legendre.leggauss(J + 4)
    x_q = 0.5 * (q_nodes_m11 + 1.0)
    w_q = 0.5 * q_weights_m11

    ell_01 = _eval_lagrange_basis(u, bary_w, x_q)  # (Q, J)
    omega_unit = w_q @ ell_01  # (J,)

    omega_mat_unit = np.zeros((J, J), dtype=np.float64)
    for i in range(1, J):
        ui = u[i]
        s_q = ui * x_q
        ws_q = ui * w_q
        ell_sub = _eval_lagrange_basis(u, bary_w, s_q)  # (Q, J)
        omega_mat_unit[i] = (ws_q * (ui - s_q)) @ ell_sub

    return u, omega_unit, omega_mat_unit


def chebyshev_lobatto_weights(J: int, h: float) -> ChebyshevLobattoRule:
    """Return Chebyshev-Lobatto nodes and exact Lagrange integration weights on [0, h]."""
    u, omega_unit, omega_mat_unit = _canonical_chebyshev_lobatto(J)
    return ChebyshevLobattoRule(
        J=J,
        h=float(h),
        nodes=h * u,
        omega=h * omega_unit,
        omega_mat=(h * h) * omega_mat_unit,
    )


@lru_cache(maxsize=32)
def gauss_legendre_collocation(J: int) -> SymplecticCollocationRule:
    """Construct J-stage Gauss-Legendre symplectic implicit RK collocation rule (order 2J)."""
    if J < 1:
        raise ValueError(f"Gauss-Legendre requires J >= 1, got {J}")
    x_gl, w_gl = np.polynomial.legendre.leggauss(J)
    c = 0.5 * (x_gl + 1.0)
    b = 0.5 * w_gl
    bary_w = _barycentric_weights(c)

    q_nodes_m11, q_weights_m11 = np.polynomial.legendre.leggauss(J + 4)
    x_q = 0.5 * (q_nodes_m11 + 1.0)
    w_q = 0.5 * q_weights_m11

    A = np.zeros((J, J), dtype=np.float64)
    for i in range(J):
        ci = c[i]
        s_q = ci * x_q
        ws_q = ci * w_q
        ell_sub = _eval_lagrange_basis(c, bary_w, s_q)
        A[i] = ws_q @ ell_sub

    M = A @ A
    d = b @ A
    rho_M = float(np.max(np.abs(np.linalg.eigvals(M))))
    return SymplecticCollocationRule(
        name=f"gauss_legendre_J{J}",
        J=J,
        order=2 * J,
        c=c,
        b=b,
        A=A,
        A_hat=A.copy(),
        M=M,
        d=d,
        spectral_radius_M=rho_M,
        first_node_is_zero=False,
    )


@lru_cache(maxsize=32)
def lobatto_iiia_iiib_collocation(J: int) -> SymplecticCollocationRule:
    """Construct J-stage Lobatto IIIA-IIIB symplectic partitioned RK rule (order 2J-2)."""
    if J < 2:
        raise ValueError(f"Lobatto IIIA-IIIB requires J >= 2, got {J}")
    if J == 2:
        c = np.array([0.0, 1.0], dtype=np.float64)
    else:
        interior_m11 = np.polynomial.legendre.Legendre.basis(J - 1).deriv().roots()
        interior = np.sort(0.5 * (interior_m11.real + 1.0))
        c = np.concatenate([[0.0], interior, [1.0]])

    bary_w = _barycentric_weights(c)
    q_nodes_m11, q_weights_m11 = np.polynomial.legendre.leggauss(J + 4)
    x_q = 0.5 * (q_nodes_m11 + 1.0)
    w_q = 0.5 * q_weights_m11

    ell_01 = _eval_lagrange_basis(c, bary_w, x_q)
    b = w_q @ ell_01

    A = np.zeros((J, J), dtype=np.float64)
    for i in range(1, J):
        ci = c[i]
        s_q = ci * x_q
        ws_q = ci * w_q
        ell_sub = _eval_lagrange_basis(c, bary_w, s_q)
        A[i] = ws_q @ ell_sub

    # Symplectic partner Lobatto IIIB: b_i A_{ij} + b_j A_hat_{ji} = b_i b_j
    A_hat = b[None, :] - (b[None, :] / b[:, None]) * A.T
    M = A @ A_hat
    d = b @ A_hat
    rho_M = float(np.max(np.abs(np.linalg.eigvals(M))))
    return SymplecticCollocationRule(
        name=f"lobatto_iiia_iiib_J{J}",
        J=J,
        order=2 * J - 2,
        c=c,
        b=b,
        A=A,
        A_hat=A_hat,
        M=M,
        d=d,
        spectral_radius_M=rho_M,
        first_node_is_zero=True,
    )


def get_collocation_rule(scheme: str, J: int) -> SymplecticCollocationRule:
    """Lookup symplectic collocation rule by name."""
    if scheme in ("gauss_legendre", "gl"):
        return gauss_legendre_collocation(J)
    if scheme in ("lobatto", "lobatto_iiia_iiib", "gl_lobatto"):
        return lobatto_iiia_iiib_collocation(J)
    raise ValueError(f"Unknown collocation scheme '{scheme}'.")


# ---------------------------------------------------------------------------
# 2. Metered Oracle Adapter (CountedTarget / MeteredTarget / Parallel Pool)
# ---------------------------------------------------------------------------


class OracleAdapter:
    """Unified potential oracle V(x) = -log_prob(x) with strict budget & batch-depth metering.

    Supports:
    - Wrapping Harlequin's ``CountedTarget`` or ``MeteredTarget`` directly (every single-point
      evaluation increments the underlying target counter and respects ``max_evals``).
    - Wrapping fast NumPy/SciPy ``(V, grad_V)`` callables with optional ``ThreadPoolExecutor``
      parallelism for realistic expensive-oracle wall-clock benchmarking.
    - Wrapping batched vectorized ``batch_vg_fn`` while still charging ``B`` gradient evaluations
      and ``1`` sequential batch depth per batch call.
    """

    def __init__(
        self,
        dim: int,
        counted_target: CountedTarget | MeteredTarget | None = None,
        vg_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
        batch_vg_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        max_evals: int | None = None,
        executor: ThreadPoolExecutor | None = None,
        name: str = "oracle",
    ) -> None:
        if counted_target is None and vg_fn is None:
            raise ValueError("Provide either counted_target or vg_fn.")
        self.dim = int(dim)
        self.counted_target = counted_target
        self._vg_fn = vg_fn
        self._batch_vg_fn = batch_vg_fn
        self.max_evals = max_evals
        self.executor = executor
        self.name = name

        self.grad_evals: int = 0
        self.batch_depth: int = 0
        self._lock = threading.Lock()

    def reset_counters(self) -> None:
        with self._lock:
            self.grad_evals = 0
            self.batch_depth = 0

    def _charge(self, n_evals: int, n_batches: int = 1) -> None:
        with self._lock:
            if self.max_evals is not None and (self.grad_evals + n_evals) > self.max_evals:
                raise BudgetExceededError(
                    f"Budget exceeded for oracle '{self.name}': "
                    f"{self.grad_evals + n_evals} > {self.max_evals}"
                )
            self.grad_evals += int(n_evals)
            self.batch_depth += int(n_batches)

    def _single_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.counted_target is not None:
            lp, glp = self.counted_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
            return float(-np.asarray(lp)), -np.asarray(glp, dtype=np.float64)
        assert self._vg_fn is not None
        v, g = self._vg_fn(np.asarray(x, dtype=np.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def value_and_grad_V(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate (V(x), grad V(x)) for a single point x in R^d."""
        if self.counted_target is not None:
            # CountedTarget enforces its own max_evals; also track local counters
            v, g = self._single_raw(x)
            self._charge(1, 1)
            return v, g
        self._charge(1, 1)
        return self._single_raw(x)

    def grad_V(self, x: np.ndarray) -> np.ndarray:
        _, g = self.value_and_grad_V(x)
        return g

    def batch_value_and_grad_V(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate (V, grad V) at a batch X of shape (B, D) as ONE parallel batch."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            v, g = self.value_and_grad_V(X_arr)
            return np.array([v], dtype=np.float64), g[None, :]
        B = X_arr.shape[0]
        if B == 0:
            return np.zeros((0,), dtype=np.float64), np.zeros((0, self.dim), dtype=np.float64)

        if self._batch_vg_fn is not None and self.counted_target is None:
            self._charge(B, 1)
            vs, gs = self._batch_vg_fn(X_arr)
            return np.asarray(vs, dtype=np.float64), np.asarray(gs, dtype=np.float64)

        if self.executor is not None and B > 1 and self.counted_target is None:
            self._charge(B, 1)
            results = list(self.executor.map(self._single_raw, [X_arr[i] for i in range(B)]))
            vs = np.array([r[0] for r in results], dtype=np.float64)
            gs = np.stack([r[1] for r in results], axis=0)
            return vs, gs

        # Sequential fallback (or CountedTarget evaluation, charging B evals & 1 batch depth)
        vs = np.empty(B, dtype=np.float64)
        gs = np.empty((B, self.dim), dtype=np.float64)
        if self.counted_target is None:
            self._charge(B, 1)
            for i in range(B):
                vs[i], gs[i] = self._single_raw(X_arr[i])
        else:
            for i in range(B):
                vs[i], gs[i] = self._single_raw(X_arr[i])
            self._charge(B, 1)
        return vs, gs

    def batch_grad_V(self, X: np.ndarray) -> np.ndarray:
        _, gs = self.batch_value_and_grad_V(X)
        return gs


class TiltedOracle(OracleAdapter):
    """Gaussian-tilted potential V_{A,u}(x) = V(x) + ||x - u||^2 / (2 A) delegating to parent oracle."""

    def __init__(self, base_oracle: OracleAdapter, A: float, u: np.ndarray) -> None:
        self.base_oracle = base_oracle
        self.A = float(A)
        self.inv_A = 1.0 / self.A
        self.u = np.asarray(u, dtype=np.float64).copy()
        self.dim = base_oracle.dim
        self.counted_target = base_oracle.counted_target
        self.executor = base_oracle.executor
        self.name = f"{base_oracle.name}_tilted"

    @property
    def grad_evals(self) -> int:  # type: ignore[override]
        return self.base_oracle.grad_evals

    @property
    def batch_depth(self) -> int:  # type: ignore[override]
        return self.base_oracle.batch_depth

    def value_and_grad_V(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = self.base_oracle.value_and_grad_V(x)
        diff = x - self.u
        v_tilt = v + 0.5 * self.inv_A * float(np.dot(diff, diff))
        g_tilt = g + self.inv_A * diff
        return v_tilt, g_tilt

    def batch_value_and_grad_V(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vs, gs = self.base_oracle.batch_value_and_grad_V(X)
        diff = X - self.u[None, :]
        vs_tilt = vs + 0.5 * self.inv_A * np.sum(diff * diff, axis=-1)
        gs_tilt = gs + self.inv_A * diff
        return vs_tilt, gs_tilt


# ---------------------------------------------------------------------------
# 3. Exact Pathwise Seed-Covariance Reduction (Family 139, lem:compiler-absorption)
# ---------------------------------------------------------------------------


def compute_seed_downdate_coeff(
    v: np.ndarray,
    noise_std: float,
    probe_radius: float,
    d_s: float | None = None,
) -> float:
    """Compute rank-1 downdate scalar c such that P = I_m - c v v^T satisfies
    P^2 + (noise_std / probe_radius)^2 v v^T = I_m.

    When noise_std = probe_radius / (2 * D_s), this reduces identically to
    P = (I_m - v v^T / (4 D_s^2))^{1/2} = I_m - c v v^T from Lemma lem:compiler-absorption.
    """
    v_arr = np.asarray(v, dtype=np.float64)
    v_norm_sq = float(np.dot(v_arr, v_arr))
    if v_norm_sq <= 0.0:
        raise ValueError("Shift vector v must be non-zero.")
    if probe_radius <= 0.0:
        raise ValueError(f"probe_radius must be > 0, got {probe_radius}")
    if noise_std < 0.0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")
    if noise_std == 0.0:
        return 0.0

    if d_s is not None:
        v_norm = math.sqrt(v_norm_sq)
        if d_s < v_norm - 1e-12:
            raise ValueError(f"D_s={d_s} must satisfy D_s >= ||v||_2={v_norm:.6f}")
        max_n = probe_radius / (2.0 * d_s)
        if noise_std > max_n * (1.0 + 1e-12):
            raise ValueError(
                f"noise_std={noise_std:.6g} exceeds admissible r/(2 D_s)={max_n:.6g}"
            )

    beta = (noise_std / probe_radius) ** 2
    alpha = beta * v_norm_sq
    if alpha >= 1.0:
        raise ValueError(
            f"Inadmissible noise ratio: (n/r)^2 ||v||^2 = {alpha:.6f} >= 1. "
            f"Require n < r / ||v||_2 = {probe_radius / math.sqrt(v_norm_sq):.6g}."
        )
    # Numerically stable form of (1 - sqrt(1 - alpha)) / ||v||^2
    return float(beta / (1.0 + math.sqrt(1.0 - alpha)))


def apply_rank1_seed_downdate(G: np.ndarray, v: np.ndarray, c: float) -> np.ndarray:
    """Apply O(md) rank-1 covariance downdate (P (x) I_d) G = G - c v (v^T G).

    Args:
        G: Gaussian seed tensor of shape ``(..., m, d)``.
        v: Shift vector of shape ``(m,)``.
        c: Rank-1 downdate coefficient from ``compute_seed_downdate_coeff``.
    """
    if c == 0.0:
        return G
    v_arr = np.asarray(v, dtype=np.float64)
    # s = v^T G -> shape (..., d)
    s = np.tensordot(G, v_arr, axes=([-2], [0]))
    return G - c * v_arr[..., :, None] * s[..., None, :]


def m_probe_smoothed_grad(
    oracle: OracleAdapter,
    center: np.ndarray,
    probe_radius: float,
    m: int,
    rng: np.random.Generator,
    noise_std: float = 0.0,
    use_downdate: bool = True,
    d_s: float | None = None,
) -> np.ndarray:
    """Evaluate m-probe smoothed gradient Q(center; G_1..G_m) = (1/m) sum_j grad V(center + r G_j).

    When ``center = x + noise_std * Z`` and ``use_downdate=True``, applies the exact O(md)
    rank-1 seed-covariance downdate so the resulting law matches Q(x; G) at the exact unnoised
    center ``x`` with zero bias and zero extra oracle queries.
    """
    c_arr = np.asarray(center, dtype=np.float64)
    d = c_arr.shape[-1]
    G = rng.standard_normal((m, d))
    if use_downdate and noise_std > 0.0:
        v = -np.ones(m, dtype=np.float64)
        coeff = compute_seed_downdate_coeff(v, noise_std=noise_std, probe_radius=probe_radius, d_s=d_s)
        G = apply_rank1_seed_downdate(G, v, coeff)
    probes = c_arr[None, :] + probe_radius * G
    grads = oracle.batch_grad_V(probes)
    return np.mean(grads, axis=0)


# ---------------------------------------------------------------------------
# 4. Variant 1A: Parallel Depth-2 Chebyshev-Lobatto Smoothed Picard HMC (T3)
# ---------------------------------------------------------------------------


@dataclass
class Picard1AResult:
    chains: np.ndarray  # (C, N, D)
    grad_evals: int
    batch_depth: int
    wall_sec: float
    divergences: int
    max_abs: float


def _eval_smoothed_grad_nodes(
    oracle: OracleAdapter,
    Y: np.ndarray,
    eta: float,
    prox_steps: int,
    m_probes: int,
    rng: np.random.Generator,
    center_noise_std: float = 0.0,
    use_seed_downdate: bool = False,
) -> np.ndarray:
    """Evaluate smoothed gradient estimator g_hat_eta(Y_j; G_j) across J collocation nodes."""
    J, d = Y.shape
    X_tilde = Y.copy()
    for _ in range(prox_steps):
        g_prox = oracle.batch_grad_V(X_tilde)
        X_tilde = Y - eta * g_prox

    if eta <= 0.0:
        return oracle.batch_grad_V(X_tilde)

    r = math.sqrt(eta)
    G = rng.standard_normal((J, m_probes, d))
    if use_seed_downdate and center_noise_std > 0.0:
        v = -np.ones(m_probes, dtype=np.float64)
        max_allowed = r / (2.0 * math.sqrt(m_probes))
        eff_noise = min(center_noise_std, max_allowed * 0.999)
        c = compute_seed_downdate_coeff(v, noise_std=eff_noise, probe_radius=r)
        G = apply_rank1_seed_downdate(G, v, c)

    probes = X_tilde[:, None, :] + r * G  # (J, m, d)
    grads_flat = oracle.batch_grad_V(probes.reshape(J * m_probes, d))
    return np.mean(grads_flat.reshape(J, m_probes, d), axis=1)


def run_picard_hmc_1a(
    oracle: OracleAdapter,
    x0: np.ndarray,
    n_steps: int,
    h: float,
    eta: float,
    J: int = 6,
    gamma: float = 1.0,
    prox_steps: int = 1,
    m_probes: int = 1,
    burn_in: int = 0,
    n_chains: int = 1,
    seed: int = 0,
    full_refresh: bool = False,
    use_seed_downdate: bool = False,
    center_noise_std: float = 0.0,
    clip_norm: float = 1e6,
) -> Picard1AResult:
    """Run Variant 1A: Parallel Depth-2 Chebyshev-Lobatto Smoothed Picard HMC (arXiv:2609.06906).

    Each iteration executes partial OU momentum refresh followed by 2 parallel Picard batches
    on J Chebyshev-Lobatto collocation nodes on [0, h].
    """
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    rule = chebyshev_lobatto_weights(J, h)
    t_nodes = rule.nodes  # (J,)
    omega = rule.omega  # (J,)
    omega_mat = rule.omega_mat  # (J, J)
    omega_end = omega_mat[-1]  # (J,)

    if full_refresh:
        ou_c, ou_s = 0.0, 1.0
    else:
        ou_c = math.exp(-0.5 * gamma * h)
        ou_s = math.sqrt(max(0.0, 1.0 - math.exp(-gamma * h)))

    x0_arr = np.asarray(x0, dtype=np.float64)
    if x0_arr.ndim == 1:
        init_states = np.broadcast_to(x0_arr[None, :], (n_chains, oracle.dim)).copy()
    else:
        init_states = x0_arr.copy()
        n_chains = init_states.shape[0]

    d = oracle.dim
    total_steps = burn_in + n_steps
    chains = np.empty((n_chains, n_steps, d), dtype=np.float64)
    divergences = 0

    for c_idx in range(n_chains):
        x = init_states[c_idx].copy()
        p = rng.standard_normal(d)
        for step in range(total_steps):
            # Half OU momentum refresh
            p0 = ou_c * p + ou_s * rng.standard_normal(d)

            # Depth-0 trajectory: X^{[0]}_{t_j} = X + t_j P_0
            X0 = x[None, :] + t_nodes[:, None] * p0[None, :]  # (J, d)

            # Parallel Batch 1
            g0 = _eval_smoothed_grad_nodes(
                oracle,
                X0,
                eta=eta,
                prox_steps=prox_steps,
                m_probes=m_probes,
                rng=rng,
                center_noise_std=center_noise_std,
                use_seed_downdate=use_seed_downdate,
            )
            X1 = X0 - omega_mat @ g0  # (J, d)

            # Parallel Batch 2
            g1 = _eval_smoothed_grad_nodes(
                oracle,
                X1,
                eta=eta,
                prox_steps=prox_steps,
                m_probes=m_probes,
                rng=rng,
                center_noise_std=center_noise_std,
                use_seed_downdate=use_seed_downdate,
            )
            x_new = x + h * p0 - omega_end @ g1
            p_h = p0 - omega @ g1

            # Second half OU momentum refresh
            p_new = ou_c * p_h + ou_s * rng.standard_normal(d)

            if not (np.all(np.isfinite(x_new)) and np.all(np.isfinite(p_new))) or float(
                np.max(np.abs(x_new))
            ) > clip_norm:
                divergences += 1
                # Reset momentum cleanly and stay put rather than propagating NaN
                p = rng.standard_normal(d)
            else:
                x, p = x_new, p_new

            if step >= burn_in:
                chains[c_idx, step - burn_in] = x

    wall_sec = time.perf_counter() - t0
    return Picard1AResult(
        chains=chains,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        divergences=divergences,
        max_abs=float(np.max(np.abs(chains))) if chains.size else 0.0,
    )


# ---------------------------------------------------------------------------
# 5. Variant 1B: Deterministic Symplectic Picard Collocation (Exact MH, T2)
# ---------------------------------------------------------------------------


@dataclass
class Picard1BResult:
    chains: np.ndarray  # (C, N, D)
    grad_evals: int
    batch_depth: int
    wall_sec: float
    accept_rate: float
    fwd_fail_rate: float
    rev_fail_rate: float
    mh_reject_rate: float
    mean_sweeps_per_step: float
    forward_grad_evals: int
    reverse_grad_evals: int


def _symplectic_collocation_step(
    oracle: OracleAdapter,
    q0: np.ndarray,
    p0: np.ndarray,
    g0: np.ndarray,
    rule: SymplecticCollocationRule,
    h: float,
    max_sweeps: int,
    tol: float,
    fixed_sweeps: bool = False,
    use_quadratic_predictor: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool, int, float]:
    """Solve one implicit symplectic collocation macro-step of size h via parallel Picard sweeps.

    Uses a symmetric state-only initializer Q^{[0]}(q0, p0, g0) so forward and reverse calls
    are identically deterministic maps.
    """
    c = rule.c
    M = rule.M
    d_w = rule.d
    b = rule.b
    h2 = h * h

    # Deterministic predictor depending ONLY on (q0, p0, g0)
    Q_lin = q0[None, :] + (c * h)[:, None] * p0[None, :]
    if use_quadratic_predictor:
        Q = Q_lin - (0.5 * (c * c) * h2)[:, None] * g0[None, :]
    else:
        Q = Q_lin.copy()

    converged = False
    last_resid = float("inf")
    sweeps_used = 0
    G = np.empty_like(Q)

    for k in range(1, max_sweeps + 1):
        sweeps_used = k
        if rule.first_node_is_zero:
            # For Lobatto IIIA-IIIB, c_0 = 0 => Q[0] == q0 identically, so G[0] == g0!
            G[0] = g0
            G[1:] = oracle.batch_grad_V(Q[1:])
        else:
            G = oracle.batch_grad_V(Q)

        if not np.all(np.isfinite(G)):
            return q0, p0, False, sweeps_used, float("inf")

        Q_next = Q_lin - h2 * (M @ G)
        if not np.all(np.isfinite(Q_next)):
            return q0, p0, False, sweeps_used, float("inf")

        scale = 1.0 + float(np.max(np.abs(Q_next)))
        last_resid = float(np.max(np.abs(Q_next - Q))) / scale
        Q = Q_next

        if not fixed_sweeps and last_resid <= tol:
            converged = True
            break

    if fixed_sweeps:
        converged = bool(np.isfinite(last_resid) and last_resid <= tol)

    # Endpoint update using final collocation gradients (for Lobatto, Q[-1] == q1 up to resid)
    q1 = q0 + h * p0 - h2 * (d_w @ G)
    p1 = p0 - h * (b @ G)
    if not (np.all(np.isfinite(q1)) and np.all(np.isfinite(p1))):
        return q0, p0, False, sweeps_used, float("inf")
    return q1, p1, converged, sweeps_used, last_resid


def _collocation_trajectory(
    oracle: OracleAdapter,
    q0: np.ndarray,
    p0: np.ndarray,
    g0: np.ndarray,
    rule: SymplecticCollocationRule,
    h: float,
    n_macro_steps: int,
    max_sweeps: int,
    tol: float,
    fixed_sweeps: bool,
    use_quadratic_predictor: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, int]:
    """Run n_macro_steps of symplectic Picard collocation, returning endpoint (q, p, g, V, ok, sweeps)."""
    q, p, g = q0, p0, g0
    total_sweeps = 0
    v_end = float("nan")
    for m in range(n_macro_steps):
        q, p, ok, sw, _ = _symplectic_collocation_step(
            oracle,
            q,
            p,
            g,
            rule=rule,
            h=h,
            max_sweeps=max_sweeps,
            tol=tol,
            fixed_sweeps=fixed_sweeps,
            use_quadratic_predictor=use_quadratic_predictor,
        )
        total_sweeps += sw
        if not ok:
            return q, p, g, float("inf"), False, total_sweeps
        # Need g at start of next macro-step (or V, g at end of trajectory)
        if m < n_macro_steps - 1:
            if use_quadratic_predictor or rule.first_node_is_zero:
                g = oracle.grad_V(q)
                if not np.all(np.isfinite(g)):
                    return q, p, g, float("inf"), False, total_sweeps
        else:
            v_end, g = oracle.value_and_grad_V(q)
            if not (np.isfinite(v_end) and np.all(np.isfinite(g))):
                return q, p, g, float("inf"), False, total_sweeps
    return q, p, g, v_end, True, total_sweeps


def run_picard_collocation_1b(
    oracle: OracleAdapter,
    x0: np.ndarray,
    n_steps: int,
    h: float,
    scheme: Literal["gauss_legendre", "lobatto_iiia_iiib"] = "gauss_legendre",
    J: int = 3,
    max_sweeps: int = 6,
    n_macro_steps: int = 1,
    tol: float = 1e-8,
    rev_tol: float = 1e-6,
    fixed_sweeps: bool = False,
    check_reversibility: bool = True,
    use_quadratic_predictor: bool = True,
    partial_refresh_rho: float = 0.0,
    jitter: float = 0.0,
    burn_in: int = 0,
    n_chains: int = 1,
    seed: int = 0,
) -> Picard1BResult:
    """Run Variant 1B: Deterministic Symplectic Picard Collocation with exact MH + reversibility guard.

    Detailed balance is 100% exact when ``check_reversibility=True``: a proposal is accepted iff
    (1) forward fixed-point iteration converges within ``tol``,
    (2) standard MH acceptance ``log(u) < -(H' - H)`` passes, AND
    (3) the identical deterministic solver run backward from ``(q', -p')`` converges and returns
        to ``(q, -p)`` within ``rev_tol``.
    Because the check is checked AFTER the MH draw (short-circuiting rejected proposals), it
    implements the exact acceptance probability I[A_rev] * min(1, exp(-dH)) while avoiding
    wasted reverse-check evaluations on MH-rejected proposals.
    """
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    rule = get_collocation_rule(scheme, J)
    x0_arr = np.asarray(x0, dtype=np.float64)
    if x0_arr.ndim == 1:
        init_states = np.broadcast_to(x0_arr[None, :], (n_chains, oracle.dim)).copy()
    else:
        init_states = x0_arr.copy()
        n_chains = init_states.shape[0]

    d = oracle.dim
    total_steps = burn_in + n_steps
    chains = np.empty((n_chains, n_steps, d), dtype=np.float64)

    n_accepted = 0
    n_fwd_fail = 0
    n_rev_fail = 0
    n_mh_reject = 0
    n_measured = 0
    sweeps_accum = 0
    forward_evals = 0
    reverse_evals = 0

    rho = float(partial_refresh_rho)
    sqrt_1m_rho2 = math.sqrt(max(0.0, 1.0 - rho * rho))

    for c_idx in range(n_chains):
        q = init_states[c_idx].copy()
        v_q, g_q = oracle.value_and_grad_V(q)
        p = rng.standard_normal(d)

        for step in range(total_steps):
            if rho == 0.0:
                p = rng.standard_normal(d)
            else:
                p = rho * p + sqrt_1m_rho2 * rng.standard_normal(d)

            h_step = h * (1.0 + jitter * rng.uniform(-1.0, 1.0)) if jitter > 0.0 else h
            H0 = v_q + 0.5 * float(np.dot(p, p))
            ev_before_fwd = oracle.grad_evals
            q_prop, p_prop, g_prop, v_prop, fwd_ok, sw_fwd = _collocation_trajectory(
                oracle,
                q,
                p,
                g_q,
                rule=rule,
                h=h_step,
                n_macro_steps=n_macro_steps,
                max_sweeps=max_sweeps,
                tol=tol,
                fixed_sweeps=fixed_sweeps,
                use_quadratic_predictor=use_quadratic_predictor,
            )
            forward_evals += oracle.grad_evals - ev_before_fwd

            is_post = step >= burn_in
            if is_post:
                n_measured += 1
                sweeps_accum += sw_fwd

            accepted = False
            if not fwd_ok:
                if is_post:
                    n_fwd_fail += 1
            else:
                H1 = v_prop + 0.5 * float(np.dot(p_prop, p_prop))
                dH = H1 - H0
                if not np.isfinite(dH) or math.log(max(rng.uniform(), 1e-300)) >= -dH:
                    if is_post:
                        n_mh_reject += 1
                else:
                    # MH check passed -> run explicit reverse-trajectory check
                    if check_reversibility:
                        ev_before_rev = oracle.grad_evals
                        q_rev, p_rev, _, _, rev_ok, _ = _collocation_trajectory(
                            oracle,
                            q_prop,
                            -p_prop,
                            g_prop,
                            rule=rule,
                            h=h_step,
                            n_macro_steps=n_macro_steps,
                            max_sweeps=max_sweeps,
                            tol=tol,
                            fixed_sweeps=fixed_sweeps,
                            use_quadratic_predictor=use_quadratic_predictor,
                        )
                        reverse_evals += oracle.grad_evals - ev_before_rev
                        scale_qp = 1.0 + float(np.max(np.abs(q))) + float(np.max(np.abs(p)))
                        err_q = float(np.max(np.abs(q_rev - q))) / scale_qp
                        err_p = float(np.max(np.abs(p_rev + p))) / scale_qp
                        if rev_ok and max(err_q, err_p) <= rev_tol:
                            accepted = True
                        else:
                            if is_post:
                                n_rev_fail += 1
                    else:
                        accepted = True

            if accepted:
                q, p, v_q, g_q = q_prop, p_prop, v_prop, g_prop
                if is_post:
                    n_accepted += 1
            else:
                # Horowitz partial-refresh momentum flip on rejection (exact detailed balance)
                if rho > 0.0:
                    p = -p

            if is_post:
                chains[c_idx, step - burn_in] = q

    wall_sec = time.perf_counter() - t0
    denom = max(n_measured, 1)
    return Picard1BResult(
        chains=chains,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        accept_rate=n_accepted / denom,
        fwd_fail_rate=n_fwd_fail / denom,
        rev_fail_rate=n_rev_fail / denom,
        mh_reject_rate=n_mh_reject / denom,
        mean_sweeps_per_step=sweeps_accum / (denom * max(n_macro_steps, 1)),
        forward_grad_evals=forward_evals,
        reverse_grad_evals=reverse_evals,
    )


# ---------------------------------------------------------------------------
# 6. Recursive Variance-Halving RGO De-Smoothing (Family 139 & arXiv:2609.06906)
# ---------------------------------------------------------------------------


@dataclass
class RGODesmoothResult:
    samples: np.ndarray  # (N, D)
    grad_evals: int
    batch_depth: int
    wall_sec: float
    mean_levels: float
    base_accept_rate: float
    fallback_rate: float


def _find_rgo_mode(
    tilted_oracle: TiltedOracle,
    x_init: np.ndarray,
    L_est: float,
    max_iters: int = 25,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Find mode x* = argmin_x {V(x) + ||x - u||^2 / (2A)} via accelerated/damped GD."""
    step = 1.0 / (L_est + tilted_oracle.inv_A)
    x = x_init.copy()
    v, g = tilted_oracle.value_and_grad_V(x)
    for _ in range(max_iters):
        gnorm = float(np.linalg.norm(g)) / math.sqrt(len(x))
        if gnorm <= tol:
            break
        x_next = x - step * g
        v_next, g_next = tilted_oracle.value_and_grad_V(x_next)
        # Simple backtracking safeguard if L_est underestimated local curvature
        if not np.isfinite(v_next) or v_next > v + 1e-12:
            step *= 0.5
            continue
        x, v, g = x_next, v_next, g_next
    return x, v, g


def _sample_rgo_base_rejection(
    tilted_oracle: TiltedOracle,
    x_star: np.ndarray,
    v_star: float,
    mu_lb: float,
    rng: np.random.Generator,
    max_proposals: int = 256,
) -> tuple[np.ndarray, bool, int]:
    """Exact mode-centered rejection sampling for strongly convex tilted target pi_{A,u}.

    When V is mu_lb-strongly convex (mu_lb >= 0), V_{A,u}(x) >= V_{A,u}(x*) + ((mu_lb + 1/A)/2)||x-x*||^2,
    so proposing from N(x*, (mu_lb + 1/A)^{-1} I) and accepting with prob exp(-(V_{A,u}(x) - q(x)))
    is an EXACT rejection sampler.
    """
    prec = mu_lb + tilted_oracle.inv_A
    std = 1.0 / math.sqrt(prec)
    d = len(x_star)

    for prop_idx in range(1, max_proposals + 1):
        z = rng.standard_normal(d)
        x_prop = x_star + std * z
        v_prop, _ = tilted_oracle.value_and_grad_V(x_prop)
        q_prop = v_star + 0.5 * float(np.dot(z, z))
        log_acc = -(v_prop - q_prop)
        if np.isfinite(log_acc) and math.log(max(rng.uniform(), 1e-300)) < min(0.0, log_acc):
            return x_prop, True, prop_idx

    # Fallback if max_proposals exhausted (recorded explicitly in fallback_rate)
    return x_star + std * rng.standard_normal(d), False, max_proposals


def _sample_rgo_base_mh(
    tilted_oracle: TiltedOracle,
    x_star: np.ndarray,
    v_star: float,
    L_est: float,
    mu_lb: float,
    rng: np.random.Generator,
    n_mh_steps: int = 6,
) -> tuple[np.ndarray, float]:
    """Exact independence-MH / MALA hybrid at the strongly conditioned base RGO level."""
    # Proposal precision matches average local curvature
    prec = 0.5 * (L_est + mu_lb) + tilted_oracle.inv_A
    std = 1.0 / math.sqrt(prec)
    d = len(x_star)

    # Start with independence draw around mode
    z = rng.standard_normal(d)
    x = x_star + std * z
    v_x, _ = tilted_oracle.value_and_grad_V(x)
    log_q_x = -0.5 * float(np.dot(z, z))
    accepted = 0

    for _ in range(n_mh_steps):
        z_p = rng.standard_normal(d)
        x_p = x_star + std * z_p
        v_p, _ = tilted_oracle.value_and_grad_V(x_p)
        log_q_p = -0.5 * float(np.dot(z_p, z_p))
        log_alpha = (-v_p - log_q_p) - (-v_x - log_q_x)
        if np.isfinite(log_alpha) and math.log(max(rng.uniform(), 1e-300)) < log_alpha:
            x, v_x, log_q_x = x_p, v_p, log_q_p
            accepted += 1
    return x, accepted / max(n_mh_steps, 1)


def rgo_desmooth_variance_halving(
    oracle: OracleAdapter,
    y_samples: np.ndarray,
    a0: float,
    a_base: float,
    L_est: float,
    mu_lb: float = 0.0,
    steps_per_level: int = 6,
    J: int = 4,
    prox_steps: int = 1,
    base_sampler: Literal["rejection", "mh_rgo"] = "rejection",
    max_rejection_proposals: int = 256,
    seed: int = 0,
) -> RGODesmoothResult:
    """Recover unnoised draws from pi given Y ~ pi * N(0, a0 I) via recursive variance-halving RGO.

    Precision doubling update (Family 139 eq:conditional-descent):
        1/A^+ = 1/A + 1/a_k,    u^+ = A^+ (u / A + Y_k / a_k),
    with a_k = A so A^+ = A / 2 at each level, terminating at A <= a_base where the tilted
    target pi_{A,u} is nearly isotropic Gaussian and solved via exact mode-centered rejection
    or MH-RGO.
    """
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    Y_arr = np.asarray(y_samples, dtype=np.float64)
    single = Y_arr.ndim == 1
    if single:
        Y_arr = Y_arr[None, :]
    n_samples, d = Y_arr.shape
    out = np.empty((n_samples, d), dtype=np.float64)

    levels_list: list[int] = []
    acc_rates: list[float] = []
    fallbacks = 0

    for idx in range(n_samples):
        A = float(a0)
        u = Y_arr[idx].copy()
        levels = 0

        while A > a_base * (1.0 + 1e-12):
            levels += 1
            a_k = A  # Precision doubling: A^+ = A / 2
            tilted = TiltedOracle(oracle, A=A, u=u)

            # Tilted target has smoothness L_k = L + 1/A, strong convexity mu_k = mu + 1/A
            L_k = L_est + 1.0 / A
            mu_k = mu_lb + 1.0 / A
            h_k = min(0.45 / math.sqrt(L_k), 0.7 / math.sqrt(mu_k))

            # Warm start near tilted mode via 1-2 quick gradient steps
            x_warm, _, _ = _find_rgo_mode(tilted, u, L_est=L_est, max_iters=3, tol=1e-4)
            # Sample Y_k ~ pi_{A,u} * N(0, a_k I) using Variant 1A on the well-conditioned tilted target
            # Note: use smoothing eta_k = min(a_k, 0.25 / L_k) for Picard stability + add residual Gaussian
            eta_picard = min(a_k, 0.2 / L_k)
            res_1a = run_picard_hmc_1a(
                tilted,
                x0=x_warm,
                n_steps=1,
                burn_in=max(steps_per_level - 1, 1),
                h=h_k,
                eta=eta_picard,
                J=J,
                gamma=math.sqrt(mu_k),
                prox_steps=prox_steps,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            y_draw = res_1a.chains[0, -1]
            rem_var = max(0.0, a_k - eta_picard)
            if rem_var > 0.0:
                y_draw = y_draw + math.sqrt(rem_var) * rng.standard_normal(d)

            # Exact Gaussian Bayes precision doubling
            A_next = 1.0 / (1.0 / A + 1.0 / a_k)
            u = A_next * (u / A + y_draw / a_k)
            A = A_next

        # Base level A <= a_base: find mode and run exact base RGO sampler
        tilted_base = TiltedOracle(oracle, A=A, u=u)
        x_star, v_star, _ = _find_rgo_mode(tilted_base, u, L_est=L_est, max_iters=20, tol=1e-7)
        if base_sampler == "rejection":
            x_out, ok, n_props = _sample_rgo_base_rejection(
                tilted_base,
                x_star,
                v_star,
                mu_lb=mu_lb,
                rng=rng,
                max_proposals=max_rejection_proposals,
            )
            acc_rates.append(1.0 / n_props)
            if not ok:
                fallbacks += 1
        else:
            x_out, mh_acc = _sample_rgo_base_mh(
                tilted_base,
                x_star,
                v_star,
                L_est=L_est,
                mu_lb=mu_lb,
                rng=rng,
            )
            acc_rates.append(mh_acc)

        out[idx] = x_out
        levels_list.append(levels)

    wall_sec = time.perf_counter() - t0
    return RGODesmoothResult(
        samples=out[0] if single else out,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        mean_levels=float(np.mean(levels_list)) if levels_list else 0.0,
        base_accept_rate=float(np.mean(acc_rates)) if acc_rates else 0.0,
        fallback_rate=fallbacks / max(n_samples, 1),
    )


def rgo_desmooth_direct_rejection(
    oracle: OracleAdapter,
    y_samples: np.ndarray,
    a0: float,
    L_est: float,
    mu_lb: float = 0.0,
    max_proposals: int = 512,
    seed: int = 0,
) -> RGODesmoothResult:
    """Direct mode-centered exact RGO rejection sampling at variance a0 (zero recursion)."""
    return rgo_desmooth_variance_halving(
        oracle,
        y_samples=y_samples,
        a0=a0,
        a_base=a0,  # forces 0 halving levels -> direct rejection at a0
        L_est=L_est,
        mu_lb=mu_lb,
        base_sampler="rejection",
        max_rejection_proposals=max_proposals,
        seed=seed,
    )


def rgo_desmooth_hmc_cleanup(
    oracle: OracleAdapter,
    y_samples: np.ndarray,
    a0: float,
    n_hmc_steps: int = 8,
    step_size: float = 0.25,
    n_leapfrog: int = 4,
    target_rgo: bool = True,
    seed: int = 0,
) -> RGODesmoothResult:
    """Short exact MH-HMC cleanup starting at Y_0 (targeting pi_{a0,Y0} or pi directly)."""
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    Y_arr = np.asarray(y_samples, dtype=np.float64)
    single = Y_arr.ndim == 1
    if single:
        Y_arr = Y_arr[None, :]
    n_samples, d = Y_arr.shape
    out = np.empty((n_samples, d), dtype=np.float64)
    accs: list[float] = []

    for idx in range(n_samples):
        y0 = Y_arr[idx]
        active_oracle: OracleAdapter = TiltedOracle(oracle, A=a0, u=y0) if target_rgo else oracle
        res = run_leapfrog_hmc(
            active_oracle,
            x0=y0,
            n_steps=1,
            burn_in=max(n_hmc_steps - 1, 0),
            step_size=step_size,
            n_leapfrog=n_leapfrog,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        out[idx] = res.chains[0, -1]
        accs.append(res.accept_rate)

    wall_sec = time.perf_counter() - t0
    return RGODesmoothResult(
        samples=out[0] if single else out,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        mean_levels=0.0,
        base_accept_rate=float(np.mean(accs)) if accs else 0.0,
        fallback_rate=0.0,
    )


# ---------------------------------------------------------------------------
# 7. Exact MCMC Baselines: Leapfrog HMC & Multinomial NUTS
# ---------------------------------------------------------------------------


@dataclass
class HMCResult:
    chains: np.ndarray  # (C, N, D)
    grad_evals: int
    batch_depth: int
    wall_sec: float
    accept_rate: float
    mean_tree_depth: float = 0.0


def run_leapfrog_hmc(
    oracle: OracleAdapter,
    x0: np.ndarray,
    n_steps: int,
    step_size: float,
    n_leapfrog: int,
    burn_in: int = 0,
    n_chains: int = 1,
    partial_refresh_rho: float = 0.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> HMCResult:
    """Exact Metropolis-Hastings Leapfrog HMC (serial L-step velocity Verlet)."""
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    x0_arr = np.asarray(x0, dtype=np.float64)
    if x0_arr.ndim == 1:
        init_states = np.broadcast_to(x0_arr[None, :], (n_chains, oracle.dim)).copy()
    else:
        init_states = x0_arr.copy()
        n_chains = init_states.shape[0]

    d = oracle.dim
    total_steps = burn_in + n_steps
    chains = np.empty((n_chains, n_steps, d), dtype=np.float64)

    rho = float(partial_refresh_rho)
    sqrt_1m_rho2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    n_acc = 0
    n_post = 0

    for c_idx in range(n_chains):
        q = init_states[c_idx].copy()
        v_q, g_q = oracle.value_and_grad_V(q)
        p = rng.standard_normal(d)

        for step in range(total_steps):
            if rho == 0.0:
                p = rng.standard_normal(d)
            else:
                p = rho * p + sqrt_1m_rho2 * rng.standard_normal(d)

            eps = step_size * (1.0 + jitter * rng.uniform(-1.0, 1.0)) if jitter > 0.0 else step_size
            H0 = v_q + 0.5 * float(np.dot(p, p))

            q_cur = q.copy()
            p_cur = p - 0.5 * eps * g_q
            v_cur, g_cur = v_q, g_q
            diverged = False

            for lf in range(n_leapfrog):
                q_cur = q_cur + eps * p_cur
                if lf < n_leapfrog - 1:
                    g_cur = oracle.grad_V(q_cur)
                    if not np.all(np.isfinite(g_cur)):
                        diverged = True
                        break
                    p_cur = p_cur - eps * g_cur
                else:
                    v_cur, g_cur = oracle.value_and_grad_V(q_cur)
                    if not (np.isfinite(v_cur) and np.all(np.isfinite(g_cur))):
                        diverged = True
                        break
                    p_cur = p_cur - 0.5 * eps * g_cur

            is_post = step >= burn_in
            if is_post:
                n_post += 1

            accepted = False
            if not diverged:
                H1 = v_cur + 0.5 * float(np.dot(p_cur, p_cur))
                dH = H1 - H0
                if np.isfinite(dH) and math.log(max(rng.uniform(), 1e-300)) < -dH:
                    accepted = True

            if accepted:
                q, p, v_q, g_q = q_cur, p_cur, v_cur, g_cur
                if is_post:
                    n_acc += 1
            elif rho > 0.0:
                p = -p

            if is_post:
                chains[c_idx, step - burn_in] = q

    wall_sec = time.perf_counter() - t0
    return HMCResult(
        chains=chains,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        accept_rate=n_acc / max(n_post, 1),
    )


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _leapfrog_single(
    oracle: OracleAdapter,
    q: np.ndarray,
    p: np.ndarray,
    g: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    p_half = p - 0.5 * eps * g
    q_new = q + eps * p_half
    v_new, g_new = oracle.value_and_grad_V(q_new)
    p_new = p_half - 0.5 * eps * g_new
    return q_new, p_new, v_new, g_new


def _nuts_uturn(q_minus: np.ndarray, q_plus: np.ndarray, p_minus: np.ndarray, p_plus: np.ndarray) -> bool:
    dq = q_plus - q_minus
    return bool(float(np.dot(dq, p_minus)) < 0.0 or float(np.dot(dq, p_plus)) < 0.0)


def _build_nuts_tree(
    oracle: OracleAdapter,
    q: np.ndarray,
    p: np.ndarray,
    g: np.ndarray,
    direction: int,
    depth: int,
    eps: float,
    H0: float,
    rng: np.random.Generator,
    max_delta_h: float = 1000.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    float,
    bool,
    float,
    int,
]:
    """Recursive Multinomial NUTS tree builder (Betancourt 2017, exact detailed balance)."""
    if depth == 0:
        q1, p1, v1, g1 = _leapfrog_single(oracle, q, p, g, direction * eps)
        H1 = v1 + 0.5 * float(np.dot(p1, p1))
        if not np.isfinite(H1):
            return q1, p1, g1, q1, p1, g1, q1, v1, g1, -math.inf, False, 0.0, 1
        dH = H1 - H0
        valid = bool(dH < max_delta_h)
        log_w = -dH if valid else -math.inf
        alpha = min(1.0, math.exp(-dH)) if dH > -700.0 else 1.0
        return q1, p1, g1, q1, p1, g1, q1, v1, g1, log_w, valid, alpha, 1

    (
        q_m,
        p_m,
        g_m,
        q_p,
        p_p,
        g_p,
        q_prop,
        v_prop,
        g_prop,
        log_w,
        valid,
        alpha,
        n_alpha,
    ) = _build_nuts_tree(oracle, q, p, g, direction, depth - 1, eps, H0, rng, max_delta_h)

    if valid:
        if direction == -1:
            (
                q_m,
                p_m,
                g_m,
                _,
                _,
                _,
                q_prop2,
                v_prop2,
                g_prop2,
                log_w2,
                valid2,
                alpha2,
                n_alpha2,
            ) = _build_nuts_tree(oracle, q_m, p_m, g_m, direction, depth - 1, eps, H0, rng, max_delta_h)
        else:
            (
                _,
                _,
                _,
                q_p,
                p_p,
                g_p,
                q_prop2,
                v_prop2,
                g_prop2,
                log_w2,
                valid2,
                alpha2,
                n_alpha2,
            ) = _build_nuts_tree(oracle, q_p, p_p, g_p, direction, depth - 1, eps, H0, rng, max_delta_h)

        log_w_tot = _logaddexp(log_w, log_w2)
        if valid2 and log_w2 > -math.inf:
            prob2 = math.exp(log_w2 - log_w_tot)
            if rng.uniform() < prob2:
                q_prop, v_prop, g_prop = q_prop2, v_prop2, g_prop2

        alpha += alpha2
        n_alpha += n_alpha2
        valid = bool(valid2 and not _nuts_uturn(q_m, q_p, p_m, p_p))
        log_w = log_w_tot

    return q_m, p_m, g_m, q_p, p_p, g_p, q_prop, v_prop, g_prop, log_w, valid, alpha, n_alpha


def run_nuts(
    oracle: OracleAdapter,
    x0: np.ndarray,
    n_steps: int,
    step_size: float = 0.25,
    max_tree_depth: int = 8,
    burn_in: int = 0,
    adapt_steps: int = 0,
    target_accept: float = 0.8,
    n_chains: int = 1,
    seed: int = 0,
) -> HMCResult:
    """Exact Multinomial NUTS baseline (Hoffman & Gelman 2014 / Betancourt 2017)."""
    t0 = time.perf_counter()
    evals_start = oracle.grad_evals
    depth_start = oracle.batch_depth
    rng = np.random.default_rng(seed)

    x0_arr = np.asarray(x0, dtype=np.float64)
    if x0_arr.ndim == 1:
        init_states = np.broadcast_to(x0_arr[None, :], (n_chains, oracle.dim)).copy()
    else:
        init_states = x0_arr.copy()
        n_chains = init_states.shape[0]

    d = oracle.dim
    total_steps = burn_in + n_steps
    chains = np.empty((n_chains, n_steps, d), dtype=np.float64)

    acc_sum = 0.0
    depth_sum = 0
    n_post = 0

    for c_idx in range(n_chains):
        q = init_states[c_idx].copy()
        v_q, g_q = oracle.value_and_grad_V(q)

        # Dual averaging state (frozen after adapt_steps)
        eps = float(step_size)
        mu_da = math.log(10.0 * eps)
        log_eps_bar = math.log(eps)
        h_bar = 0.0
        gamma_da, t0_da, kappa_da = 0.05, 10.0, 0.75

        for step in range(total_steps):
            p0 = rng.standard_normal(d)
            H0 = v_q + 0.5 * float(np.dot(p0, p0))

            q_m = q_p = q
            p_m = p_p = p0
            g_m = g_p = g_q
            log_w = 0.0  # log weight of initial point = -(H0 - H0) = 0
            valid = True
            depth = 0
            alpha_stat = 0.0
            n_alpha_tot = 0

            while valid and depth < max_tree_depth:
                direction = -1 if rng.uniform() < 0.5 else 1
                if direction == -1:
                    (
                        q_m,
                        p_m,
                        g_m,
                        _,
                        _,
                        _,
                        q_prop,
                        v_prop,
                        g_prop,
                        log_w2,
                        valid2,
                        alpha,
                        n_alpha,
                    ) = _build_nuts_tree(oracle, q_m, p_m, g_m, direction, depth, eps, H0, rng)
                else:
                    (
                        _,
                        _,
                        _,
                        q_p,
                        p_p,
                        g_p,
                        q_prop,
                        v_prop,
                        g_prop,
                        log_w2,
                        valid2,
                        alpha,
                        n_alpha,
                    ) = _build_nuts_tree(oracle, q_p, p_p, g_p, direction, depth, eps, H0, rng)

                alpha_stat += alpha
                n_alpha_tot += n_alpha

                if valid2 and log_w2 > -math.inf:
                    # Biased progressive sampling (exact detailed balance per Betancourt 2017)
                    accept_subtree = min(1.0, math.exp(min(0.0, log_w2 - log_w)))
                    if rng.uniform() < accept_subtree:
                        q, v_q, g_q = q_prop, v_prop, g_prop

                log_w = _logaddexp(log_w, log_w2)
                valid = bool(valid2 and not _nuts_uturn(q_m, q_p, p_m, p_p))
                depth += 1

            mean_alpha = alpha_stat / max(n_alpha_tot, 1)
            if step < adapt_steps:
                m_iter = step + 1
                w_m = 1.0 / (m_iter + t0_da)
                h_bar = (1.0 - w_m) * h_bar + w_m * (target_accept - mean_alpha)
                log_eps = mu_da - (math.sqrt(m_iter) / gamma_da) * h_bar
                log_eps = float(np.clip(log_eps, math.log(1e-5), math.log(5.0)))
                eps = math.exp(log_eps)
                m_pow = m_iter ** (-kappa_da)
                log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
            elif step == adapt_steps and adapt_steps > 0:
                eps = math.exp(log_eps_bar)

            if step >= burn_in:
                chains[c_idx, step - burn_in] = q
                acc_sum += mean_alpha
                depth_sum += depth
                n_post += 1

    wall_sec = time.perf_counter() - t0
    return HMCResult(
        chains=chains,
        grad_evals=oracle.grad_evals - evals_start,
        batch_depth=oracle.batch_depth - depth_start,
        wall_sec=wall_sec,
        accept_rate=acc_sum / max(n_post, 1),
        mean_tree_depth=depth_sum / max(n_post, 1),
    )


# ---------------------------------------------------------------------------
# 8. Diagnostics (Split R-hat, z-scores)
# ---------------------------------------------------------------------------


def split_rhat(chains: np.ndarray) -> float:
    """Compute maximum split R-hat across all dimensions (Vehtari et al. 2021)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    c, n, d = arr.shape
    half = n // 2
    if half < 4:
        return 1.0
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    chain_means = np.mean(split, axis=1)  # (2C, D)
    chain_vars = np.var(split, axis=1, ddof=1)  # (2C, D)
    W = np.mean(chain_vars, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_plus = ((half - 1.0) / half) * W + B / half
    rhat = np.where(W > 1e-15, np.sqrt(var_plus / np.maximum(W, 1e-15)), 1.0)
    return float(np.max(rhat))


def moment_z_scores(
    chains: np.ndarray,
    true_mean: np.ndarray,
    true_var: np.ndarray,
    ess_mean: float | None = None,
    ess_var: float | None = None,
) -> tuple[float, float]:
    """Compute max |z_mean| and max |z_var| across dimensions using proper first/second-moment ESS."""
    from shared.metrics import min_ess as _min_ess

    arr = np.asarray(chains, dtype=np.float64)
    flat = arr.reshape(-1, arr.shape[-1])
    n_eff_m = (
        float(ess_mean)
        if ess_mean is not None and ess_mean > 1.0
        else float(_min_ess(arr))
    )
    if ess_var is not None and ess_var > 1.0:
        n_eff_v = float(ess_var)
    else:
        sq = (arr - np.asarray(true_mean, dtype=np.float64)) ** 2
        n_eff_v = float(_min_ess(sq))

    emp_mean = np.mean(flat, axis=0)
    emp_var = np.var(flat, axis=0, ddof=1)
    se_mean = np.sqrt(np.maximum(true_var, 1e-15) / max(n_eff_m, 1.0))
    se_var = np.maximum(true_var, 1e-15) * math.sqrt(2.0 / max(n_eff_v - 1.0, 1.0))
    z_mean = float(np.max(np.abs(emp_mean - true_mean) / se_mean))
    z_var = float(np.max(np.abs(emp_var - true_var) / se_var))
    return z_mean, z_var
