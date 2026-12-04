"""[IMMUTABLE] Budget accounting, timeout enforcement, and statistical validation gates."""

from __future__ import annotations

import signal
import threading
from typing import Any, Callable, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.targets import Target

T = TypeVar("T")


class BudgetExceededError(Exception):
    """Raised when a target evaluation budget is exceeded."""


class TimeoutError(Exception):  # noqa: A001
    """Raised when a harness run exceeds its wall-clock timeout."""


class CountedTarget:
    """Wraps a Target's log_prob and grad/value_and_grad with strict evaluation counting.

    Safe under both eager execution and ``jax.jit`` tracing via
    ``jax.experimental.io_callback`` so JIT compilation cannot bypass or elide
    evaluation accounting.
    """

    def __init__(self, target: Target, max_evals: int | None = None) -> None:
        self.target = target
        self.max_evals = max_evals
        self.eval_count: int = 0
        self.grad_count: int = 0
        self._lock = threading.Lock()
        self._value_and_grad_fn = jax.jit(jax.value_and_grad(target.log_prob))
        self._log_prob_fn = jax.jit(target.log_prob)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def reset(self) -> None:
        with self._lock:
            self.eval_count = 0
            self.grad_count = 0

    def _record_eval(self, n: int = 1) -> np.int64:
        with self._lock:
            if self.max_evals is not None and (self.total_calls + int(n)) > self.max_evals:
                raise BudgetExceededError(
                    f"Budget exceeded for '{self.target.name}': "
                    f"{self.total_calls + int(n)} > {self.max_evals}"
                )
            self.eval_count += int(n)
            return np.int64(self.total_calls)

    def _record_grad(self, n: int = 1) -> np.int64:
        with self._lock:
            if self.max_evals is not None and (self.total_calls + int(n)) > self.max_evals:
                raise BudgetExceededError(
                    f"Budget exceeded for '{self.target.name}': "
                    f"{self.total_calls + int(n)} > {self.max_evals}"
                )
            self.grad_count += int(n)
            return np.int64(self.total_calls)

    def log_prob(self, theta: jax.Array) -> jax.Array:
        """Evaluate log_prob(theta) and increment eval_count."""
        if isinstance(theta, jax.core.Tracer):
            token = jax.experimental.io_callback(
                lambda: self._record_eval(1),
                jax.ShapeDtypeStruct((), jnp.int64),
                ordered=True,
            )
            val = self.target.log_prob(theta)
            return val + 0.0 * token
        self._record_eval(1)
        return self._log_prob_fn(theta)

    def value_and_grad(self, theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Evaluate (log_prob, grad_log_prob) and increment grad_count."""
        if isinstance(theta, jax.core.Tracer):
            token = jax.experimental.io_callback(
                lambda: self._record_grad(1),
                jax.ShapeDtypeStruct((), jnp.int64),
                ordered=True,
            )
            val, grad = jax.value_and_grad(self.target.log_prob)(theta)
            return val + 0.0 * token, grad
        self._record_grad(1)
        return self._value_and_grad_fn(theta)

    def grad_log_prob(self, theta: jax.Array) -> jax.Array:
        """Evaluate grad_log_prob(theta) and increment grad_count."""
        _, grad = self.value_and_grad(theta)
        return grad


def run_with_timeout(
    fn: Callable[..., T],
    timeout_sec: float,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Execute ``fn(*args, **kwargs)`` with a wall-clock timeout (main thread, Unix)."""
    if timeout_sec <= 0:
        return fn(*args, **kwargs)

    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("run_with_timeout with SIGALRM must be called from the main thread.")

    def _handler(signum: int, frame: Any) -> None:
        raise TimeoutError(f"Execution timed out after {timeout_sec:.1f}s")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def check_no_nans(arr: np.ndarray | jax.Array, name: str = "array") -> None:
    """Assert that ``arr`` contains only finite values (no NaN or Inf)."""
    np_arr = np.asarray(arr)
    if not np.all(np.isfinite(np_arr)):
        n_bad = int(np.sum(~np.isfinite(np_arr)))
        raise ValueError(f"{name} contains {n_bad} non-finite (NaN/Inf) entries.")


def check_normalized_weights(w: np.ndarray | jax.Array, atol: float = 1e-5) -> None:
    """Assert that importance/particle weights are non-negative, finite, and sum to 1."""
    arr = np.asarray(w, dtype=np.float64)
    check_no_nans(arr, name="weights")
    if np.any(arr < 0.0):
        raise ValueError("Weights contain negative entries.")
    total = float(np.sum(arr))
    if not np.isclose(total, 1.0, atol=atol):
        raise ValueError(f"Weights sum to {total:.8f}, expected 1.0 (atol={atol}).")


def check_unbiased_z(
    log_z_estimates: np.ndarray | list[float],
    true_log_z: float,
    tol_sigma: float = 3.0,
) -> tuple[bool, float]:
    """Check whether replicate log-Z estimates are consistent with true_log_z.

    Converts log-Z estimates to Z-space (via log-sum-exp shift for numerical
    stability) because unbiasedness holds in Z-space, and tests
    ``|mean(Z_hat) - Z_true| <= tol_sigma * SE(Z_hat)``.
    Returns ``(passed, z_score)``.
    """
    lz = np.asarray(log_z_estimates, dtype=np.float64)
    check_no_nans(lz, name="log_z_estimates")
    if len(lz) < 2:
        raise ValueError("check_unbiased_z requires at least 2 replicate estimates.")

    # Shift by true_log_z so true_z_scaled == 1.0
    z_scaled = np.exp(lz - true_log_z)
    mean_z = float(np.mean(z_scaled))
    se_z = float(np.std(z_scaled, ddof=1) / np.sqrt(len(z_scaled)))
    if se_z < 1e-15:
        passed = bool(np.isclose(mean_z, 1.0, atol=1e-6))
        return passed, 0.0 if passed else float("inf")
    z_score = abs(mean_z - 1.0) / se_z
    return bool(z_score <= tol_sigma), float(z_score)


def gate_finite_unbiased(
    estimates: np.ndarray | list[float],
    true_val: float,
    tol_sigma: float = 3.0,
) -> bool:
    """T0 Gate: check that replicate estimates are unbiased around ``true_val`` within ``tol_sigma`` SE."""
    est = np.asarray(estimates, dtype=np.float64)
    if est.size < 2 or not np.all(np.isfinite(est)) or not np.isfinite(true_val):
        return False
    mean_est = float(np.mean(est))
    se = float(np.std(est, ddof=1) / np.sqrt(est.size))
    if se < 1e-15:
        return bool(np.isclose(mean_est, float(true_val), atol=1e-6))
    z_score = abs(mean_est - float(true_val)) / se
    return bool(z_score <= tol_sigma)


def gate_certified_containment(
    bounds_list: list[tuple[float, float]] | np.ndarray,
    true_vals: list[float] | np.ndarray,
) -> bool:
    """T1 Gate: check that every certified interval ``(lo, hi)`` contains its ``true_val``."""
    bounds = np.asarray(bounds_list, dtype=np.float64)
    truth = np.asarray(true_vals, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] == 0:
        return False
    if truth.shape != (bounds.shape[0],):
        return False
    if not (np.all(np.isfinite(bounds)) and np.all(np.isfinite(truth))):
        return False
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    return bool(np.all(lo <= hi) and np.all((lo <= truth) & (truth <= hi)))


def gate_asymptotic_exact(
    swd: float,
    moment_err: float,
    max_swd: float = 2.0,
    max_moment_err: float = 2.0,
) -> bool:
    """T2 Gate: check that SWD and moment error are finite and within asymptotic tolerances."""
    if not (np.isfinite(swd) and np.isfinite(moment_err)):
        return False
    return bool(0.0 <= float(swd) <= max_swd and 0.0 <= float(moment_err) <= max_moment_err)


def gate_tunable_stability(
    draws: np.ndarray | jax.Array,
    max_abs: float = 1e6,
) -> bool:
    """T3 Gate: check that draws are non-empty, finite, and bounded by ``max_abs``."""
    arr = np.asarray(draws, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False
    return bool(np.all(np.abs(arr) <= max_abs))


def gate_projection_generalization(
    held_in_score: float,
    held_out_score: float,
    min_held_out: float = -1e6,
) -> bool:
    """T4 Gate: check that held-in and held-out scores are finite and held-out >= ``min_held_out``."""
    if not (np.isfinite(held_in_score) and np.isfinite(held_out_score)):
        return False
    return bool(float(held_out_score) >= min_held_out)


def gate_frequentist_coverage(
    coverages: list[float] | np.ndarray,
    lo: float = 0.85,
    hi: float = 0.98,
) -> bool:
    """T5 Gate: check that empirical coverage rates are finite and lie within ``[lo, hi]``."""
    cov = np.asarray(coverages, dtype=np.float64)
    if cov.size == 0 or not np.all(np.isfinite(cov)):
        return False
    return bool(np.all((cov >= lo) & (cov <= hi)))


__all__ = [
    "BudgetExceededError",
    "TimeoutError",
    "CountedTarget",
    "run_with_timeout",
    "check_no_nans",
    "check_normalized_weights",
    "check_unbiased_z",
    "gate_finite_unbiased",
    "gate_certified_containment",
    "gate_asymptotic_exact",
    "gate_tunable_stability",
    "gate_projection_generalization",
    "gate_frequentist_coverage",
]
