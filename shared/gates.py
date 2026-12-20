"""[IMMUTABLE] Budget accounting, timeout enforcement, and statistical validation gates."""

from __future__ import annotations

import signal
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import custom_batching
from jax.experimental import io_callback

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.metrics import mode_weight_tvd, pareto_khat, sliced_wasserstein_distance
from shared.targets import Target

T = TypeVar("T")


class BudgetExceededError(Exception):
    """Raised when a target evaluation budget is exceeded."""


class TimeoutError(Exception):  # noqa: A001
    """Raised when a harness run exceeds its wall-clock timeout."""


class PhaseViolationError(Exception):
    """Raised when a single-use ExecToken is reused or a stage boundary is violated."""


@dataclass(frozen=True)
class GateResult:
    """Structured outcome returned by T0-T5 tier validation gates."""

    passed: bool
    tier: str
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


class ExecToken:
    """Single-use stage-boundary guard preventing adaptive-bias leakage across stages."""

    def __init__(self, stage_name: str = "stage") -> None:
        self.stage_name = stage_name
        self._consumed: bool = False
        self._lock = threading.Lock()

    @property
    def consumed(self) -> bool:
        return self._consumed

    def consume(self) -> None:
        """Consume this token once; raises PhaseViolationError on double invocation."""
        with self._lock:
            if self._consumed:
                raise PhaseViolationError(
                    f"ExecToken for '{self.stage_name}' has already been consumed."
                )
            self._consumed = True

    def __call__(self, fn: Callable[..., T] | None = None, *args: Any, **kwargs: Any) -> Any:
        """Consume the token and optionally invoke ``fn(*args, **kwargs)``."""
        self.consume()
        if fn is not None:
            return fn(*args, **kwargs)
        return None


class MeteredTarget:
    """Zero-leakage, JIT/vmap/scan-safe metered wrapper around a Target.

    Exposes only ``dim``, ``log_prob``, ``value_and_grad``, ``grad_log_prob``,
    and metering counters so routers cannot inspect target names or ground-truth
    metadata. Uses ``custom_vmap`` + ``io_callback(..., ordered=True)`` so
    counts remain exact under eager execution, ``jit``, ``vmap``, and ``lax.scan``.
    """

    def __init__(self, target: Target, max_evals: int | None = None) -> None:
        self.dim: int = int(target.dim)
        self.max_evals: int | None = max_evals
        self.eval_count: int = 0
        self.grad_count: int = 0
        self._lock = threading.Lock()

        raw_log_prob = target.log_prob
        raw_val_and_grad = jax.value_and_grad(raw_log_prob)
        raw_grad = jax.grad(raw_log_prob)
        target_label = target.name

        def _record_eval(n: int = 1) -> np.int64:
            with self._lock:
                if self.max_evals is not None and (self.total_calls + int(n)) > self.max_evals:
                    raise BudgetExceededError(
                        f"Budget exceeded for target '{target_label}': "
                        f"{self.total_calls + int(n)} > {self.max_evals}"
                    )
                self.eval_count += int(n)
                return np.int64(self.total_calls)

        def _record_grad(n: int = 1) -> np.int64:
            with self._lock:
                if self.max_evals is not None and (self.total_calls + int(n)) > self.max_evals:
                    raise BudgetExceededError(
                        f"Budget exceeded for target '{target_label}': "
                        f"{self.total_calls + int(n)} > {self.max_evals}"
                    )
                self.grad_count += int(n)
                return np.int64(self.total_calls)

        @custom_batching.custom_vmap
        def _eval_tick_n(theta: jax.Array, mult: jax.Array) -> jax.Array:
            tok = io_callback(
                _record_eval,
                jax.ShapeDtypeStruct((), jnp.int64),
                mult,
                ordered=True,
            )
            return 0.0 * tok

        @_eval_tick_n.def_vmap
        def _eval_tick_n_vmap(
            axis_size: int, in_batched: Any, theta: jax.Array, mult: jax.Array
        ) -> tuple[jax.Array, bool]:
            # Empty mapped axis charges zero calls and must not index theta[0].
            if axis_size == 0:
                return jnp.zeros((0,), dtype=jnp.result_type(0.0, jnp.int64)), True
            # Collapse this batch axis into mult and recurse on theta[0] so any
            # enclosing outer vmap triggers _eval_tick_n_vmap again.
            m = mult[0] if in_batched[1] else mult
            t0 = theta[0] if in_batched[0] else theta
            tok = _eval_tick_n(t0, m * jnp.int64(axis_size))
            return jnp.broadcast_to(tok, (axis_size,)), True

        def _eval_tick(theta: jax.Array) -> jax.Array:
            return _eval_tick_n(theta, jnp.int64(1))

        @custom_batching.custom_vmap
        def _grad_tick_n(theta: jax.Array, mult: jax.Array) -> jax.Array:
            tok = io_callback(
                _record_grad,
                jax.ShapeDtypeStruct((), jnp.int64),
                mult,
                ordered=True,
            )
            return 0.0 * tok

        @_grad_tick_n.def_vmap
        def _grad_tick_n_vmap(
            axis_size: int, in_batched: Any, theta: jax.Array, mult: jax.Array
        ) -> tuple[jax.Array, bool]:
            if axis_size == 0:
                return jnp.zeros((0,), dtype=jnp.result_type(0.0, jnp.int64)), True
            m = mult[0] if in_batched[1] else mult
            t0 = theta[0] if in_batched[0] else theta
            tok = _grad_tick_n(t0, m * jnp.int64(axis_size))
            return jnp.broadcast_to(tok, (axis_size,)), True

        def _grad_tick(theta: jax.Array) -> jax.Array:
            return _grad_tick_n(theta, jnp.int64(1))

        @jax.custom_vjp
        def _metered_lp(theta: jax.Array) -> jax.Array:
            return raw_log_prob(theta) + _eval_tick(theta)

        def _lp_fwd(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
            return raw_log_prob(theta) + _grad_tick(theta), theta

        def _lp_bwd(res: jax.Array, g: jax.Array) -> tuple[jax.Array]:
            return (g * raw_grad(res),)

        _metered_lp.defvjp(_lp_fwd, _lp_bwd)

        def _metered_vag(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
            val, grad = raw_val_and_grad(theta)
            return val + _grad_tick(theta), grad

        self._record_eval_host = _record_eval
        self._record_grad_host = _record_grad
        self._metered_lp = _metered_lp
        self._metered_vag = _metered_vag
        self._jit_raw_lp = jax.jit(raw_log_prob)
        self._jit_raw_vag = jax.jit(raw_val_and_grad)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def reset(self) -> None:
        with self._lock:
            self.eval_count = 0
            self.grad_count = 0

    def log_prob(self, theta: jax.Array) -> jax.Array:
        """Evaluate log_prob(theta) and increment eval_count."""
        if isinstance(theta, jax.core.Tracer):
            return self._metered_lp(theta)
        self._record_eval_host(1)
        return self._jit_raw_lp(theta)

    def value_and_grad(self, theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Evaluate (log_prob, grad_log_prob) and increment grad_count."""
        if isinstance(theta, jax.core.Tracer):
            return self._metered_vag(theta)
        self._record_grad_host(1)
        return self._jit_raw_vag(theta)

    def grad_log_prob(self, theta: jax.Array) -> jax.Array:
        """Evaluate grad_log_prob(theta) and increment grad_count."""
        _, grad = self.value_and_grad(theta)
        return grad


class CountedTarget:
    """Wraps a Target's log_prob and grad/value_and_grad with strict evaluation counting.

    Safe under eager execution, ``jax.jit``, ``jax.vmap``, and ``jax.lax.scan``
    via ``custom_vmap`` + ``jax.experimental.io_callback(..., ordered=True)``
    so JIT compilation and batching cannot bypass or undercount evaluations.
    """

    def __init__(self, target: Target, max_evals: int | None = None) -> None:
        self.target = target
        self.max_evals = max_evals
        self.eval_count: int = 0
        self.grad_count: int = 0
        self._lock = threading.Lock()
        self._value_and_grad_fn = jax.jit(jax.value_and_grad(target.log_prob))
        self._log_prob_fn = jax.jit(target.log_prob)

        raw_log_prob = target.log_prob
        raw_val_and_grad = jax.value_and_grad(raw_log_prob)
        raw_grad = jax.grad(raw_log_prob)

        @custom_batching.custom_vmap
        def _eval_tick_n(theta: jax.Array, mult: jax.Array) -> jax.Array:
            tok = io_callback(
                self._record_eval,
                jax.ShapeDtypeStruct((), jnp.int64),
                mult,
                ordered=True,
            )
            return 0.0 * tok

        @_eval_tick_n.def_vmap
        def _eval_tick_n_vmap(
            axis_size: int, in_batched: Any, theta: jax.Array, mult: jax.Array
        ) -> tuple[jax.Array, bool]:
            if axis_size == 0:
                return jnp.zeros((0,), dtype=jnp.result_type(0.0, jnp.int64)), True
            m = mult[0] if in_batched[1] else mult
            t0 = theta[0] if in_batched[0] else theta
            tok = _eval_tick_n(t0, m * jnp.int64(axis_size))
            return jnp.broadcast_to(tok, (axis_size,)), True

        def _eval_tick(theta: jax.Array) -> jax.Array:
            return _eval_tick_n(theta, jnp.int64(1))

        @custom_batching.custom_vmap
        def _grad_tick_n(theta: jax.Array, mult: jax.Array) -> jax.Array:
            tok = io_callback(
                self._record_grad,
                jax.ShapeDtypeStruct((), jnp.int64),
                mult,
                ordered=True,
            )
            return 0.0 * tok

        @_grad_tick_n.def_vmap
        def _grad_tick_n_vmap(
            axis_size: int, in_batched: Any, theta: jax.Array, mult: jax.Array
        ) -> tuple[jax.Array, bool]:
            if axis_size == 0:
                return jnp.zeros((0,), dtype=jnp.result_type(0.0, jnp.int64)), True
            m = mult[0] if in_batched[1] else mult
            t0 = theta[0] if in_batched[0] else theta
            tok = _grad_tick_n(t0, m * jnp.int64(axis_size))
            return jnp.broadcast_to(tok, (axis_size,)), True

        def _grad_tick(theta: jax.Array) -> jax.Array:
            return _grad_tick_n(theta, jnp.int64(1))

        @jax.custom_vjp
        def _counted_lp(theta: jax.Array) -> jax.Array:
            return raw_log_prob(theta) + _eval_tick(theta)

        def _lp_fwd(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
            return raw_log_prob(theta) + _grad_tick(theta), theta

        def _lp_bwd(res: jax.Array, g: jax.Array) -> tuple[jax.Array]:
            return (g * raw_grad(res),)

        _counted_lp.defvjp(_lp_fwd, _lp_bwd)

        def _counted_vag(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
            val, grad = raw_val_and_grad(theta)
            return val + _grad_tick(theta), grad

        self._counted_lp = _counted_lp
        self._counted_vag = _counted_vag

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
            return self._counted_lp(theta)
        self._record_eval(1)
        return self._log_prob_fn(theta)

    def value_and_grad(self, theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Evaluate (log_prob, grad_log_prob) and increment grad_count."""
        if isinstance(theta, jax.core.Tracer):
            return self._counted_vag(theta)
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


# ---------------------------------------------------------------------------
# Hardened T0-T5 Tier Gates (returning structured GateResult)
# ---------------------------------------------------------------------------


def gate_t0_finite_unbiased(
    estimates: np.ndarray | list[float],
    true_val: float,
    tol_sigma: float = 3.0,
) -> GateResult:
    """T0 Gate: replicate estimates are finite and unbiased around ``true_val``."""
    est = np.asarray(estimates, dtype=np.float64)
    if est.size < 2 or not np.all(np.isfinite(est)) or not np.isfinite(true_val):
        return GateResult(False, "T0", "Non-finite or insufficient (<2) estimates.")
    mean_est = float(np.mean(est))
    se = float(np.std(est, ddof=1) / np.sqrt(est.size))
    if se < 1e-15:
        passed = bool(np.isclose(mean_est, float(true_val), atol=1e-6))
        z_score = 0.0 if passed else float("inf")
    else:
        z_score = abs(mean_est - float(true_val)) / se
        passed = bool(z_score <= tol_sigma)
    return GateResult(
        passed=passed,
        tier="T0",
        reason="" if passed else f"z_score={z_score:.3f} > tol_sigma={tol_sigma}",
        metrics={"mean": mean_est, "se": se, "z_score": float(z_score)},
    )


def gate_t1_certified_bounds(
    bounds_list: list[tuple[float, float]] | np.ndarray,
    true_vals: list[float] | np.ndarray,
) -> GateResult:
    """T1 Gate: every certified interval ``(lo, hi)`` strictly contains ``true_val``."""
    bounds = np.asarray(bounds_list, dtype=np.float64)
    truth = np.asarray(true_vals, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] == 0:
        return GateResult(False, "T1", "Invalid bounds shape.")
    if truth.shape != (bounds.shape[0],):
        return GateResult(False, "T1", "Shape mismatch between bounds and true_vals.")
    if not (np.all(np.isfinite(bounds)) and np.all(np.isfinite(truth))):
        return GateResult(False, "T1", "Non-finite bounds or true_vals.")
    lo, hi = bounds[:, 0], bounds[:, 1]
    bad_order = int(np.sum(lo > hi))
    violations = int(np.sum((lo > truth) | (truth > hi)))
    passed = bad_order == 0 and violations == 0
    return GateResult(
        passed=passed,
        tier="T1",
        reason="" if passed else f"bad_order={bad_order}, violations={violations}",
        metrics={"n_checked": int(bounds.shape[0]), "n_violations": violations},
    )


def gate_t2_exact_start_invariance(
    draws_a: np.ndarray | jax.Array,
    draws_b: np.ndarray | jax.Array,
    max_swd: float = 0.5,
    max_mean_diff: float = 0.5,
    seed: int = 0,
) -> GateResult:
    """T2 Gate: independent runs from distinct initializations agree in distribution."""
    a = np.asarray(draws_a, dtype=np.float64)
    b = np.asarray(draws_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] != b.shape[1]:
        return GateResult(False, "T2", "Invalid or mismatched draw shapes.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return GateResult(False, "T2", "Non-finite draws.")
    swd = sliced_wasserstein_distance(a, b, seed=seed)
    mean_diff = float(np.linalg.norm(np.mean(a, axis=0) - np.mean(b, axis=0)))
    passed = bool(swd <= max_swd and mean_diff <= max_mean_diff)
    return GateResult(
        passed=passed,
        tier="T2",
        reason="" if passed else f"swd={swd:.4f}, mean_diff={mean_diff:.4f}",
        metrics={"swd": swd, "mean_diff": mean_diff},
    )


def gate_t2_density_and_logz(
    draws: np.ndarray | jax.Array,
    log_weights: np.ndarray | jax.Array,
    ref_draws: np.ndarray | jax.Array,
    log_z_hat: float,
    log_z_true: float,
    max_swd: float = 1.5,
    max_log_z_err: float = 2.5,
    max_khat: float = 0.7,
    mode_centers: np.ndarray | None = None,
    true_weights: np.ndarray | None = None,
    max_tvd: float = 0.15,
    seed: int = 0,
) -> GateResult:
    """T2 Gate: validate weighted particles, log-Z accuracy, Pareto k-hat, SWD, and mode TVD."""
    d = np.asarray(draws, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    ref = np.asarray(ref_draws, dtype=np.float64)
    if d.ndim != 2 or ref.ndim != 2 or d.shape[0] != lw.shape[0] or d.shape[1] != ref.shape[1]:
        return GateResult(False, "T2", "Shape mismatch among draws, log_weights, and ref_draws.")
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(lw)) and np.all(np.isfinite(ref))):
        return GateResult(False, "T2", "Non-finite draws or log_weights.")
    if not (np.isfinite(log_z_hat) and np.isfinite(log_z_true)):
        return GateResult(False, "T2", "Non-finite log_Z.")

    log_z_err = abs(float(log_z_hat) - float(log_z_true))
    k_hat = pareto_khat(lw) if lw.size >= 20 else 0.0

    # Resample according to normalized weights for SWD/TVD
    lw_shift = lw - np.max(lw)
    w = np.exp(lw_shift)
    w /= np.sum(w)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=min(len(ref), max(len(d), 500)), replace=True, p=w)
    d_res = d[idx]

    swd = sliced_wasserstein_distance(d_res, ref, seed=seed)
    tvd = 0.0
    if mode_centers is not None and true_weights is not None:
        tvd = mode_weight_tvd(d_res, mode_centers, true_weights)

    passed = bool(
        log_z_err <= max_log_z_err
        and k_hat <= max_khat
        and swd <= max_swd
        and (mode_centers is None or tvd <= max_tvd)
    )
    return GateResult(
        passed=passed,
        tier="T2",
        reason="" if passed else f"log_z_err={log_z_err:.3f}, khat={k_hat:.3f}, swd={swd:.3f}, tvd={tvd:.3f}",
        metrics={"log_z_err": log_z_err, "k_hat": k_hat, "swd": swd, "tvd": tvd},
    )


def gate_t2_structural_bijection(
    draws_orig: np.ndarray | jax.Array,
    draws_transformed: np.ndarray | jax.Array,
    inverse_fn: Callable[[np.ndarray], np.ndarray],
    atol: float = 1e-5,
) -> GateResult:
    """T2 Gate: verify bijective round-trip consistency for transformed coordinates."""
    orig = np.asarray(draws_orig, dtype=np.float64)
    trans = np.asarray(draws_transformed, dtype=np.float64)
    if orig.size == 0 or trans.size == 0 or not (np.all(np.isfinite(orig)) and np.all(np.isfinite(trans))):
        return GateResult(False, "T2", "Empty or non-finite draws.")
    rec = np.asarray(inverse_fn(trans), dtype=np.float64)
    if rec.shape != orig.shape or not np.all(np.isfinite(rec)):
        return GateResult(False, "T2", "Inverse transform produced invalid shape or non-finite values.")
    max_err = float(np.max(np.abs(rec - orig)))
    passed = bool(max_err <= atol)
    return GateResult(
        passed=passed,
        tier="T2",
        reason="" if passed else f"max_err={max_err:.3e} > atol={atol:.3e}",
        metrics={"max_err": max_err},
    )


def gate_t2_bayessort_portfolio(
    per_model_results: list[dict[str, Any]],
    max_swd: float = 1.5,
    max_tvd: float = 0.15,
    max_log_z_err: float = 2.5,
) -> GateResult:
    """T2 Gate: Zero Silent-Failure Gate across a BayesSort mixed-regime portfolio."""
    if not per_model_results:
        return GateResult(False, "T2", "Empty portfolio results.")

    n_failed = 0
    worst_swd = 0.0
    worst_tvd = 0.0
    reasons: list[str] = []

    for r in per_model_results:
        name = str(r.get("name", "unknown"))
        swd = float(r.get("swd", float("inf")))
        tvd = r.get("tvd", None)
        lz_err = r.get("log_z_err", None)
        model_ok = bool(r.get("gate_pass", False)) and np.isfinite(swd) and swd <= max_swd

        if np.isfinite(swd):
            worst_swd = max(worst_swd, swd)
        if tvd is not None:
            tvd_f = float(tvd)
            if not np.isfinite(tvd_f) or tvd_f > max_tvd:
                model_ok = False
            else:
                worst_tvd = max(worst_tvd, tvd_f)
        if lz_err is not None:
            lz_err_f = float(lz_err)
            if not np.isfinite(lz_err_f) or lz_err_f > max_log_z_err:
                model_ok = False
        if not model_ok:
            n_failed += 1
            if lz_err is not None:
                reasons.append(f"{name}(swd={swd:.3f}, tvd={tvd}, log_z_err={lz_err_f:.3f})")
            else:
                reasons.append(f"{name}(swd={swd:.3f}, tvd={tvd})")

    passed = n_failed == 0
    return GateResult(
        passed=passed,
        tier="T2",
        reason="" if passed else f"{n_failed} model(s) failed: {', '.join(reasons[:3])}",
        metrics={
            "n_models": len(per_model_results),
            "n_failed": n_failed,
            "max_swd": worst_swd,
            "max_tvd": worst_tvd,
        },
    )


def gate_t3_tunable_stability(
    draws: np.ndarray | jax.Array,
    max_abs: float = 1e6,
) -> GateResult:
    """T3 Gate: draws are non-empty, finite, and bounded by ``max_abs``."""
    arr = np.asarray(draws, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return GateResult(False, "T3", "Empty or non-finite draws.")
    peak = float(np.max(np.abs(arr)))
    passed = bool(peak <= max_abs)
    return GateResult(
        passed=passed,
        tier="T3",
        reason="" if passed else f"max_abs={peak:.3e} > {max_abs:.3e}",
        metrics={"max_abs": peak},
    )


def gate_t4_projection_generalization(
    held_in_score: float,
    held_out_score: float,
    min_held_out: float = -1e6,
    max_gap: float | None = None,
) -> GateResult:
    """T4 Gate: held-in and held-out scores are finite with bounded generalization."""
    if not (np.isfinite(held_in_score) and np.isfinite(held_out_score)):
        return GateResult(False, "T4", "Non-finite held-in or held-out score.")
    gap = float(held_in_score) - float(held_out_score)
    passed = bool(float(held_out_score) >= min_held_out)
    if max_gap is not None and gap > max_gap:
        passed = False
    return GateResult(
        passed=passed,
        tier="T4",
        reason="" if passed else f"held_out={held_out_score:.4f}, gap={gap:.4f}",
        metrics={"held_in_score": float(held_in_score), "held_out_score": float(held_out_score), "gap": gap},
    )


def gate_t5_frequentist_coverage(
    coverages: list[float] | np.ndarray,
    lo: float = 0.85,
    hi: float = 0.98,
) -> GateResult:
    """T5 Gate: empirical coverage rates are finite and lie within ``[lo, hi]``."""
    cov = np.asarray(coverages, dtype=np.float64)
    if cov.size == 0 or not np.all(np.isfinite(cov)):
        return GateResult(False, "T5", "Empty or non-finite coverages.")
    passed = bool(np.all((cov >= lo) & (cov <= hi)))
    return GateResult(
        passed=passed,
        tier="T5",
        reason="" if passed else f"coverage out of [{lo}, {hi}]: min={np.min(cov):.3f}, max={np.max(cov):.3f}",
        metrics={"min_cov": float(np.min(cov)), "max_cov": float(np.max(cov))},
    )


__all__ = [
    "BudgetExceededError",
    "TimeoutError",
    "PhaseViolationError",
    "GateResult",
    "ExecToken",
    "CountedTarget",
    "MeteredTarget",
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
    "gate_t0_finite_unbiased",
    "gate_t1_certified_bounds",
    "gate_t2_exact_start_invariance",
    "gate_t2_density_and_logz",
    "gate_t2_structural_bijection",
    "gate_t2_bayessort_portfolio",
    "gate_t3_tunable_stability",
    "gate_t4_projection_generalization",
    "gate_t5_frequentist_coverage",
]
