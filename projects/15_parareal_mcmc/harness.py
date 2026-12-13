"""[IMMUTABLE] Harness for Project 15: Parareal / Parallel-in-Time MCMC (T2).

Verifies exact trajectory coupling (max_diff < 1e-4) against a serial MALA
reference chain under identical pre-drawn noise (z_{1:T}, u_{1:T}), enforces
genuine parallel-in-time sequential-round reduction via MeteredTarget, and
scores sequential-round speedup ((T + 1) / parallel_rounds).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import custom_batching
from jax.experimental import io_callback

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import BudgetExceededError, MeteredTarget, TimeoutError, check_no_nans, run_with_timeout
from shared.targets import get_target

from parareal_mcmc import run_parareal_mala

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 100_000
T_STEPS = 500
STEP_SIZE = 0.05

HELD_IN_TARGETS = ["rosenbrock_10d", "gmm_4mode_10d"]
HELD_OUT_TARGETS = ["student_t_10d"]

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "held_in_score",
    "held_out_score",
    "gate_pass",
    "wall_sec",
    "notes",
]


class RoundTrackedTarget:
    """Wraps MeteredTarget to count both total evaluations and parallel rounds.

    A single eager call or a single jax.vmap batch over B proposals counts as
    B evaluations toward MAX_EVALS_PER_TARGET and 1 sequential parallel round.
    """

    def __init__(self, target, max_evals: int) -> None:
        self._mt = MeteredTarget(target, max_evals=max_evals)
        self.rounds = 0
        self._lock = threading.Lock()
        self._active = True

        def _tick_round() -> np.int64:
            with self._lock:
                if self._active:
                    self.rounds += 1
                return np.int64(self.rounds)

        @custom_batching.custom_vmap
        def _round_tick(theta: jax.Array) -> jax.Array:
            tok = io_callback(_tick_round, jax.ShapeDtypeStruct((), jnp.int64), ordered=True)
            return jnp.astype(tok * 0, theta.dtype)

        @_round_tick.def_vmap
        def _round_tick_vmap(axis_size, in_batched, theta):
            # One vmap batch of size B counts as ONE parallel round
            tok = io_callback(_tick_round, jax.ShapeDtypeStruct((), jnp.int64), ordered=True)
            zeros = jnp.zeros((axis_size,), dtype=theta.dtype) + jnp.astype(tok * 0, theta.dtype)
            return zeros, True

        self._round_tick = _round_tick

    def reset_rounds(self) -> None:
        with self._lock:
            self.rounds = 0

    @property
    def total_calls(self) -> int:
        return self._mt.total_calls

    def value_and_grad(self, theta: jax.Array):
        lp, g = self._mt.value_and_grad(theta)
        return lp + self._round_tick(theta), g


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def log_result(status: str, hi: float | str, ho: float | str, gate_pass: bool, wall: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": f"{hi:.6f}" if isinstance(hi, float) else hi,
                "held_out_score": f"{ho:.6f}" if isinstance(ho, float) else ho,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall:.2f}",
                "notes": notes,
            }
        )


def _serial_mala_reference(val_and_grad_fn, x0: np.ndarray, z_noise: np.ndarray, u_accept: np.ndarray, step_size: float) -> np.ndarray:
    eps = float(step_size)
    half_eps2 = 0.5 * eps * eps
    inv_2eps2 = 1.0 / (2.0 * eps * eps)

    x0_j = jnp.asarray(x0, dtype=jnp.float64)
    z_j = jnp.asarray(z_noise, dtype=jnp.float64)
    u_j = jnp.asarray(u_accept, dtype=jnp.float64)

    @jax.jit
    def _run(x_init, zs, us):
        lp0, g0 = val_and_grad_fn(x_init)

        def _step(carry, inputs):
            x, lp, g = carry
            z, u = inputs
            mean_fwd = x + half_eps2 * g
            x_prop = mean_fwd + eps * z
            lp_prop, g_prop = val_and_grad_fn(x_prop)
            mean_rev = x_prop + half_eps2 * g_prop
            log_q_fwd = -inv_2eps2 * jnp.sum((x_prop - mean_fwd) ** 2)
            log_q_rev = -inv_2eps2 * jnp.sum((x - mean_rev) ** 2)
            log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
            accept = jnp.log(u) < log_alpha
            x_next = jnp.where(accept, x_prop, x)
            lp_next = jnp.where(accept, lp_prop, lp)
            g_next = jnp.where(accept, g_prop, g)
            return (x_next, lp_next, g_next), x_next

        _, chain = jax.lax.scan(_step, (x_init, lp0, g0), (zs, us))
        return chain

    return np.asarray(_run(x0_j, z_j, u_j), dtype=np.float64)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    round_speedups: list[float] = []
    max_diffs: list[float] = []
    rounds_list: list[int] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        rng = np.random.default_rng(100 + idx)
        x0 = rng.normal(0.0, 0.5, size=(target.dim,))
        z_noise = rng.normal(0.0, 1.0, size=(T_STEPS, target.dim))
        u_accept = rng.uniform(0.0, 1.0, size=(T_STEPS,))

        # Clean unmetered JIT serial MALA reference (no asymmetric io_callback overhead)
        raw_vag = jax.value_and_grad(target.log_prob)
        ref_chain = _serial_mala_reference(raw_vag, x0, z_noise, u_accept, STEP_SIZE)

        # Metered + round-tracked Parareal candidate
        rt_cand = RoundTrackedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        cand_chain = np.asarray(
            run_parareal_mala(rt_cand.value_and_grad, x0, z_noise, u_accept, STEP_SIZE),
            dtype=np.float64,
        )
        cand_rounds = max(rt_cand.rounds, 1)

        check_no_nans(cand_chain, name=f"{name}_cand_chain")
        if cand_chain.shape != ref_chain.shape:
            gates_ok = False
            max_diff = float("inf")
        else:
            max_diff = float(np.max(np.abs(cand_chain - ref_chain)))
            # Must match serial trajectory AND genuinely reduce sequential rounds (< T_STEPS)
            gates_ok = gates_ok and (max_diff < 1e-4) and (cand_rounds < T_STEPS)

        max_diffs.append(max_diff)
        rounds_list.append(cand_rounds)
        round_speedups.append((T_STEPS + 1) / float(cand_rounds))

    return {
        "score": float(np.mean(round_speedups)),
        "mean_speedup": float(np.mean(round_speedups)),
        "mean_rounds": float(np.mean(rounds_list)),
        "max_diff": float(np.max(max_diffs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parareal MCMC Harness")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_speedup={hi['mean_speedup']:.3f}x hi_rounds={hi['mean_rounds']:.1f} hi_diff={hi['max_diff']:.2e} "
            f"ho_speedup={ho['mean_speedup']:.3f}x ho_rounds={ho['mean_rounds']:.1f} ho_diff={ho['max_diff']:.2e}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
