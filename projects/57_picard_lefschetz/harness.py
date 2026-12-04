"""[IMMUTABLE] Harness for Project 57: Picard-Lefschetz Thimble Sampling (T2, Weighted Particles).

Evaluates complex-action oscillatory integral estimators Z = int exp(-S(x)) dx
against exact closed-form analytical Z_true.
Hard Gate: Unbiased complex-reweighted integral estimate (rel_err <= 0.5),
valid phase_ess in (0, 1], zero NaNs.
Metric: mean(phase_ess) - 2.0 * mean(rel_err).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from thimble_sampler import sample_thimble

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 20_000

HELD_IN_TARGETS = ["osc_gauss_2d", "fresnel_tilt_3d"]
HELD_OUT_TARGETS = ["osc_chirp_4d", "sign_problem_4d"]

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


class ComplexActionTarget:
    """Oscillatory complex-action target S(x) with exact analytical Z_true."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "osc_gauss_2d":
            self.dim = 2
            self.a = np.array([1.2, 0.9], dtype=np.float64)
            self.b = np.array([0.5, -0.4], dtype=np.float64)
            self.c = np.array([0.8, -0.6], dtype=np.float64)
        elif name == "fresnel_tilt_3d":
            self.dim = 3
            self.a = np.array([1.0, 1.3, 0.8], dtype=np.float64)
            self.b = np.array([0.6, -0.5, 0.4], dtype=np.float64)
            self.c = np.array([0.7, 0.9, -0.5], dtype=np.float64)
        elif name == "osc_chirp_4d":
            self.dim = 4
            self.a = np.array([1.1, 0.9, 1.2, 1.0], dtype=np.float64)
            self.b = np.array([0.7, -0.6, 0.5, -0.4], dtype=np.float64)
            self.c = np.array([1.0, -0.8, 0.9, -0.7], dtype=np.float64)
        elif name == "sign_problem_4d":
            self.dim = 4
            self.a = np.array([0.8, 1.0, 0.9, 1.1], dtype=np.float64)
            self.b = np.array([1.1, -0.9, 0.8, -0.7], dtype=np.float64)
            self.c = np.array([1.1, 1.0, -0.9, 0.8], dtype=np.float64)
        else:
            raise ValueError(f"Unknown target: {name}")

        # Exact complex Gaussian integral: prod_d sqrt(2*pi/(a_d + i*c_d)) * exp(-0.5 * b_d^2 / (a_d + i*c_d))
        z_c = self.a + 1j * self.c
        self.z_true: complex = complex(
            np.prod(np.sqrt(2.0 * np.pi / z_c) * np.exp(-0.5 * (self.b**2) / z_c))
        )

    def action_batch(self, x: np.ndarray) -> np.ndarray:
        """Evaluate complex action S(x) for real or complex x of shape (N, D)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.complex128))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        quad_r = 0.5 * np.sum(self.a[None, :] * (arr**2), axis=-1)
        quad_i = 0.5 * np.sum(self.c[None, :] * (arr**2), axis=-1)
        lin_i = np.sum(self.b[None, :] * arr, axis=-1)
        return quad_r + 1j * (lin_i + quad_i)

    def action_grad_batch(self, x: np.ndarray) -> np.ndarray:
        """Evaluate complex gradient dS/dx."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.complex128))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return (self.a + 1j * self.c)[None, :] * arr + 1j * self.b[None, :]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 570 + idx + seed_offset
        target = ComplexActionTarget(name)
        out = sample_thimble(target, seed=seed)

        z_hat = complex(out["Z_hat"])
        log_w = np.asarray(out["log_weights"], dtype=np.float64).ravel()
        phases = np.asarray(out["phases"], dtype=np.float64).ravel()

        check_no_nans(np.array([z_hat.real, z_hat.imag]), name=f"{name}_Z_hat")
        check_no_nans(log_w, name=f"{name}_log_weights")
        check_no_nans(phases, name=f"{name}_phases")

        if log_w.size == 0 or log_w.shape != phases.shape:
            gates_ok = False
            scores.append(-100.0)
            continue

        lw_s = log_w - np.max(log_w)
        w = np.exp(lw_s)
        w /= np.sum(w)
        phase_ess = float(np.abs(np.sum(w * np.exp(1j * phases))) ** 2 / np.sum(w**2)) / float(len(w))
        rel_err = float(abs(z_hat - target.z_true) / max(abs(target.z_true), 1e-12))

        if not (np.isfinite(phase_ess) and np.isfinite(rel_err) and 0.0 <= phase_ess <= 1.0 + 1e-9 and rel_err <= 0.5):
            gates_ok = False

        scores.append(phase_ess - 2.0 * rel_err)

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 57: Picard-Lefschetz Thimble Sampling harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def _run() -> tuple[dict, dict]:
            hi = evaluate_split(HELD_IN_TARGETS, seed_offset=0)
            ho = evaluate_split(HELD_OUT_TARGETS, seed_offset=100)
            return hi, ho

        hi, ho = run_with_timeout(_run, args.timeout)
        wall = time.perf_counter() - t0
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
