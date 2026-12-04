"""[IMMUTABLE] Harness for Project 18: Fixed-Point / Zero-Autodiff VI (T4).

Enforces zero autodiff calls (allow_grad=False), <= 2,000 log-density calls,
valid normalized variational density, and T4 held-in/held-out generalization.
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
from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_t4_projection_generalization,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance
from shared.targets import get_target

from fixed_point_vi import fit_bbvi

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 2_000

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


class NoGradTarget:
    """Strictly forbids autodiff calls (allow_grad=False)."""

    def __init__(self, ct: CountedTarget) -> None:
        self._ct = ct
        self.dim = ct.target.dim

    @property
    def total_calls(self) -> int:
        return self._ct.total_calls

    @property
    def grad_count(self) -> int:
        return self._ct.grad_count

    def log_prob(self, theta):
        return self._ct.log_prob(theta)

    def value_and_grad(self, theta):
        raise RuntimeError("Autodiff forbidden: allow_grad=False")

    def grad_log_prob(self, theta):
        raise RuntimeError("Autodiff forbidden: allow_grad=False")


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    moment_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        ngt = NoGradTarget(ct)

        samples, log_q, mu, sigma = fit_bbvi(ngt, target.dim, seed=idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        # Verify zero autodiff & budget
        if ngt.grad_count != 0 or ngt.total_calls > MAX_EVALS_PER_TARGET:
            gates_ok = False

        # Verify valid normalized Gaussian variational family
        if np.any(sigma <= 0.0):
            gates_ok = False
        z = (samples - mu[None, :]) / sigma[None, :]
        exact_log_q = -0.5 * np.sum(z ** 2, axis=-1) - np.sum(np.log(sigma)) - 0.5 * target.dim * np.log(2.0 * np.pi)
        if np.max(np.abs(log_q - exact_log_q)) > 1e-5:
            gates_ok = False

        swd = sliced_wasserstein_distance(samples, ref)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        swds.append(swd)
        moment_errs.append(mean_err)

    score = float(-np.mean(np.array(swds) + 0.5 * np.array(moment_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_moment_err": float(np.mean(moment_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    t4 = gate_t4_projection_generalization(float(hi["score"]), float(ho["score"]), min_held_out=-50.0)
    hi["gate_pass"] = bool(hi["gate_pass"] and t4.passed)
    ho["gate_pass"] = bool(ho["gate_pass"] and t4.passed)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed-Point / Zero-Autodiff VI Harness")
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
            f"hi_swd={hi['mean_swd']:.4f} hi_merr={hi['mean_moment_err']:.4f} "
            f"ho_swd={ho['mean_swd']:.4f} ho_merr={ho['mean_moment_err']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError, RuntimeError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
