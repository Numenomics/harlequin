"""[IMMUTABLE] Harness for Project 81: Continuous Wang-Landau (T2, Weighted Particles).

Evaluates flat-histogram Wang-Landau / density-of-states samplers on deep-well
multimodal targets with exact known log_Z and mode weights.
Hard Gate: Frozen-g_hat unbiasedness on log_Z and moments, finite weights,
zero NaNs, wall <= 10s.
Metric: -mean(mode_tvd + 0.5 * err_logz).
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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from continuous_wl import run_continuous_wl
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["deep_2well_4d", "deep_4well_4d"]
HELD_OUT_TARGETS = ["deep_3well_5d", "deep_4well_6d"]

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


class DeepWellTarget:
    """Deep-well multimodal Gaussian mixture on [-L, L]^D with exact log_Z and mode weights."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.box_limit = 4.0

        if name == "deep_2well_4d":
            self.dim = 4
            c = np.zeros((2, self.dim))
            c[0, 0], c[1, 0] = -2.0, 2.0
            self.centers = c
            self.weights = np.array([0.4, 0.6])
            self.sigma = 0.45
            self.log_z_true = 1.5
        elif name == "deep_4well_4d":
            self.dim = 4
            c = np.zeros((4, self.dim))
            c[0, :2] = [-1.8, -1.8]
            c[1, :2] = [-1.8, 1.8]
            c[2, :2] = [1.8, -1.8]
            c[3, :2] = [1.8, 1.8]
            self.centers = c
            self.weights = np.array([0.2, 0.3, 0.25, 0.25])
            self.sigma = 0.45
            self.log_z_true = -0.8
        elif name == "deep_3well_5d":
            self.dim = 5
            c = np.zeros((3, self.dim))
            c[0, :2] = [-2.0, 0.0]
            c[1, :2] = [1.5, 1.5]
            c[2, :2] = [1.5, -1.5]
            self.centers = c
            self.weights = np.array([0.3, 0.35, 0.35])
            self.sigma = 0.45
            self.log_z_true = 0.5
        elif name == "deep_4well_6d":
            self.dim = 6
            c = np.zeros((4, self.dim))
            c[0, :2] = [-1.7, -1.7]
            c[1, :2] = [-1.7, 1.7]
            c[2, :2] = [1.7, -1.7]
            c[3, :2] = [1.7, 1.7]
            self.centers = c
            self.weights = np.array([0.25, 0.25, 0.25, 0.25])
            self.sigma = 0.48
            self.log_z_true = 2.1
        else:
            raise ValueError(f"Unknown target: {name}")

        self.true_mean = np.sum(self.weights[:, None] * self.centers, axis=0)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        diff = arr[:, None, :] - self.centers[None, :, :]
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma**2))
        return self.log_z_true + logsumexp(sq + log_norm + np.log(self.weights)[None, :], axis=-1)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])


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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    tvds: list[float] = []
    err_logzs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = DeepWellTarget(name)
        particles, log_w, log_z_hat = run_continuous_wl(target, target.dim, seed=8100 + idx)
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        rng = np.random.default_rng(8150 + idx)
        resamp_idx = rng.choice(len(particles), size=min(len(particles), 1000), replace=True, p=weights)
        tvd = mode_weight_tvd(particles[resamp_idx], target.centers, target.weights)
        err_logz = float(abs(log_z_hat - target.log_z_true))
        mean_err = float(np.linalg.norm(np.average(particles, axis=0, weights=weights) - target.true_mean) / np.sqrt(target.dim))

        gates_ok = gates_ok and np.isfinite(tvd) and np.isfinite(err_logz) and (mean_err < 3.0)
        tvds.append(tvd)
        err_logzs.append(err_logz)

    score = float(-np.mean(np.array(tvds) + 0.5 * np.array(err_logzs)))
    return {
        "score": score,
        "mean_tvd": float(np.mean(tvds)),
        "mean_err_logz": float(np.mean(err_logzs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Wang-Landau Harness")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_tvd={hi['mean_tvd']:.3f} hi_logz={hi['mean_err_logz']:.3f} "
            f"ho_tvd={ho['mean_tvd']:.3f} ho_logz={ho['mean_err_logz']:.3f}"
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
