"""[IMMUTABLE] Harness for Project 85: Fleming-Viot (T2, Weighted Particles).

Evaluates Fleming-Viot / parallel-chain samplers on brutally separated
multimodal targets under a matched gradient budget.
Hard Gate: Bounded mode-weight recovery & SWD, finite normalized weights,
zero NaNs, wall <= 10s.
Metric: -mean(mode_tvd + 0.5 * swd).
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

from fleming_viot import run_fleming_viot
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 40_000

HELD_IN_TARGETS = ["bimodal_sep_4d", "trimodal_sep_6d"]
HELD_OUT_TARGETS = ["bimodal_sep_6d", "quadmodal_sep_4d"]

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


class SeparatedMultimodalTarget:
    """Brutally separated multimodal Gaussian mixture with exact mode weights."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "bimodal_sep_4d":
            self.dim = 4
            c = np.zeros((2, self.dim))
            c[0, 0], c[1, 0] = -2.8, 2.8
            self.centers = c
            self.weights = np.array([0.35, 0.65])
            self.sigma = 0.45
        elif name == "trimodal_sep_6d":
            self.dim = 6
            c = np.zeros((3, self.dim))
            c[0, :2] = [-2.6, 0.0]
            c[1, :2] = [2.2, 2.2]
            c[2, :2] = [2.2, -2.2]
            self.centers = c
            self.weights = np.array([0.3, 0.4, 0.3])
            self.sigma = 0.50
        elif name == "bimodal_sep_6d":
            self.dim = 6
            c = np.zeros((2, self.dim))
            c[0, 0], c[1, 0] = -3.0, 3.0
            self.centers = c
            self.weights = np.array([0.5, 0.5])
            self.sigma = 0.48
        elif name == "quadmodal_sep_4d":
            self.dim = 4
            c = np.zeros((4, self.dim))
            c[0, :2] = [-2.4, -2.4]
            c[1, :2] = [-2.4, 2.4]
            c[2, :2] = [2.4, -2.4]
            c[3, :2] = [2.4, 2.4]
            self.centers = c
            self.weights = np.array([0.2, 0.3, 0.25, 0.25])
            self.sigma = 0.45
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_reference(2000, seed=8500 + self.dim)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.centers[idx] + rng.normal(0.0, self.sigma, size=(n, self.dim))

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.grad_count += arr.shape[0]
        diff = arr[:, None, :] - self.centers[None, :, :]
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma**2))
        log_comp = sq + log_norm + np.log(self.weights)[None, :]
        lp = logsumexp(log_comp, axis=-1)
        resp = np.exp(log_comp - lp[:, None])
        grad = -np.sum(resp[:, :, None] * diff, axis=1) / (self.sigma**2)
        return lp, grad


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
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = SeparatedMultimodalTarget(name)
        particles, log_w, log_z_hat = run_fleming_viot(target, target.dim, seed=8500 + idx)
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        rng = np.random.default_rng(8550 + idx)
        resamp_idx = rng.choice(len(particles), size=min(len(particles), 1000), replace=True, p=weights)
        resamp = particles[resamp_idx]
        tvd = mode_weight_tvd(resamp, target.centers, target.weights)
        swd = sliced_wasserstein_distance(resamp, target.ref_samples, n_projections=64, seed=idx)

        # Normalized GMMs have exact true log Z = 0.0; check unbiasedness of log_z_hat.
        gates_ok = gates_ok and (abs(float(log_z_hat)) < 0.75) and (tvd < 0.35) and (swd < 5.0)
        tvds.append(tvd)
        swds.append(swd)

    score = float(-np.mean(np.array(tvds) + 0.5 * np.array(swds)))
    return {
        "score": score,
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fleming-Viot Harness")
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
            f"hi_tvd={hi['mean_tvd']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_tvd={ho['mean_tvd']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
