"""[IMMUTABLE] Harness for Project 65: Warp Bridge (T2, Functional).

Evaluates log-evidence estimators (log_Z_hat) on analytical-evidence
held-in and held-out targets.
Hard Gate: Strictly <= 1,000 target evals, low bias across seeds, finite log_Z.
Metric: -mean(rmse_logz).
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

from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout
from warp_bridge import estimate_log_z

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 1_000
N_SEEDS = 3

HELD_IN_TARGETS = ["aniso_gaussian_8d", "gmm_2mode_6d"]
HELD_OUT_TARGETS = ["corr_gaussian_12d", "gmm_4mode_8d"]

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


class AnalyticEvidenceTarget:
    """Analytical unnormalized log-density with exact known log Z and strict <= 1,000 budget."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "aniso_gaussian_8d":
            self.dim = 8
            rng = np.random.default_rng(6501)
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            eigs = np.geomspace(0.2, 5.0, self.dim)
            self._cov = q_mat @ np.diag(eigs) @ q_mat.T
            self._prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
            self._mean = rng.uniform(-0.8, 0.8, size=self.dim)
            self._offset = 2.5
            self.log_z_true = self._offset + 0.5 * self.dim * np.log(2.0 * np.pi) + 0.5 * float(
                np.sum(np.log(eigs))
            )
            self._mode = "gaussian"
        elif name == "corr_gaussian_12d":
            self.dim = 12
            rng = np.random.default_rng(6502)
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            eigs = np.geomspace(0.15, 6.0, self.dim)
            self._cov = q_mat @ np.diag(eigs) @ q_mat.T
            self._prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
            self._mean = rng.uniform(-0.6, 0.6, size=self.dim)
            self._offset = -1.75
            self.log_z_true = self._offset + 0.5 * self.dim * np.log(2.0 * np.pi) + 0.5 * float(
                np.sum(np.log(eigs))
            )
            self._mode = "gaussian"
        elif name == "gmm_2mode_6d":
            self.dim = 6
            self._centers = np.vstack([np.full(self.dim, -1.0), np.full(self.dim, 1.0)])
            self._sigma = 0.7
            self._weights = np.array([0.4, 0.6])
            self._offset = 1.2
            self.log_z_true = self._offset
            self._mode = "gmm"
        elif name == "gmm_4mode_8d":
            self.dim = 8
            rng = np.random.default_rng(6504)
            self._centers = rng.uniform(-1.2, 1.2, size=(4, self.dim))
            self._sigma = 0.65
            self._weights = np.array([0.25, 0.25, 0.25, 0.25])
            self._offset = -0.8
            self.log_z_true = self._offset
            self._mode = "gmm"
        else:
            raise ValueError(f"Unknown target: {name}")

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': {self.total_calls + n} > {self.max_evals}")

    def _raw_log_prob_batch(self, arr: np.ndarray) -> np.ndarray:
        if self._mode == "gaussian":
            diff = arr - self._mean[None, :]
            return self._offset - 0.5 * np.sum((diff @ self._prec) * diff, axis=-1)
        diff = arr[:, None, :] - self._centers[None, :, :]
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self._sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma**2))
        comp = np.log(self._weights)[None, :] + log_norm + sq
        m = np.max(comp, axis=-1, keepdims=True)
        return self._offset + np.squeeze(m, axis=-1) + np.log(np.sum(np.exp(comp - m), axis=-1))

    def _raw_grad(self, x: np.ndarray) -> np.ndarray:
        if self._mode == "gaussian":
            return -(self._prec @ (x - self._mean))
        diff = x[None, :] - self._centers
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self._sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma**2))
        log_c = np.log(self._weights) + log_norm + sq
        m = np.max(log_c)
        w = np.exp(log_c - m)
        w /= np.sum(w)
        return -np.sum((w[:, None] * diff) / (self._sigma**2), axis=0)

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        lp = float(self._raw_log_prob_batch(arr[None, :])[0])
        g = self._raw_grad(arr)
        return lp, g

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        _, g = self.value_and_grad(x)
        return g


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
    rmses: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        ests: list[float] = []
        for s in range(N_SEEDS):
            target = AnalyticEvidenceTarget(name, max_evals=MAX_EVALS_PER_TARGET)
            log_z_hat = float(estimate_log_z(target, seed=650 + idx * 10 + s + seed_offset))
            if target.total_calls > MAX_EVALS_PER_TARGET:
                raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")
            check_no_nans(np.array([log_z_hat]), name=f"{name}_log_z")
            if not np.isfinite(log_z_hat):
                gates_ok = False
            ests.append(log_z_hat)

        true_z = AnalyticEvidenceTarget(name).log_z_true
        errs = np.asarray(ests, dtype=np.float64) - true_z
        rmse = float(np.sqrt(np.mean(errs**2)))
        bias = float(abs(np.mean(errs)))
        gates_ok = gates_ok and (bias <= 2.0) and (rmse <= 3.0)
        rmses.append(rmse)

    return {
        "score": -float(np.mean(rmses)),
        "mean_rmse": float(np.mean(rmses)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 65: Warp Bridge harness")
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
        notes = f"{args.desc} | hi_rmse={hi['mean_rmse']:.4f} ho_rmse={ho['mean_rmse']:.4f}".strip(" |")
        log_result(args.status if gate_pass else "crash", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in={hi['score']:.6f} held_out={ho['score']:.6f} wall={wall:.2f}s | {notes}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
