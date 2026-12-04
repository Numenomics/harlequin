"""[IMMUTABLE] Harness for Project 83: SPH Euler Flow (T3, MCMC Stream).

Evaluates particle-based transport / SPH Euler flow on ill-conditioned targets.
Hard Gate: Strictly 128 particles, <= 300 gradient steps, zero NaNs/energy
blowup, wall <= 10s.
Metric: -mean(swd + var_cal_err).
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

from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance
from sph_euler_flow import run_sph_euler_flow

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
REQUIRED_PARTICLES = 128
MAX_GRAD_STEPS = 300
MAX_EVALS_PER_TARGET = REQUIRED_PARTICLES * MAX_GRAD_STEPS

HELD_IN_TARGETS = ["ill_cond_8d", "ill_cond_12d"]
HELD_OUT_TARGETS = ["ill_cond_16d", "aniso_student_8d"]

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


class IllCondTarget:
    """Ill-conditioned Gaussian and anisotropic Student-t targets."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ill_cond_8d":
            self.dim, self.kind, seed_t = 8, "gaussian", 8301
            eigs = np.geomspace(0.05, 4.0, self.dim)
        elif name == "ill_cond_12d":
            self.dim, self.kind, seed_t = 12, "gaussian", 8302
            eigs = np.geomspace(0.04, 5.0, self.dim)
        elif name == "ill_cond_16d":
            self.dim, self.kind, seed_t = 16, "gaussian", 8303
            eigs = np.geomspace(0.03, 6.0, self.dim)
        elif name == "aniso_student_8d":
            self.dim, self.kind, seed_t = 8, "student_t", 8304
            eigs = np.geomspace(0.1, 3.0, self.dim)
            self.df = 5.0
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        self.cov = q_mat @ np.diag(eigs) @ q_mat.T
        self.prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self.chol = np.linalg.cholesky(self.cov)
        self.ref_samples = self._sample_reference(2000, seed=seed_t + 50)
        self.true_var = np.diag(self.cov) if self.kind == "gaussian" else (self.df / (self.df - 2.0)) * np.diag(self.cov)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n, self.dim)) @ self.chol.T
        if self.kind == "gaussian":
            return z
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return z / np.sqrt(chi2 / self.df)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': {self.total_calls + n} > {self.max_evals}")

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.grad_count += arr.shape[0]
        px = arr @ self.prec
        quad = np.sum(px * arr, axis=-1)
        if self.kind == "gaussian":
            return -0.5 * quad, -px
        lp = -0.5 * (self.df + self.dim) * np.log1p(quad / self.df)
        grad = -((self.df + self.dim) / (self.df + quad))[:, None] * px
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
    swds: list[float] = []
    var_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = IllCondTarget(name)
        particles = np.asarray(run_sph_euler_flow(target, target.dim, seed=8300 + idx), dtype=np.float64)
        if particles.shape != (REQUIRED_PARTICLES, target.dim):
            raise ValueError(f"{name}: expected shape ({REQUIRED_PARTICLES}, {target.dim}), got {particles.shape}")
        check_no_nans(particles, name=f"{name}_particles")
        gates_ok = gates_ok and gate_tunable_stability(particles, max_abs=1e3)

        swd = sliced_wasserstein_distance(particles, target.ref_samples, n_projections=64, seed=idx)
        est_var = np.var(particles, axis=0)
        var_cal_err = float(np.sqrt(np.mean((est_var - target.true_var) ** 2)))
        swds.append(swd)
        var_errs.append(var_cal_err)

    score = float(-np.mean(np.array(swds) + np.array(var_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_var_err": float(np.mean(var_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SPH Euler Flow Harness")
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
            f"hi_swd={hi['mean_swd']:.3f} hi_verr={hi['mean_var_err']:.3f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_verr={ho['mean_var_err']:.3f}"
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
