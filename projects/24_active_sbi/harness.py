"""[IMMUTABLE] Harness for Project 24: Active Simulation-Based Inference (T5).

Evaluates sequential NPE algorithms under <= 2,000 simulator calls, enforcing
T5 TARP/SBC coverage calibration (0.80 <= cov <= 0.99) and posterior accuracy.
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
    gate_t5_frequentist_coverage,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from sbi_loop import fit_tsnpe

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_SIM_CALLS = 2_000

HELD_IN_TARGETS = ["gaussian_linear_2d", "nonlinear_slcp_2d"]
HELD_OUT_TARGETS = ["two_moons_sbi_2d"]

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


class SBITarget:
    def __init__(self, name: str) -> None:
        self.name = name
        self.theta_dim = 2
        self.prior_std = 1.5
        self.x_obs = np.array([0.8, -0.4], dtype=np.float64)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, self.prior_std, size=(n, self.theta_dim))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = theta.shape[0]
        if self.name == "gaussian_linear_2d":
            return theta + rng.normal(0.0, 0.4, size=(n, 2))
        if self.name == "nonlinear_slcp_2d":
            eps = rng.normal(0.0, 0.35, size=(n, 2))
            x0 = theta[:, 0] + 0.25 * (theta[:, 1] ** 2) + eps[:, 0]
            x1 = theta[:, 1] - 0.25 * theta[:, 0] + eps[:, 1]
            return np.stack([x0, x1], axis=1)
        if self.name == "two_moons_sbi_2d":
            eps = rng.normal(0.0, 0.35, size=(n, 2))
            x0 = np.cos(theta[:, 0]) + 0.5 * theta[:, 1] + eps[:, 0]
            x1 = np.sin(theta[:, 0]) - 0.3 * theta[:, 1] + eps[:, 1]
            return np.stack([x0, x1], axis=1)
        raise ValueError(self.name)

    def log_likelihood(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.name == "gaussian_linear_2d":
            mu = theta
            sig = 0.4
        elif self.name == "nonlinear_slcp_2d":
            mu = np.stack([theta[:, 0] + 0.25 * (theta[:, 1] ** 2), theta[:, 1] - 0.25 * theta[:, 0]], axis=1)
            sig = 0.35
        elif self.name == "two_moons_sbi_2d":
            mu = np.stack([np.cos(theta[:, 0]) + 0.5 * theta[:, 1], np.sin(theta[:, 0]) - 0.3 * theta[:, 1]], axis=1)
            sig = 0.35
        else:
            raise ValueError(self.name)
        return -0.5 * np.sum(((x[None, :] - mu) / sig) ** 2, axis=1)

    def reference_posterior(self, n_ref: int = 1000) -> np.ndarray:
        rng = np.random.default_rng(7777)
        th = self.sample_prior(30000, rng)
        lw = self.log_likelihood(th, self.x_obs)
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
        idx = rng.choice(len(th), size=n_ref, replace=True, p=w)
        return th[idx]


class BudgetedSimulator:
    def __init__(self, target: SBITarget, max_calls: int) -> None:
        self.target = target
        self.max_calls = max_calls
        self.calls = 0

    def __call__(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(theta.shape[0])
        if self.calls + n > self.max_calls:
            raise BudgetExceededError(f"Simulator budget exceeded for '{self.target.name}': {self.calls + n} > {self.max_calls}")
        self.calls += n
        return self.target.simulate(theta, rng)


def _compute_tarp_coverage(target: SBITarget, estimator, seed: int, n_cal: int = 120, n_post: int = 200) -> float:
    rng = np.random.default_rng(seed + 5000)
    th_true = target.sample_prior(n_cal, rng)
    x_cal = target.simulate(th_true, rng)
    in_90 = 0
    for i in range(n_cal):
        post_i = estimator(x_cal[i], n_post, rng)
        u = rng.normal(size=(target.theta_dim,))
        u /= np.linalg.norm(u)
        rank = float(np.mean((post_i @ u) < float(th_true[i] @ u)))
        if 0.05 <= rank <= 0.95:
            in_90 += 1
    return float(in_90 / n_cal)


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
    mean_errs: list[float] = []
    covs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt = SBITarget(name)
        sim = BudgetedSimulator(tgt, MAX_SIM_CALLS)
        ref = tgt.reference_posterior()

        samples, log_q, estimator = fit_tsnpe(sim, tgt.sample_prior, tgt.x_obs, tgt.theta_dim, max_calls=MAX_SIM_CALLS, seed=idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        cov = _compute_tarp_coverage(tgt, estimator, seed=idx)
        cov_gate = gate_t5_frequentist_coverage([cov], lo=0.80, hi=0.99)
        gates_ok = gates_ok and cov_gate.passed and (sim.calls <= MAX_SIM_CALLS)

        swd = sliced_wasserstein_distance(samples, ref)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(tgt.theta_dim))
        swds.append(swd)
        mean_errs.append(mean_err)
        covs.append(cov)

    score = float(-np.mean(np.array(swds) + 0.5 * np.array(mean_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_err": float(np.mean(mean_errs)),
        "mean_cov": float(np.mean(covs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Active SBI Harness")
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
            f"hi_swd={hi['mean_swd']:.4f} hi_cov={hi['mean_cov']:.3f} "
            f"ho_swd={ho['mean_swd']:.4f} ho_cov={ho['mean_cov']:.3f}"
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
