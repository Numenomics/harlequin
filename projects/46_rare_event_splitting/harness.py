"""[IMMUTABLE] Harness for Project 46: Rare-Event Splitting (T2).

Evaluates rare-event probability estimators P(g(theta) > c) ~ 1e-4 on
known analytical targets. Enforces unbiasedness / bounded relative error
across seeds, valid normalized weights, zero NaNs, and evaluation budget.
Metric: -mean(abs(log10(p_hat / p_true))).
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
from scipy.stats import chi2, norm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_finite_unbiased,
    run_with_timeout,
)

from tail_splitting import run_tail_splitting

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_SEEDS = 8

HELD_IN_TARGETS = ["norm_8d_tail"]
HELD_OUT_TARGETS = ["chi2_10d_tail"]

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


class RareEventTarget:
    """Analytical rare-event target with P(g(theta) > c) = 1e-4."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.p_true = 1e-4

        if name == "norm_8d_tail":
            self.dim = 8
            rng = np.random.default_rng(4601)
            v = rng.normal(size=self.dim)
            self._dir = v / np.linalg.norm(v)
            self.threshold = float(norm.isf(self.p_true))
        elif name == "chi2_10d_tail":
            self.dim = 10
            self.threshold = float(chi2.isf(self.p_true, df=self.dim))
        else:
            raise ValueError(f"Unknown target: {name}")

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        return -0.5 * np.sum(arr ** 2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)

    def score_fn(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        if self.name == "norm_8d_tail":
            return arr @ self._dir
        return np.sum(arr ** 2, axis=-1)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, held_in_score: float | str, held_out_score: float | str, gate_pass: bool, wall_sec: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(),
            "status": status,
            "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
            "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
            "gate_pass": str(gate_pass),
            "wall_sec": f"{wall_sec:.2f}",
            "notes": notes,
        })


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    log10_errs, rel_errs = [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        p_hats = []
        for s in range(N_SEEDS):
            target = RareEventTarget(name, MAX_EVALS_PER_TARGET)
            particles, log_weights, p_hat = run_tail_splitting(target, n_particles=4096, seed=460 + 10 * idx + s)
            particles = np.asarray(particles, dtype=np.float64)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            p_hat = float(p_hat)

            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_weights, name=f"{name}_log_weights")
            if not np.isfinite(p_hat) or p_hat <= 0.0:
                raise ValueError(f"Invalid p_hat={p_hat} for {name}")
            if target.eval_count > MAX_EVALS_PER_TARGET:
                raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

            w = np.exp(log_weights - logsumexp(log_weights))
            check_normalized_weights(w)

            p_hats.append(p_hat)
            log10_errs.append(abs(np.log10(p_hat / target.p_true)))
            rel_errs.append(abs(p_hat - target.p_true) / target.p_true)

        unbiased_ok = gate_finite_unbiased(p_hats, target.p_true, tol_sigma=4.0)
        if not unbiased_ok:
            all_ok = False
        if max(abs(np.log10(p / target.p_true)) for p in p_hats) > 1.5:
            all_ok = False

    return {
        "score": float(-np.mean(log10_errs)),
        "mean_log10_err": float(np.mean(log10_errs)),
        "mean_rel_err": float(np.mean(rel_errs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rare-Event Splitting Harness")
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
            f"hi_l10={hi['mean_log10_err']:.3f} hi_rel={hi['mean_rel_err']:.3f} "
            f"ho_l10={ho['mean_log10_err']:.3f} ho_rel={ho['mean_rel_err']:.3f}"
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
