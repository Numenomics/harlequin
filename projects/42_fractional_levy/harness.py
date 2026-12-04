"""[IMMUTABLE] Harness for Project 42: Fractional / Levy MCMC (T2).

Evaluates MCMC samplers on heavy-tailed (student_t_10d) and multimodal
(gmm_4mode_10d) targets. Enforces exact MH detailed balance (bounded SWD and
moment error via gate_asymptotic_exact), zero NaNs, and evaluation budget.
Metric: min_ess_per_1k - 0.5 * swd.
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
from scipy.special import gammaln, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance
from shared.targets import get_target

from levy_sampler import run_levy_sampler

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["student_t_10d"]
HELD_OUT_TARGETS = ["gmm_4mode_10d"]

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


class FastTarget:
    """Fast NumPy wrapper matching shared.targets definitions and eval budget."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "student_t_10d":
            self.dim = 10
            self.nu = 2.5
            idx = np.arange(self.dim)
            cov = 0.5 ** np.abs(idx[:, None] - idx[None, :])
            self.inv_cov = np.linalg.inv(cov)
            _, logdet = np.linalg.slogdet(cov)
            self.log_norm = float(
                gammaln(0.5 * (self.nu + self.dim))
                - gammaln(0.5 * self.nu)
                - 0.5 * self.dim * np.log(self.nu * np.pi)
                - 0.5 * logdet
            )
        elif name == "gmm_4mode_10d":
            base = get_target(name)
            self.dim = base.dim
            self.centers = np.asarray(base.mode_centers, dtype=np.float64)
            self.weights = np.asarray(base.true_weights, dtype=np.float64)
            self.log_weights = np.log(self.weights)
            self.sigma = 0.6
        else:
            raise ValueError(f"Unknown target: {name}")

    def _lpg_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.name == "student_t_10d":
            inv_x = self.inv_cov @ x
            quad = float(x @ inv_x)
            denom = 1.0 + quad / self.nu
            lp = self.log_norm - 0.5 * (self.nu + self.dim) * np.log(denom)
            grad = -((self.nu + self.dim) / (self.nu * denom)) * inv_x
            return float(lp), grad
        else:
            inv_var = 1.0 / (self.sigma ** 2)
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma ** 2))
            diff = x[None, :] - self.centers
            comp_lp = -0.5 * inv_var * np.sum(diff ** 2, axis=-1) + log_norm + self.log_weights
            lp = float(logsumexp(comp_lp))
            resp = np.exp(comp_lp - lp)
            grad = np.sum(resp[:, None] * (-inv_var * diff), axis=0)
            return lp, grad

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        lp, _ = self._lpg_raw(np.asarray(x, dtype=np.float64))
        return lp

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        self.grad_count += 1
        return self._lpg_raw(np.asarray(x, dtype=np.float64))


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
    scores, ess_1k_list, swds = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = FastTarget(name, MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_levy_sampler(target, n_chains=4, n_samples=500, seed=420 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"][:2048]

        swd = sliced_wasserstein_distance(flat, ref, seed=42 + idx)
        mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=2.5, max_moment_err=2.5)
        if not ok:
            all_ok = False

        ess = min_ess(chains)
        ess_per_1k = 1000.0 * ess / max(target.eval_count, 1)
        score = ess_per_1k - 0.5 * swd

        scores.append(score)
        ess_1k_list.append(ess_per_1k)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_1k": float(np.mean(ess_1k_list)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fractional / Levy MCMC Harness")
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
            f"hi_ess1k={hi['mean_ess_1k']:.2f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess1k={ho['mean_ess_1k']:.2f} ho_swd={ho['mean_swd']:.3f}"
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
