"""[IMMUTABLE] Harness for Project 43: DAG Interventional MCMC (T2).

Evaluates MCMC samplers on hierarchical Bayesian DAG / causal Gaussian
models with DAG adjacency exposed (`target.adj`). Enforces exact detailed
balance / bounded SWD & moment error vs exact posterior, zero NaNs, and
evaluation budget. Metric: min_ess_per_1k - 0.5 * swd.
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
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance

from dag_sampler import run_dag_sampler

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["causal_dag_8d"]
HELD_OUT_TARGETS = ["causal_dag_16d"]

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


class CausalDAGTarget:
    """Hierarchical Bayesian DAG target with exposed adjacency and exact posterior."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "causal_dag_8d":
            self.dim = 8
            seed = 4301
        elif name == "causal_dag_16d":
            self.dim = 16
            seed = 4302
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed)
        # Lower-triangular DAG adjacency (j -> i for j < i)
        self.adj = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.weights_mat = np.zeros((self.dim, self.dim), dtype=np.float64)
        for i in range(1, self.dim):
            n_parents = min(i, 2)
            parents = rng.choice(i, size=n_parents, replace=False)
            self.adj[i, parents] = 1.0
            self.weights_mat[i, parents] = rng.uniform(0.3, 0.7, size=n_parents) * rng.choice([-1.0, 1.0], size=n_parents)

        self.sigma_node = rng.uniform(0.5, 0.9, size=self.dim)
        # Observe leaf/downstream half of nodes
        self.obs_idx = np.arange(self.dim // 2, self.dim)
        self.sigma_y = 0.5

        # Generate synthetic observations from the generative DAG
        z_true = np.zeros(self.dim, dtype=np.float64)
        for i in range(self.dim):
            z_true[i] = float(self.weights_mat[i] @ z_true) + rng.normal(0.0, self.sigma_node[i])
        self.y = z_true[self.obs_idx] + rng.normal(0.0, self.sigma_y, size=len(self.obs_idx))

        # Exact Gaussian posterior precision and mean
        B = np.eye(self.dim) - self.weights_mat
        D_inv = np.diag(1.0 / (self.sigma_node ** 2))
        prior_prec = B.T @ D_inv @ B

        H = np.zeros((len(self.obs_idx), self.dim), dtype=np.float64)
        for k, idx in enumerate(self.obs_idx):
            H[k, idx] = 1.0
        lik_prec = (H.T @ H) / (self.sigma_y ** 2)

        self._post_prec = prior_prec + lik_prec
        self._post_cov = np.linalg.inv(self._post_prec)
        self._post_mean = self._post_cov @ ((H.T @ self.y) / (self.sigma_y ** 2))

    def _lpg_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        diff = x - self._post_mean
        px = self._post_prec @ diff
        lp = -0.5 * float(diff @ px)
        return lp, -px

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

    def sample_reference(self, n_samples: int = 2048, seed: int = 9943) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self._post_mean, self._post_cov, size=n_samples)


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


class _MeteredDAGOracle:
    """Strict oracle wrapper exposing only dim, adj (copy), log_prob, log_prob_and_grad, and budget."""

    def __init__(self, target: CausalDAGTarget) -> None:
        self._target = target

    @property
    def dim(self) -> int:
        return self._target.dim

    @property
    def adj(self) -> np.ndarray:
        return self._target.adj.copy()

    @property
    def eval_count(self) -> int:
        return self._target.eval_count

    @property
    def max_evals(self) -> int:
        return self._target.max_evals

    def log_prob(self, x: np.ndarray) -> float:
        return self._target.log_prob(x)

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        return self._target.log_prob_and_grad(x)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, ess_1k_list, swds = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = CausalDAGTarget(name, MAX_EVALS_PER_TARGET)
        oracle = _MeteredDAGOracle(target)
        chains = np.asarray(run_dag_sampler(oracle, n_chains=4, n_samples=500, seed=430 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C, N, {target.dim}), got {chains.shape}")
        if target.eval_count <= 0:
            raise ValueError(f"Sampler performed zero target evaluations on '{name}'")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ref = target.sample_reference(2048, seed=9943 + idx)

        swd = sliced_wasserstein_distance(flat, ref, seed=43 + idx)
        mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=2.0, max_moment_err=2.0)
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
    parser = argparse.ArgumentParser(description="DAG Interventional MCMC Harness")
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
