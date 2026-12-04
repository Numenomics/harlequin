"""[IMMUTABLE] Harness for Project 12: Discrete Multi-Flip MCMC (T2).

Evaluates discrete samplers on small enumerable Ising and binary spike-and-slab
targets where exact partition functions and ground-truth marginals are known.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_tunable_stability, run_with_timeout
from shared.metrics import min_ess

from discrete_kernel import run_discrete_mcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 40_000

HELD_IN_TARGETS = ["ising_chain_8d", "ising_grid_3x3"]
HELD_OUT_TARGETS = ["binary_spike_slab_10d"]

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


@dataclass
class EnumerableDiscreteTarget:
    name: str
    dim: int
    J: np.ndarray
    h: np.ndarray

    def log_prob_raw(self, x: np.ndarray) -> float:
        s = 2.0 * x - 1.0
        return float(0.5 * s @ self.J @ s + self.h @ s)

    def grad_log_prob_raw(self, x: np.ndarray) -> np.ndarray:
        s = 2.0 * x - 1.0
        return 2.0 * (self.J @ s + self.h)

    def exact_distribution(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (all_states, exact_joint_probs, exact_marginals)."""
        n_states = 1 << self.dim
        idx = np.arange(n_states, dtype=np.int64)[:, None]
        bits = ((idx >> np.arange(self.dim)) & 1).astype(np.float64)
        s = 2.0 * bits - 1.0
        lps = 0.5 * np.sum((s @ self.J) * s, axis=1) + s @ self.h
        lps -= np.max(lps)
        probs = np.exp(lps)
        probs /= np.sum(probs)
        marginals = probs @ bits
        return bits, probs, marginals


def _build_target(name: str) -> EnumerableDiscreteTarget:
    if name == "ising_chain_8d":
        d = 8
        J = np.zeros((d, d), dtype=np.float64)
        for i in range(d - 1):
            J[i, i + 1] = J[i + 1, i] = 0.45
        h = np.linspace(-0.2, 0.2, d)
        return EnumerableDiscreteTarget(name, d, J, h)
    if name == "ising_grid_3x3":
        d = 9
        J = np.zeros((d, d), dtype=np.float64)
        for r in range(3):
            for c in range(3):
                u = 3 * r + c
                if r + 1 < 3:
                    v = 3 * (r + 1) + c
                    J[u, v] = J[v, u] = 0.35
                if c + 1 < 3:
                    v = 3 * r + (c + 1)
                    J[u, v] = J[v, u] = 0.35
        h = np.array([0.1, -0.1, 0.15, -0.05, 0.0, 0.05, -0.15, 0.1, -0.1], dtype=np.float64)
        return EnumerableDiscreteTarget(name, d, J, h)
    if name == "binary_spike_slab_10d":
        d = 10
        rng = np.random.default_rng(1234)
        A = rng.normal(0.0, 0.22, size=(d, d))
        J = 0.5 * (A + A.T)
        np.fill_diagonal(J, 0.0)
        h = rng.normal(0.0, 0.25, size=(d,))
        return EnumerableDiscreteTarget(name, d, J, h)
    raise ValueError(f"Unknown target: {name}")


class DiscreteBudgetWrapper:
    def __init__(self, target: EnumerableDiscreteTarget, max_evals: int) -> None:
        self.target = target
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def log_prob(self, x: np.ndarray) -> float:
        if self.total_calls + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.target.name}': > {self.max_evals}")
        self.eval_count += 1
        return self.target.log_prob_raw(np.asarray(x, dtype=np.float64))

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        if self.total_calls + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.target.name}': > {self.max_evals}")
        self.grad_count += 1
        return self.target.grad_log_prob_raw(np.asarray(x, dtype=np.float64))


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
    ess_per_eval: list[float] = []
    tvds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt = _build_target(name)
        wrapper = DiscreteBudgetWrapper(tgt, MAX_EVALS_PER_TARGET)
        chains = np.asarray(
            run_discrete_mcmc(wrapper.log_prob, wrapper.grad_log_prob, tgt.dim, seed=idx),
            dtype=np.float64,
        )
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, tgt.dim)
        # Verify binary support {0, 1}
        if not np.all((flat == 0.0) | (flat == 1.0)):
            gates_ok = False

        _, exact_probs, exact_marg = tgt.exact_distribution()
        emp_marg = np.mean(flat, axis=0)
        marg_tvd = float(np.mean(np.abs(emp_marg - exact_marg)))

        # Joint empirical TVD on enumerable states
        powers = (1 << np.arange(tgt.dim)).astype(np.int64)
        state_ids = np.sum(flat.astype(np.int64) * powers[None, :], axis=1)
        emp_probs = np.bincount(state_ids, minlength=1 << tgt.dim).astype(np.float64) / len(state_ids)
        joint_tvd = float(0.5 * np.sum(np.abs(emp_probs - exact_probs)))

        ess = min_ess(chains)
        calls = max(wrapper.total_calls, 1)
        ess_per_eval.append(ess / calls)
        tvds.append(joint_tvd)

        gates_ok = gates_ok and gate_tunable_stability(flat)
        gates_ok = gates_ok and (marg_tvd <= 0.08) and (joint_tvd <= 0.25)

    score = float(np.mean(ess_per_eval) - 2.0 * np.mean(tvds))
    return {
        "score": score,
        "mean_ess_per_eval": float(np.mean(ess_per_eval)),
        "mean_tvd": float(np.mean(tvds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discrete Multi-Flip MCMC Harness")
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
            f"hi_ess_eval={hi['mean_ess_per_eval']:.4f} hi_tvd={hi['mean_tvd']:.4f} "
            f"ho_ess_eval={ho['mean_ess_per_eval']:.4f} ho_tvd={ho['mean_tvd']:.4f}"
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
