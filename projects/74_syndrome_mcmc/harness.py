"""[IMMUTABLE] Harness for Project 74: Syndrome MCMC (T2, MCMC Stream).

Evaluates discrete MCMC samplers on correlated binary / parity-constrained
Ising models with exact enumerable ground truth.
Hard Gate: Exact discrete detailed balance (bounded TVD on enumerable instance), zero NaNs.
Metric: min_ess_per_eval + 0.2 * mean_hamming_jump - 2.0 * tvd.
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
from shared.metrics import min_ess
from syndrome_mcmc import sample_syndrome_mcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["ising_parity_10d"]
HELD_OUT_TARGETS = ["ising_parity_12d"]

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


class EnumerableBinaryTarget:
    """Correlated binary Ising + soft-parity model on {0, 1}^D with exact 2^D ground truth."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ising_parity_10d":
            self.dim, seed_t = 10, 7401
        elif name == "ising_parity_12d":
            self.dim, seed_t = 12, 7402
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        j_raw = rng.normal(0.0, 0.35, size=(self.dim, self.dim))
        self.J = 0.5 * (j_raw + j_raw.T)
        np.fill_diagonal(self.J, 0.0)
        self.h = rng.normal(0.0, 0.3, size=(self.dim,))
        self._parity_weight = 0.6

        # Exact enumeration over all 2^D states
        n_states = 1 << self.dim
        bits = ((np.arange(n_states)[:, None] >> np.arange(self.dim)) & 1).astype(np.float64)
        lps = self._raw_log_prob_batch(bits)
        m = float(np.max(lps))
        p = np.exp(lps - m)
        self.p_true = p / np.sum(p)
        self._powers = (1 << np.arange(self.dim)).astype(np.int64)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def _validate_binary(self, arr: np.ndarray) -> None:
        if not np.all((np.abs(arr) < 1e-9) | (np.abs(arr - 1.0) < 1e-9)):
            raise ValueError(f"Non-binary input passed to '{self.name}' oracle")

    def _raw_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        # Map {0, 1} -> {-1, +1}
        s = 2.0 * x - 1.0
        quad = 0.5 * np.sum((s @ self.J) * s, axis=-1)
        lin = s @ self.h
        # Soft pairwise + 4-spin higher-order parity coupling on first 4 spins
        par2 = self._parity_weight * (s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3])
        par4 = 0.5 * (s[:, 0] * s[:, 1] * s[:, 2] * s[:, 3])
        return quad + lin + par2 + par4

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._validate_binary(arr)
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._validate_binary(arr)
        self._check_budget(1)
        self.grad_count += 1
        s = 2.0 * arr - 1.0
        p4 = float(s[0] * s[1] * s[2] * s[3])
        lp = (
            0.5 * float(s @ self.J @ s)
            + float(s @ self.h)
            + self._parity_weight * float(s[0] * s[1] + s[2] * s[3])
            + 0.5 * p4
        )
        g_s = self.J @ s + self.h
        g_s[0] += self._parity_weight * s[1] + 0.5 * s[1] * s[2] * s[3]
        g_s[1] += self._parity_weight * s[0] + 0.5 * s[0] * s[2] * s[3]
        g_s[2] += self._parity_weight * s[3] + 0.5 * s[0] * s[1] * s[3]
        g_s[3] += self._parity_weight * s[2] + 0.5 * s[0] * s[1] * s[2]
        return lp, 2.0 * g_s

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        _, g = self.value_and_grad(x)
        return g

    def empirical_tvd(self, flat_binary: np.ndarray) -> float:
        idx = (flat_binary.astype(np.int64) @ self._powers).ravel()
        counts = np.bincount(idx, minlength=len(self.p_true)).astype(np.float64)
        p_emp = counts / np.sum(counts)
        return float(0.5 * np.sum(np.abs(p_emp - self.p_true)))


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
    scores: list[float] = []
    tvds: list[float] = []
    jumps: list[float] = []
    ess_evals: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = EnumerableBinaryTarget(name)
        chains = np.asarray(sample_syndrome_mcmc(target, seed=740 + idx + seed_offset), dtype=np.float64)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")
        check_no_nans(chains, name=f"{name}_chains")

        # Verify valid binary states {0, 1} and genuine oracle-queried transitions
        if not np.all(np.isin(chains, [0.0, 1.0])):
            gates_ok = False
        n_total_draws = int(chains.shape[0] * chains.shape[1])
        if target.total_calls < max(1, n_total_draws // 2):
            gates_ok = False

        flat = chains.reshape(-1, target.dim)
        tvd = target.empirical_tvd(flat)
        ess = min_ess(chains)
        ess_per_eval = ess / max(target.total_calls, 1)
        hamming_jump = float(np.mean(np.sum(np.abs(chains[:, 1:, :] - chains[:, :-1, :]), axis=-1)))

        gates_ok = gates_ok and np.isfinite(tvd) and (tvd <= 0.40)
        scores.append(ess_per_eval + 0.2 * hamming_jump - 2.0 * tvd)
        tvds.append(tvd)
        jumps.append(hamming_jump)
        ess_evals.append(ess_per_eval)

    return {
        "score": float(np.mean(scores)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_jump": float(np.mean(jumps)),
        "mean_ess_eval": float(np.mean(ess_evals)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 74: Syndrome MCMC harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--no-log", action="store_true")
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
        notes = (
            f"{args.desc} | hi_tvd={hi['mean_tvd']:.3f} hi_jump={hi['mean_jump']:.2f} "
            f"ho_tvd={ho['mean_tvd']:.3f} ho_jump={ho['mean_jump']:.2f}"
        ).strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "crash", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in={hi['score']:.6f} held_out={ho['score']:.6f} wall={wall:.2f}s | {notes}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
