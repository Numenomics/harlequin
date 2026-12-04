"""[IMMUTABLE] Harness for Project 70: p-adic Ultrametric (T2, MCMC Stream).

Evaluates hierarchical mode-jumping samplers on rugged ultrametric 4-mode and
8-mode mixtures. Enforces exact detailed balance (bounded SWD), zero NaNs.
Metric: mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd.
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

from padic_sampler import sample_padic_ultrametric
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["ultrametric_4mode_6d"]
HELD_OUT_TARGETS = ["ultrametric_8mode_10d"]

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


class UltrametricMixtureTarget:
    """Hierarchical ultrametric Gaussian mixture (2x2 or 2x2x2 tree)."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ultrametric_4mode_6d":
            self.dim = 6
            self._sigma = 0.40
            # 2-level binary tree centers
            c = []
            for s1 in (-1.5, 1.5):
                for s2 in (-0.8, 0.8):
                    v = np.zeros(self.dim)
                    v[0] = s1
                    v[1] = s2
                    c.append(v)
            self._centers = np.asarray(c, dtype=np.float64)
        elif name == "ultrametric_8mode_10d":
            self.dim = 10
            self._sigma = 0.40
            c = []
            for s1 in (-1.5, 1.5):
                for s2 in (-0.8, 0.8):
                    for s3 in (-0.5, 0.5):
                        v = np.zeros(self.dim)
                        v[0], v[1], v[2] = s1, s2, s3
                        c.append(v)
            self._centers = np.asarray(c, dtype=np.float64)
        else:
            raise ValueError(f"Unknown target: {name}")

        self._weights = np.full(len(self._centers), 1.0 / len(self._centers), dtype=np.float64)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def _raw_log_prob_batch(self, arr: np.ndarray) -> np.ndarray:
        diff = arr[:, None, :] - self._centers[None, :, :]
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self._sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma**2))
        comp = np.log(self._weights)[None, :] + log_norm + sq
        m = np.max(comp, axis=-1, keepdims=True)
        return np.squeeze(m, axis=-1) + np.log(np.sum(np.exp(comp - m), axis=-1))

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
        diff = arr[None, :] - self._centers
        sq = -0.5 * np.sum(diff * diff, axis=-1) / (self._sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma**2))
        log_c = np.log(self._weights) + log_norm + sq
        m = np.max(log_c)
        w = np.exp(log_c - m)
        lp = float(m + np.log(np.sum(w)))
        w /= np.sum(w)
        g = -np.sum((w[:, None] * diff) / (self._sigma**2), axis=0)
        return lp, g

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        _, g = self.value_and_grad(x)
        return g

    def sample_reference(self, n_samples: int = 1024, seed: int = 7000) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self._weights), size=n_samples, p=self._weights)
        return self._centers[idx] + rng.normal(0.0, self._sigma, size=(n_samples, self.dim))

    def mode_switch_rate(self, chains: np.ndarray) -> float:
        c_count, n_steps, _ = chains.shape
        flat = chains.reshape(-1, self.dim)
        dists = np.linalg.norm(flat[:, None, :] - self._centers[None, :, :], axis=-1)
        modes = np.argmin(dists, axis=-1).reshape(c_count, n_steps)
        return float(np.mean(modes[:, 1:] != modes[:, :-1]))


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
    switches: list[float] = []
    tvds: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = UltrametricMixtureTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=7000 + idx)
        chains = np.asarray(sample_padic_ultrametric(target, seed=700 + idx + seed_offset), dtype=np.float64)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, target.dim)
        sw_rate = target.mode_switch_rate(chains)
        tvd = mode_weight_tvd(flat, target._centers, target._weights)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=5.0, max_moment_err=5.0)
        scores.append(sw_rate - 2.0 * tvd - 0.2 * swd)
        switches.append(sw_rate)
        tvds.append(tvd)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_switch": float(np.mean(switches)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 70: p-adic Ultrametric harness")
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
        notes = (
            f"{args.desc} | hi_sw={hi['mean_switch']:.3f} hi_tvd={hi['mean_tvd']:.3f} "
            f"ho_sw={ho['mean_switch']:.3f} ho_tvd={ho['mean_tvd']:.3f}"
        ).strip(" |")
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
