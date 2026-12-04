"""[IMMUTABLE] Harness for Project 72: LLL Lattice Sampler (T2, MCMC Stream).

Evaluates samplers on periodic / skewed-lattice multimodal posteriors using
wrapped periodic observables.
Hard Gate: Exact invariance on periodic/wrapped observables, zero NaNs.
Metric: min_ess_wrapped_per_1k - 0.5 * swd_wrapped.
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

from lll_sampler import sample_lll_lattice
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["skewed_lattice_6d"]
HELD_OUT_TARGETS = ["skewed_lattice_10d"]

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


class SkewedLatticeTarget:
    """Periodic / skewed-lattice multimodal target on R^D."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "skewed_lattice_6d":
            self.dim, seed_t = 6, 7201
        elif name == "skewed_lattice_10d":
            self.dim, seed_t = 10, 7202
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        # Unimodular-like skewed basis matrix B (upper-triangular shear + orthogonal)
        b_mat = np.eye(self.dim)
        for i in range(self.dim - 1):
            b_mat[i, i + 1] = 1.2
        self.B = b_mat
        self.B_inv = np.linalg.inv(b_mat)
        self._sigma = 0.65
        self._outer_r = 3.0
        self._shift = rng.uniform(-0.2, 0.2, size=self.dim)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        u = self.B_inv @ (arr - self._shift)
        s = np.sin(np.pi * u)
        c = np.cos(np.pi * u)
        lp = -0.5 * float(np.sum(s * s)) / (self._sigma**2) - 0.5 * float(np.sum(u * u)) / (self._outer_r**2)
        grad_u = -(np.pi * s * c) / (self._sigma**2) - u / (self._outer_r**2)
        g = self.B_inv.T @ grad_u
        return lp, g

    def log_prob(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.eval_count += 1
        u = self.B_inv @ (arr - self._shift)
        s = np.sin(np.pi * u)
        return -0.5 * float(np.sum(s * s)) / (self._sigma**2) - 0.5 * float(np.sum(u * u)) / (self._outer_r**2)

    def wrapped_observables(self, x: np.ndarray) -> np.ndarray:
        """Map x -> [cos(2*pi * u), sin(2*pi * u)] in R^(2D), periodic on lattice B."""
        u = (x - self._shift) @ self.B_inv.T
        return np.concatenate([np.cos(2.0 * np.pi * u), np.sin(2.0 * np.pi * u)], axis=-1)

    def sample_wrapped_reference(self, n_samples: int = 1024, seed: int = 7200) -> np.ndarray:
        """High-budget reference in u-coordinates mapped to wrapped observables."""
        rng = np.random.default_rng(seed)
        # In u-coordinates, coordinates are independent! Sample via fast 1D grid/rejection
        u = np.zeros((n_samples, self.dim), dtype=np.float64)
        for d in range(self.dim):
            grid = np.linspace(-8.0, 8.0, 4000)
            lp = -0.5 * (np.sin(np.pi * grid) ** 2) / (self._sigma**2) - 0.5 * (grid**2) / (self._outer_r**2)
            p = np.exp(lp - np.max(lp))
            p /= np.sum(p)
            u[:, d] = rng.choice(grid, size=n_samples, p=p)
        x = u @ self.B.T + self._shift
        return self.wrapped_observables(x)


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
    ess_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = SkewedLatticeTarget(name)
        wrapped_ref = target.sample_wrapped_reference(n_samples=1024, seed=7200 + idx)
        chains = np.asarray(sample_lll_lattice(target, seed=720 + idx + seed_offset), dtype=np.float64)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")
        check_no_nans(chains, name=f"{name}_chains")

        c_cnt, n_steps, _ = chains.shape
        wrapped_flat = target.wrapped_observables(chains.reshape(-1, target.dim))
        wrapped_chains = wrapped_flat.reshape(c_cnt, n_steps, 2 * target.dim)

        ess = min_ess(wrapped_chains)
        swd = sliced_wasserstein_distance(wrapped_flat, wrapped_ref)
        mean_err = float(
            np.linalg.norm(np.mean(wrapped_flat, axis=0) - np.mean(wrapped_ref, axis=0)) / np.sqrt(2 * target.dim)
        )

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=3.0)
        calls = max(target.total_calls, 1)
        e1k = ess / calls * 1000.0
        scores.append(e1k - 0.5 * swd)
        ess_1k.append(e1k)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess1k": float(np.mean(ess_1k)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 72: LLL Lattice harness")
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
            f"{args.desc} | hi_ess1k={hi['mean_ess1k']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess1k={ho['mean_ess1k']:.3f} ho_swd={ho['mean_swd']:.4f}"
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
