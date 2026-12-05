"""[IMMUTABLE] Harness for Project 73: Eikonal Ray (T2, MCMC Stream).

Evaluates HMC / piecewise-smooth ray-reflection samplers on sharp-interface
targets (Laplace, sharp ridge, rotated Laplace).
Hard Gate: Exact involution / MH detailed balance (bounded SWD), zero NaNs.
Metric: mean(min_ess_per_1k) - 0.5 * mean(swd).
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

from eikonal_ray import sample_eikonal_ray
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["laplace_aniso_8d", "sharp_ridge_6d"]
HELD_OUT_TARGETS = ["laplace_rotated_12d"]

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


class SharpInterfaceTarget:
    """Piecewise-smooth / sharp-interface target with exact reference draws."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "laplace_aniso_8d":
            self.dim = 8
            self._kind = "laplace"
            self._scales = np.geomspace(0.4, 2.5, self.dim)
            self._rot = np.eye(self.dim)
        elif name == "sharp_ridge_6d":
            self.dim = 6
            self._kind = "ridge"
            self._scales = np.ones(self.dim)
            self._rot = np.eye(self.dim)
        elif name == "laplace_rotated_12d":
            self.dim = 12
            self._kind = "laplace"
            rng = np.random.default_rng(7303)
            self._rot, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            self._scales = np.geomspace(0.35, 2.8, self.dim)
        else:
            raise ValueError(f"Unknown target: {name}")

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
        if self._kind == "laplace":
            u = self._rot.T @ arr
            lp = -float(np.sum(np.abs(u) / self._scales))
            g_u = -np.sign(u) / self._scales
            return lp, self._rot @ g_u
        # sharp_ridge_6d: |x0 - x1^2| / 0.25 + 0.5 * sum(x_i^2)
        diff = arr[0] - arr[1] ** 2
        s_diff = np.sign(diff)
        lp = -abs(diff) / 0.25 - 0.5 * float(np.sum(arr[1:] ** 2) + 0.25 * arr[0] ** 2)
        g = np.zeros(self.dim, dtype=np.float64)
        g[0] = -s_diff / 0.25 - 0.25 * arr[0]
        g[1] = (2.0 * arr[1] * s_diff) / 0.25 - arr[1]
        g[2:] = -arr[2:]
        return lp, g

    def log_prob(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.eval_count += 1
        if self._kind == "laplace":
            u = self._rot.T @ arr
            return -float(np.sum(np.abs(u) / self._scales))
        diff = arr[0] - arr[1] ** 2
        return -abs(diff) / 0.25 - 0.5 * float(np.sum(arr[1:] ** 2) + 0.25 * arr[0] ** 2)

    def sample_reference(self, n_samples: int = 1024, seed: int = 7300) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self._kind == "laplace":
            u = rng.laplace(loc=0.0, scale=self._scales[None, :], size=(n_samples, self.dim))
            return u @ self._rot.T
        # sharp_ridge_6d: exact via x0 | x1 ~ Laplace + Gaussian tilt? Use fast long-run MH/IS on 2D (x0, x1) + N(0,1)
        x = np.zeros((n_samples, self.dim), dtype=np.float64)
        x[:, 2:] = rng.normal(size=(n_samples, self.dim - 2))
        # Importance-resample (x0, x1) from wide Gaussian
        n_prop = 20_000
        x1 = rng.normal(0.0, 1.2, size=n_prop)
        x0 = x1**2 + rng.laplace(0.0, 0.25, size=n_prop)
        # log target(x0, x1) - log prop(x0, x1) = -0.25*0.5*x0^2 - 0.5*x1^2 - (-0.5*x1^2 / 1.44)
        lw = -0.125 * (x0**2) - 0.5 * (x1**2) + 0.5 * (x1**2) / 1.44
        w = np.exp(lw - np.max(lw))
        w /= np.sum(w)
        idx = rng.choice(n_prop, size=n_samples, p=w, replace=True)
        x[:, 0] = x0[idx]
        x[:, 1] = x1[idx]
        return x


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
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = SharpInterfaceTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=7300 + idx)
        chains = np.asarray(sample_eikonal_ray(target, seed=730 + idx + seed_offset), dtype=np.float64)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=0.5, max_moment_err=0.25)
        calls = max(target.total_calls, 1)
        ess_per_1k.append(ess / calls * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 73: Eikonal Ray harness")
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
            f"{args.desc} | hi_ess1k={hi['mean_ess_per_1k']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess1k={ho['mean_ess_per_1k']:.3f} ho_swd={ho['mean_swd']:.4f}"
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
