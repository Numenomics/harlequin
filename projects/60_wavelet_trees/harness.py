"""[IMMUTABLE] Harness for Project 60: Wavelet Trees (T2, Tractable Density).

Evaluates gradient-free multi-scale Haar / box-tree density approximations on
2D-6D multi-scale targets on [-4, 4]^D with exact analytical log_Z_true.
Hard Gate: Non-negative normalized log_q, zero gradients (allow_grad=False),
<= 10,000 evals, zero NaNs, finite log_Z_hat.
Metric: mean(ess/M) - 0.5 * mean(|log_Z_hat - log_Z_true|).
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
from scipy.special import erf, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from shared.metrics import is_ess
from wavelet_tree import fit_wavelet_tree

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 10_000
M_IS = 2048

HELD_IN_TARGETS = ["multiscale_2d", "multiscale_3d"]
HELD_OUT_TARGETS = ["multiscale_4d", "multiscale_6d"]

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


def _trunc_gauss_integral(m: np.ndarray, s: np.ndarray, bound: float) -> float:
    hi = (bound - m) / (s * np.sqrt(2.0))
    lo = (-bound - m) / (s * np.sqrt(2.0))
    int_1d = s * np.sqrt(np.pi / 2.0) * (erf(hi) - erf(lo))
    return float(np.prod(int_1d))


class MultiScaleBoxTarget:
    """Compact [-4, 4]^D multi-scale mixture target with allow_grad=False and exact log_Z_true."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.bound = 4.0

        if name == "multiscale_2d":
            self.dim = 2
        elif name == "multiscale_3d":
            self.dim = 3
        elif name == "multiscale_4d":
            self.dim = 4
        elif name == "multiscale_6d":
            self.dim = 6
        else:
            raise ValueError(f"Unknown target: {name}")

        self.bounds = np.tile([-self.bound, self.bound], (self.dim, 1))
        self._m1 = np.full(self.dim, -0.8, dtype=np.float64)
        self._s1 = np.full(self.dim, 1.1, dtype=np.float64)
        self._m2 = np.full(self.dim, 1.0, dtype=np.float64)
        self._s2 = np.full(self.dim, 0.35, dtype=np.float64)
        self._w1 = 0.6
        self._w2 = 0.4

        z1 = self._w1 * _trunc_gauss_integral(self._m1, self._s1, self.bound)
        z2 = self._w2 * _trunc_gauss_integral(self._m2, self._s2, self.bound)
        self.log_z_true = float(np.log(z1 + z2))

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def value_and_grad(self, x: np.ndarray):
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def _raw_log_prob(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        in_box = np.all((arr >= -self.bound) & (arr <= self.bound), axis=-1)
        lp1 = np.log(self._w1) - 0.5 * np.sum(((arr - self._m1[None, :]) / self._s1[None, :]) ** 2, axis=-1)
        lp2 = np.log(self._w2) - 0.5 * np.sum(((arr - self._m2[None, :]) / self._s2[None, :]) ** 2, axis=-1)
        lp = np.logaddexp(lp1, lp2)
        return np.where(in_box, lp, -np.inf)

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])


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


def _check_box_normalized(log_q_fn, bounds: np.ndarray, seed: int) -> bool:
    """Verify q(x) integrates to ~1 on the compact box via uniform Monte Carlo."""
    rng = np.random.default_rng(seed + 777)
    n_chk = 4096
    dim = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]
    vol = float(np.prod(hi - lo))
    u = rng.uniform(lo, hi, size=(n_chk, dim))
    lq = np.asarray(log_q_fn(u), dtype=np.float64).ravel()
    if lq.shape != (n_chk,) or not np.all(np.isfinite(lq)):
        return False
    m = float(np.max(lq))
    est = float(vol * np.exp(m) * np.mean(np.exp(lq - m)))
    return bool(0.5 <= est <= 1.5)


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 600 + idx + seed_offset
        target = MultiScaleBoxTarget(name)
        fit = fit_wavelet_tree(target, seed=seed)

        if target.grad_count > 0 or target.eval_count + M_IS > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: grad={target.grad_count}, eval={target.eval_count}")

        sample_fn = fit["sample"]
        log_q_fn = fit["log_q"]
        if not _check_box_normalized(log_q_fn, target.bounds, seed):
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = np.asarray(sample_fn(M_IS, seed + 100), dtype=np.float64)
        check_no_nans(draws, name=f"{name}_draws")

        log_p = target.log_prob_batch(draws)
        log_q = np.asarray(log_q_fn(draws), dtype=np.float64).ravel()
        check_no_nans(log_p, name=f"{name}_log_p")
        check_no_nans(log_q, name=f"{name}_log_q")

        lw = log_p - log_q
        log_z_hat = float(logsumexp(lw) - np.log(M_IS))
        ess = is_ess(lw)
        log_z_err = abs(log_z_hat - target.log_z_true)

        if not (np.isfinite(log_z_hat) and np.isfinite(ess) and log_z_err <= 2.5):
            gates_ok = False

        scores.append(float(ess / M_IS) - 0.5 * float(log_z_err))

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 60: Wavelet Trees harness")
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
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
