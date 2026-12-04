"""[IMMUTABLE] Harness for Project 55: Lasserre SOS Moment Bounds (T1, Certified Audit).

Evaluates certified moment-bound interval solvers on polynomial and
exponential-family 2D-4D targets on [-1, 1]^D with known exact moments.
Hard Gate: PSD moment_matrix (min_eig >= -1e-8) + 100% certified containment
of true moments (gate_t1_certified_bounds).
Metric: -mean(upper - lower).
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
from numpy.polynomial.legendre import leggauss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from lasserre_bayes import solve_moment_bounds
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t1_certified_bounds,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 20_000

HELD_IN_TARGETS = ["tilted_poly_2d", "exp_quartic_2d"]
HELD_OUT_TARGETS = ["coupled_poly_3d", "exp_family_4d"]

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


def _exact_moments_factored(block_fn, dim: int, block_dim: int = 2, n_pts: int = 24) -> np.ndarray:
    """Compute exact moments [E[x_0..x_{D-1}], E[x_0^2..x_{D-1}^2]] via high-order GL quadrature."""
    xi, wi = leggauss(n_pts)
    if block_dim == 1:
        pts = xi[:, None]
        wt = wi
    else:
        g0, g1 = np.meshgrid(xi, xi, indexing="ij")
        pts = np.stack([g0.ravel(), g1.ravel()], axis=-1)
        wt = np.outer(wi, wi).ravel()

    n_blocks = dim // block_dim
    means = np.zeros(dim, dtype=np.float64)
    sec_moms = np.zeros(dim, dtype=np.float64)
    for b in range(n_blocks):
        lp = block_fn(pts, b)
        lp_shift = lp - np.max(lp)
        w = np.exp(lp_shift) * wt
        w /= np.sum(w)
        for j in range(block_dim):
            d = b * block_dim + j
            means[d] = float(np.sum(w * pts[:, j]))
            sec_moms[d] = float(np.sum(w * (pts[:, j] ** 2)))
    return np.concatenate([means, sec_moms])


class MomentTarget:
    """Compact [-1, 1]^D polynomial / exponential-family target with exact moments."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "tilted_poly_2d":
            self.dim = 2
            self.domain = np.tile([-1.0, 1.0], (self.dim, 1))
            self._true_moments = _exact_moments_factored(self._block_lp, 2, block_dim=2)
        elif name == "exp_quartic_2d":
            self.dim = 2
            self.domain = np.tile([-1.0, 1.0], (self.dim, 1))
            self._true_moments = _exact_moments_factored(self._block_lp, 2, block_dim=2)
        elif name == "coupled_poly_3d":
            self.dim = 3
            self.domain = np.tile([-1.0, 1.0], (self.dim, 1))
            self._true_moments = _exact_moments_factored(self._block_lp, 3, block_dim=1)
        elif name == "exp_family_4d":
            self.dim = 4
            self.domain = np.tile([-1.0, 1.0], (self.dim, 1))
            self._true_moments = _exact_moments_factored(self._block_lp, 4, block_dim=2)
        else:
            raise ValueError(f"Unknown target: {name}")

    def _block_lp(self, pts: np.ndarray, block_idx: int) -> np.ndarray:
        if self.name == "tilted_poly_2d":
            return 0.6 * pts[:, 0] - 0.5 * pts[:, 1] - 0.8 * pts[:, 0] ** 2 - 0.6 * pts[:, 1] ** 2 + 0.4 * pts[:, 0] * pts[:, 1]
        if self.name == "exp_quartic_2d":
            return -1.2 * pts[:, 0] ** 4 - 0.9 * pts[:, 1] ** 4 + 0.4 * pts[:, 0] - 0.3 * pts[:, 1]
        if self.name == "coupled_poly_3d":
            c = [0.5, -0.4, 0.3][block_idx]
            return c * pts[:, 0] - (0.7 + 0.2 * block_idx) * pts[:, 0] ** 2
        # exp_family_4d
        shift = 0.2 * (block_idx + 1)
        return -1.0 * (pts[:, 0] - shift) ** 2 - 0.8 * pts[:, 1] ** 2 + 0.35 * pts[:, 0] * pts[:, 1]

    def _raw_log_prob(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.name in ("tilted_poly_2d", "exp_quartic_2d"):
            return self._block_lp(arr, 0)
        if self.name == "coupled_poly_3d":
            return (
                self._block_lp(arr[:, 0:1], 0)
                + self._block_lp(arr[:, 1:2], 1)
                + self._block_lp(arr[:, 2:3], 2)
            )
        return self._block_lp(arr[:, 0:2], 0) + self._block_lp(arr[:, 2:4], 1)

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


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    widths: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 550 + idx + seed_offset
        target = MomentTarget(name)
        lower, upper, moment_matrix = solve_moment_bounds(target, seed=seed)

        lo = np.asarray(lower, dtype=np.float64).ravel()
        hi = np.asarray(upper, dtype=np.float64).ravel()
        M = np.asarray(moment_matrix, dtype=np.float64)
        check_no_nans(lo, name=f"{name}_lower")
        check_no_nans(hi, name=f"{name}_upper")
        check_no_nans(M, name=f"{name}_moment_matrix")

        # PSD check on symmetric moment matrix
        M_sym = 0.5 * (M + M.T)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < target.dim + 1:
            gates_ok = False
        else:
            min_eig = float(np.min(np.linalg.eigvalsh(M_sym)))
            if min_eig < -1e-8 or abs(float(M_sym[0, 0]) - 1.0) > 1e-4:
                gates_ok = False

        bounds = np.stack([lo, hi], axis=-1)
        g_res = gate_t1_certified_bounds(bounds, target._true_moments)
        gates_ok = gates_ok and g_res.passed

        widths.append(float(np.mean(hi - lo)))

    return {"score": -float(np.mean(widths)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 55: Lasserre SOS Moment Bounds harness")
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
