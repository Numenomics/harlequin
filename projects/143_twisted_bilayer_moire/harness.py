"""[IMMUTABLE] Evaluation harness for 143_twisted_bilayer_moire (T4, Implicit Generator).

Evaluates gradient-free implicit generators under a strict <= 900 log_prob
evaluation budget on multi-wavevector Moire / optical-lattice interference
posteriors in 4D-6D containing 25 to 45 separated interference dimples.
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
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_projection_generalization,
    run_with_timeout,
)
from shared.metrics import energy_distance, mmd_rbf, sliced_wasserstein_distance  # noqa: E402
from twisted_bilayer_moire import generate_moire_samples  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS = 900
N_GENERATED_SAMPLES = 1000

HELD_IN_TARGETS = ["hex_moire_superlattice_4d", "crossed_optical_lattice_5d"]
HELD_OUT_TARGETS = ["sheared_trilayer_interference_5d", "oblique_moire_carton_6d"]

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


class MoireSuperlatticeTarget:
    """Multi-wavevector corrugated interference posterior with exact rejection draws."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "hex_moire_superlattice_4d":
            self.dim, seed_t = 4, 12601
            self.mu0 = np.array([0.25, -0.20, 0.15, -0.10])
            cov0 = np.diag([1.35**2, 1.30**2, 0.85**2, 0.65**2])
            cov0[0, 1] = cov0[1, 0] = 0.28
            self.k_vecs = np.array(
                [
                    [3.50, 1.40, -0.75, 0.0],
                    [-1.45, 3.40, 1.05, 0.0],
                ]
            )
            self.amps = np.array([1.55, 1.45])
            self.phases = np.array([0.40, -0.75])

        elif name == "crossed_optical_lattice_5d":
            self.dim, seed_t = 5, 12602
            self.mu0 = np.array([-0.20, 0.25, -0.15, 0.10, 0.0])
            cov0 = np.diag([1.30**2, 1.25**2, 0.90**2, 0.75**2, 0.60**2])
            cov0[0, 2] = cov0[2, 0] = -0.22
            self.k_vecs = np.array(
                [
                    [3.35, -2.05, 1.15, 0.0, 0.0],
                    [1.75, 3.15, -1.30, 0.85, 0.0],
                ]
            )
            self.amps = np.array([1.60, 1.45])
            self.phases = np.array([-0.55, 0.85])

        elif name == "sheared_trilayer_interference_5d":
            self.dim, seed_t = 5, 12603
            self.mu0 = np.array([0.18, 0.15, -0.20, 0.05, -0.10])
            cov0 = np.diag([1.35**2, 1.35**2, 0.85**2, 0.65**2, 0.60**2])
            cov0[0, 1] = cov0[1, 0] = -0.25
            self.k_vecs = np.array(
                [
                    [3.40, 0.90, 0.70, 0.0, 0.0],
                    [-1.10, 3.30, -0.80, 0.0, 0.0],
                    [2.10, -2.20, 1.10, 0.65, 0.0],
                ]
            )
            self.amps = np.array([1.20, 1.15, 1.00])
            self.phases = np.array([0.30, -0.60, 0.95])

        elif name == "oblique_moire_carton_6d":
            self.dim, seed_t = 6, 12604
            self.mu0 = np.array([-0.15, -0.22, 0.18, -0.10, 0.08, 0.0])
            cov0 = np.diag([1.30**2, 1.30**2, 0.90**2, 0.75**2, 0.60**2, 0.60**2])
            cov0[1, 2] = cov0[2, 1] = 0.24
            self.k_vecs = np.array(
                [
                    [3.45, 1.65, -1.05, 0.75, 0.0, 0.0],
                    [-1.85, 3.25, 1.25, -0.65, 0.0, 0.0],
                ]
            )
            self.amps = np.array([1.60, 1.50])
            self.phases = np.array([0.70, -0.45])
        else:
            raise ValueError(f"Unknown target: {name}")

        self.cov0 = cov0
        self.chol0 = np.linalg.cholesky(cov0)
        self.prec0 = np.linalg.inv(cov0)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 71)

    def _oscillation(self, x: np.ndarray) -> np.ndarray:
        angles = x @ self.k_vecs.T + self.phases[None, :]
        return np.sum(self.amps[None, :] * np.cos(angles), axis=-1)

    def _raw_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        diff = x - self.mu0[None, :]
        quad = 0.5 * np.einsum("ni,ij,nj->n", diff, self.prec0, diff)
        return -quad + self._oscillation(x)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        """Exact analytical envelope rejection sampling from N(mu0, cov0)."""
        rng = np.random.default_rng(seed)
        amp_bound = float(np.sum(np.abs(self.amps)))
        accepted: list[np.ndarray] = []
        total = 0
        while total < n:
            batch = 8000
            cand = self.mu0[None, :] + rng.standard_normal((batch, self.dim)) @ self.chol0.T
            log_acc = self._oscillation(cand) - amp_bound
            keep = cand[np.log(rng.uniform(size=batch)) < log_acc]
            if len(keep) > 0:
                accepted.append(keep)
                total += len(keep)
        return np.vstack(accepted)[:n]

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def log_result(status: str, hi: float | str, ho: float | str, gate_pass: bool, wall: float, notes: str = "") -> None:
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
                "held_in_score": f"{hi:.6f}" if isinstance(hi, float) else hi,
                "held_out_score": f"{ho:.6f}" if isinstance(ho, float) else ho,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str]) -> dict[str, float]:
    swds, eds, mmds = [], [], []
    for idx, name in enumerate(target_names):
        target = MoireSuperlatticeTarget(name, max_evals=MAX_EVALS)
        samples = np.asarray(
            generate_moire_samples(target, target.dim, n_samples=N_GENERATED_SAMPLES, seed=1260 + idx),
            dtype=np.float64,
        )
        if target.eval_count > MAX_EVALS:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS}")
        check_no_nans(samples, name=f"{name}_samples")
        if samples.shape != (N_GENERATED_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_GENERATED_SAMPLES, target.dim)}, got {samples.shape}")

        swds.append(sliced_wasserstein_distance(samples, target.ref_samples, seed=idx))
        eds.append(energy_distance(samples, target.ref_samples, seed=idx))
        mmds.append(mmd_rbf(samples, target.ref_samples, seed=idx))

    score = float(-(np.mean(swds) + 0.5 * np.mean(eds) + 2.0 * np.mean(mmds)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_ed": float(np.mean(eds)),
        "mean_mmd": float(np.mean(mmds)),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 143_twisted_bilayer_moire")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(
            gate_projection_generalization(hi["score"], ho["score"], min_held_out=-10.0)
            and wall <= MAX_WALL_SEC
        )
        summary = (
            f"hi_swd={hi['mean_swd']:.3f} hi_ed={hi['mean_ed']:.3f} hi_mmd={hi['mean_mmd']:.4f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_ed={ho['mean_ed']:.3f} ho_mmd={ho['mean_mmd']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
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
