"""[IMMUTABLE] Harness for Project 44: Particle Belief Propagation (T4).

Evaluates graphical-model inference (mean-field baseline vs particle BP)
on chain and 2D grid pairwise MRFs with exposed factor graph potentials.
Enforces non-degenerate draws, finite moments, T4 generalization, zero NaNs.
Metric: -mean(swd + 0.5 * marginal_err).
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
    gate_t4_projection_generalization,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from particle_bp import run_particle_bp

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0

HELD_IN_TARGETS = ["chain_mrf_8d"]
HELD_OUT_TARGETS = ["grid_mrf_3x3"]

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


class PairwiseMRFTarget:
    """Pairwise Gaussian MRF with exposed graph edges and factor potentials."""

    def __init__(self, name: str) -> None:
        self.name = name
        if name == "chain_mrf_8d":
            self.dim = 8
            self.edges = [(i, i + 1) for i in range(self.dim - 1)]
            seed = 4401
            coupling_scale = 0.45
        elif name == "grid_mrf_3x3":
            self.dim = 9
            self.edges = []
            for r in range(3):
                for c in range(3):
                    idx = 3 * r + c
                    if c + 1 < 3:
                        self.edges.append((idx, idx + 1))
                    if r + 1 < 3:
                        self.edges.append((idx, idx + 3))
            seed = 4402
            coupling_scale = 0.35
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed)
        self.node_prec = rng.uniform(1.5, 2.5, size=self.dim)
        self.h = rng.uniform(-1.0, 1.0, size=self.dim)
        self.J = np.zeros((self.dim, self.dim), dtype=np.float64)
        for i, j in self.edges:
            w = float(rng.uniform(0.5, 1.0) * coupling_scale * rng.choice([-1.0, 1.0]))
            self.J[i, j] = w
            self.J[j, i] = w

        self._prec = np.diag(self.node_prec) - self.J
        self._cov = np.linalg.inv(self._prec)
        self._mean = self._cov @ self.h

    def log_prob(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(-0.5 * (x @ self._prec @ x) + self.h @ x)

    def sample_reference(self, n_samples: int = 2048, seed: int = 9944) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self._mean, self._cov, size=n_samples)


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
    scores, swds, marg_errs = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = PairwiseMRFTarget(name)
        chains = np.asarray(run_particle_bp(target, n_chains=4, n_samples=500, seed=440 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C, N, {target.dim}), got {chains.shape}")

        flat = chains.reshape(-1, target.dim)
        if np.max(np.abs(flat)) > 1e4:
            all_ok = False
        cov_est = np.cov(flat, rowvar=False)
        if float(np.min(np.linalg.eigvalsh(cov_est))) <= 1e-4:
            all_ok = False

        ref = target.sample_reference(2048, seed=9944 + idx)
        swd = sliced_wasserstein_distance(flat, ref, seed=44 + idx)

        mean_err = float(np.mean(np.abs(np.mean(flat, axis=0) - np.mean(ref, axis=0))))
        std_err = float(np.mean(np.abs(np.std(flat, axis=0) - np.std(ref, axis=0))))
        marginal_err = 0.5 * (mean_err + std_err)

        scores.append(-(swd + 0.5 * marginal_err))
        swds.append(swd)
        marg_errs.append(marginal_err)

    return {
        "score": float(np.mean(scores)),
        "mean_swd": float(np.mean(swds)),
        "mean_marg_err": float(np.mean(marg_errs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    t4_res = gate_t4_projection_generalization(float(hi["score"]), float(ho["score"]), min_held_out=-10.0)
    hi["gate_pass"] = bool(hi["gate_pass"] and t4_res.passed)
    ho["gate_pass"] = bool(ho["gate_pass"] and t4_res.passed)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Particle BP Harness")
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
            f"hi_swd={hi['mean_swd']:.3f} hi_merr={hi['mean_marg_err']:.3f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_merr={ho['mean_marg_err']:.3f}"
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
