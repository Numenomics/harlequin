"""[IMMUTABLE] Harness for Project 66: Homotopy Bifurcation (T2, Tractable Density).

Evaluates multimodal mixture discovery & density approximation on 4-8 mode
landscapes without prior knowledge of mode count.
Hard Gate: Valid normalized mixture log_q, zero NaNs, T2 bounded SWD & moment err.
Metric: mode_recall + 0.5 * mean(ess/M) - 0.2 * mean(swd).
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

from homotopy_bifurcation import fit_homotopy_mixture
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import is_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["gmm_4mode_6d", "gmm_6mode_8d"]
HELD_OUT_TARGETS = ["gmm_8mode_10d"]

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


class MultimodalLandscapeTarget:
    """Multimodal Gaussian mixture target (mode count hidden from solver)."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "gmm_4mode_6d":
            self.dim = 6
            k, seed_t, sigma = 4, 6601, 0.45
        elif name == "gmm_6mode_8d":
            self.dim = 8
            k, seed_t, sigma = 6, 6602, 0.45
        elif name == "gmm_8mode_10d":
            self.dim = 10
            k, seed_t, sigma = 8, 6603, 0.45
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        centers = []
        while len(centers) < k:
            cand = rng.uniform(-2.0, 2.0, size=self.dim)
            if all(np.linalg.norm(cand - c) > 1.8 for c in centers):
                centers.append(cand)
        self._centers = np.asarray(centers, dtype=np.float64)
        self._sigma = sigma
        self._weights = np.full(k, 1.0 / k, dtype=np.float64)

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

    def sample_reference(self, n_samples: int = 1024, seed: int = 6600) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self._weights), size=n_samples, p=self._weights)
        return self._centers[idx] + rng.normal(0.0, self._sigma, size=(n_samples, self.dim))

    def mode_recall(self, samples: np.ndarray) -> float:
        dists = np.linalg.norm(samples[:, None, :] - self._centers[None, :, :], axis=-1)
        min_d = np.min(dists, axis=0)
        thresh = 2.5 * self._sigma * np.sqrt(self.dim)
        return float(np.mean(min_d <= thresh))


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
    recalls: list[float] = []
    ess_ratios: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = MultimodalLandscapeTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=6600 + idx)
        samples, log_q = fit_homotopy_mixture(target, seed=660 + idx + seed_offset)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64).ravel()
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        log_p = target._raw_log_prob_batch(samples)
        log_w = log_p - log_q
        ess = is_ess(log_w)
        swd = sliced_wasserstein_distance(samples, ref)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        # Check normalization consistency via IS evidence estimate near 1.0
        max_lw = float(np.max(log_w))
        z_est = float(np.exp(max_lw) * np.mean(np.exp(log_w - max_lw)))
        norm_ok = np.isfinite(z_est) and (0.05 <= z_est <= 20.0)

        gates_ok = gates_ok and norm_ok and gate_asymptotic_exact(swd, mean_err, max_swd=5.0, max_moment_err=5.0)
        recalls.append(target.mode_recall(samples))
        ess_ratios.append(ess / max(len(samples), 1))
        swds.append(swd)

    score = float(np.mean(recalls) + 0.5 * np.mean(ess_ratios) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_recall": float(np.mean(recalls)),
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 66: Homotopy Bifurcation harness")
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
            f"{args.desc} | hi_rec={hi['mean_recall']:.3f} hi_ess={hi['mean_ess']:.3f} "
            f"ho_rec={ho['mean_recall']:.3f} ho_ess={ho['mean_ess']:.3f}"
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
