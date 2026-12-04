"""[IMMUTABLE] Harness for Project 38: Implicit Wasserstein Gradient Flows (T4).

Evaluates amortized pushforward generators G_phi(z) fitted via reverse-KL /
score matching without target samples. Enforces non-degenerate covariance,
beating the naive N(0, I) prior, T4 projection generalization, and zero NaNs.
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

from implicit_wgf import fit_and_sample_wgf

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_GRAD_EVALS = 10_000
N_SAMPLES = 512

HELD_IN_TARGETS = ["correlated_gauss_10d"]
HELD_OUT_TARGETS = ["ill_cond_gauss_20d"]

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


class ScoreTarget:
    """Target exposing only score/gradient queries (no target samples)."""

    def __init__(self, name: str, max_evals: int = MAX_GRAD_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        if name == "correlated_gauss_10d":
            self.dim = 10
            rng = np.random.default_rng(3801)
            eigs = np.geomspace(0.25, 3.0, self.dim)
            self.mean = rng.uniform(-1.0, 1.0, size=self.dim)
        elif name == "ill_cond_gauss_20d":
            self.dim = 20
            rng = np.random.default_rng(3802)
            eigs = np.geomspace(0.2, 4.0, self.dim)
            self.mean = rng.uniform(-0.8, 0.8, size=self.dim)
        else:
            raise ValueError(f"Unknown target: {name}")

        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        self._cov = q_mat @ np.diag(eigs) @ q_mat.T
        self._prec = np.linalg.inv(self._cov)

    def grad_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Grad budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return -((arr - self.mean[None, :]) @ self._prec)

    def sample_reference(self, n_samples: int = 1024, seed: int = 9938) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.mean, self._cov, size=n_samples)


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
    scores, swds, var_errs = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = ScoreTarget(name, MAX_GRAD_EVALS)
        samples = np.asarray(fit_and_sample_wgf(target, target.dim, n_samples=N_SAMPLES, seed=380 + idx), dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        if samples.shape != (N_SAMPLES, target.dim):
            raise ValueError(f"Expected ({N_SAMPLES}, {target.dim}), got {samples.shape}")

        # Non-degenerate covariance check
        cov_est = np.cov(samples, rowvar=False)
        min_eig = float(np.min(np.linalg.eigvalsh(cov_est)))
        if min_eig <= 1e-4:
            all_ok = False

        ref = target.sample_reference(1024, seed=9938 + idx)
        swd = sliced_wasserstein_distance(samples, ref, seed=38 + idx)

        # Must beat naive N(0, I) prior
        rng_p = np.random.default_rng(1234 + idx)
        naive_swd = sliced_wasserstein_distance(rng_p.normal(size=(N_SAMPLES, target.dim)), ref, seed=38 + idx)
        if swd >= naive_swd:
            all_ok = False

        var_est = np.var(samples, axis=0)
        var_ref = np.var(ref, axis=0)
        var_err = float(np.mean(np.abs(var_est - var_ref) / np.maximum(var_ref, 1e-6)))

        scores.append(-(swd + 0.5 * var_err))
        swds.append(swd)
        var_errs.append(var_err)

    return {
        "score": float(np.mean(scores)),
        "mean_swd": float(np.mean(swds)),
        "mean_var_err": float(np.mean(var_errs)),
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
    parser = argparse.ArgumentParser(description="Implicit WGF Harness")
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
            f"hi_swd={hi['mean_swd']:.3f} hi_verr={hi['mean_var_err']:.3f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_verr={ho['mean_var_err']:.3f}"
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
