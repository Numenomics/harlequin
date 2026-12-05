"""[IMMUTABLE] Harness for Project 48: Optimal-Transport Ensemble Fusion (T2).

Evaluates fusion of 3 heterogeneous imperfect samplers (Laplace, diagonal VI,
short MALA) polished by exact Importance Sampling. Enforces valid normalized
importance weights, bounded SWD & moment error (gate_asymptotic_exact), and
zero NaNs. Metric: mean(ess/M) - 0.5 * mean(swd).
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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance

from ot_fusion import fuse_ensembles

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_PER_SAMPLER = 256

HELD_IN_TARGETS = ["correlated_gauss_8d"]
HELD_OUT_TARGETS = ["gmm_2mode_10d"]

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


class FusionTarget:
    """Target + 3 heterogeneous imperfect sampler ensembles (Laplace, DiagVI, short MALA)."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "correlated_gauss_8d":
            self.dim = 8
            rng = np.random.default_rng(4801)
            eigs = np.geomspace(0.2, 2.5, self.dim)
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            self._cov = q_mat @ np.diag(eigs) @ q_mat.T
            self._prec = np.linalg.inv(self._cov)
            _, self._logdet = np.linalg.slogdet(self._cov)
            self._mean = rng.uniform(-0.8, 0.8, size=self.dim)
        elif name == "gmm_2mode_10d":
            self.dim = 10
            self._centers = np.zeros((2, self.dim), dtype=np.float64)
            self._centers[0, 0] = -1.2
            self._centers[1, 0] = 1.2
            self._sigma = 0.75
        else:
            raise ValueError(f"Unknown target: {name}")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]

        if self.name == "correlated_gauss_8d":
            diff = arr - self._mean[None, :]
            quad = np.sum((diff @ self._prec) * diff, axis=-1)
            return -0.5 * (quad + self.dim * np.log(2.0 * np.pi) + self._logdet)
        else:
            inv_v = 1.0 / (self._sigma ** 2)
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma ** 2)) - np.log(2.0)
            diff = arr[:, None, :] - self._centers[None, :, :]
            comp = -0.5 * inv_v * np.sum(diff ** 2, axis=-1) + log_norm
            return logsumexp(comp, axis=-1)

    def sample_reference(self, n_samples: int = 2048, seed: int = 9948) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "correlated_gauss_8d":
            return rng.multivariate_normal(self._mean, self._cov, size=n_samples)
        comps = rng.integers(0, 2, size=n_samples)
        return self._centers[comps] + rng.normal(0.0, self._sigma, size=(n_samples, self.dim))

    def generate_imperfect_ensembles(self, n_per_sampler: int = N_PER_SAMPLER, seed: int = 480) -> list[np.ndarray]:
        """Generate 3 imperfect ensembles: Laplace, Diagonal VI, and short MALA."""
        rng = np.random.default_rng(seed)
        if self.name == "correlated_gauss_8d":
            # 1. Over-dispersed Laplace approx
            e1 = rng.multivariate_normal(self._mean + 0.15, 1.35 * self._cov, size=n_per_sampler)
            # 2. Diagonal VI approx (matches marginal precisions, underestimates variance)
            diag_std = 1.0 / np.sqrt(np.diag(self._prec))
            e2 = self._mean[None, :] + rng.normal(size=(n_per_sampler, self.dim)) * diag_std[None, :]
            # 3. Shifted / under-converged short MALA ensemble
            e3 = rng.multivariate_normal(self._mean - 0.2, 0.9 * self._cov + 0.15 * np.eye(self.dim), size=n_per_sampler)
        else:
            # 1. Mode-0 biased Laplace
            e1 = self._centers[0][None, :] + rng.normal(0.0, 0.85, size=(n_per_sampler, self.dim))
            # 2. Mode-1 biased diagonal VI
            e2 = self._centers[1][None, :] + rng.normal(0.0, 0.85, size=(n_per_sampler, self.dim))
            # 3. Broad over-dispersed short MALA
            e3 = rng.normal(0.0, 1.15, size=(n_per_sampler, self.dim))
        return [e1, e2, e3]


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
    ess_ratios, swds, logz_errs = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = FusionTarget(name, MAX_EVALS_PER_TARGET)
        ensembles = target.generate_imperfect_ensembles(N_PER_SAMPLER, seed=480 + idx)
        particles, log_weights, log_z_hat = fuse_ensembles(target, ensembles, seed=480 + idx)

        particles = np.asarray(particles, dtype=np.float64)
        log_weights = np.asarray(log_weights, dtype=np.float64)
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_weights, name=f"{name}_log_weights")
        if not np.isfinite(float(log_z_hat)):
            raise ValueError(f"Non-finite log_Z_hat: {log_z_hat}")
        if particles.ndim != 2 or particles.shape[1] != target.dim:
            raise ValueError(f"Expected (M, {target.dim}), got {particles.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        # Both normalized targets have exact log Z = 0.0; reject biased IS denominators
        logz_err = abs(float(log_z_hat))
        if logz_err > 0.25:
            all_ok = False

        log_w_norm = log_weights - logsumexp(log_weights)
        w = np.exp(log_w_norm)
        check_normalized_weights(w)

        m_total = particles.shape[0]
        ess = is_ess(log_w_norm)
        ess_ratio = ess / max(m_total, 1)

        rng = np.random.default_rng(7748 + idx)
        resamp_idx = rng.choice(m_total, size=2048, replace=True, p=w)
        post_draws = particles[resamp_idx]
        ref = target.sample_reference(2048, seed=9948 + idx)

        swd = sliced_wasserstein_distance(post_draws, ref, seed=48 + idx)
        mom_err = float(np.linalg.norm(np.mean(post_draws, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=1.5, max_moment_err=1.5)
        if not ok:
            all_ok = False

        ess_ratios.append(ess_ratio)
        swds.append(swd)
        logz_errs.append(logz_err)

    mean_ess_r = float(np.mean(ess_ratios))
    mean_swd = float(np.mean(swds))
    return {
        "score": mean_ess_r - 0.5 * mean_swd,
        "mean_ess_ratio": mean_ess_r,
        "mean_swd": mean_swd,
        "max_logz_err": float(np.max(logz_errs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="OT Ensemble Fusion Harness")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_swd={hi['mean_swd']:.3f} hi_lz={hi['max_logz_err']:.4f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_swd={ho['mean_swd']:.3f} ho_lz={ho['max_logz_err']:.4f}"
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
