"""[IMMUTABLE] Evaluation harness for 91_active_subspace (T2, Tractable Density).

Evaluates importance samplers on 50D-100D inverse problems with a low-rank r=4
active likelihood subspace and a prior-dominated orthogonal complement.
Hard Gate: Exact full-space normalized log_q / IS unbiasedness (zero truncation
bias from orthogonal complement), zero NaNs, wall <= 10s.
Metric: mean(ess/M) - 0.2 * mean(swd).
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

from active_subspace import fit_and_sample_active_subspace  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_IMPORTANCE_SAMPLES = 2000

HELD_IN_TARGETS = ["active_inv_50d", "active_nonlinear_60d"]
HELD_OUT_TARGETS = ["active_inv_80d", "active_inv_100d"]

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


class ActiveSubspaceTarget:
    """50D-100D inverse problem with r=4 active subspace + Gaussian prior."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.rank = 4

        if name == "active_inv_50d":
            self.dim, self.kind, seed_t = 50, "linear", 9101
            self.obs_var = np.array([0.05, 0.10, 0.20, 0.40])
            self.y_obs = np.array([1.2, -0.8, 0.6, -1.0])
        elif name == "active_nonlinear_60d":
            self.dim, self.kind, seed_t = 60, "nonlinear", 9102
            self.obs_var = np.array([0.12, 0.18, 0.25, 0.35])
            self.y_obs = np.array([1.0, -0.7, 0.8, -0.5])
        elif name == "active_inv_80d":
            self.dim, self.kind, seed_t = 80, "linear", 9103
            self.obs_var = np.array([0.04, 0.08, 0.16, 0.32])
            self.y_obs = np.array([-1.1, 0.9, -0.6, 1.2])
        elif name == "active_inv_100d":
            self.dim, self.kind, seed_t = 100, "linear", 9104
            self.obs_var = np.array([0.03, 0.07, 0.15, 0.30])
            self.y_obs = np.array([0.9, 1.1, -1.0, 0.5])
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.rank)))
        self.basis = q_mat  # (dim, 4), orthonormal columns
        self.true_log_z, self.ref_samples = self._build_ground_truth(seed=seed_t + 100)

    def _build_ground_truth(self, seed: int) -> tuple[float, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_ref = 2000
        z_perp = rng.normal(0.0, 1.0, size=(n_ref, self.dim))
        # Project out active subspace from z_perp
        z_perp = z_perp - (z_perp @ self.basis) @ self.basis.T

        if self.kind == "linear":
            post_var = 1.0 / (1.0 + 1.0 / self.obs_var)
            post_mean = post_var * (self.y_obs / self.obs_var)
            log_z = float(
                np.sum(
                    -0.5 * np.log(1.0 + 1.0 / self.obs_var)
                    - 0.5 * (self.y_obs**2) / (1.0 + self.obs_var)
                )
            )
            z_act = post_mean[None, :] + rng.normal(size=(n_ref, self.rank)) * np.sqrt(post_var)[None, :]
            samples = z_act @ self.basis.T + z_perp
            return log_z, samples

        # Nonlinear 4D active subspace: exact IS from prior N(0, I_4) with 25,000 draws
        z_prior = rng.normal(0.0, 1.0, size=(25_000, self.rank))
        ll = self._nonlinear_log_lik(z_prior)
        log_z = float(logsumexp(ll) - np.log(len(z_prior)))
        w = np.exp(ll - logsumexp(ll))
        idx = rng.choice(len(z_prior), size=n_ref, replace=True, p=w)
        samples = z_prior[idx] @ self.basis.T + z_perp
        return log_z, samples

    def _nonlinear_log_lik(self, z: np.ndarray) -> np.ndarray:
        diff1 = z - self.y_obs[None, :]
        diff2 = z[:, :2] ** 2 - 1.0
        return -0.5 * np.sum((diff1**2) / self.obs_var[None, :], axis=-1) - 0.35 * np.sum(
            diff2**2, axis=-1
        )

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def _log_prob_and_grad(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_prior = -0.5 * np.sum(arr**2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)
        grad_prior = -arr
        z = arr @ self.basis
        if self.kind == "linear":
            diff = z - self.y_obs[None, :]
            log_lik = -0.5 * np.sum((diff**2) / self.obs_var[None, :], axis=-1)
            grad_z = -diff / self.obs_var[None, :]
        else:
            diff1 = z - self.y_obs[None, :]
            log_lik = self._nonlinear_log_lik(z)
            grad_z = -diff1 / self.obs_var[None, :]
            grad_z[:, :2] -= 1.4 * (z[:, :2] ** 2 - 1.0) * z[:, :2]
        return log_prior + log_lik, grad_prior + grad_z @ self.basis.T

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        lp, _ = self._log_prob_and_grad(arr)
        return lp

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._log_prob_and_grad(arr)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = self.value_and_grad_batch(np.asarray(x, dtype=np.float64)[None, :])
        return float(lp[0]), grad[0]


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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    swds: list[float] = []
    logz_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = ActiveSubspaceTarget(name)
        samples, log_q = fit_and_sample_active_subspace(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=9100 + idx
        )
        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_IMPORTANCE_SAMPLES, target.dim)}, got {samples.shape}")
        if log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: expected ({N_IMPORTANCE_SAMPLES},), got {log_q.shape}")

        log_p = target.log_prob_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")

        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        logz_err = abs(log_z_hat - target.true_log_z)
        ess = is_ess(log_w)

        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(9150 + idx)
        res_idx = rng.choice(len(samples), size=len(samples), replace=True, p=w_norm)
        resampled = samples[res_idx]

        swd = sliced_wasserstein_distance(resampled, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(resampled, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=2.0)
        gates_ok = gates_ok and (logz_err <= 2.5)
        ess_ratios.append(ess / len(samples))
        swds.append(swd)
        logz_errs.append(logz_err)

    score = float(np.mean(ess_ratios) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_swd": float(np.mean(swds)),
        "mean_logz_err": float(np.mean(logz_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 91_active_subspace")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_ess={hi['mean_ess_ratio']:.4f} hi_swd={hi['mean_swd']:.3f} hi_lz={hi['mean_logz_err']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.4f} ho_swd={ho['mean_swd']:.3f} ho_lz={ho['mean_logz_err']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["score"]),
                float(ho["score"]),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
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
