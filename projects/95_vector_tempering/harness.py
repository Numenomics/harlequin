"""[IMMUTABLE] Evaluation harness for 95_vector_tempering (T2, Weighted Particles).

Evaluates scalar vs vector-temperature SMC on outlier-contaminated /
conflicting-likelihood regression posteriors.
Hard Gate: Unbiased log_Z across seeds, strictly reaches beta = 1, finite
normalized weights, zero NaNs, wall <= 10s.
Metric: mean(ess/M) - 0.5 * std(log_Z) - 0.2 * swd.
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

from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance  # noqa: E402
from vector_tempering import run_vector_tempering  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 120_000
N_PARTICLES = 256
N_SEEDS = 3

HELD_IN_TARGETS = ["outlier_reg_2d", "outlier_reg_4d"]
HELD_OUT_TARGETS = ["outlier_reg_6d"]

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


class OutlierRegressionTarget:
    """Linear regression with outlier-contaminated / conflicting likelihoods."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "outlier_reg_2d":
            self.dim, self.n_data, n_out, seed_t = 2, 20, 3, 9501
        elif name == "outlier_reg_4d":
            self.dim, self.n_data, n_out, seed_t = 4, 24, 4, 9502
        elif name == "outlier_reg_6d":
            self.dim, self.n_data, n_out, seed_t = 6, 30, 5, 9503
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        self.x_design = rng.normal(0.0, 1.0, size=(self.n_data, self.dim))
        self.w_true = rng.normal(0.0, 0.8, size=self.dim)
        self.noise_std = 0.5
        self.y_obs = self.x_design @ self.w_true + rng.normal(0.0, self.noise_std, size=self.n_data)
        # Inject conflicting outliers
        self.y_obs[:n_out] += rng.choice([-4.5, 4.5], size=n_out)
        self.prior_std = 1.5
        self.true_log_z, self.ref_samples = self._build_reference(seed=seed_t + 50)

    def _build_reference(self, seed: int) -> tuple[float, np.ndarray]:
        rng = np.random.default_rng(seed)
        draws = rng.normal(0.0, self.prior_std, size=(40_000, self.dim))
        ll = np.sum(self._raw_log_lik_per_datum(draws), axis=-1)
        log_z = float(logsumexp(ll) - np.log(len(draws)))
        w = np.exp(ll - logsumexp(ll))
        idx = rng.choice(len(draws), size=1500, replace=True, p=w)
        return log_z, draws[idx]

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, self.prior_std, size=(n, self.dim))

    def log_prior_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return (
            -0.5 * np.sum((arr / self.prior_std) ** 2, axis=-1)
            - 0.5 * self.dim * np.log(2.0 * np.pi * (self.prior_std**2))
        )

    def _raw_log_lik_per_datum(self, arr: np.ndarray) -> np.ndarray:
        pred = arr @ self.x_design.T  # (B, N)
        resid = pred - self.y_obs[None, :]
        return -0.5 * (resid / self.noise_std) ** 2 - np.log(np.sqrt(2.0 * np.pi) * self.noise_std)

    def log_lik_per_datum_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        return self._raw_log_lik_per_datum(arr)

    def tempered_log_prob_and_grad(
        self, x: np.ndarray, beta: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        b = np.asarray(beta, dtype=np.float64)
        if np.any(b < -1e-12) or np.any(b > 1.0 + 1e-12):
            raise ValueError(f"Temperature beta out of [0, 1]: min={b.min()}, max={b.max()}")
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]

        lp0 = self.log_prior_batch(arr)
        g0 = -arr / (self.prior_std**2)

        pred = arr @ self.x_design.T  # (B, N)
        resid = pred - self.y_obs[None, :]
        ll_n = -0.5 * (resid / self.noise_std) ** 2 - np.log(np.sqrt(2.0 * np.pi) * self.noise_std)
        if b.ndim == 0:
            ll = float(b) * np.sum(ll_n, axis=-1)
            g_lik = -(float(b) / (self.noise_std**2)) * (resid @ self.x_design)
        else:
            ll = ll_n @ b
            g_lik = -((resid * b[None, :]) / (self.noise_std**2)) @ self.x_design
        return lp0 + ll, g0 + g_lik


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
    std_logzs: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        log_zs = []
        target_ess = []
        target_swd = []
        for s in range(N_SEEDS):
            target = OutlierRegressionTarget(name)
            out = run_vector_tempering(target, target.dim, n_particles=N_PARTICLES, seed=9500 + t_idx * 10 + s)
            particles = np.asarray(out["particles"], dtype=np.float64)
            log_w = np.asarray(out["log_weights"], dtype=np.float64)
            log_z = float(out["log_Z"])
            final_beta = np.asarray(out["final_beta"], dtype=np.float64)

            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if not np.isfinite(log_z):
                raise ValueError(f"{name}: non-finite log_Z")
            if not np.allclose(final_beta, 1.0, atol=1e-9):
                raise ValueError(f"{name}: final_beta must strictly reach 1.0, got {final_beta}")

            w_norm = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(w_norm)
            ess = is_ess(log_w)
            target_ess.append(ess / len(particles))
            log_zs.append(log_z)

            rng = np.random.default_rng(9550 + t_idx * 10 + s)
            idx = rng.choice(len(particles), size=len(particles), replace=True, p=w_norm)
            resampled = particles[idx]
            swd = sliced_wasserstein_distance(resampled, target.ref_samples, n_projections=64, seed=s)
            mean_err = float(
                np.linalg.norm(np.mean(resampled, axis=0) - np.mean(target.ref_samples, axis=0))
                / np.sqrt(target.dim)
            )
            gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=1.5, max_moment_err=0.8)
            target_swd.append(swd)

        z_bias = abs(float(np.mean(log_zs)) - target.true_log_z)
        z_std = float(np.std(log_zs))
        gates_ok = gates_ok and (z_bias <= max(1.0, 3.0 * z_std + 0.3))
        ess_ratios.append(float(np.mean(target_ess)))
        std_logzs.append(z_std)
        swds.append(float(np.mean(target_swd)))

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(std_logzs) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_std_logz": float(np.mean(std_logzs)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 95_vector_tempering")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_zstd={hi['mean_std_logz']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_zstd={ho['mean_std_logz']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
