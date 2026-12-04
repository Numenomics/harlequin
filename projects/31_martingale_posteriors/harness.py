"""[IMMUTABLE] Harness for Project 31: Martingale Posteriors (T5).

Evaluates predictive-resampling martingale posterior generators on Gaussian
location and Bayesian linear regression tasks. Enforces martingale mean-
invariance, frequentist coverage calibration (T5), zero NaNs, and SWD/mean_err.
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
    gate_frequentist_coverage,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from martingale_update import sample_martingale_posterior

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
N_DATASETS = 24
N_DRAWS = 256

HELD_IN_TARGETS = ["gaussian_loc_4d"]
HELD_OUT_TARGETS = ["bayesian_linreg_6d"]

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


def _generate_task(name: str, dataset_idx: int) -> dict:
    rng = np.random.default_rng(3100 + 100 * (0 if name == "gaussian_loc_4d" else 1) + dataset_idx)
    if name == "gaussian_loc_4d":
        dim = 4
        n_obs = 40
        theta_true = rng.normal(0.0, 1.0, size=dim)
        sigma_obs = 1.0
        sigma_0 = 2.0
        y_obs = theta_true[None, :] + rng.normal(0.0, sigma_obs, size=(n_obs, dim))
        # Exact conjugate posterior
        post_var = 1.0 / (n_obs / (sigma_obs ** 2) + 1.0 / (sigma_0 ** 2))
        post_mean = post_var * (np.sum(y_obs, axis=0) / (sigma_obs ** 2))
        post_cov = post_var * np.eye(dim)
        return {
            "kind": "gaussian_loc",
            "dim": dim,
            "data": y_obs,
            "theta_true": theta_true,
            "post_mean": post_mean,
            "post_cov": post_cov,
            "emp_mean": np.mean(y_obs, axis=0),
        }
    if name == "bayesian_linreg_6d":
        dim = 6
        n_obs = 50
        theta_true = rng.normal(0.0, 0.8, size=dim)
        X = rng.normal(0.0, 1.0, size=(n_obs, dim))
        sigma_obs = 0.8
        sigma_0 = 2.0
        y = X @ theta_true + rng.normal(0.0, sigma_obs, size=n_obs)
        prec = (X.T @ X) / (sigma_obs ** 2) + np.eye(dim) / (sigma_0 ** 2)
        post_cov = np.linalg.inv(prec)
        post_mean = post_cov @ (X.T @ y) / (sigma_obs ** 2)
        ols_mean = np.linalg.lstsq(X, y, rcond=None)[0]
        return {
            "kind": "linreg",
            "dim": dim,
            "data": (X, y),
            "theta_true": theta_true,
            "post_mean": post_mean,
            "post_cov": post_cov,
            "emp_mean": ols_mean,
        }
    raise ValueError(f"Unknown target: {name}")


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
    scores, swds, mean_errs, covs = [], [], [], []
    all_ok = True
    for t_idx, name in enumerate(target_names):
        covered = []
        martingale_errs = []
        for d_idx in range(N_DATASETS):
            task = _generate_task(name, d_idx)
            draws = np.asarray(
                sample_martingale_posterior(task["kind"], task["data"], task["dim"], n_draws=N_DRAWS, seed=310 + 20 * t_idx + d_idx),
                dtype=np.float64,
            )
            check_no_nans(draws, name=f"{name}_draws")
            if draws.shape != (N_DRAWS, task["dim"]):
                raise ValueError(f"Expected ({N_DRAWS}, {task['dim']}), got {draws.shape}")

            # Martingale mean-invariance check against empirical/posterior mean
            draw_mean = np.mean(draws, axis=0)
            m_err = float(np.linalg.norm(draw_mean - task["post_mean"]) / np.sqrt(task["dim"]))
            martingale_errs.append(m_err)

            # 90% marginal credible interval coverage
            lo = np.quantile(draws, 0.05, axis=0)
            hi = np.quantile(draws, 0.95, axis=0)
            covered.append(np.mean((task["theta_true"] >= lo) & (task["theta_true"] <= hi)))

            if d_idx == 0:
                rng = np.random.default_rng(9931 + t_idx)
                ref = rng.multivariate_normal(task["post_mean"], task["post_cov"], size=512)
                swd = sliced_wasserstein_distance(draws, ref, seed=31 + t_idx)
                swds.append(swd)

        cov = float(np.mean(covered))
        mean_err = float(np.mean(martingale_errs))
        mean_errs.append(mean_err)
        covs.append(cov)

        # Martingale mean-invariance + T5 coverage calibration
        martingale_ok = mean_err <= 0.25
        cov_ok = gate_frequentist_coverage([cov], lo=0.85, hi=0.98)
        all_ok = all_ok and martingale_ok and cov_ok
        scores.append(-(swds[-1] + 0.5 * mean_err))

    return {
        "score": float(np.mean(scores)),
        "mean_swd": float(np.mean(swds)),
        "mean_err": float(np.mean(mean_errs)),
        "mean_cov": float(np.mean(covs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Martingale Posteriors Harness")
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
            f"hi_swd={hi['mean_swd']:.3f} hi_cov={hi['mean_cov']:.3f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_cov={ho['mean_cov']:.3f}"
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
