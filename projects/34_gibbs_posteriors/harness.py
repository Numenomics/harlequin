"""[IMMUTABLE] Harness for Project 34: Gibbs Posteriors / Generalized Bayes (T5).

Evaluates MCMC samplers for Gibbs / generalized Bayes posteriors on
misspecified heavy-tailed and outlier-contaminated linear regression regimes.
Enforces T5 empirical coverage in [0.85, 0.98], zero NaNs, and eval budget.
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

from gibbs_calibrator import sample_gibbs_posterior

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
N_DATASETS = 16

HELD_IN_TARGETS = ["misspec_linreg_t_4d"]
HELD_OUT_TARGETS = ["outlier_linreg_6d"]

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


def _make_regression_dataset(name: str, dataset_idx: int) -> dict:
    rng = np.random.default_rng(3400 + 100 * (0 if name == "misspec_linreg_t_4d" else 1) + dataset_idx)
    if name == "misspec_linreg_t_4d":
        dim = 4
        n_train, n_test = 60, 100
        theta_true = rng.normal(0.0, 1.0, size=dim)
        X_tr = rng.normal(0.0, 1.0, size=(n_train, dim))
        X_te = rng.normal(0.0, 1.0, size=(n_test, dim))
        # Student-t(df=4) noise scaled to unit-ish variance (misspecified vs Gaussian)
        eps_tr = rng.standard_t(df=4.0, size=n_train) * 0.75
        eps_te = rng.standard_t(df=4.0, size=n_test) * 0.75
    elif name == "outlier_linreg_6d":
        dim = 6
        n_train, n_test = 80, 100
        theta_true = rng.normal(0.0, 0.9, size=dim)
        X_tr = rng.normal(0.0, 1.0, size=(n_train, dim))
        X_te = rng.normal(0.0, 1.0, size=(n_test, dim))
        eps_tr = rng.normal(0.0, 0.9, size=n_train)
        # 5% mild outlier contamination
        outliers = rng.uniform(size=n_train) < 0.05
        eps_tr[outliers] += rng.choice([-1.0, 1.0], size=int(np.sum(outliers))) * 2.2
        eps_te = rng.normal(0.0, 0.9, size=n_test)
    else:
        raise ValueError(f"Unknown target: {name}")

    y_tr = X_tr @ theta_true + eps_tr
    y_te = X_te @ theta_true + eps_te
    return {
        "dim": dim,
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "theta_true": theta_true,
        "sigma_model": 1.0,
    }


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
    scores, covs, widths, nlls = [], [], [], []
    all_ok = True
    for t_idx, name in enumerate(target_names):
        ds_covs, ds_widths, ds_nlls = [], [], []
        for d_idx in range(N_DATASETS):
            ds = _make_regression_dataset(name, d_idx)
            chains = np.asarray(
                sample_gibbs_posterior(ds["X_train"], ds["y_train"], ds["sigma_model"], seed=340 + 20 * t_idx + d_idx),
                dtype=np.float64,
            )
            check_no_nans(chains, name=f"{name}_chains")
            if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[2] != ds["dim"]:
                raise ValueError(f"Expected (C>=2, N, {ds['dim']}), got {chains.shape}")

            flat = chains.reshape(-1, ds["dim"])
            lo = np.quantile(flat, 0.05, axis=0)
            hi = np.quantile(flat, 0.95, axis=0)
            cov = float(np.mean((ds["theta_true"] >= lo) & (ds["theta_true"] <= hi)))
            width = float(np.mean(hi - lo))

            # Held-out predictive NLL using posterior predictive Gaussian approximation
            preds = flat @ ds["X_test"].T  # (S, N_test)
            pred_mean = np.mean(preds, axis=0)
            pred_var = np.var(preds, axis=0) + ds["sigma_model"] ** 2
            nll = float(np.mean(0.5 * np.log(2.0 * np.pi * pred_var) + 0.5 * ((ds["y_test"] - pred_mean) ** 2) / pred_var))

            ds_covs.append(cov)
            ds_widths.append(width)
            ds_nlls.append(nll)

        mean_cov = float(np.mean(ds_covs))
        mean_width = float(np.mean(ds_widths))
        mean_nll = float(np.mean(ds_nlls))
        ok = gate_frequentist_coverage([mean_cov], lo=0.85, hi=0.98)
        all_ok = all_ok and ok
        score = -(mean_width + mean_nll + 5.0 * max(0.0, 0.88 - mean_cov))
        scores.append(score)
        covs.append(mean_cov)
        widths.append(mean_width)
        nlls.append(mean_nll)

    return {
        "score": float(np.mean(scores)),
        "mean_cov": float(np.mean(covs)),
        "mean_width": float(np.mean(widths)),
        "mean_nll": float(np.mean(nlls)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Gibbs Posteriors Harness")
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
            f"hi_cov={hi['mean_cov']:.3f} hi_w={hi['mean_width']:.3f} hi_nll={hi['mean_nll']:.3f} "
            f"ho_cov={ho['mean_cov']:.3f} ho_w={ho['mean_width']:.3f} ho_nll={ho['mean_nll']:.3f}"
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
