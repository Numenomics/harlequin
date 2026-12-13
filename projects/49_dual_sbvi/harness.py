"""[IMMUTABLE] Harness for Project 49: Dual / Score-Based Variational Inference (T4).

Evaluates tractable-density VI methods (sample-free / score-based) on
correlated and multimodal targets. Enforces valid normalized log_q,
beating naive N(0, I) prior, non-degenerate covariance, T4 generalization,
zero NaNs, and <= 10,000 grad evals. Metric: -mean(swd + 0.5 * var_err).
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
    gate_t4_projection_generalization,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from dual_sbvi import fit_dual_sbvi

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_GRAD_EVALS = 10_000
N_SAMPLES = 512

HELD_IN_TARGETS = ["correlated_gauss_8d"]
HELD_OUT_TARGETS = ["gmm_2mode_8d"]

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


class ScoreVITarget:
    """Target exposing score/gradient queries and exact reference samples."""

    def __init__(self, name: str, max_evals: int = MAX_GRAD_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "correlated_gauss_8d":
            self.dim = 8
            rng = np.random.default_rng(4901)
            eigs = np.geomspace(0.25, 2.8, self.dim)
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            self._cov = q_mat @ np.diag(eigs) @ q_mat.T
            self._prec = np.linalg.inv(self._cov)
            self._mean = rng.uniform(-1.0, 1.0, size=self.dim)
        elif name == "gmm_2mode_8d":
            self.dim = 8
            self._centers = np.zeros((2, self.dim), dtype=np.float64)
            self._centers[0, 0] = -1.2
            self._centers[1, 0] = 1.2
            self._sigma = 0.7
        else:
            raise ValueError(f"Unknown target: {name}")

    def grad_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Grad budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]

        if self.name == "correlated_gauss_8d":
            return -((arr - self._mean[None, :]) @ self._prec)
        else:
            inv_v = 1.0 / (self._sigma ** 2)
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self._sigma ** 2)) - np.log(2.0)
            diff = arr[:, None, :] - self._centers[None, :, :]
            comp = -0.5 * inv_v * np.sum(diff ** 2, axis=-1) + log_norm
            lse = logsumexp(comp, axis=-1, keepdims=True)
            resp = np.exp(comp - lse)
            return np.sum(resp[:, :, None] * (-inv_v * diff), axis=1)

    def sample_reference(self, n_samples: int = 1024, seed: int = 9949) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "correlated_gauss_8d":
            return rng.multivariate_normal(self._mean, self._cov, size=n_samples)
        comps = rng.integers(0, 2, size=n_samples)
        return self._centers[comps] + rng.normal(0.0, self._sigma, size=(n_samples, self.dim))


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
        target = ScoreVITarget(name, MAX_GRAD_EVALS)
        samples, log_q, log_q_fn = fit_dual_sbvi(target, target.dim, n_samples=N_SAMPLES, seed=490 + idx)
        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_SAMPLES, target.dim) or log_q.shape != (N_SAMPLES,):
            raise ValueError(f"Invalid shapes: samples={samples.shape}, log_q={log_q.shape}")
        if target.eval_count > MAX_GRAD_EVALS:
            raise BudgetExceededError(f"Grad budget exceeded: {target.eval_count} > {MAX_GRAD_EVALS}")

        # Verify tractable normalized log_q consistency and unit integral via bridge sampling
        log_q_check = np.asarray(log_q_fn(samples), dtype=np.float64)
        check_no_nans(log_q_check, name=f"{name}_log_q_check")
        if np.max(np.abs(log_q - log_q_check)) > 1e-5:
            all_ok = False

        cov_est = np.cov(samples, rowvar=False)
        if float(np.min(np.linalg.eigvalsh(cov_est))) <= 1e-4:
            all_ok = False

        # Bridge-sampling normalization check: verify integral q(x) dx == 1
        mu_g = np.mean(samples, axis=0)
        cov_g = 1.5 * (0.5 * (cov_est + cov_est.T) + 1e-3 * np.eye(target.dim))
        chol_g = np.linalg.cholesky(cov_g)
        logdet_g = 2.0 * float(np.sum(np.log(np.diag(chol_g))))
        rng_norm = np.random.default_rng(5549 + idx)
        g_samples = mu_g[None, :] + rng_norm.standard_normal((N_SAMPLES, target.dim)) @ chol_g.T
        def _log_g(arr: np.ndarray) -> np.ndarray:
            zc = np.linalg.solve(chol_g, (arr - mu_g[None, :]).T).T
            return -0.5 * np.sum(zc * zc, axis=-1) - 0.5 * logdet_g - 0.5 * target.dim * np.log(2.0 * np.pi)
        lq_on_q = log_q_check
        lg_on_q = _log_g(samples)
        lq_on_g = np.asarray(log_q_fn(g_samples), dtype=np.float64)
        lg_on_g = _log_g(g_samples)
        num = float(np.mean(1.0 / (1.0 + np.exp(np.clip(lg_on_g - lq_on_g, -50.0, 50.0)))))
        den = float(np.mean(1.0 / (1.0 + np.exp(np.clip(lq_on_q - lg_on_q, -50.0, 50.0)))))
        z_q_hat = num / max(den, 1e-12)
        if not (0.85 <= z_q_hat <= 1.15):
            all_ok = False

        # Anti-mode-collapse check on multimodal target
        if name == "gmm_2mode_8d":
            pos_frac = float(np.mean(samples[:, 0] > 0.0))
            if not (0.25 <= pos_frac <= 0.75):
                all_ok = False

        ref = target.sample_reference(1024, seed=9949 + idx)
        swd = sliced_wasserstein_distance(samples, ref, seed=49 + idx)

        rng_p = np.random.default_rng(1234 + idx)
        naive_swd = sliced_wasserstein_distance(rng_p.normal(size=(N_SAMPLES, target.dim)), ref, seed=49 + idx)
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
    parser = argparse.ArgumentParser(description="Dual SBVI Harness")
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
