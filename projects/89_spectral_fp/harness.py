"""[IMMUTABLE] Harness for Project 89: Spectral Fokker-Planck (T3, Functional).

Evaluates deterministic (zero-RNG) functional posterior solvers returning
dict(mean, cov, q95, log_Z) on 2D-6D skewed and multimodal targets.
Hard Gate: Deterministic (zero RNG during solve), finite estimates, wall <= 10s.
Metric: -mean(err_logz + err_mean + err_cov + err_q95).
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

from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_projection_generalization,
    run_with_timeout,
)
from spectral_fp import solve_spectral_fp

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["skew_2d", "bimodal_4d"]
HELD_OUT_TARGETS = ["skew_4d", "bimodal_6d"]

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


class SpectralTarget:
    """Factorized 2D-6D skewed / bimodal targets with exact quadrature ground truth."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "skew_2d":
            self.dim, self.kind = 2, "skew"
            self.shift = np.array([0.4, -0.3])
        elif name == "bimodal_4d":
            self.dim, self.kind = 4, "bimodal"
            self.shift = np.zeros(4)
        elif name == "skew_4d":
            self.dim, self.kind = 4, "skew"
            self.shift = np.array([0.3, -0.2, 0.25, -0.15])
        elif name == "bimodal_6d":
            self.dim, self.kind = 6, "bimodal"
            self.shift = np.zeros(6)
        else:
            raise ValueError(f"Unknown target: {name}")

        self.true_mean, self.true_cov, self.true_q95, self.true_log_z = self._compute_exact_truth()

    def _compute_exact_truth(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        if self.kind == "bimodal":
            # Mixture of 2 isotropic Gaussians at [-1, 0, ...] and [+1, 0, ...], sigma=0.7
            mu1 = np.zeros(self.dim)
            mu2 = np.zeros(self.dim)
            mu1[0], mu2[0] = -1.0, 1.0
            w1, w2 = 0.4, 0.6
            sigma = 0.7
            mean = w1 * mu1 + w2 * mu2
            cov = (sigma**2) * np.eye(self.dim)
            cov[0, 0] += w1 * (mu1[0] - mean[0]) ** 2 + w2 * (mu2[0] - mean[0]) ** 2
            # Exact q95 along coordinate 0 via fine 1D grid
            xs = np.linspace(-5.0, 5.0, 4001)
            p0 = w1 * np.exp(-0.5 * ((xs - mu1[0]) / sigma) ** 2) + w2 * np.exp(-0.5 * ((xs - mu2[0]) / sigma) ** 2)
            cdf = np.cumsum(p0) / np.sum(p0)
            q95 = float(xs[np.searchsorted(cdf, 0.95)])
            return mean, cov, q95, 0.0

        # Factorized 1D skewed-quartic density per dimension: exp(-0.5*(x-s)^2 - 0.1*(x-s)^3 - 0.05*(x-s)^4)
        xs = np.linspace(-6.0, 6.0, 2001)
        dx = xs[1] - xs[0]
        means = np.zeros(self.dim)
        vars_ = np.zeros(self.dim)
        log_z = 0.0
        q95_0 = 0.0
        for d in range(self.dim):
            u = xs - self.shift[d]
            lp = -0.5 * u * u - 0.1 * (u**3) - 0.05 * (u**4)
            m = float(np.max(lp))
            w = np.exp(lp - m) * dx
            z_d = float(np.sum(w))
            p = w / z_d
            log_z += m + np.log(z_d)
            mu_d = float(np.sum(p * xs))
            means[d] = mu_d
            vars_[d] = float(np.sum(p * ((xs - mu_d) ** 2)))
            if d == 0:
                cdf = np.cumsum(p)
                q95_0 = float(xs[np.searchsorted(cdf, 0.95)])
        return means, np.diag(vars_), q95_0, log_z

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        if self.kind == "bimodal":
            mu1 = np.zeros(self.dim)
            mu2 = np.zeros(self.dim)
            mu1[0], mu2[0] = -1.0, 1.0
            sigma = 0.7
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (sigma**2))
            lp1 = -0.5 * np.sum((arr - mu1[None, :]) ** 2, axis=-1) / (sigma**2) + log_norm + np.log(0.4)
            lp2 = -0.5 * np.sum((arr - mu2[None, :]) ** 2, axis=-1) / (sigma**2) + log_norm + np.log(0.6)
            return logsumexp(np.stack([lp1, lp2], axis=-1), axis=-1)
        u = arr - self.shift[None, :]
        return np.sum(-0.5 * u * u - 0.1 * (u**3) - 0.05 * (u**4), axis=-1)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        if self.kind == "bimodal":
            mu1 = np.zeros(self.dim)
            mu2 = np.zeros(self.dim)
            mu1[0], mu2[0] = -1.0, 1.0
            sigma = 0.7
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (sigma**2))
            lp1 = -0.5 * float(np.sum((arr - mu1) ** 2)) / (sigma**2) + log_norm + np.log(0.4)
            lp2 = -0.5 * float(np.sum((arr - mu2) ** 2)) / (sigma**2) + log_norm + np.log(0.6)
            lp = float(logsumexp([lp1, lp2]))
            w1 = np.exp(lp1 - lp)
            w2 = np.exp(lp2 - lp)
            grad = -(w1 * (arr - mu1) + w2 * (arr - mu2)) / (sigma**2)
            return lp, grad
        u = arr - self.shift
        lp = float(np.sum(-0.5 * u * u - 0.1 * (u**3) - 0.05 * (u**4)))
        grad = -(u + 0.3 * (u**2) + 0.2 * (u**3))
        return lp, grad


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
    errs: list[float] = []
    gates_ok = True

    for name in target_names:
        t1 = SpectralTarget(name)
        out1 = solve_spectral_fp(t1, t1.dim)
        t2 = SpectralTarget(name)
        out2 = solve_spectral_fp(t2, t2.dim)

        mean = np.asarray(out1["mean"], dtype=np.float64)
        cov = np.asarray(out1["cov"], dtype=np.float64)
        q95 = float(out1["q95"])
        log_z = float(out1["log_Z"])

        check_no_nans(mean, name=f"{name}_mean")
        check_no_nans(cov, name=f"{name}_cov")
        if not (np.isfinite(q95) and np.isfinite(log_z)):
            raise ValueError(f"{name}: non-finite q95 or log_Z")

        # Strict determinism gate (zero RNG during solve)
        det_ok = (
            np.allclose(mean, out2["mean"], atol=1e-12, rtol=1e-12)
            and np.allclose(cov, out2["cov"], atol=1e-12, rtol=1e-12)
            and abs(q95 - float(out2["q95"])) < 1e-12
            and abs(log_z - float(out2["log_Z"])) < 1e-12
        )
        if not det_ok:
            raise ValueError(f"{name}: solver is non-deterministic")

        err_logz = float(abs(log_z - t1.true_log_z))
        err_mean = float(np.sqrt(np.mean((mean - t1.true_mean) ** 2)))
        err_cov = float(np.sqrt(np.mean((cov - t1.true_cov) ** 2)))
        err_q95 = float(abs(q95 - t1.true_q95))
        errs.append(err_logz + err_mean + err_cov + err_q95)

    return {
        "score": float(-np.mean(errs)),
        "mean_err": float(np.mean(errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectral FP Harness")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(
            hi["gate_pass"]
            and ho["gate_pass"]
            and gate_projection_generalization(float(hi["score"]), float(ho["score"]))
            and wall <= MAX_WALL_SEC
        )
        summary = f"hi_err={hi['mean_err']:.4f} ho_err={ho['mean_err']:.4f}"
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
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
