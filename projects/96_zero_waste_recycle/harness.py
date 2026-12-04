"""[IMMUTABLE] Evaluation harness for 96_zero_waste_recycle (T2, Weighted Particles).

Evaluates zero-waste / Rao-Blackwellized / stationary-warmup recycling of raw
HMC traces (warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals).
Hard Gate: Zero systematic bias from early non-stationary warmup states
(bounded moment_mse and quantile_mse vs reference), normalized weights,
zero NaNs, wall <= 10s.
Metric: -mean(moment_mse + quantile_mse).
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

from shared.gates import (  # noqa: E402
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from zero_waste_recycle import recycle_trace  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0

HELD_IN_TARGETS = ["skew_banana_2d", "corr_gaussian_6d"]
HELD_OUT_TARGETS = ["student_t_5d", "corr_gaussian_10d"]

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


class TraceTarget:
    """Fast target generating raw HMC traces with non-stationary warmup."""

    def __init__(self, name: str) -> None:
        self.name = name
        if name == "skew_banana_2d":
            self.dim, self.kind, seed_t = 2, "banana", 9601
            eigs = np.array([1.0, 1.0])
        elif name == "corr_gaussian_6d":
            self.dim, self.kind, seed_t = 6, "gaussian", 9602
            eigs = np.geomspace(0.3, 3.0, self.dim)
        elif name == "student_t_5d":
            self.dim, self.kind, seed_t = 5, "student_t", 9603
            eigs = np.geomspace(0.4, 2.5, self.dim)
            self.df = 6.0
        elif name == "corr_gaussian_10d":
            self.dim, self.kind, seed_t = 10, "gaussian", 9604
            eigs = np.geomspace(0.25, 4.0, self.dim)
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        self.cov = q_mat @ np.diag(eigs) @ q_mat.T
        self.prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self.chol = np.linalg.cholesky(self.cov)
        self.ref_samples = self._sample_reference(4000, seed=seed_t + 50)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "banana":
            x0 = rng.normal(0.0, 1.2, size=n)
            x1 = 0.5 * (x0**2 - 1.44) + rng.normal(0.0, 0.5, size=n)
            return np.column_stack([x0, x1])
        if self.kind == "gaussian":
            return rng.normal(size=(n, self.dim)) @ self.chol.T
        z = rng.normal(size=(n, self.dim)) @ self.chol.T
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return z / np.sqrt(chi2 / self.df)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.kind == "banana":
            x0, x1 = float(x[0]), float(x[1])
            b = x1 - 0.5 * (x0**2 - 1.44)
            lp = -0.5 * (x0 / 1.2) ** 2 - 0.5 * (b / 0.5) ** 2
            g0 = -x0 / 1.44 + (b / 0.25) * x0
            g1 = -b / 0.25
            return lp, np.array([g0, g1], dtype=np.float64)
        if self.kind == "gaussian":
            g = -(self.prec @ x)
            lp = 0.5 * float(x @ g)
            return lp, g
        quad = float(x @ (self.prec @ x))
        coef = -(self.df + self.dim) / (self.df + quad)
        lp = -0.5 * (self.df + self.dim) * np.log1p(quad / self.df)
        return float(lp), coef * (self.prec @ x)

    def generate_hmc_trace(
        self, n_chains: int = 4, n_warmup: int = 80, n_samples: int = 120, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        warmup_draws = np.zeros((n_chains, n_warmup, self.dim), dtype=np.float64)
        post_draws = np.zeros((n_chains, n_samples, self.dim), dtype=np.float64)
        proposed_draws = np.zeros((n_chains, n_samples, self.dim), dtype=np.float64)
        accept_probs = np.zeros((n_chains, n_samples), dtype=np.float64)
        log_p_vals = np.zeros((n_chains, n_samples), dtype=np.float64)

        n_leap = 5
        for c in range(n_chains):
            # Deliberately off-center initialization so early warmup has strong bias
            q = rng.normal(2.5, 0.4, size=self.dim)
            lp, grad = self.value_and_grad(q)
            eps = 0.28 / np.sqrt(self.dim)

            for it in range(n_warmup + n_samples):
                p = rng.normal(size=self.dim)
                q_p = q.copy()
                p_p = p + 0.5 * eps * grad
                for s in range(n_leap):
                    q_p = q_p + eps * p_p
                    lp_p, grad_p = self.value_and_grad(q_p)
                    if s < n_leap - 1:
                        p_p = p_p + eps * grad_p
                p_p = p_p + 0.5 * eps * grad_p

                h_cur = -lp + 0.5 * float(np.sum(p * p))
                h_prop = -lp_p + 0.5 * float(np.sum(p_p * p_p))
                alpha = float(min(1.0, np.exp(min(0.0, h_cur - h_prop))))
                if rng.uniform() < alpha:
                    q, lp, grad = q_p, lp_p, grad_p

                if it < n_warmup:
                    eps = float(np.clip(eps * np.exp(0.04 * (alpha - 0.72)), 1e-3, 1.0))
                    warmup_draws[c, it] = q
                else:
                    idx = it - n_warmup
                    post_draws[c, idx] = q
                    proposed_draws[c, idx] = q_p
                    accept_probs[c, idx] = alpha
                    log_p_vals[c, idx] = lp

        return warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals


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


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v_sorted))


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    moment_mses: list[float] = []
    quantile_mses: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = TraceTarget(name)
        trace = target.generate_hmc_trace(seed=9600 + idx)
        particles, weights = recycle_trace(*trace)
        particles = np.asarray(particles, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(weights, name=f"{name}_weights")
        check_normalized_weights(weights)
        if particles.ndim != 2 or particles.shape[1] != target.dim:
            raise ValueError(f"{name}: invalid particles shape {particles.shape}")
        if weights.shape != (particles.shape[0],):
            raise ValueError(f"{name}: weights shape mismatch {weights.shape}")

        ref = target.ref_samples
        ref_mean = np.mean(ref, axis=0)
        ref_var = np.var(ref, axis=0)

        est_mean = np.sum(weights[:, None] * particles, axis=0)
        est_var = np.sum(weights[:, None] * ((particles - est_mean[None, :]) ** 2), axis=0)
        moment_mse = float(np.mean((est_mean - ref_mean) ** 2) + np.mean((est_var - ref_var) ** 2))

        q_errs = []
        for d in range(target.dim):
            for q in (0.1, 0.5, 0.9):
                q_ref = float(np.quantile(ref[:, d], q))
                q_est = _weighted_quantile(particles[:, d], weights, q)
                q_errs.append((q_est - q_ref) ** 2)
        quantile_mse = float(np.mean(q_errs))

        gates_ok = gates_ok and (moment_mse <= 0.35) and (quantile_mse <= 0.25)
        moment_mses.append(moment_mse)
        quantile_mses.append(quantile_mse)

    score = -float(np.mean(moment_mses) + np.mean(quantile_mses))
    return {
        "score": score,
        "mean_moment_mse": float(np.mean(moment_mses)),
        "mean_quantile_mse": float(np.mean(quantile_mses)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 96_zero_waste_recycle")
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
            f"hi_mom={hi['mean_moment_mse']:.4f} hi_q={hi['mean_quantile_mse']:.4f} "
            f"ho_mom={ho['mean_moment_mse']:.4f} ho_q={ho['mean_quantile_mse']:.4f}"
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
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
