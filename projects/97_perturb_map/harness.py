"""[IMMUTABLE] Evaluation harness for 97_perturb_map (T2, Tractable Density).

Evaluates Perturb-and-MAP / randomized prior optimization samplers with exact
normalized log_q / implicit-diff Jacobian IS weights on skewed and hierarchical
targets.
Hard Gate: Exact normalized log_q / IS unbiasedness, zero NaNs, wall <= 10s.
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

from perturb_map import fit_and_sample_perturb_map  # noqa: E402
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
MAX_EVALS_PER_TARGET = 80_000
N_IMPORTANCE_SAMPLES = 1500

HELD_IN_TARGETS = ["skew_hier_4d", "funnel_4d"]
HELD_OUT_TARGETS = ["skew_hier_6d", "funnel_6d"]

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


class PerturbMapTarget:
    """Skewed hierarchical and funnel targets with exact normalized log_Z."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "skew_hier_4d":
            self.dim, self.kind, seed_t = 4, "skew_hier", 9701
            self.y_obs = np.array([0.8, -0.6, 0.5])
        elif name == "funnel_4d":
            self.dim, self.kind, seed_t = 4, "funnel", 9702
        elif name == "skew_hier_6d":
            self.dim, self.kind, seed_t = 6, "skew_hier", 9703
            self.y_obs = np.array([0.7, -0.5, 0.4, -0.6, 0.3])
        elif name == "funnel_6d":
            self.dim, self.kind, seed_t = 6, "funnel", 9704
        else:
            raise ValueError(f"Unknown target: {name}")

        self.true_log_z, self.ref_samples = self._build_reference(seed=seed_t + 50)

    def _build_reference(self, seed: int) -> tuple[float, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_ref = 2000
        if self.kind == "funnel":
            # Exact normalized funnel: v ~ N(0, 0.7^2), x_i | v ~ N(0, exp(v))
            v = rng.normal(0.0, 0.7, size=(n_ref, 1))
            x = rng.normal(0.0, 1.0, size=(n_ref, self.dim - 1)) * np.exp(0.5 * v)
            return 0.0, np.hstack([v, x])

        # Skewed hierarchical: exact IS from prior N(0, I) with 30,000 draws
        draws = rng.normal(0.0, 1.0, size=(30_000, self.dim))
        log_prior = -0.5 * np.sum(draws**2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)
        lp = self._raw_log_prob(draws)
        ll = lp - log_prior
        log_z = float(logsumexp(ll) - np.log(len(draws)))
        w = np.exp(ll - logsumexp(ll))
        idx = rng.choice(len(draws), size=n_ref, replace=True, p=w)
        return log_z, draws[idx]

    def _raw_log_prob(self, arr: np.ndarray) -> np.ndarray:
        if self.kind == "funnel":
            v = arr[:, 0]
            rest = arr[:, 1:]
            lp_v = -0.5 * (v / 0.7) ** 2 - np.log(np.sqrt(2.0 * np.pi) * 0.7)
            lp_r = -0.5 * np.sum(rest**2, axis=-1) * np.exp(-v) - 0.5 * (self.dim - 1) * (
                v + np.log(2.0 * np.pi)
            )
            return lp_v + lp_r
        # skew_hier: z0 ~ N(0, 1), theta_i ~ N(0.5 * z0 + 0.15 * z0^2, 0.6^2), y_i ~ N(theta_i, 0.7^2)
        z0 = arr[:, 0]
        theta = arr[:, 1:]
        mean_th = 0.5 * z0[:, None] + 0.15 * (z0[:, None] ** 2)
        lp0 = -0.5 * (z0**2) - 0.5 * np.log(2.0 * np.pi)
        lp_th = -0.5 * np.sum(((theta - mean_th) / 0.6) ** 2, axis=-1) - (self.dim - 1) * np.log(
            np.sqrt(2.0 * np.pi) * 0.6
        )
        ll = -0.5 * np.sum(((theta - self.y_obs[None, :]) / 0.7) ** 2, axis=-1)
        return lp0 + lp_th + ll

    def _raw_log_prob_and_grad(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp = self._raw_log_prob(arr)
        grad = np.zeros_like(arr)
        if self.kind == "funnel":
            v = arr[:, 0]
            rest = arr[:, 1:]
            exp_mv = np.exp(-v)
            grad[:, 0] = -v / (0.7**2) + 0.5 * np.sum(rest**2, axis=-1) * exp_mv - 0.5 * (self.dim - 1)
            grad[:, 1:] = -rest * exp_mv[:, None]
            return lp, grad
        z0 = arr[:, 0]
        theta = arr[:, 1:]
        mean_th = 0.5 * z0[:, None] + 0.15 * (z0[:, None] ** 2)
        diff_th = theta - mean_th
        dmean_dz0 = 0.5 + 0.30 * z0[:, None]
        grad[:, 0] = -z0 + np.sum((diff_th / (0.6**2)) * dmean_dz0, axis=-1)
        grad[:, 1:] = -diff_th / (0.6**2) - (theta - self.y_obs[None, :]) / (0.7**2)
        return lp, grad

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
        return self._raw_log_prob(arr)

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._raw_log_prob_and_grad(arr)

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
        target = PerturbMapTarget(name)
        samples, log_q = fit_and_sample_perturb_map(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=9700 + idx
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
        rng = np.random.default_rng(9750 + idx)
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
    parser = argparse.ArgumentParser(description="Evaluate 97_perturb_map")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_swd={hi['mean_swd']:.3f} hi_lz={hi['mean_logz_err']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_swd={ho['mean_swd']:.3f} ho_lz={ho['mean_logz_err']:.3f}"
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
