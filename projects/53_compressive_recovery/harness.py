"""[IMMUTABLE] Harness for Project 53: Compressive Recovery (T2, Tractable Density).

Evaluates gradient-free basis / compressive density approximations on smooth
and sparse targets. Enforces zero gradients (allow_grad=False), <= 2,000 evals,
valid normalized log_q, zero NaNs, and bounded SWD.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from compressive_bayes import fit_compressive_bayes
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 2_000
M_IS = 1024

HELD_IN_TARGETS = ["sparse_poly_2d", "bimodal_trig_3d"]
HELD_OUT_TARGETS = ["coupled_ridge_3d", "anisotropic_4d"]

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


class GradientFreeTarget:
    """Target with allow_grad=False and strict <= 2,000 evaluation budget."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "sparse_poly_2d":
            self.dim = 2
            self._loc = np.array([0.4, -0.5], dtype=np.float64)
        elif name == "bimodal_trig_3d":
            self.dim = 3
        elif name == "coupled_ridge_3d":
            self.dim = 3
        elif name == "anisotropic_4d":
            self.dim = 4
            self._scales = np.array([0.4, 1.2, 0.6, 1.8], dtype=np.float64)
            self._loc = np.array([0.3, -0.4, 0.2, -0.1], dtype=np.float64)
        else:
            raise ValueError(f"Unknown target: {name}")

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def value_and_grad(self, x: np.ndarray):
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def _raw_log_prob(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.name == "sparse_poly_2d":
            z = arr - self._loc[None, :]
            return -0.5 * (z[:, 0] ** 2 + z[:, 1] ** 2) - 0.15 * (z[:, 0] * z[:, 1]) ** 2 - 0.2 * z[:, 0] ** 2
        if self.name == "bimodal_trig_3d":
            return -0.5 * np.sum(arr**2, axis=-1) + 0.6 * np.cos(1.5 * arr[:, 0]) - 0.2 * (arr[:, 1] - 0.4 * arr[:, 2]) ** 2
        if self.name == "coupled_ridge_3d":
            r1 = arr[:, 0] - 0.5 * arr[:, 1]
            r2 = arr[:, 1] + 0.4 * arr[:, 2]
            return -1.2 * r1**2 - 0.8 * r2**2 - 0.35 * np.sum(arr**2, axis=-1)
        # anisotropic_4d
        z = (arr - self._loc[None, :]) / self._scales[None, :]
        return -0.5 * np.sum(z**2, axis=-1) - 0.1 * (z[:, 0] + z[:, 1]) ** 2

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': {self.eval_count + arr.shape[0]} > {self.max_evals}")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def sample_reference(self, n_samples: int = 1024, seed: int = 5300) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n_prop = 16384
        prop = rng.normal(0.0, 2.0, size=(n_prop, self.dim))
        log_g = -0.5 * np.sum((prop / 2.0) ** 2, axis=-1) - self.dim * np.log(2.0 * np.sqrt(2.0 * np.pi))
        lw = self._raw_log_prob(prop) - log_g
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
        idx = rng.choice(n_prop, size=n_samples, replace=True, p=w)
        return prop[idx]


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


def _check_normalized_log_q(sample_fn, log_q_fn, dim: int, seed: int) -> bool:
    s_test = np.asarray(sample_fn(512, seed + 13), dtype=np.float64)
    if s_test.shape != (512, dim) or not np.all(np.isfinite(s_test)):
        return False
    lq_s = np.asarray(log_q_fn(s_test), dtype=np.float64).ravel()
    if lq_s.shape != (512,) or not np.all(np.isfinite(lq_s)):
        return False

    mu_hat = np.mean(s_test, axis=0)
    sd_hat = np.maximum(np.std(s_test, axis=0) * 1.25, 0.25)
    rng = np.random.default_rng(seed + 777)
    n_chk = 2048
    z = mu_hat[None, :] + rng.normal(0.0, 1.0, size=(n_chk, dim)) * sd_hat[None, :]
    log_g = -0.5 * np.sum(((z - mu_hat[None, :]) / sd_hat[None, :]) ** 2, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi) - float(np.sum(np.log(sd_hat)))
    lq_z = np.asarray(log_q_fn(z), dtype=np.float64).ravel()
    if lq_z.shape != (n_chk,) or not np.all(np.isfinite(lq_z)):
        return False
    lw = lq_z - log_g
    m = float(np.max(lw))
    est = float(np.exp(m) * np.mean(np.exp(lw - m)))
    return bool(0.75 <= est <= 1.25)


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 530 + idx + seed_offset
        target = GradientFreeTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=9100 + seed)

        fit = fit_compressive_bayes(target, seed=seed)
        if target.grad_count > 0 or target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: grad_count={target.grad_count}, eval_count={target.eval_count}")

        sample_fn = fit["sample"]
        log_q_fn = fit["log_q"]
        if not _check_normalized_log_q(sample_fn, log_q_fn, target.dim, seed):
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = np.asarray(sample_fn(M_IS, seed + 100), dtype=np.float64)
        check_no_nans(draws, name=f"{name}_draws")

        # Exact IS using remaining eval budget or fresh metered check <= 2,000
        if target.eval_count + M_IS > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: total evals {target.eval_count + M_IS} > {MAX_EVALS_PER_TARGET}")

        log_p = target.log_prob_batch(draws)
        log_q = np.asarray(log_q_fn(draws), dtype=np.float64).ravel()
        check_no_nans(log_p, name=f"{name}_log_p")
        check_no_nans(log_q, name=f"{name}_log_q")

        lw = log_p - log_q
        ess = is_ess(lw)
        lw_s = lw - np.max(lw)
        w = np.exp(lw_s)
        w /= np.sum(w)

        rng = np.random.default_rng(seed + 200)
        res_draws = draws[rng.choice(M_IS, size=1024, replace=True, p=w)]
        swd = sliced_wasserstein_distance(res_draws, ref, seed=seed)
        m_err = float(np.linalg.norm(np.mean(res_draws, axis=0) - np.mean(ref, axis=0)))
        g_ok = gate_asymptotic_exact(swd, m_err, max_swd=2.5, max_moment_err=2.5)
        gates_ok = gates_ok and bool(g_ok)

        scores.append(float(ess / M_IS) - 0.2 * float(swd))

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 53: Compressive Recovery harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def _run() -> tuple[dict, dict]:
            hi = evaluate_split(HELD_IN_TARGETS, seed_offset=0)
            ho = evaluate_split(HELD_OUT_TARGETS, seed_offset=100)
            return hi, ho

        hi, ho = run_with_timeout(_run, args.timeout)
        wall = time.perf_counter() - t0
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
