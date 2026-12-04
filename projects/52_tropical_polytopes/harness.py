"""[IMMUTABLE] Harness for Project 52: Tropical Polytopes (T2, Tractable Density).

Evaluates piecewise-linear / max-plus / skewed posterior approximations that
expose exact normalized ``log_q(x)`` and ``sample(n, seed)``.
Hard Gate: Valid normalized log_q, zero NaNs, bounded SWD.
Metric: mean(ess/M) - 0.2 * mean(swd) - 0.1 * mean(min(k_hat, 2.0)).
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
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance
from tropical_approx import fit_tropical_approx

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 5_000
M_IS = 2048

HELD_IN_TARGETS = ["maxplus_laplace_4d", "skewed_poly_4d"]
HELD_OUT_TARGETS = ["maxplus_funnel_6d", "tropical_mixture_6d"]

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


class TropicalTarget:
    """Piecewise-linear / max-plus / skewed target with metered evaluations."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "maxplus_laplace_4d":
            self.dim = 4
            self._loc = np.array([0.4, -0.3, 0.2, -0.5], dtype=np.float64)
            self._scale = np.array([0.8, 1.1, 0.7, 0.9], dtype=np.float64)
        elif name == "skewed_poly_4d":
            self.dim = 4
            self._loc = np.array([-0.2, 0.5, -0.4, 0.3], dtype=np.float64)
            self._alpha = np.array([1.8, 0.7, 1.4, 2.0], dtype=np.float64)
            self._beta = np.array([0.6, 1.6, 0.8, 0.5], dtype=np.float64)
        elif name == "maxplus_funnel_6d":
            self.dim = 6
            self._loc = np.array([0.3, -0.2, 0.1, -0.4, 0.2, -0.1], dtype=np.float64)
        elif name == "tropical_mixture_6d":
            self.dim = 6
            self._c1 = np.array([0.6, 0.4, -0.3, 0.2, -0.2, 0.3], dtype=np.float64)
            self._c2 = np.array([-0.6, -0.4, 0.3, -0.2, 0.2, -0.3], dtype=np.float64)
        else:
            raise ValueError(f"Unknown target: {name}")

    def _raw_log_prob(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.name == "maxplus_laplace_4d":
            z = (arr - self._loc[None, :]) / self._scale[None, :]
            pl = np.sum(np.abs(z) + 0.35 * np.maximum(0.0, z - 0.4), axis=-1)
            trop = np.maximum(
                np.maximum(z[:, 0] + 0.5 * z[:, 1], -0.5 * z[:, 0] + z[:, 2]),
                0.3 * z[:, 3],
            )
            return -pl - 0.4 * np.maximum(0.0, trop) - 0.08 * np.sum(z**2, axis=-1)
        if self.name == "skewed_poly_4d":
            z = arr - self._loc[None, :]
            pos = self._alpha[None, :] * np.maximum(0.0, z)
            neg = self._beta[None, :] * np.maximum(0.0, -z)
            return -np.sum(pos + neg + 0.15 * z**2, axis=-1)
        if self.name == "maxplus_funnel_6d":
            z = arr - self._loc[None, :]
            v = z[:, 0]
            rest = z[:, 1:]
            scale = np.exp(0.25 * np.clip(v, -4.0, 4.0))
            return -0.5 * v**2 - 0.5 * np.abs(v) - np.sum(
                np.abs(rest) / scale[:, None] + 0.25 * (rest / scale[:, None]) ** 2,
                axis=-1,
            ) - (self.dim - 1) * 0.25 * np.clip(v, -4.0, 4.0)
        # tropical_mixture_6d
        d1 = np.sum(np.abs(arr - self._c1[None, :]) + 0.15 * (arr - self._c1[None, :]) ** 2, axis=-1)
        d2 = np.sum(np.abs(arr - self._c2[None, :]) + 0.15 * (arr - self._c2[None, :]) ** 2, axis=-1)
        return -np.minimum(d1, d2)

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def sample_reference(self, n_samples: int = 1024, seed: int = 5200) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n_prop = 16384
        prop = rng.normal(0.0, 1.8, size=(n_prop, self.dim))
        log_q = -0.5 * np.sum((prop / 1.8) ** 2, axis=-1) - self.dim * np.log(1.8 * np.sqrt(2.0 * np.pi))
        log_p = self._raw_log_prob(prop)
        lw = log_p - log_q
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
    """Verify q(x) integrates to 1 via defensive importance sampling around q's samples."""
    s_test = np.asarray(sample_fn(512, seed + 13), dtype=np.float64)
    if s_test.shape != (512, dim) or not np.all(np.isfinite(s_test)):
        return False
    lq_s = np.asarray(log_q_fn(s_test), dtype=np.float64).ravel()
    if lq_s.shape != (512,) or not np.all(np.isfinite(lq_s)):
        return False

    mu_hat = np.mean(s_test, axis=0)
    sd_hat = np.maximum(np.std(s_test, axis=0) * 1.15, 0.25)
    rng = np.random.default_rng(seed + 777)
    n_chk = 4096
    z = mu_hat[None, :] + rng.normal(0.0, 1.0, size=(n_chk, dim)) * sd_hat[None, :]
    log_g = -0.5 * np.sum(((z - mu_hat[None, :]) / sd_hat[None, :]) ** 2, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi) - float(np.sum(np.log(sd_hat)))
    lq_z = np.asarray(log_q_fn(z), dtype=np.float64).ravel()
    if lq_z.shape != (n_chk,) or not np.all(np.isfinite(lq_z)):
        return False
    lw = lq_z - log_g
    m = float(np.max(lw))
    est = float(np.exp(m) * np.mean(np.exp(lw - m)))
    return bool(0.65 <= est <= 1.35)


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 520 + idx + seed_offset
        target = TropicalTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=9000 + seed)

        fit = fit_tropical_approx(target, seed=seed)
        sample_fn = fit["sample"]
        log_q_fn = fit["log_q"]

        if not _check_normalized_log_q(sample_fn, log_q_fn, target.dim, seed):
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = np.asarray(sample_fn(M_IS, seed + 100), dtype=np.float64)
        check_no_nans(draws, name=f"{name}_draws")

        # Charge IS evaluations against remaining budget
        target.eval_count = 0
        target.max_evals = MAX_EVALS_PER_TARGET
        log_p = target.log_prob_batch(draws)
        log_q = np.asarray(log_q_fn(draws), dtype=np.float64).ravel()
        check_no_nans(log_p, name=f"{name}_log_p")
        check_no_nans(log_q, name=f"{name}_log_q")

        lw = log_p - log_q
        ess = is_ess(lw)
        k_hat = pareto_khat(lw)

        lw_s = lw - np.max(lw)
        w = np.exp(lw_s)
        w /= np.sum(w)
        rng = np.random.default_rng(seed + 200)
        res_idx = rng.choice(M_IS, size=1024, replace=True, p=w)
        res_draws = draws[res_idx]

        swd = sliced_wasserstein_distance(res_draws, ref, seed=seed)
        m_err = float(np.linalg.norm(np.mean(res_draws, axis=0) - np.mean(ref, axis=0)))
        g_ok = gate_asymptotic_exact(swd, m_err, max_swd=2.5, max_moment_err=2.5)
        gates_ok = gates_ok and bool(g_ok)

        score = float(ess / M_IS) - 0.2 * float(swd) - 0.1 * float(min(k_hat, 2.0))
        scores.append(score)

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 52: Tropical Polytopes harness")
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
