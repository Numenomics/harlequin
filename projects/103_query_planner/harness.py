"""[IMMUTABLE] Evaluation harness for 103_query_planner."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from query_planner import estimate_query  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_QUERY = 5_000
N_REPLICATES = 10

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


@dataclass(frozen=True)
class QueryTask:
    name: str
    target: Target
    query_fn: Callable[[jax.Array], jax.Array]
    true_val: float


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
                "held_in_score": (
                    f"{held_in_score:.6f}"
                    if isinstance(held_in_score, float)
                    else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}"
                    if isinstance(held_out_score, float)
                    else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _make_diag_gaussian_target(name: str, dim: int, scales: np.ndarray, mu: np.ndarray, split: str) -> Target:
    inv_var = jnp.asarray(1.0 / (scales**2))
    mu_j = jnp.asarray(mu)
    log_norm = float(-0.5 * np.sum(np.log(2.0 * np.pi * (scales**2))))

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(((theta - mu_j) ** 2) * inv_var) + log_norm

    return Target(name=name, dim=dim, split=split, log_prob=log_prob)  # type: ignore[arg-type]


def _make_student_t_target(name: str, dim: int, df: float, scales: np.ndarray, mu: np.ndarray, split: str) -> Target:
    inv_var = jnp.asarray(1.0 / (scales**2))
    mu_j = jnp.asarray(mu)

    def log_prob(theta: jax.Array) -> jax.Array:
        # Independent multivariate Student-t product for exact analytical marginals/contrasts
        z2 = ((theta - mu_j) ** 2) * inv_var
        return -0.5 * (df + 1.0) * jnp.sum(jnp.log1p(z2 / df))

    return Target(name=name, dim=dim, split=split, log_prob=log_prob)  # type: ignore[arg-type]


def _make_hier_gaussian_target(name: str, dim: int, split: str) -> tuple[Target, np.ndarray]:
    """theta[0] ~ N(0, 1.5^2), theta[1:] | theta[0] ~ N(theta[0], 0.8^2)."""
    s0 = 1.5
    s1 = 0.8

    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        return -0.5 * (v / s0) ** 2 - 0.5 * jnp.sum(((x - v) / s1) ** 2)

    # Exact marginal covariance matrix
    cov = np.full((dim, dim), s0**2, dtype=np.float64)
    for i in range(1, dim):
        cov[i, i] += s1**2
    return Target(name=name, dim=dim, split=split, log_prob=log_prob), cov  # type: ignore[arg-type]


def _build_query_suite(split: str) -> list[QueryTask]:
    rng = np.random.default_rng(42 if split == "held_in" else 99)
    tasks: list[QueryTask] = []

    if split == "held_in":
        # 1. 50D Anisotropic Gaussian: linear contrast + tail indicator
        dim1 = 50
        scales1 = np.geomspace(0.5, 2.5, dim1)
        mu1 = rng.normal(0.0, 0.3, size=dim1)
        t1 = _make_diag_gaussian_target("gauss_50d", dim1, scales1, mu1, "held_in")

        a1 = rng.normal(size=dim1)
        a1 /= np.linalg.norm(a1)
        a1_j = jnp.asarray(a1)
        true_lin1 = float(np.dot(a1, mu1))
        tasks.append(QueryTask("gauss50_linear", t1, lambda th, a=a1_j: jnp.dot(a, th), true_lin1))

        a2 = rng.normal(size=dim1)
        a2 /= np.linalg.norm(a2)
        a2_j = jnp.asarray(a2)
        std_a2 = float(np.sqrt(np.sum((a2 * scales1) ** 2)))
        c2 = float(np.dot(a2, mu1) + 1.5 * std_a2)
        true_tail2 = float(scipy_norm.sf((c2 - np.dot(a2, mu1)) / std_a2))
        tasks.append(
            QueryTask(
                "gauss50_tail",
                t1,
                lambda th, a=a2_j, c=c2: jnp.where(jnp.dot(a, th) > c, 1.0, 0.0),
                true_tail2,
            )
        )

        # 2. 60D Student-t (df=8): quadratic risk along random contrast
        dim2 = 60
        df2 = 8.0
        scales2 = np.geomspace(0.6, 1.8, dim2)
        mu2 = rng.normal(0.0, 0.2, size=dim2)
        t2 = _make_student_t_target("student_t_60d", dim2, df2, scales2, mu2, "held_in")

        a3 = rng.normal(size=dim2)
        a3 /= np.linalg.norm(a3)
        a3_j = jnp.asarray(a3)
        # E[(a^T (theta - mu))^2] = (df/(df-2)) * sum(a_i^2 * scales_i^2)
        true_quad3 = float((df2 / (df2 - 2.0)) * np.sum((a3 * scales2) ** 2) + (np.dot(a3, mu2)) ** 2)
        tasks.append(QueryTask("student60_quad", t2, lambda th, a=a3_j: jnp.dot(a, th) ** 2, true_quad3))

    else:
        # Held-out: 100D Ill-conditioned Gaussian + 50D Hierarchical Gaussian
        dim1 = 100
        scales1 = np.geomspace(0.3, 3.0, dim1)
        mu1 = rng.normal(0.0, 0.25, size=dim1)
        t1 = _make_diag_gaussian_target("gauss_100d", dim1, scales1, mu1, "held_out")

        a1 = rng.normal(size=dim1)
        a1 /= np.linalg.norm(a1)
        a1_j = jnp.asarray(a1)
        std_a1 = float(np.sqrt(np.sum((a1 * scales1) ** 2)))
        c1 = float(np.dot(a1, mu1) + 1.2 * std_a1)
        true_tail1 = float(scipy_norm.sf((c1 - np.dot(a1, mu1)) / std_a1))
        tasks.append(
            QueryTask(
                "gauss100_tail",
                t1,
                lambda th, a=a1_j, c=c1: jnp.where(jnp.dot(a, th) > c, 1.0, 0.0),
                true_tail1,
            )
        )

        dim2 = 50
        t2, cov2 = _make_hier_gaussian_target("hier_gauss_50d", dim2, "held_out")
        a2 = rng.normal(size=dim2)
        a2 /= np.linalg.norm(a2)
        a2_j = jnp.asarray(a2)
        true_quad2 = float(a2 @ cov2 @ a2)
        tasks.append(QueryTask("hier50_quad", t2, lambda th, a=a2_j: jnp.dot(a, th) ** 2, true_quad2))

    return tasks


def evaluate_split(split: str) -> dict[str, float | bool]:
    tasks = _build_query_suite(split)
    neg_log10_mses: list[float] = []
    gates_ok = True

    for t_idx, task in enumerate(tasks):
        estimates: list[float] = []
        for rep in range(N_REPLICATES):
            mt = MeteredTarget(task.target, max_evals=MAX_EVALS_PER_QUERY)
            est = estimate_query(
                mt,
                task.target.dim,
                task.query_fn,
                max_evals=MAX_EVALS_PER_QUERY,
                seed=1000 * t_idx + rep,
            )
            if not np.isfinite(est):
                raise ValueError(f"{task.name} rep={rep}: non-finite estimate {est}")
            estimates.append(float(est))

        est_arr = np.asarray(estimates, dtype=np.float64)
        check_no_nans(est_arr, name=f"{task.name}_estimates")
        gate_res = gate_t0_finite_unbiased(est_arr, task.true_val, tol_sigma=3.5)
        gates_ok = gates_ok and gate_res.passed

        mse = float(np.mean((est_arr - task.true_val) ** 2))
        neg_log10_mses.append(float(-np.log10(mse + 1e-12)))

    score = float(np.mean(neg_log10_mses))
    return {
        "score": score,
        "mean_neg_log10_mse": score,
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split("held_in"),
        "held_out": evaluate_split("held_out"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 103_query_planner")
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
        summary = f"hi_score={hi['score']:.4f} ho_score={ho['score']:.4f}"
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
