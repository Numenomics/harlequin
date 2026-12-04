"""[IMMUTABLE] Benchmark harness for 02_highd_svgd (T3, MCMC Stream)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from interaction import compute_kernel, svgd_sample  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_t3_tunable_stability,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000
N_PARTICLES = 64

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d", "neals_funnel_50d"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "student_t_10d"]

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


def _check_psd_kernel(particles: np.ndarray) -> bool:
    k_mat = np.asarray(compute_kernel(jnp.asarray(particles, dtype=jnp.float64)), dtype=np.float64)
    if k_mat.shape != (N_PARTICLES, N_PARTICLES) or not np.all(np.isfinite(k_mat)):
        return False
    if not np.allclose(k_mat, k_mat.T, atol=1e-6):
        return False
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (k_mat + k_mat.T))))
    return min_eig >= -1e-6


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    var_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        particles = np.asarray(svgd_sample(ct, target.dim, seed=idx, n_particles=N_PARTICLES), dtype=np.float64)
        if particles.shape != (N_PARTICLES, target.dim):
            raise ValueError(f"{name}: expected ({N_PARTICLES}, {target.dim}), got {particles.shape}")
        check_no_nans(particles, name=f"{name}_particles")

        psd_ok = _check_psd_kernel(particles)
        stab_ok = gate_t3_tunable_stability(particles).passed
        gates_ok = gates_ok and psd_ok and stab_ok

        swd = sliced_wasserstein_distance(particles, ref)
        var_est = np.var(particles, axis=0)
        var_ref = np.var(ref, axis=0)
        var_cal_err = float(np.mean(np.abs(var_est - var_ref) / (var_ref + 1.0)))

        swds.append(swd)
        var_errs.append(var_cal_err)

    score = float(-(np.mean(swds) + np.mean(var_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_var_err": float(np.mean(var_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="02_highd_svgd Harness")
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
            f"hi_swd={hi['mean_swd']:.4f} hi_verr={hi['mean_var_err']:.4f} "
            f"ho_swd={ho['mean_swd']:.4f} ho_verr={ho['mean_var_err']:.4f}"
        )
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
