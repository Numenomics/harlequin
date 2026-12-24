"""[IMMUTABLE] Evaluation harness for 19_posterior_distillation."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distill import distill_posterior  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
M_PARTICLES = 50
MAX_SEC_PER_CHAIN = 1.0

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


def _weighted_quantiles_1d(values: np.ndarray, weights: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute weighted quantiles for a 1D array."""
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
    cdf /= cdf[-1] + 0.5 * w_sorted[-1]
    return np.interp(q, cdf, v_sorted)


def _weighted_swd(
    particles: np.ndarray,
    weights: np.ndarray,
    ref_samples: np.ndarray,
    n_projections: int = 128,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    dim = ref_samples.shape[1]
    dirs = rng.standard_normal((dim, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    p_proj = particles @ dirs  # (M, P)
    r_proj = np.sort(ref_samples @ dirs, axis=0)  # (N, P)

    q_grid = np.linspace(0.01, 0.99, 250)
    r_q = np.quantile(r_proj, q_grid, axis=0)  # (Q, P)
    p_q = np.column_stack(
        [_weighted_quantiles_1d(p_proj[:, j], weights, q_grid) for j in range(n_projections)]
    )
    return float(np.sqrt(np.mean((p_q - r_q) ** 2)))


def _tail_quantile_error_5_95(
    particles: np.ndarray, weights: np.ndarray, ref_samples: np.ndarray
) -> float:
    dim = ref_samples.shape[1]
    ref_std = np.std(ref_samples, axis=0) + 1e-8
    q_targets = np.array([0.05, 0.95])
    ref_q = np.quantile(ref_samples, q_targets, axis=0)  # (2, D)
    p_q = np.column_stack(
        [_weighted_quantiles_1d(particles[:, j], weights, q_targets) for j in range(dim)]
    )
    return float(np.mean(np.abs(p_q - ref_q) / ref_std[None, :]))


def _mean_var_error(
    particles: np.ndarray, weights: np.ndarray, ref_samples: np.ndarray
) -> float:
    ref_mean = np.mean(ref_samples, axis=0)
    ref_std = np.std(ref_samples, axis=0) + 1e-8

    p_mean = np.sum(weights[:, None] * particles, axis=0)
    p_var = np.sum(weights[:, None] * (particles - p_mean[None, :]) ** 2, axis=0)
    p_std = np.sqrt(np.maximum(p_var, 0.0))

    mean_err = float(np.mean(np.abs(p_mean - ref_mean) / ref_std))
    std_err = float(np.mean(np.abs(p_std - ref_std) / ref_std))
    return mean_err + std_err


def _evaluate_split(entries: list[dict], cache_dir: Path) -> dict[str, float]:
    swds: list[float] = []
    tails: list[float] = []
    mvs: list[float] = []
    times: list[float] = []

    for entry in entries:
        data = np.load(cache_dir / entry["file"], allow_pickle=False)
        samples = np.asarray(data["samples"], dtype=np.float64)
        log_prob = np.asarray(data["log_prob"], dtype=np.float64)
        dim = samples.shape[1]

        t0 = time.perf_counter()
        particles, weights = distill_posterior(samples, log_prob)
        dt = time.perf_counter() - t0
        times.append(dt)

        particles = np.asarray(particles, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

        if particles.shape != (M_PARTICLES, dim):
            raise ValueError(
                f"Expected particles shape {(M_PARTICLES, dim)}, got {particles.shape} on {entry['file']}"
            )
        if weights.shape != (M_PARTICLES,):
            raise ValueError(
                f"Expected weights shape {(M_PARTICLES,)}, got {weights.shape} on {entry['file']}"
            )
        check_no_nans(particles, name=f"particles({entry['file']})")
        check_normalized_weights(weights, atol=1e-6)

        if dt > MAX_SEC_PER_CHAIN:
            raise ValueError(
                f"Per-chain runtime {dt:.3f}s > {MAX_SEC_PER_CHAIN:.1f}s on {entry['file']}"
            )

        swds.append(_weighted_swd(particles, weights, samples))
        tails.append(_tail_quantile_error_5_95(particles, weights, samples))
        mvs.append(_mean_var_error(particles, weights, samples))

    mean_swd = float(np.mean(swds))
    mean_tail = float(np.mean(tails))
    mean_mv = float(np.mean(mvs))
    composite = -(mean_swd + mean_tail + mean_mv)

    return {
        "composite": composite,
        "swd": mean_swd,
        "tail_q05_95": mean_tail,
        "mean_var_err": mean_mv,
        "max_chain_sec": float(np.max(times)),
    }


def run_experiment() -> dict[str, object]:
    cache_dir = get_cache_dir() / "p19_distill"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    held_in = [e for e in manifest if e["split"] == "held_in"]
    held_out = [e for e in manifest if e["split"] == "held_out"]

    hi_metrics = _evaluate_split(held_in, cache_dir)
    ho_metrics = _evaluate_split(held_out, cache_dir)
    return {"held_in": hi_metrics, "held_out": ho_metrics}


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 19_posterior_distillation")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi = res["held_in"]  # type: ignore[index]
        ho = res["held_out"]  # type: ignore[index]
        gate_pass = True
        summary = (
            f"hi_swd={hi['swd']:.4f} hi_tail={hi['tail_q05_95']:.4f} hi_mv={hi['mean_var_err']:.4f} "
            f"ho_swd={ho['swd']:.4f} ho_tail={ho['tail_q05_95']:.4f} ho_mv={ho['mean_var_err']:.4f} "
            f"max_chain={max(hi['max_chain_sec'], ho['max_chain_sec']):.3f}s"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status,
                float(hi["composite"]),
                float(ho["composite"]),
                gate_pass,
                wall,
                notes,
            )
        print(
            f"[PASS] held_in_score={hi['composite']:.6f} "
            f"held_out_score={ho['composite']:.6f} wall={wall:.2f}s | {summary}"
        )
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    except Exception as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("error", "nan", "nan", False, wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
