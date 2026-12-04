"""[IMMUTABLE] Evaluation harness for 01_auto_bounding_pdmp (Bouncy Particle Sampler)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from bounder import propose_bound  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import CountedTarget, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 90.0
MAX_WALL_SEC = 45.0

HELD_IN_TARGETS = ["eight_schools", "rosenbrock_10d"]
HELD_OUT_TARGETS = ["student_t_10d", "hier_logistic"]

N_CHAINS = 4
T_WARMUP = 20.0
DT_SAMPLE = 0.25
N_SAMPLES = 300
REFRESH_RATE = 0.5
MAX_EVALS_PER_TARGET = 120_000

MAX_SWD_TOL = 2.0
MAX_MEAN_ERR_SIGMA = 0.6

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


def _load_reference_samples(target_name: str) -> np.ndarray:
    path = get_cache_dir() / "targets" / f"{target_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference target cache: {path}")
    data = np.load(path, allow_pickle=False)
    return np.asarray(data["samples"], dtype=np.float64)


def _sample_linear_nhpp(rng: np.random.Generator, a: float, b: float, t_max: float) -> float | None:
    """Sample first arrival time on [0, t_max] for rate lambda_bar(t) = a + b*t >= 0."""
    e = rng.exponential(1.0)
    if abs(b) < 1e-12:
        if a <= 1e-15:
            return None
        t = e / a
        return t if t <= t_max else None

    # Integral(0, t_max) = a*t_max + 0.5*b*t_max^2
    # Note: if b < 0, lambda_bar(t_max) must be >= 0 so integral is monotone increasing on [0, t_max]
    max_int = a * t_max + 0.5 * b * (t_max**2)
    if e > max_int:
        return None
    disc = a * a + 2.0 * b * e
    if disc < 0.0:
        return None
    t = (-a + np.sqrt(disc)) / b
    if 0.0 < t <= t_max:
        return float(t)
    return None


def _run_bps_chain(
    target: CountedTarget,
    dim: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Run Bouncy Particle Sampler with Poisson thinning using propose_bound()."""
    rng = np.random.default_rng(seed)
    theta = 0.25 * rng.standard_normal(dim)
    v = rng.standard_normal(dim)
    grad = np.asarray(target.grad_log_prob(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64)

    t_cur = 0.0
    t_next_ref = rng.exponential(1.0 / REFRESH_RATE)
    next_sample_t = T_WARMUP + DT_SAMPLE
    samples: list[np.ndarray] = []
    violations = 0

    while len(samples) < N_SAMPLES:
        t_max, a, b = propose_bound(target, theta.copy(), v.copy(), grad.copy())
        t_max = float(t_max)
        a = float(a)
        b = float(b)
        if not (np.isfinite(t_max) and np.isfinite(a) and np.isfinite(b)):
            raise ValueError("propose_bound returned non-finite parameters")
        if t_max <= 0.0:
            raise ValueError(f"propose_bound returned non-positive t_max={t_max}")
        if a < -1e-12 or (a + b * t_max) < -1e-12:
            raise ValueError(
                f"propose_bound returned negative bound: a={a}, a+b*t_max={a + b * t_max}"
            )
        a = max(0.0, a)

        t_prop = _sample_linear_nhpp(rng, a, b, t_max)
        dt_bounce = t_prop if t_prop is not None else t_max
        dt_ref = t_next_ref - t_cur

        if dt_ref <= dt_bounce and dt_ref <= t_max:
            # Refreshment happens before bounce or window end
            dt = dt_ref
            while next_sample_t <= t_cur + dt and len(samples) < N_SAMPLES:
                frac = next_sample_t - t_cur
                samples.append(theta + frac * v)
                next_sample_t += DT_SAMPLE
            theta = theta + dt * v
            t_cur += dt
            v = rng.standard_normal(dim)
            grad = np.asarray(
                target.grad_log_prob(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64
            )
            t_next_ref = t_cur + rng.exponential(1.0 / REFRESH_RATE)
        elif t_prop is not None:
            # Candidate bounce event at t_prop
            dt = t_prop
            while next_sample_t <= t_cur + dt and len(samples) < N_SAMPLES:
                frac = next_sample_t - t_cur
                samples.append(theta + frac * v)
                next_sample_t += DT_SAMPLE
            theta = theta + dt * v
            t_cur += dt
            grad = np.asarray(
                target.grad_log_prob(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64
            )
            lam_true = max(0.0, float(-np.dot(v, grad)))
            lam_bar = a + b * dt
            if lam_true > lam_bar + 1e-7:
                violations += 1
            if lam_bar > 0.0 and rng.uniform() * lam_bar < lam_true:
                # Specular reflection against grad
                g_norm2 = float(np.dot(grad, grad))
                if g_norm2 > 1e-24:
                    v = v - 2.0 * (float(np.dot(v, grad)) / g_norm2) * grad
        else:
            # No event in [0, t_max], advance to t_max
            dt = t_max
            while next_sample_t <= t_cur + dt and len(samples) < N_SAMPLES:
                frac = next_sample_t - t_cur
                samples.append(theta + frac * v)
                next_sample_t += DT_SAMPLE
            theta = theta + dt * v
            t_cur += dt
            grad = np.asarray(
                target.grad_log_prob(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64
            )

    return np.asarray(samples, dtype=np.float64), violations


def _evaluate_target(target_name: str, seed_offset: int) -> dict[str, float]:
    target = get_target(target_name)
    ref_samples = _load_reference_samples(target_name)
    counted = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

    chains = []
    total_violations = 0
    for c in range(N_CHAINS):
        draws, viol = _run_bps_chain(counted, target.dim, 100 + seed_offset + c)
        check_no_nans(draws, name=f"{target_name}_chain_{c}")
        chains.append(draws)
        total_violations += viol

    if total_violations > 0:
        raise ValueError(
            f"Bound violation gate failed on {target_name}: {total_violations} violations (> 0)"
        )

    grad_evals = max(1, counted.total_calls)
    chains_arr = np.stack(chains, axis=0)
    flat_samples = chains_arr.reshape(-1, target.dim)

    ess = float(min_ess(chains_arr))
    ess_per_1k = (ess / float(grad_evals)) * 1000.0

    ref_mean = np.mean(ref_samples, axis=0)
    ref_std = np.std(ref_samples, axis=0) + 1e-8
    emp_mean = np.mean(flat_samples, axis=0)
    mean_err_sigma = float(np.mean(np.abs(emp_mean - ref_mean) / ref_std))

    swd_std = sliced_wasserstein_distance(
        (flat_samples - ref_mean) / ref_std,
        (ref_samples - ref_mean) / ref_std,
        n_projections=128,
        seed=42,
    )

    if swd_std > MAX_SWD_TOL:
        raise ValueError(f"Standardized SWD {swd_std:.4f} > {MAX_SWD_TOL:.2f} on {target_name}")
    if mean_err_sigma > MAX_MEAN_ERR_SIGMA:
        raise ValueError(
            f"Mean error {mean_err_sigma:.4f} > {MAX_MEAN_ERR_SIGMA:.2f} sigma on {target_name}"
        )

    return {
        "ess_per_1k": ess_per_1k,
        "min_ess": ess,
        "grad_evals": float(grad_evals),
        "swd_std": swd_std,
        "violations": float(total_violations),
    }


def _evaluate_split(target_names: list[str], base_seed: int) -> dict[str, float]:
    per_target = [
        _evaluate_target(name, base_seed + idx * 100) for idx, name in enumerate(target_names)
    ]
    return {
        "score": float(np.mean([m["ess_per_1k"] for m in per_target])),
        "mean_ess": float(np.mean([m["min_ess"] for m in per_target])),
        "mean_evals": float(np.mean([m["grad_evals"] for m in per_target])),
        "max_swd": float(np.max([m["swd_std"] for m in per_target])),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    hi = _evaluate_split(HELD_IN_TARGETS, base_seed=100)
    ho = _evaluate_split(HELD_OUT_TARGETS, base_seed=1000)
    return {"held_in": hi, "held_out": ho}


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
    parser = argparse.ArgumentParser(description="Evaluate 01_auto_bounding_pdmp")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi = res["held_in"]
        ho = res["held_out"]
        gate_pass = wall <= MAX_WALL_SEC
        summary = (
            f"hi_ess={hi['mean_ess']:.1f} hi_evals={hi['mean_evals']:.0f} hi_swd={hi['max_swd']:.4f} "
            f"ho_ess={ho['mean_ess']:.1f} ho_evals={ho['mean_evals']:.0f} ho_swd={ho['max_swd']:.4f}"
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
        tag = "PASS" if gate_pass else "GATE FAIL (wall)"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} "
            f"held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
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
