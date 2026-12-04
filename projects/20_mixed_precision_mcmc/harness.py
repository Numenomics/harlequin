"""[IMMUTABLE] Evaluation harness for 20_mixed_precision_mcmc."""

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
from quantized_hmc import run_chain  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import CountedTarget, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 90.0
MAX_WALL_SEC = 45.0

HELD_IN_TARGETS = ["rosenbrock_10d", "ill_cond_gaussian_100d", "eight_schools"]
HELD_OUT_TARGETS = ["student_t_10d", "hier_logistic"]

N_CHAINS = 4
N_WARMUP = 400
N_SAMPLES = 800
MAX_FP64_EQUIV_COST_PER_TARGET = 150_000.0
MAX_RAW_CALLS_PER_PRECISION = 600_000

COST_FP64 = 1.0
COST_BF16 = 0.25
COST_FP8 = 0.125

MAX_SWD_TOL = 2.0
MAX_MEAN_ERR_SIGMA = 0.45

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


def _quantize_fp8_e4m3(x: jax.Array) -> jax.Array:
    """Simulated IEEE/OCP FP8 E4M3 quantization in pure JAX (4 exp, 3 mantissa, max 448)."""
    x_f32 = x.astype(jnp.float32)
    abs_x = jnp.abs(x_f32)
    sign = jnp.sign(x_f32)
    # Clamp to E4M3 finite range [0, 448.0]
    clamped = jnp.clip(abs_x, 0.0, 448.0)
    # E4M3 exponent bias = 7, min normal = 2^-6, 3 mantissa bits
    is_zero = clamped < 2.0**-10
    safe_x = jnp.where(is_zero, 1.0, clamped)
    exp = jnp.floor(jnp.log2(safe_x))
    exp_clamped = jnp.maximum(exp, -6.0)
    step = jnp.exp2(exp_clamped - 3.0)
    q_abs = jnp.round(clamped / step) * step
    q_abs = jnp.where(is_zero, 0.0, jnp.clip(q_abs, 0.0, 448.0))
    return (sign * q_abs).astype(jnp.float64)


def _make_bf16_target(base: Target) -> Target:
    """Wrap Target so inputs and outputs are quantized through bfloat16."""

    def log_prob_bf16(theta: jax.Array) -> jax.Array:
        if theta.ndim != 1 or theta.shape[0] != base.dim:
            raise ValueError(f"Expected theta shape ({base.dim},), got {theta.shape}")
        theta_q = theta.astype(jnp.bfloat16).astype(jnp.float64)
        lp = base.log_prob(theta_q)
        return lp.astype(jnp.bfloat16).astype(jnp.float64)

    return Target(
        name=f"{base.name}_bf16",
        dim=base.dim,
        split=base.split,
        log_prob=log_prob_bf16,
    )


def _make_fp8_target(base: Target) -> Target:
    """Wrap Target so inputs and outputs are quantized through simulated FP8 E4M3."""

    def log_prob_fp8(theta: jax.Array) -> jax.Array:
        if theta.ndim != 1 or theta.shape[0] != base.dim:
            raise ValueError(f"Expected theta shape ({base.dim},), got {theta.shape}")
        theta_q = _quantize_fp8_e4m3(theta)
        lp = base.log_prob(theta_q)
        return _quantize_fp8_e4m3(lp)

    return Target(
        name=f"{base.name}_fp8",
        dim=base.dim,
        split=base.split,
        log_prob=log_prob_fp8,
    )


class MixedPrecisionTarget:
    """Bundle of fp64, bf16, and simulated fp8 CountedTargets with honest FLOP accounting."""

    def __init__(self, target: Target) -> None:
        self.name = target.name
        self.dim = target.dim
        self.target_fp64 = CountedTarget(target, max_evals=MAX_RAW_CALLS_PER_PRECISION)
        self.target_bf16 = CountedTarget(
            _make_bf16_target(target), max_evals=MAX_RAW_CALLS_PER_PRECISION
        )
        self.target_fp8 = CountedTarget(
            _make_fp8_target(target), max_evals=MAX_RAW_CALLS_PER_PRECISION
        )

    @property
    def fp64_equiv_cost(self) -> float:
        return (
            COST_FP64 * self.target_fp64.total_calls
            + COST_BF16 * self.target_bf16.total_calls
            + COST_FP8 * self.target_fp8.total_calls
        )


def _load_reference_samples(target_name: str) -> np.ndarray:
    path = get_cache_dir() / "targets" / f"{target_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference target cache: {path}")
    data = np.load(path, allow_pickle=False)
    return np.asarray(data["samples"], dtype=np.float64)


def _evaluate_target(target_name: str, seed_offset: int) -> dict[str, float]:
    target = get_target(target_name)
    ref_samples = _load_reference_samples(target_name)
    bundle = MixedPrecisionTarget(target)

    chains = []
    base_key = jax.random.PRNGKey(2026 + seed_offset)
    chain_keys = jax.random.split(base_key, N_CHAINS)
    for c in range(N_CHAINS):
        draws = run_chain(bundle, chain_keys[c], N_WARMUP, N_SAMPLES)
        draws_np = np.asarray(draws, dtype=np.float64)
        if draws_np.shape != (N_SAMPLES, target.dim):
            raise ValueError(
                f"Expected chain shape {(N_SAMPLES, target.dim)}, got {draws_np.shape} on {target_name}"
            )
        check_no_nans(draws_np, name=f"{target_name}_chain_{c}")
        chains.append(draws_np)

    cost = bundle.fp64_equiv_cost
    if cost <= 0.0:
        raise ValueError(f"Zero target evaluations recorded on {target_name}")
    if cost > MAX_FP64_EQUIV_COST_PER_TARGET:
        raise ValueError(
            f"FP64-equiv cost {cost:.1f} exceeded budget {MAX_FP64_EQUIV_COST_PER_TARGET:.1f} on {target_name}"
        )

    chains_arr = np.stack(chains, axis=0)  # (C, N, D)
    flat_samples = chains_arr.reshape(-1, target.dim)

    ess = float(min_ess(chains_arr))
    ess_per_cost = ess / cost

    # Compare against reference draws
    ref_std = np.std(ref_samples, axis=0) + 1e-8
    ref_mean = np.mean(ref_samples, axis=0)
    emp_mean = np.mean(flat_samples, axis=0)
    mean_err_sigma = float(np.mean(np.abs(emp_mean - ref_mean) / ref_std))

    # Standardized SWD (divide by ref_std so high-scale dimensions don't dominate)
    swd_std = sliced_wasserstein_distance(
        (flat_samples - ref_mean) / ref_std,
        (ref_samples - ref_mean) / ref_std,
        n_projections=128,
        seed=42,
    )

    if swd_std > MAX_SWD_TOL:
        raise ValueError(
            f"Standardized SWD {swd_std:.4f} > {MAX_SWD_TOL:.2f} on {target_name} (invariance broken)"
        )
    if mean_err_sigma > MAX_MEAN_ERR_SIGMA:
        raise ValueError(
            f"Mean error {mean_err_sigma:.4f} > {MAX_MEAN_ERR_SIGMA:.2f} sigma on {target_name}"
        )

    return {
        "ess_per_cost": ess_per_cost,
        "min_ess": ess,
        "fp64_equiv_cost": cost,
        "swd_std": swd_std,
        "mean_err_sigma": mean_err_sigma,
    }


def _evaluate_split(target_names: list[str], base_seed: int) -> dict[str, float]:
    per_target = [
        _evaluate_target(name, base_seed + idx * 100) for idx, name in enumerate(target_names)
    ]
    return {
        "score": float(np.mean([m["ess_per_cost"] for m in per_target]) * 1000.0),
        "mean_ess": float(np.mean([m["min_ess"] for m in per_target])),
        "mean_cost": float(np.mean([m["fp64_equiv_cost"] for m in per_target])),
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
    parser = argparse.ArgumentParser(description="Evaluate 20_mixed_precision_mcmc")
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
            f"hi_ess={hi['mean_ess']:.1f} hi_cost={hi['mean_cost']:.0f} hi_swd={hi['max_swd']:.4f} "
            f"ho_ess={ho['mean_ess']:.1f} ho_cost={ho['mean_cost']:.0f} ho_swd={ho['max_swd']:.4f}"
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
