"""[IMMUTABLE] Evaluation harness for 36_algebraic_blowup."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from blowup_sampler import sample_singular_posterior  # noqa: E402
from shared.gates import CountedTarget, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import SplitType, Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0

N_CHAINS = 4
N_SAMPLES = 400
MAX_EVALS_PER_TARGET = 120_000
MAX_SWD_TOL = 0.65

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
class SingularBenchmark:
    target: Target
    invariant_fn: Callable[[np.ndarray], np.ndarray]
    reference_invariants: np.ndarray


def _make_bilinear_1d() -> SingularBenchmark:
    rng = np.random.default_rng(3601)
    y_obs = 1.2 + 0.4 * rng.standard_normal(12)
    y_j = jnp.asarray(y_obs, dtype=jnp.float64)
    sigma_obs = 0.4
    sigma_prior = 1.5

    def log_prob(theta: jax.Array) -> jax.Array:
        u, v = theta[0], theta[1]
        mu = u * v
        lp_lik = -0.5 * jnp.sum(((y_j - mu) / sigma_obs) ** 2)
        lp_prior = -0.5 * (u**2 + v**2) / (sigma_prior**2)
        return lp_lik + lp_prior

    def invariant_fn(samples: np.ndarray) -> np.ndarray:
        return (samples[:, 0] * samples[:, 1])[:, None]

    # Exact 2D grid reference on [-4.5, 4.5]^2
    grid = np.linspace(-4.5, 4.5, 140)
    dx = grid[1] - grid[0]
    uu, vv = np.meshgrid(grid, grid, indexing="ij")
    mu = (uu * vv)[..., None]
    lp = -0.5 * np.sum(((y_obs[None, None, :] - mu) / sigma_obs) ** 2, axis=-1) - 0.5 * (
        uu**2 + vv**2
    ) / (sigma_prior**2)
    lp_flat = lp.ravel()
    w = np.exp(lp_flat - np.max(lp_flat))
    w /= np.sum(w)
    idx = rng.choice(len(w), size=3000, replace=True, p=w)
    pts = np.column_stack([uu.ravel()[idx], vv.ravel()[idx]])
    pts += rng.uniform(-0.5 * dx, 0.5 * dx, size=pts.shape)

    target = Target(name="bilinear_1d", dim=2, split="held_in", log_prob=log_prob)
    return SingularBenchmark(
        target=target, invariant_fn=invariant_fn, reference_invariants=invariant_fn(pts)
    )


def _make_cusp_ridge_2d() -> SingularBenchmark:
    rng = np.random.default_rng(3602)
    y_obs = 0.05 + 0.25 * rng.standard_normal(8)
    y_j = jnp.asarray(y_obs, dtype=jnp.float64)
    sigma_obs = 0.25
    sigma_prior = 1.2

    def log_prob(theta: jax.Array) -> jax.Array:
        x, y = theta[0], theta[1]
        pred = x**2 - y**3
        lp_lik = -0.5 * jnp.sum(((y_j - pred) / sigma_obs) ** 2)
        lp_prior = -0.5 * (x**2 + y**2) / (sigma_prior**2)
        return lp_lik + lp_prior

    def invariant_fn(samples: np.ndarray) -> np.ndarray:
        x = samples[:, 0]
        y = samples[:, 1]
        return np.column_stack([x**2 - y**3, y])

    grid = np.linspace(-3.5, 3.5, 140)
    dx = grid[1] - grid[0]
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    pred = (xx**2 - yy**3)[..., None]
    lp = -0.5 * np.sum(((y_obs[None, None, :] - pred) / sigma_obs) ** 2, axis=-1) - 0.5 * (
        xx**2 + yy**2
    ) / (sigma_prior**2)
    lp_flat = lp.ravel()
    w = np.exp(lp_flat - np.max(lp_flat))
    w /= np.sum(w)
    idx = rng.choice(len(w), size=3000, replace=True, p=w)
    pts = np.column_stack([xx.ravel()[idx], yy.ravel()[idx]])
    pts += rng.uniform(-0.5 * dx, 0.5 * dx, size=pts.shape)

    target = Target(name="cusp_ridge_2d", dim=2, split="held_in", log_prob=log_prob)
    return SingularBenchmark(
        target=target, invariant_fn=invariant_fn, reference_invariants=invariant_fn(pts)
    )


def _make_rank1_bilinear_2x2() -> SingularBenchmark:
    rng = np.random.default_rng(3603)
    m_true = np.array([[1.4, -0.7], [0.6, -0.3]], dtype=np.float64)
    n_rep = 6
    y_obs = m_true[None, :, :] + 0.35 * rng.standard_normal((n_rep, 2, 2))
    y_j = jnp.asarray(y_obs, dtype=jnp.float64)
    sigma_obs = 0.35
    sigma_prior = 1.5

    def log_prob(theta: jax.Array) -> jax.Array:
        u = theta[:2]
        v = theta[2:]
        m_hat = jnp.outer(u, v)
        lp_lik = -0.5 * jnp.sum(((y_j - m_hat[None, :, :]) / sigma_obs) ** 2)
        lp_prior = -0.5 * jnp.sum(theta**2) / (sigma_prior**2)
        return lp_lik + lp_prior

    def invariant_fn(samples: np.ndarray) -> np.ndarray:
        u = samples[:, :2]
        v = samples[:, 2:]
        return np.column_stack(
            [u[:, 0] * v[:, 0], u[:, 0] * v[:, 1], u[:, 1] * v[:, 0], u[:, 1] * v[:, 1]]
        )

    # Vectorized defensive importance sampling reference in 4D
    n_ref_pool = 60_000
    prop = rng.normal(0.0, 1.35, size=(n_ref_pool, 4))
    log_q = -0.5 * np.sum((prop / 1.35) ** 2, axis=1) - 4.0 * np.log(1.35 * np.sqrt(2.0 * np.pi))
    m_prop = prop[:, :2, None] * prop[:, None, 2:]
    lp_lik = -0.5 * np.sum(((y_obs[None, :, :, :] - m_prop[:, None, :, :]) / sigma_obs) ** 2, axis=(1, 2, 3))
    lp_prior = -0.5 * np.sum(prop**2, axis=1) / (sigma_prior**2)
    lw = (lp_lik + lp_prior) - log_q
    w = np.exp(lw - np.max(lw))
    w /= np.sum(w)
    idx = rng.choice(n_ref_pool, size=3000, replace=True, p=w)
    pts = prop[idx]

    target = Target(name="rank1_bilinear_2x2", dim=4, split="held_out", log_prob=log_prob)
    return SingularBenchmark(
        target=target, invariant_fn=invariant_fn, reference_invariants=invariant_fn(pts)
    )


def _make_singular_2mode_mix() -> SingularBenchmark:
    rng = np.random.default_rng(3604)
    y_obs = 0.4 + 0.75 * rng.standard_normal(24)
    y_j = jnp.asarray(y_obs, dtype=jnp.float64)
    sigma_comp = 0.7

    def log_prob(theta: jax.Array) -> jax.Array:
        mu = theta[0]
        delta = theta[1]
        logit_w = theta[2]
        w = jax.nn.sigmoid(logit_w)
        mu1 = mu - (1.0 - w) * delta
        mu2 = mu + w * delta
        lp1 = jnp.log(w + 1e-12) - 0.5 * ((y_j - mu1) / sigma_comp) ** 2 - jnp.log(sigma_comp * jnp.sqrt(2.0 * jnp.pi))
        lp2 = jnp.log(1.0 - w + 1e-12) - 0.5 * ((y_j - mu2) / sigma_comp) ** 2 - jnp.log(sigma_comp * jnp.sqrt(2.0 * jnp.pi))
        lp_lik = jnp.sum(jnp.logaddexp(lp1, lp2))
        lp_prior = -0.5 * (mu / 1.5) ** 2 - 0.5 * (delta / 1.2) ** 2 - 0.5 * (logit_w / 1.5) ** 2
        return lp_lik + lp_prior

    def invariant_fn(samples: np.ndarray) -> np.ndarray:
        mu = samples[:, 0]
        delta = samples[:, 1]
        w = 1.0 / (1.0 + np.exp(-np.clip(samples[:, 2], -30.0, 30.0)))
        var_mix = sigma_comp**2 + w * (1.0 - w) * (delta**2)
        skew_num = w * (1.0 - w) * (1.0 - 2.0 * w) * (delta**3)
        return np.column_stack([mu, var_mix, skew_num])

    n_ref_pool = 50_000
    prop = np.column_stack(
        [
            rng.normal(0.4, 0.4, size=n_ref_pool),
            rng.normal(0.0, 1.3, size=n_ref_pool),
            rng.normal(0.0, 1.6, size=n_ref_pool),
        ]
    )
    log_q = (
        -0.5 * ((prop[:, 0] - 0.4) / 0.4) ** 2 - np.log(0.4)
        - 0.5 * (prop[:, 1] / 1.3) ** 2 - np.log(1.3)
        - 0.5 * (prop[:, 2] / 1.6) ** 2 - np.log(1.6)
        - 1.5 * np.log(2.0 * np.pi)
    )
    mu = prop[:, 0:1]
    delta = prop[:, 1:2]
    w = 1.0 / (1.0 + np.exp(-prop[:, 2:3]))
    mu1 = mu - (1.0 - w) * delta
    mu2 = mu + w * delta
    lp1 = np.log(w + 1e-12) - 0.5 * ((y_obs[None, :] - mu1) / sigma_comp) ** 2 - np.log(sigma_comp * np.sqrt(2.0 * np.pi))
    lp2 = np.log(1.0 - w + 1e-12) - 0.5 * ((y_obs[None, :] - mu2) / sigma_comp) ** 2 - np.log(sigma_comp * np.sqrt(2.0 * np.pi))
    lp_lik = np.sum(np.logaddexp(lp1, lp2), axis=1)
    lp_prior = (
        -0.5 * (prop[:, 0] / 1.5) ** 2
        - 0.5 * (prop[:, 1] / 1.2) ** 2
        - 0.5 * (prop[:, 2] / 1.5) ** 2
    )
    lw = (lp_lik + lp_prior) - log_q
    wt = np.exp(lw - np.max(lw))
    wt /= np.sum(wt)
    idx = rng.choice(n_ref_pool, size=3000, replace=True, p=wt)
    pts = prop[idx]

    target = Target(name="singular_2mode_mix", dim=3, split="held_out", log_prob=log_prob)
    return SingularBenchmark(
        target=target, invariant_fn=invariant_fn, reference_invariants=invariant_fn(pts)
    )


def _build_benchmarks() -> dict[SplitType, list[SingularBenchmark]]:
    return {
        "held_in": [_make_bilinear_1d(), _make_cusp_ridge_2d()],
        "held_out": [_make_rank1_bilinear_2x2(), _make_singular_2mode_mix()],
    }


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _evaluate_benchmark(bench: SingularBenchmark, seed: int) -> dict[str, float]:
    counted = CountedTarget(bench.target, max_evals=MAX_EVALS_PER_TARGET)
    chains = sample_singular_posterior(
        counted,
        dim=bench.target.dim,
        n_chains=N_CHAINS,
        n_samples=N_SAMPLES,
        seed=seed,
    )
    check_no_nans(chains, name=f"chains({bench.target.name})")
    if chains.shape != (N_CHAINS, N_SAMPLES, bench.target.dim):
        raise ValueError(
            f"Expected shape {(N_CHAINS, N_SAMPLES, bench.target.dim)}, got {chains.shape}"
        )

    flat = chains.reshape(-1, bench.target.dim)
    inv_flat = bench.invariant_fn(flat)
    check_no_nans(inv_flat, name=f"invariants({bench.target.name})")
    inv_chains = inv_flat.reshape(N_CHAINS, N_SAMPLES, -1)

    ess_inv = min_ess(inv_chains)
    grad_evals = max(1, counted.total_calls)
    ess_per_1k = (ess_inv / float(grad_evals)) * 1000.0

    ref_inv = bench.reference_invariants
    ref_std = np.maximum(np.std(ref_inv, axis=0), 1e-6)
    swd_inv = sliced_wasserstein_distance(inv_flat / ref_std, ref_inv / ref_std, seed=seed)
    if swd_inv > MAX_SWD_TOL:
        raise ValueError(
            f"Invariant SWD gate failed on '{bench.target.name}': {swd_inv:.4f} > {MAX_SWD_TOL}"
        )

    score = ess_per_1k - 2.0 * swd_inv
    return {
        "score": float(score),
        "ess_per_1k": float(ess_per_1k),
        "swd_inv": float(swd_inv),
        "grad_evals": float(grad_evals),
    }


def _evaluate_split(benchmarks: list[SingularBenchmark], base_seed: int) -> dict[str, float]:
    per_target = [_evaluate_benchmark(b, base_seed + idx * 100) for idx, b in enumerate(benchmarks)]
    return {
        "score": float(np.mean([m["score"] for m in per_target])),
        "mean_ess_per_1k": float(np.mean([m["ess_per_1k"] for m in per_target])),
        "max_swd": float(np.max([m["swd_inv"] for m in per_target])),
        "mean_evals": float(np.mean([m["grad_evals"] for m in per_target])),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    benches = _build_benchmarks()
    hi = _evaluate_split(benches["held_in"], base_seed=100)
    ho = _evaluate_split(benches["held_out"], base_seed=1000)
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
    parser = argparse.ArgumentParser(description="Evaluate 36_algebraic_blowup")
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
            f"hi_ess/1k={hi['mean_ess_per_1k']:.2f} hi_swd={hi['max_swd']:.4f} "
            f"ho_ess/1k={ho['mean_ess_per_1k']:.2f} ho_swd={ho['max_swd']:.4f} "
            f"evals={hi['mean_evals']:.0f}"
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
