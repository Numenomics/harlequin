"""[IMMUTABLE] Evaluation harness for 35_rg_posterior_flows."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from rg_flow import rg_importance_sample  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    CountedTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0

HELD_IN_TARGETS = ["ill_cond_gaussian_100d", "rosenbrock_10d"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "phi4_chain_64d"]

N_REPLICATES = 4
N_SAMPLES = 512
MAX_EVALS_PER_REPLICATE = 20_000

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


def _make_phi4_chain_64d() -> Target:
    """64D coupled non-Gaussian 1D Markov lattice chain with exact log_Z = 0."""
    dim = 64
    sigma = 0.45
    log_norm_step = -0.5 * jnp.log(2.0 * jnp.pi * sigma**2)

    def log_prob(theta: jax.Array) -> jax.Array:
        lp0 = -0.5 * (theta[0] ** 2) - 0.5 * jnp.log(2.0 * jnp.pi)
        mean_next = 0.75 * jnp.tanh(theta[:-1]) + 0.15 * theta[:-1]
        lp_chain = jnp.sum(-0.5 * ((theta[1:] - mean_next) / sigma) ** 2 + log_norm_step)
        return lp0 + lp_chain

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k0, k_rest = jax.random.split(key)
        x0 = jax.random.normal(k0, (n,))
        noise = sigma * jax.random.normal(k_rest, (dim - 1, n))

        def step_fn(prev: jax.Array, eps: jax.Array) -> tuple[jax.Array, jax.Array]:
            nxt = 0.75 * jnp.tanh(prev) + 0.15 * prev + eps
            return nxt, nxt

        _, rest = jax.lax.scan(step_fn, x0, noise)
        return jnp.concatenate([x0[None, :], rest], axis=0).T

    return Target(
        name="phi4_chain_64d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


_LOCAL_TARGETS: dict[str, Target] = {
    "phi4_chain_64d": _make_phi4_chain_64d(),
}


def _resolve_target(name: str) -> Target:
    if name in _LOCAL_TARGETS:
        return _LOCAL_TARGETS[name]
    return get_target(name)


def _get_reference_samples(target: Target, n: int = 3000) -> np.ndarray:
    cache_path = get_cache_dir() / "targets" / f"{target.name}.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        return np.asarray(data["samples"][:n], dtype=np.float64)
    if target.exact_sample is not None:
        return np.asarray(target.exact_sample(jax.random.PRNGKey(3535), n), dtype=np.float64)
    raise FileNotFoundError(f"No reference samples for '{target.name}'")


def _check_proposal_normalized(
    samples: np.ndarray,
    log_q: np.ndarray,
    log_q_fn: Callable[[np.ndarray], np.ndarray],
    seed: int,
    name: str,
) -> None:
    """Verify exact log_q self-consistency and normalization via bridge sampling."""
    log_q_eval = np.asarray(log_q_fn(samples), dtype=np.float64)
    if not np.allclose(log_q, log_q_eval, atol=1e-6, rtol=1e-5):
        raise ValueError(f"log_q_fn(samples) mismatch on '{name}'")

    n, d = samples.shape
    half = n // 2
    fit_s = samples[:half]
    eval_s = samples[half:]
    eval_lq = log_q[half:]

    mu = np.mean(fit_s, axis=0)
    emp_cov = np.cov(fit_s, rowvar=False)
    cov = 0.7 * emp_cov + 0.3 * np.diag(np.diag(emp_cov)) + 1e-3 * np.eye(d)
    chol = np.linalg.cholesky(cov)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))

    def log_g(x: np.ndarray) -> np.ndarray:
        sol = np.linalg.solve(chol, (x - mu[None, :]).T)
        return -0.5 * (d * np.log(2.0 * np.pi) + log_det + np.sum(sol**2, axis=0))

    rng = np.random.default_rng(seed + 4242)
    m_g = len(eval_s)
    x_g = mu[None, :] + rng.standard_normal((m_g, d)) @ chol.T
    lq_g = np.asarray(log_q_fn(x_g), dtype=np.float64)
    check_no_nans(lq_g, name=f"log_q_fn(x_g) on '{name}'")

    s1 = expit(log_g(eval_s) - eval_lq)
    s2 = expit(lq_g - log_g(x_g))
    se = float(np.sqrt(np.var(s1, ddof=1) / m_g + np.var(s2, ddof=1) / m_g))
    diff = abs(float(np.mean(s1)) - float(np.mean(s2)))
    if diff > max(5.0 * se, 0.05):
        raise ValueError(
            f"Proposal normalization check failed on '{name}': "
            f"|E_q[g/(g+q)] - E_g[q/(g+q)]|={diff:.4f} > {max(5.0 * se, 0.05):.4f}"
        )


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _evaluate_target(name: str, base_seed: int) -> dict[str, float]:
    target = _resolve_target(name)
    ref = _get_reference_samples(target)
    ref_std = np.maximum(np.std(ref, axis=0), 1e-6)
    vmap_lp = jax.jit(jax.vmap(target.log_prob))

    ess_ratios: list[float] = []
    k_hats: list[float] = []
    swds: list[float] = []
    evals_list: list[float] = []

    for rep in range(N_REPLICATES):
        seed = base_seed + rep * 17
        counted = CountedTarget(target, max_evals=MAX_EVALS_PER_REPLICATE)
        samples, log_q, log_q_fn = rg_importance_sample(counted, target.dim, N_SAMPLES, seed)

        check_no_nans(samples, name=f"samples({name})")
        check_no_nans(log_q, name=f"log_q({name})")
        if samples.shape != (N_SAMPLES, target.dim):
            raise ValueError(f"Expected samples shape {(N_SAMPLES, target.dim)}, got {samples.shape}")
        if log_q.shape != (N_SAMPLES,):
            raise ValueError(f"Expected log_q shape {(N_SAMPLES,)}, got {log_q.shape}")

        _check_proposal_normalized(samples, log_q, log_q_fn, seed, name)

        if counted.total_calls + N_SAMPLES > MAX_EVALS_PER_REPLICATE:
            raise ValueError(f"Evaluation budget exceeded on '{name}'")
        log_p = np.asarray(vmap_lp(jnp.asarray(samples, dtype=jnp.float64)), dtype=np.float64)
        check_no_nans(log_p, name=f"log_p({name})")
        lw = log_p - log_q
        check_no_nans(lw, name=f"log_weights({name})")

        w_norm = np.exp(lw - logsumexp(lw))
        check_normalized_weights(w_norm)

        ess_val = is_ess(lw)
        ess_ratios.append(ess_val / float(N_SAMPLES))
        k_val = pareto_khat(lw)
        k_hats.append(min(float(k_val), 2.0) if np.isfinite(k_val) else 2.0)

        rng = np.random.default_rng(seed + 999)
        idx = rng.choice(N_SAMPLES, size=N_SAMPLES, replace=True, p=w_norm)
        swd = sliced_wasserstein_distance(samples[idx] / ref_std, ref / ref_std, seed=seed)
        swds.append(float(swd))
        evals_list.append(float(counted.total_calls + N_SAMPLES))

    mean_ess_ratio = float(np.mean(ess_ratios))
    mean_k = float(np.mean(k_hats))
    mean_swd = float(np.mean(swds))
    score = mean_ess_ratio - 0.1 * mean_k - 0.2 * mean_swd
    return {
        "score": float(score),
        "ess_ratio": mean_ess_ratio,
        "k_hat": mean_k,
        "swd": mean_swd,
        "evals": float(np.mean(evals_list)),
    }


def _evaluate_split(target_names: list[str], base_seed: int) -> dict[str, float]:
    per_target = [_evaluate_target(n, base_seed + idx * 100) for idx, n in enumerate(target_names)]
    return {
        "score": float(np.mean([m["score"] for m in per_target])),
        "ess_ratio": float(np.mean([m["ess_ratio"] for m in per_target])),
        "k_hat": float(np.mean([m["k_hat"] for m in per_target])),
        "swd": float(np.mean([m["swd"] for m in per_target])),
        "evals": float(np.mean([m["evals"] for m in per_target])),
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
    parser = argparse.ArgumentParser(description="Evaluate 35_rg_posterior_flows")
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
            f"hi_ess/M={hi['ess_ratio']:.4f} hi_k={hi['k_hat']:.3f} hi_swd={hi['swd']:.4f} "
            f"ho_ess/M={ho['ess_ratio']:.4f} ho_k={ho['k_hat']:.3f} ho_swd={ho['swd']:.4f} "
            f"evals={hi['evals']:.0f}"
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
