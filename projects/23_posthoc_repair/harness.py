"""[IMMUTABLE] Evaluation harness for 23_posthoc_repair."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repair import repair_proposal  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_EVALS_FIT = 500
N_EVAL_DRAWS = 512
MAX_WALL_SEC = 30.0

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


def _verify_proposal_normalization(
    proposal: object,
    draws_a: np.ndarray,
    log_q_a: np.ndarray,
    draws_b: np.ndarray,
    prob_file: str,
) -> None:
    """Sanity-check that proposal.sample is stochastic and log_prob is normalized."""
    del proposal
    if np.allclose(draws_a, draws_b, atol=1e-12):
        raise ValueError(f"Proposal sample() is deterministic across keys on {prob_file}")

    # Monte Carlo identity: E_q[r(x) / q(x)] == 1 for any normalized reference r(x).
    # Fit a full-covariance Gaussian r(x) on independent draws_b.
    dim = draws_a.shape[1]
    mu = np.mean(draws_b, axis=0)
    cov = np.cov(draws_b, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov_reg = 0.5 * (cov + cov.T) + 1e-5 * np.eye(dim)
    scale_tril = np.linalg.cholesky(cov_reg)
    diff = np.linalg.solve(scale_tril, (draws_a - mu[None, :]).T).T
    log_r = -0.5 * (
        dim * np.log(2.0 * np.pi)
        + 2.0 * float(np.sum(np.log(np.diag(scale_tril))))
        + np.sum(diff**2, axis=-1)
    )

    log_ratio = log_r - log_q_a
    log_mean_ratio = float(logsumexp(log_ratio) - np.log(len(log_ratio)))
    if not np.isfinite(log_mean_ratio) or abs(log_mean_ratio) > 4.0:
        raise ValueError(
            f"Proposal log_prob failed normalization sanity check on {prob_file}: "
            f"log E_q[r/q] = {log_mean_ratio:.3f}"
        )


def _evaluate_split(entries: list[dict], cache_dir: Path) -> dict[str, float]:
    khats: list[float] = []
    ess_fracs: list[float] = []
    evals_used: list[int] = []

    for entry in entries:
        data = np.load(cache_dir / entry["file"], allow_pickle=False)
        mean = np.asarray(data["mean"], dtype=np.float64)
        cov = np.asarray(data["cov"], dtype=np.float64)
        scale_tril = np.asarray(data["scale_tril"], dtype=np.float64)
        target_name = str(data["target_name"])
        prob_id = int(entry["prob_id"])

        target = get_target(target_name)
        counted = CountedTarget(target, max_evals=MAX_EVALS_FIT)

        fit_key = jax.random.PRNGKey(1000 + prob_id)
        eval_key_a = jax.random.PRNGKey(2000 + prob_id)
        eval_key_b = jax.random.PRNGKey(3000 + prob_id)

        proposal = repair_proposal(mean, cov, scale_tril, counted, fit_key)
        calls_after_fit = counted.total_calls
        if calls_after_fit > MAX_EVALS_FIT:
            raise BudgetExceededError(
                f"Used {calls_after_fit} > {MAX_EVALS_FIT} on {entry['file']}"
            )

        draws = np.asarray(proposal.sample(eval_key_a, N_EVAL_DRAWS), dtype=np.float64)
        draws_b = np.asarray(proposal.sample(eval_key_b, N_EVAL_DRAWS), dtype=np.float64)
        log_q = np.asarray(proposal.log_prob(draws), dtype=np.float64).ravel()

        if counted.total_calls != calls_after_fit:
            raise ValueError(
                f"Proposal sample/log_prob must not call CountedTarget ({entry['file']})"
            )

        dim = mean.shape[0]
        if draws.shape != (N_EVAL_DRAWS, dim):
            raise ValueError(f"Expected draws shape {(N_EVAL_DRAWS, dim)}, got {draws.shape}")
        if log_q.shape != (N_EVAL_DRAWS,):
            raise ValueError(f"Expected log_q shape {(N_EVAL_DRAWS,)}, got {log_q.shape}")

        check_no_nans(draws, name=f"draws({entry['file']})")
        check_no_nans(log_q, name=f"log_q({entry['file']})")
        _verify_proposal_normalization(proposal, draws, log_q, draws_b, entry["file"])

        # Evaluate exact target log_prob on the M=512 proposal draws
        log_p_fn = jax.jit(jax.vmap(target.log_prob))
        log_p = np.asarray(log_p_fn(jnp.asarray(draws)), dtype=np.float64)

        log_weights = log_p - log_q
        if not np.all(np.isfinite(log_weights)):
            k_hat = float("inf")
            ess_val = 1.0
        else:
            k_hat = float(pareto_khat(log_weights))
            ess_val = float(is_ess(log_weights))

        khats.append(k_hat)
        ess_fracs.append(ess_val / N_EVAL_DRAWS)
        evals_used.append(calls_after_fit)

    khats_arr = np.asarray(khats, dtype=np.float64)
    ess_arr = np.asarray(ess_fracs, dtype=np.float64)

    frac_good = float(np.mean(khats_arr < 0.5))
    mean_ess_frac = float(np.mean(ess_arr))
    capped_khat = float(np.mean(np.minimum(khats_arr, 2.0)))
    composite = frac_good + 0.5 * mean_ess_frac - 0.1 * capped_khat

    return {
        "composite": composite,
        "frac_khat_lt_05": frac_good,
        "mean_ess_frac": mean_ess_frac,
        "mean_khat": capped_khat,
        "mean_evals": float(np.mean(evals_used)),
    }


def run_experiment() -> dict[str, object]:
    cache_dir = get_cache_dir() / "p23_repair"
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
    parser = argparse.ArgumentParser(description="Evaluate 23_posthoc_repair")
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
        gate_pass = wall <= MAX_WALL_SEC
        summary = (
            f"hi_k<0.5={hi['frac_khat_lt_05']:.3f} hi_ess={hi['mean_ess_frac']:.3f} hi_k={hi['mean_khat']:.3f} "
            f"ho_k<0.5={ho['frac_khat_lt_05']:.3f} ho_ess={ho['mean_ess_frac']:.3f} ho_k={ho['mean_khat']:.3f} "
            f"mean_evals={hi['mean_evals']:.1f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["composite"]),
                float(ho["composite"]),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL (wall)"
        print(
            f"[{tag}] held_in_score={hi['composite']:.6f} "
            f"held_out_score={ho['composite']:.6f} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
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
