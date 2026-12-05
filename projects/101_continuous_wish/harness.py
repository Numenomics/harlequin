"""[IMMUTABLE] Evaluation harness for 101_continuous_wish."""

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
from scipy.special import gammaln, ndtr
from scipy.stats import t as scipy_t
from scipy.stats import truncnorm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from continuous_wish import solve_evidence_and_posterior  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_LOG_Z_ERR = 2.5
MAX_EVALS = 20_000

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
class CubeProblem:
    name: str
    dim: int
    split: str
    log_lik_fn: Callable[[jax.Array], jax.Array]
    log_z_true: float
    exact_posterior: Callable[[np.random.Generator, int], np.ndarray]


def _make_cube_gmm(
    name: str,
    dim: int,
    split: str,
    means_np: np.ndarray,
    scales_np: np.ndarray,
    weights_np: np.ndarray,
) -> CubeProblem:
    means = jnp.asarray(means_np, dtype=jnp.float64)
    scales = jnp.asarray(scales_np, dtype=jnp.float64)
    log_weights = jnp.log(jnp.asarray(weights_np, dtype=jnp.float64))
    log_norm = -0.5 * dim * jnp.log(2.0 * jnp.pi) - jnp.sum(jnp.log(scales), axis=-1)

    def log_lik_fn(theta: jax.Array) -> jax.Array:
        z = (theta[None, :] - means) / scales
        comp_lp = -0.5 * jnp.sum(z**2, axis=-1) + log_norm
        return jax.scipy.special.logsumexp(log_weights + comp_lp)

    # Exact integral over [0, 1]^d
    comp_z = np.prod(ndtr((1.0 - means_np) / scales_np) - ndtr((0.0 - means_np) / scales_np), axis=-1)
    z_true = float(np.sum(weights_np * comp_z))
    log_z_true = float(np.log(z_true))
    post_weights = (weights_np * comp_z) / z_true

    def exact_posterior(rng: np.random.Generator, n: int) -> np.ndarray:
        k_idx = rng.choice(len(post_weights), size=n, p=post_weights)
        out = np.empty((n, dim), dtype=np.float64)
        for k in range(len(post_weights)):
            mask = k_idx == k
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            for j in range(dim):
                a = (0.0 - means_np[k, j]) / scales_np[k, j]
                b = (1.0 - means_np[k, j]) / scales_np[k, j]
                out[mask, j] = truncnorm.rvs(
                    a, b, loc=means_np[k, j], scale=scales_np[k, j], size=cnt, random_state=rng
                )
        return out

    return CubeProblem(
        name=name,
        dim=dim,
        split=split,
        log_lik_fn=log_lik_fn,
        log_z_true=log_z_true,
        exact_posterior=exact_posterior,
    )


def _make_cube_student_t(
    name: str,
    dim: int,
    split: str,
    loc_np: np.ndarray,
    scale_np: np.ndarray,
    df: float,
) -> CubeProblem:
    loc = jnp.asarray(loc_np, dtype=jnp.float64)
    scale = jnp.asarray(scale_np, dtype=jnp.float64)
    log_norm = float(
        dim * (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi))
        - np.sum(np.log(scale_np))
    )

    def log_lik_fn(theta: jax.Array) -> jax.Array:
        z = (theta - loc) / scale
        return -0.5 * (df + 1.0) * jnp.sum(jnp.log1p((z**2) / df)) + log_norm

    cdf_lo = scipy_t.cdf((0.0 - loc_np) / scale_np, df=df)
    cdf_hi = scipy_t.cdf((1.0 - loc_np) / scale_np, df=df)
    z_true = float(np.prod(cdf_hi - cdf_lo))
    log_z_true = float(np.log(z_true))

    def exact_posterior(rng: np.random.Generator, n: int) -> np.ndarray:
        u = rng.uniform(0.0, 1.0, size=(n, dim))
        p = cdf_lo[None, :] + u * (cdf_hi - cdf_lo)[None, :]
        return loc_np[None, :] + scale_np[None, :] * scipy_t.ppf(p, df=df)

    return CubeProblem(
        name=name,
        dim=dim,
        split=split,
        log_lik_fn=log_lik_fn,
        log_z_true=log_z_true,
        exact_posterior=exact_posterior,
    )


def _build_problems() -> list[CubeProblem]:
    # Held-in: 4D 4-mode mixture, 6D Gaussian
    m1 = np.full((4, 4), 0.5)
    m1[:, :2] = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]])
    p1 = _make_cube_gmm(
        "unit_cube_gmm_4d_4mode",
        4,
        "held_in",
        m1,
        np.full((4, 4), 0.07),
        np.array([0.25, 0.25, 0.25, 0.25]),
    )
    p2 = _make_cube_gmm(
        "unit_cube_gaussian_6d",
        6,
        "held_in",
        np.full((1, 6), 0.5),
        np.full((1, 6), 0.10),
        np.array([1.0]),
    )

    # Held-out: 4D 6-mode mixture, 8D anisotropic Gaussian
    m3 = np.full((6, 4), 0.5)
    m3[:, :2] = np.array(
        [[0.2, 0.2], [0.2, 0.5], [0.2, 0.8], [0.8, 0.2], [0.8, 0.5], [0.8, 0.8]]
    )
    p3 = _make_cube_gmm(
        "unit_cube_gmm_4d_6mode",
        4,
        "held_out",
        m3,
        np.full((6, 4), 0.06),
        np.array([0.15, 0.20, 0.15, 0.20, 0.15, 0.15]),
    )
    aniso_scales = np.geomspace(0.05, 0.20, 8)[None, :]
    p4 = _make_cube_gmm(
        "unit_cube_aniso_gaussian_8d",
        8,
        "held_out",
        np.full((1, 8), 0.5),
        aniso_scales,
        np.array([1.0]),
    )
    p5 = _make_cube_student_t(
        "unit_cube_student_t_4d",
        4,
        "held_out",
        np.array([0.45, 0.55, 0.45, 0.55]),
        np.array([0.07, 0.08, 0.07, 0.08]),
        df=3.5,
    )
    return [p1, p2, p3, p4, p5]


PROBLEMS = _build_problems()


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


def evaluate_split(split: str) -> dict[str, float | bool]:
    z_errs: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, prob in enumerate(p for p in PROBLEMS if p.split == split):
        tgt = Target(name=prob.name, dim=prob.dim, split=prob.split, log_prob=prob.log_lik_fn)  # type: ignore[arg-type]
        mt = MeteredTarget(tgt, max_evals=MAX_EVALS)
        log_z_hat, draws = solve_evidence_and_posterior(
            mt.log_prob, prob.dim, seed=idx, max_evals=MAX_EVALS
        )
        draws = np.asarray(draws, dtype=np.float64)
        check_no_nans(draws, name=f"{prob.name}_draws")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{prob.name}: non-finite log_z_hat")
        if not np.all((draws >= 0.0) & (draws <= 1.0)):
            raise ValueError(f"{prob.name}: draws outside [0, 1]^d")

        ref = prob.exact_posterior(np.random.default_rng(100 + idx), 2000)
        z_err = abs(float(log_z_hat) - prob.log_z_true)
        swd = sliced_wasserstein_distance(draws, ref)
        mean_err = float(np.linalg.norm(np.mean(draws, axis=0) - np.mean(ref, axis=0)))

        if z_err > MAX_LOG_Z_ERR:
            gates_ok = False
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=1.0, max_moment_err=1.0)
        z_errs.append(z_err)
        swds.append(swd)

    score = float(-(np.mean(z_errs) + np.mean(swds)))
    return {
        "score": score,
        "mean_z_err": float(np.mean(z_errs)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split("held_in"), "held_out": evaluate_split("held_out")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 101_continuous_wish")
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
            f"hi_z_err={hi['mean_z_err']:.4f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_z_err={ho['mean_z_err']:.4f} ho_swd={ho['mean_swd']:.4f}"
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
