"""[IMMUTABLE] Evaluation harness for 102_bayessort (Mixed-Regime Portfolio)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    ExecToken,
    MeteredTarget,
    PhaseViolationError,
    TimeoutError,
    check_no_nans,
    gate_t2_bayessort_portfolio,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402
from timsort_router import solve_bayessort  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 90.0
MAX_WALL_SEC = 60.0
MAX_SWD = 1.5
MAX_TVD = 0.15
EVAL_COST_WEIGHT = 0.5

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
class PortfolioItem:
    name: str
    regime: str
    split: str
    target: Target
    ref_samples: np.ndarray


def _make_iso_gaussian(name: str, dim: int, split: str, shift: float, seed: int) -> PortfolioItem:
    rng = np.random.default_rng(seed)
    mu_np = rng.normal(shift, 0.5, size=dim)
    mu = jnp.asarray(mu_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((theta - mu) ** 2) - 0.5 * dim * jnp.log(2.0 * jnp.pi)

    ref = rng.normal(size=(2000, dim)) + mu_np[None, :]
    t = Target(name=name, dim=dim, split=split, log_prob=log_prob)
    return PortfolioItem(name=name, regime="unimodal", split=split, target=t, ref_samples=ref)


def _make_aniso_gaussian(name: str, dim: int, split: str, cond: float, seed: int) -> PortfolioItem:
    rng = np.random.default_rng(seed)
    scales_np = np.geomspace(1.0 / np.sqrt(cond), 1.0, dim)
    mu_np = rng.normal(0.0, 0.5, size=dim)
    mu = jnp.asarray(mu_np, dtype=jnp.float64)
    inv_var = jnp.asarray(1.0 / (scales_np**2), dtype=jnp.float64)
    log_norm = -0.5 * dim * jnp.log(2.0 * jnp.pi) - float(np.sum(np.log(scales_np)))

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(((theta - mu) ** 2) * inv_var) + log_norm

    ref = mu_np[None, :] + rng.normal(size=(2000, dim)) * scales_np[None, :]
    t = Target(name=name, dim=dim, split=split, log_prob=log_prob)
    return PortfolioItem(name=name, regime="unimodal", split=split, target=t, ref_samples=ref)


def _make_ridge_bayes(name: str, dim: int, split: str, n_obs: int, seed: int) -> PortfolioItem:
    rng = np.random.default_rng(seed)
    x_np = rng.normal(size=(n_obs, dim)) / np.sqrt(dim)
    w_true = rng.normal(0.0, 0.8, size=dim)
    sigma_y = 0.6
    y_np = x_np @ w_true + sigma_y * rng.normal(size=n_obs)

    prec = np.eye(dim) + (x_np.T @ x_np) / (sigma_y**2)
    cov_post = np.linalg.inv(prec)
    mean_post = cov_post @ (x_np.T @ y_np) / (sigma_y**2)

    x_j = jnp.asarray(x_np, dtype=jnp.float64)
    y_j = jnp.asarray(y_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        resid = y_j - x_j @ theta
        return -0.5 * jnp.sum(resid**2) / (sigma_y**2) - 0.5 * jnp.sum(theta**2)

    ref = rng.multivariate_normal(mean_post, cov_post, size=2000)
    t = Target(name=name, dim=dim, split=split, log_prob=log_prob)
    return PortfolioItem(name=name, regime="unimodal", split=split, target=t, ref_samples=ref)


def _make_ar1_gaussian(name: str, dim: int, split: str, rho: float, seed: int) -> PortfolioItem:
    rng = np.random.default_rng(seed)
    idx = np.arange(dim)
    cov_np = rho ** np.abs(idx[:, None] - idx[None, :])
    prec_j = jnp.asarray(np.linalg.inv(cov_np), dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * (theta @ prec_j @ theta)

    ref = rng.multivariate_normal(np.zeros(dim), cov_np, size=2000)
    t = Target(name=name, dim=dim, split=split, log_prob=log_prob)
    return PortfolioItem(name=name, regime="unimodal", split=split, target=t, ref_samples=ref)


def _make_skew_sinh(name: str, dim: int, split: str, skew: float, seed: int) -> PortfolioItem:
    rng = np.random.default_rng(seed)

    def log_prob(theta: jax.Array) -> jax.Array:
        z = jnp.sinh(jnp.arcsinh(theta) - skew)
        log_jac = jnp.sum(jnp.log(jnp.cosh(jnp.arcsinh(theta) - skew)) - 0.5 * jnp.log1p(theta**2))
        return -0.5 * jnp.sum(z**2) + log_jac

    z_ref = rng.normal(size=(2000, dim))
    ref = np.sinh(np.arcsinh(z_ref) + skew)
    t = Target(name=name, dim=dim, split=split, log_prob=log_prob)
    return PortfolioItem(name=name, regime="skewed", split=split, target=t, ref_samples=ref)


def _load_cached_item(name: str, regime: str, split: str) -> PortfolioItem:
    t = get_target(name)
    cache_path = get_cache_dir() / "targets" / f"{name}.npz"
    samples = np.asarray(np.load(cache_path)["samples"], dtype=np.float64)
    return PortfolioItem(name=name, regime=regime, split=split, target=t, ref_samples=samples[:2000])


def _build_portfolio() -> list[PortfolioItem]:
    return [
        # Held-in (10 models: 6 unimodal, 2 skewed, 1 stiff, 1 multimodal)
        _make_iso_gaussian("syn_iso_gaussian_8d", 8, "held_in", shift=0.8, seed=101),
        _make_aniso_gaussian("syn_aniso_gaussian_12d", 12, "held_in", cond=50.0, seed=102),
        _make_ridge_bayes("syn_ridge_bayes_8d", 8, "held_in", n_obs=60, seed=103),
        _make_ridge_bayes("syn_ridge_bayes_12d", 12, "held_in", n_obs=80, seed=104),
        _load_cached_item("german_credit", "unimodal", "held_in"),
        _load_cached_item("ill_cond_gaussian_100d", "unimodal", "held_in"),
        _make_skew_sinh("syn_skew_sinh_8d", 8, "held_in", skew=0.45, seed=105),
        _load_cached_item("rosenbrock_10d", "skewed", "held_in"),
        _load_cached_item("eight_schools", "stiff", "held_in"),
        _load_cached_item("gmm_4mode_10d", "multimodal", "held_in"),
        # Held-out (6 models: 3 unimodal, 1 skewed, 1 stiff, 1 multimodal)
        _make_iso_gaussian("syn_iso_gaussian_10d", 10, "held_out", shift=-0.7, seed=201),
        _make_ridge_bayes("syn_ridge_bayes_10d", 10, "held_out", n_obs=70, seed=202),
        _make_ar1_gaussian("syn_ar1_gaussian_16d", 16, "held_out", rho=0.7, seed=203),
        _load_cached_item("student_t_10d", "skewed", "held_out"),
        _load_cached_item("hier_logistic", "stiff", "held_out"),
        _load_cached_item("gmm_8mode_20d", "multimodal", "held_out"),
    ]


PORTFOLIO = _build_portfolio()


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str,
) -> None:
    file_exists = RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_commit(),
                "status": status,
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _resample_if_weighted(draws: np.ndarray, log_w: np.ndarray, seed: int) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    if len(lw) != len(draws):
        raise ValueError(f"Length mismatch: draws={len(draws)} vs log_w={len(lw)}")
    if np.allclose(lw, lw[0], atol=1e-12):
        return draws
    lw_norm = lw - logsumexp(lw)
    w = np.exp(lw_norm)
    w /= np.sum(w)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(draws), size=min(2000, max(len(draws), 500)), replace=True, p=w)
    return draws[idx]


def evaluate_split(split: str) -> dict[str, Any]:
    items = [p for p in PORTFOLIO if p.split == split]
    per_model: list[dict[str, Any]] = []
    j_total = 0.0
    total_evals = 0
    stages: list[int] = []

    for idx, item in enumerate(items):
        metered = MeteredTarget(item.target)
        tokens = {
            "stage1": ExecToken(f"{item.name}:stage1"),
            "stage2": ExecToken(f"{item.name}:stage2"),
            "stage3": ExecToken(f"{item.name}:stage3"),
            "exec": ExecToken(f"{item.name}:exec"),
        }
        key = jax.random.PRNGKey(1000 * (1 if split == "held_in" else 2) + idx)

        t0 = time.perf_counter()
        out = solve_bayessort(metered, key, tokens)
        dt = time.perf_counter() - t0

        if not tokens["stage1"].consumed:
            raise PhaseViolationError(f"{item.name}: stage1 ExecToken was not consumed.")
        if not tokens["exec"].consumed:
            raise PhaseViolationError(f"{item.name}: terminal exec ExecToken was not consumed.")

        draws = np.asarray(out["draws"], dtype=np.float64)
        log_w = np.asarray(out["log_w"], dtype=np.float64)
        check_no_nans(draws, name=f"{item.name}_draws")
        check_no_nans(log_w, name=f"{item.name}_log_w")

        draws_eval = _resample_if_weighted(draws, log_w, seed=500 + idx)
        swd = sliced_wasserstein_distance(draws_eval, item.ref_samples, seed=42 + idx)

        tvd: float | None = None
        if item.target.mode_centers is not None and item.target.true_weights is not None:
            tvd = mode_weight_tvd(draws_eval, item.target.mode_centers, item.target.true_weights)

        model_ok = bool(np.isfinite(swd) and swd <= MAX_SWD and (tvd is None or tvd <= MAX_TVD))
        evals = metered.total_calls
        total_evals += evals
        j_m = dt + EVAL_COST_WEIGHT * (evals / 1000.0)
        j_total += j_m
        stages.append(int(out.get("stage_used", 3)))

        per_model.append(
            {
                "name": item.name,
                "regime": item.regime,
                "swd": swd,
                "tvd": tvd,
                "evals": evals,
                "wall_sec": dt,
                "stage_used": stages[-1],
                "gate_pass": model_ok,
            }
        )

    port_gate = gate_t2_bayessort_portfolio(per_model, max_swd=MAX_SWD, max_tvd=MAX_TVD)
    return {
        "score": float(-j_total),
        "gate_pass": port_gate.passed,
        "gate_reason": port_gate.reason,
        "total_evals": total_evals,
        "max_swd": float(port_gate.metrics.get("max_swd", 0.0)),
        "max_tvd": float(port_gate.metrics.get("max_tvd", 0.0)),
        "stages": stages,
        "per_model": per_model,
    }


def run_experiment() -> dict[str, dict[str, Any]]:
    return {"held_in": evaluate_split("held_in"), "held_out": evaluate_split("held_out")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 102_bayessort")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--verbose", action="store_true", help="Print per-model breakdown")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_evals={hi['total_evals']} ho_evals={ho['total_evals']} "
            f"hi_max_swd={hi['max_swd']:.3f} ho_max_swd={ho['max_swd']:.3f} "
            f"hi_tvd={hi['max_tvd']:.3f} ho_tvd={ho['max_tvd']:.3f}"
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
        if args.verbose:
            for split_name, sres in (("held_in", hi), ("held_out", ho)):
                print(f"--- {split_name} (gate={sres['gate_pass']}, reason={sres['gate_reason']}) ---")
                for m in sres["per_model"]:
                    print(
                        f"  {m['name']:24s} [{m['regime']:10s}] stg={m['stage_used']} "
                        f"swd={m['swd']:.3f} tvd={m['tvd']} evals={m['evals']:6d} "
                        f"t={m['wall_sec']:.2f}s ok={m['gate_pass']}"
                    )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError, PhaseViolationError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
