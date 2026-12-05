"""[IMMUTABLE] Evaluation harness for 110_model_fep_graph (FEP Cycle-Closure Multi-Model Bayes)."""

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
from model_fep_graph import (  # noqa: E402
    ModelSpec,
    estimate_model_family,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 120.0
MAX_WALL_SEC = 45.0
MAX_EVALS_PER_MODEL = 20_000
N_MODELS = 16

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
class ModelSuite:
    name: str
    models: list[ModelSpec]
    true_log_z: np.ndarray  # (M,)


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


def _exact_linear_gaussian_log_z(x: np.ndarray, y: np.ndarray, prior_sd: float, noise_sd: float) -> float:
    """Exact marginal likelihood log p(y) for y | theta ~ N(X theta, noise_sd^2 I), theta ~ N(0, prior_sd^2 I)."""
    n = len(y)
    cov_y = (noise_sd**2) * np.eye(n) + (prior_sd**2) * (x @ x.T)
    sign, logdet = np.linalg.slogdet(cov_y)
    assert sign > 0
    quad = float(y @ np.linalg.solve(cov_y, y))
    return float(-0.5 * (n * np.log(2.0 * np.pi) + logdet + quad))


def _make_linear_model(
    name: str,
    param_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    prior_sd: float,
    noise_sd: float,
) -> tuple[ModelSpec, float]:
    x_j = jnp.asarray(x_mat, dtype=jnp.float64)
    y_j = jnp.asarray(y_vec, dtype=jnp.float64)
    n_obs = len(y_vec)
    d = len(param_names)
    inv_2sig2 = 0.5 / (noise_sd**2)
    inv_2tau2 = 0.5 / (prior_sd**2)
    c_lik = -0.5 * n_obs * np.log(2.0 * np.pi * (noise_sd**2))
    c_pri = -0.5 * d * np.log(2.0 * np.pi * (prior_sd**2))

    def log_prob(theta: jax.Array) -> jax.Array:
        resid = y_j - (x_j @ theta)
        ll = c_lik - inv_2sig2 * jnp.sum(resid**2)
        lp = c_pri - inv_2tau2 * jnp.sum(theta**2)
        return ll + lp

    true_lz = _exact_linear_gaussian_log_z(x_mat, y_vec, prior_sd, noise_sd)
    return ModelSpec(name=name, param_names=param_names, log_prob=log_prob), true_lz


def _make_bimodal_linear_model(
    name: str,
    param_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    prior_sd: float,
    noise_sd: float,
    shift_vec: np.ndarray,
) -> tuple[ModelSpec, float]:
    """2-component mixture prior 0.5*N(-shift, tau^2 I) + 0.5*N(+shift, tau^2 I) with Gaussian likelihood."""
    x_j = jnp.asarray(x_mat, dtype=jnp.float64)
    y_j = jnp.asarray(y_vec, dtype=jnp.float64)
    s_j = jnp.asarray(shift_vec, dtype=jnp.float64)
    n_obs = len(y_vec)
    d = len(param_names)
    inv_2sig2 = 0.5 / (noise_sd**2)
    inv_2tau2 = 0.5 / (prior_sd**2)
    c_lik = -0.5 * n_obs * np.log(2.0 * np.pi * (noise_sd**2))
    c_pri = -0.5 * d * np.log(2.0 * np.pi * (prior_sd**2))

    def log_prob(theta: jax.Array) -> jax.Array:
        resid = y_j - (x_j @ theta)
        ll = c_lik - inv_2sig2 * jnp.sum(resid**2)
        lp1 = c_pri - inv_2tau2 * jnp.sum((theta - s_j) ** 2)
        lp2 = c_pri - inv_2tau2 * jnp.sum((theta + s_j) ** 2)
        lp = jnp.logaddexp(lp1, lp2) - jnp.log(2.0)
        return ll + lp

    # Exact marginal likelihood: 0.5 * p_1(y) + 0.5 * p_2(y)
    lz1 = _exact_linear_gaussian_log_z(x_mat, y_vec - x_mat @ shift_vec, prior_sd, noise_sd)
    lz2 = _exact_linear_gaussian_log_z(x_mat, y_vec + x_mat @ shift_vec, prior_sd, noise_sd)
    m = max(lz1, lz2)
    true_lz = float(m + np.log(0.5 * (np.exp(lz1 - m) + np.exp(lz2 - m))))
    return ModelSpec(name=name, param_names=param_names, log_prob=log_prob), true_lz


def _build_held_in_suite() -> ModelSuite:
    """16-model varying-dimension GLM discovery suite (all subsets of 4 covariates + intercept, 2 prior scales)."""
    rng = np.random.default_rng(110)
    n_obs = 40
    x_raw = rng.standard_normal((n_obs, 4))
    # Correlated covariates so conditional pseudo-priors matter
    x_raw[:, 1] = 0.6 * x_raw[:, 0] + 0.8 * x_raw[:, 1]
    x_raw[:, 3] = 0.5 * x_raw[:, 2] + 0.866 * x_raw[:, 3]
    x_full = np.column_stack([np.ones(n_obs), x_raw, x_raw[:, 0] * x_raw[:, 2]])
    all_names = ("b0", "b1", "b2", "b3", "b4", "b13")
    true_beta = np.array([0.5, 0.8, -0.4, 0.3, 0.0, 0.5])
    noise_sd = 0.8
    y = x_full @ true_beta + rng.normal(0.0, noise_sd, size=n_obs)

    # 8 feature subsets x 2 prior scales = 16 candidate models (dims 2..6)
    subsets = [
        (0, 1),
        (0, 1, 2),
        (0, 1, 3),
        (0, 1, 2, 3),
        (0, 1, 3, 5),
        (0, 1, 2, 3, 4),
        (0, 1, 2, 3, 5),
        (0, 1, 2, 3, 4, 5),
    ]
    prior_scales = [0.7, 1.4]
    models: list[ModelSpec] = []
    true_lzs: list[float] = []
    for s_idx, cols in enumerate(subsets):
        for p_idx, tau in enumerate(prior_scales):
            pnames = tuple(all_names[c] for c in cols)
            m, lz = _make_linear_model(
                f"glm_s{s_idx}_p{p_idx}",
                pnames,
                x_full[:, cols],
                y,
                prior_sd=tau,
                noise_sd=noise_sd,
            )
            models.append(m)
            true_lzs.append(lz)

    return ModelSuite(name="nested_glm_16", models=models, true_log_z=np.array(true_lzs, dtype=np.float64))


def _build_held_out_suite() -> ModelSuite:
    """16-model mixed unimodal + genuinely bimodal hierarchical discovery suite with exact analytical log Z."""
    rng = np.random.default_rng(220)
    n_obs = 36
    x_raw = rng.standard_normal((n_obs, 5))
    x_raw[:, 2] = 0.5 * x_raw[:, 0] + 0.866 * x_raw[:, 2]
    x_full = np.column_stack([np.ones(n_obs), x_raw])
    all_names = ("a0", "a1", "a2", "a3", "a4", "a5")
    true_beta = np.array([0.0, 0.7, 0.2, -0.5, 0.4, 0.0])
    noise_sd = 1.6
    y = x_full @ true_beta + rng.normal(0.0, noise_sd, size=n_obs)
    y = y - np.mean(y)

    subsets = [
        (0, 1, 2),
        (0, 1, 3),
        (0, 1, 2, 3),
        (0, 1, 3, 4),
        (0, 1, 2, 3, 4),
        (0, 1, 2, 4, 5),
        (0, 1, 3, 4, 5),
        (0, 1, 2, 3, 4, 5),
    ]
    models: list[ModelSpec] = []
    true_lzs: list[float] = []
    for s_idx, cols in enumerate(subsets):
        pnames = tuple(all_names[c] for c in cols)
        # Unimodal variant
        m_u, lz_u = _make_linear_model(
            f"hier_u{s_idx}",
            pnames,
            x_full[:, cols],
            y,
            prior_sd=1.0,
            noise_sd=noise_sd,
        )
        models.append(m_u)
        true_lzs.append(lz_u)

        # Genuinely bimodal posterior variant (Mahalanobis separation > 5.5, balanced mode weights)
        shift = np.zeros(len(cols), dtype=np.float64)
        shift[0] = 4.2
        m_b, lz_b = _make_bimodal_linear_model(
            f"hier_b{s_idx}",
            pnames,
            x_full[:, cols],
            y,
            prior_sd=0.6,
            noise_sd=noise_sd,
            shift_vec=shift,
        )
        models.append(m_b)
        true_lzs.append(lz_b)

    return ModelSuite(name="hierarchical_mixed_16", models=models, true_log_z=np.array(true_lzs, dtype=np.float64))


def _compute_cycle_holonomies(
    cycles: list[list[tuple[int, int]]],
    delta_hat: np.ndarray,
    var_hat: np.ndarray,
) -> np.ndarray:
    """Immutable harness holonomy computation: |sum_C sgn_e delta_e| / sqrt(sum_C var_e)."""
    hols = []
    for cyc in cycles:
        c_sum = sum(sgn * float(delta_hat[e_idx]) for e_idx, sgn in cyc)
        c_var = sum(max(float(var_hat[e_idx]), 1e-12) for e_idx, _ in cyc)
        hols.append(abs(c_sum) / np.sqrt(c_var))
    return np.array(hols, dtype=np.float64)


def _evaluate_synthetic_alarm_recall(res: dict, seed: int, holonomy_threshold: float = 3.0) -> float:
    """Inject synthetic mode-drop corruptions into graph edges and measure cycle-closure alarm recall.

    Computes cycle holonomies directly in the immutable harness, requires the uncorrupted
    graph to be alarm-free first, and only credits an alarm when at least one cycle
    containing the corrupted edge exceeds the holonomy threshold.
    """
    graph = res.get("graph")
    if graph is None:
        return 0.0
    edges = graph["edges"]
    cycles = graph["cycles"]
    delta_hat = np.asarray(graph["delta_hat"], dtype=np.float64)
    var_hat = np.asarray(graph["var_hat"], dtype=np.float64)
    if len(cycles) == 0 or len(edges) == 0:
        return 0.0

    # Clean graph must not already be alarming
    clean_hols = _compute_cycle_holonomies(cycles, delta_hat, var_hat)
    if np.any(clean_hols > holonomy_threshold):
        return 0.0

    rng = np.random.default_rng(seed)
    n_trials = 12
    cycle_edges = sorted({e_idx for cyc in cycles for e_idx, _ in cyc})
    if not cycle_edges:
        return 0.0

    detected = 0
    for t in range(n_trials):
        corrupted_edge = int(cycle_edges[t % len(cycle_edges)])
        corrupted_delta = delta_hat.copy()
        sign = 1.0 if (t % 2 == 0) else -1.0
        bias = sign * float(rng.uniform(1.5, 2.5))
        corrupted_delta[corrupted_edge] += bias
        hols = _compute_cycle_holonomies(cycles, corrupted_delta, var_hat)
        affected_cycles = [
            c_idx for c_idx, cyc in enumerate(cycles) if any(e_idx == corrupted_edge for e_idx, _ in cyc)
        ]
        if affected_cycles and np.any(hols[affected_cycles] > holonomy_threshold):
            detected += 1
    return float(detected) / float(n_trials)


def evaluate_suite(suite: ModelSuite, seed: int) -> dict[str, float | bool]:
    metered_models: list[ModelSpec] = []
    cts: list[MeteredTarget] = []
    for m in suite.models:
        tgt = Target(name=m.name, dim=m.dim, split=suite.name, log_prob=m.log_prob)  # type: ignore[arg-type]
        ct = MeteredTarget(tgt, max_evals=MAX_EVALS_PER_MODEL)
        cts.append(ct)
        metered_models.append(ModelSpec(name=m.name, param_names=m.param_names, log_prob=ct.log_prob))

    t0 = time.perf_counter()
    res = estimate_model_family(
        metered_models,
        plan_key=jax.random.PRNGKey(seed),
        exec_key=jax.random.PRNGKey(seed + 10_000),
    )
    wall_sec = time.perf_counter() - t0

    log_z_hat = np.asarray(res["log_z"], dtype=np.float64)
    check_no_nans(log_z_hat, name=f"{suite.name}_log_z")
    if log_z_hat.shape != (len(suite.models),):
        raise ValueError(f"{suite.name}: expected log_z shape {(len(suite.models),)}, got {log_z_hat.shape}")

    # Evaluate all M*(M-1)/2 pairwise log-Bayes factors
    pair_errs: list[float] = []
    M = len(suite.models)
    for i in range(M):
        for j in range(i + 1, M):
            est_bf = float(log_z_hat[j] - log_z_hat[i])
            true_bf = float(suite.true_log_z[j] - suite.true_log_z[i])
            pair_errs.append(est_bf - true_bf)
    errs = np.array(pair_errs, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(errs**2)))
    max_err = float(np.max(np.abs(errs)))
    mean_bias = float(abs(np.mean(errs)))
    total_evals = int(sum(ct.total_calls for ct in cts))

    alarm_recall = _evaluate_synthetic_alarm_recall(res, seed=seed + 500)
    gate_pass = bool(
        rmse <= 0.60
        and max_err <= 2.2
        and mean_bias <= 0.25
        and alarm_recall > 0.80
        and total_evals <= N_MODELS * MAX_EVALS_PER_MODEL
    )

    score = float(-rmse - 0.1 * max_err - 0.02 * wall_sec)
    return {
        "score": score,
        "rmse": rmse,
        "max_err": max_err,
        "alarm_recall": alarm_recall,
        "total_evals": float(total_evals),
        "wall_sec": float(wall_sec),
        "gate_pass": gate_pass,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_suite(_build_held_in_suite(), seed=0),
        "held_out": evaluate_suite(_build_held_out_suite(), seed=100),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 110_model_fep_graph")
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
            f"hi_rmse={hi['rmse']:.4f} hi_recall={hi['alarm_recall']:.2f} hi_evals={int(hi['total_evals'])} "
            f"ho_rmse={ho['rmse']:.4f} ho_recall={ho['alarm_recall']:.2f} ho_evals={int(ho['total_evals'])}"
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
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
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
