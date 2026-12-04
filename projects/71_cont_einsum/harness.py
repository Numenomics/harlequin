"""[IMMUTABLE] Harness for Project 71: Continuous Einsum Marginalization (T2, Functional).

Evaluates marginal inference of global parameters over continuous nuisance
variables on hierarchical linear-Gaussian models with exact analytical
marginalized posteriors.
Hard Gate: Quadrature/marginalization error check + finite moments/SWD.
Metric: global_ess_per_sec - 2.0 * mean_err.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cont_einsum import infer_global_marginal
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["hier_lg_4_20"]
HELD_OUT_TARGETS = ["hier_lg_6_40"]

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


class HierarchicalLGModel:
    """Hierarchical linear-Gaussian model with exact closed-form marginal p(theta | y)."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "hier_lg_4_20":
            self.d_global, self.d_nuisance, seed_t = 4, 20, 7101
        elif name == "hier_lg_6_40":
            self.d_global, self.d_nuisance, seed_t = 6, 40, 7102
        else:
            raise ValueError(f"Unknown target: {name}")

        self.dim = self.d_global + self.d_nuisance
        rng = np.random.default_rng(seed_t)

        self.sigma_theta = 1.5
        self.sigma_z = 0.5
        self.sigma_y = 0.6

        self.A = rng.normal(0.0, 0.35, size=(self.d_nuisance, self.d_global))
        self.y = rng.normal(0.0, 1.0, size=(self.d_nuisance,))

        # Joint precision matrix over (theta, z)
        # log p(theta, z, y) = -0.5 * (||theta||^2/st^2 + ||z - A theta||^2/sz^2 + ||y - z||^2/sy^2) + const
        p_tt = (1.0 / self.sigma_theta**2) * np.eye(self.d_global) + (1.0 / self.sigma_z**2) * (self.A.T @ self.A)
        p_tz = -(1.0 / self.sigma_z**2) * self.A.T
        p_zz = (1.0 / self.sigma_z**2 + 1.0 / self.sigma_y**2) * np.eye(self.d_nuisance)

        self._prec = np.block([[p_tt, p_tz], [p_tz.T, p_zz]])
        rhs = np.concatenate([np.zeros(self.d_global), self.y / (self.sigma_y**2)])
        self._joint_mean = np.linalg.solve(self._prec, rhs)
        self._joint_cov = np.linalg.inv(self._prec)

        # Exact analytical marginal p(theta | y)
        self.true_global_mean = self._joint_mean[: self.d_global]
        self.true_global_cov = self._joint_cov[: self.d_global, : self.d_global]

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        diff = arr - self._joint_mean
        g = -(self._prec @ diff)
        lp = 0.5 * float(diff @ g)
        return lp, g

    def log_prob(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.eval_count += 1
        diff = arr - self._joint_mean
        return -0.5 * float(diff @ (self._prec @ diff))

    def sample_global_reference(self, n_samples: int = 1024, seed: int = 7100) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.true_global_mean, self.true_global_cov, size=n_samples)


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


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    ess_secs: list[float] = []
    errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        model = HierarchicalLGModel(name)
        ref = model.sample_global_reference(n_samples=1024, seed=7100 + idx)

        t_start = time.perf_counter()
        out = infer_global_marginal(model, seed=710 + idx + seed_offset)
        elapsed = max(time.perf_counter() - t_start, 1e-4)

        if model.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {model.total_calls} > {MAX_EVALS_PER_TARGET}")

        chains = np.asarray(out["global_chains"], dtype=np.float64)
        check_no_nans(chains, name=f"{name}_global_chains")
        flat = chains.reshape(-1, model.d_global)

        ess = min_ess(chains)
        ess_per_sec = ess / elapsed
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - model.true_global_mean) / np.sqrt(model.d_global))
        swd = sliced_wasserstein_distance(flat, ref)

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=3.0)
        scores.append(ess_per_sec - 2.0 * mean_err)
        ess_secs.append(ess_per_sec)
        errs.append(mean_err)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_sec": float(np.mean(ess_secs)),
        "mean_err": float(np.mean(errs)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 71: Continuous Einsum harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def _run() -> tuple[dict, dict]:
            hi = evaluate_split(HELD_IN_TARGETS, seed_offset=0)
            ho = evaluate_split(HELD_OUT_TARGETS, seed_offset=100)
            return hi, ho

        hi, ho = run_with_timeout(_run, args.timeout)
        wall = time.perf_counter() - t0
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        notes = (
            f"{args.desc} | hi_ess_s={hi['mean_ess_sec']:.1f} hi_err={hi['mean_err']:.4f} "
            f"ho_ess_s={ho['mean_ess_sec']:.1f} ho_err={ho['mean_err']:.4f}"
        ).strip(" |")
        log_result(args.status if gate_pass else "crash", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in={hi['score']:.6f} held_out={ho['score']:.6f} wall={wall:.2f}s | {notes}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
