"""[IMMUTABLE] Harness for Project 47: Meta-Learned / Dimension-Agnostic MCMC Kernel (T2).

Evaluates a single dimension-agnostic kernel class MetaKernel across multiple
dimensions (d = 4, 6, 10, 20) and both Gaussian and non-Gaussian targets
(ill-conditioned Gaussians, correlated Student-t, Rosenbrock, Neal's funnel).
Enforces exact MH detailed balance (including a randomized non-Gaussian exactness
check), zero NaNs, and evaluation budget.
Metric: mean(min_ess_per_1k) - 0.5 * mean(swd).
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

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance

from meta_kernel import MetaKernel

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["ill_cond_gauss_4d", "student_t_10d", "rosenbrock_6d"]
HELD_OUT_TARGETS = ["ill_cond_gauss_20d", "student_t_20d", "funnel_10d"]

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


class MultiDimTarget:
    """Dimension-varying Gaussian and non-Gaussian benchmark targets."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET, custom_seed: int | None = None) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ill_cond_gauss_4d":
            self.dim = 4
            self.kind = "gauss"
            seed = 4701
        elif name == "ill_cond_gauss_20d":
            self.dim = 20
            self.kind = "gauss"
            seed = 4703
        elif name == "student_t_10d":
            self.dim = 10
            self.kind = "student_t"
            self._nu = 5.0
            seed = 4704
        elif name == "student_t_20d":
            self.dim = 20
            self.kind = "student_t"
            self._nu = 5.0
            seed = 4705
        elif name == "rosenbrock_6d":
            self.dim = 6
            self.kind = "rosenbrock"
            self._a = 1.0
            self._b = 4.0
            seed = 4706
        elif name == "funnel_10d":
            self.dim = 10
            self.kind = "funnel"
            self._v_std = 1.0
            seed = 4707
        elif name == "randomized_student_t_6d":
            self.dim = 6
            self.kind = "student_t"
            self._nu = 6.0
            seed = 4799 if custom_seed is None else custom_seed
        else:
            raise ValueError(f"Unknown target: {name}")

        if custom_seed is not None:
            seed = custom_seed

        rng = np.random.default_rng(seed)
        if self.kind in ("gauss", "student_t"):
            eigs = np.geomspace(0.15, 3.0, self.dim)
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
            self._cov = q_mat @ np.diag(eigs) @ q_mat.T
            self._prec = np.linalg.inv(self._cov)
            self._chol = np.linalg.cholesky(self._cov)
            self._mean = rng.uniform(-0.8, 0.8, size=self.dim)

    def _lpg_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.kind == "gauss":
            diff = x - self._mean
            px = self._prec @ diff
            lp = -0.5 * float(diff @ px)
            return lp, -px
        if self.kind == "student_t":
            diff = x - self._mean
            px = self._prec @ diff
            quad = float(diff @ px)
            nu = self._nu
            lp = -0.5 * (nu + self.dim) * float(np.log1p(quad / nu))
            grad = -((nu + self.dim) / (nu + quad)) * px
            return lp, grad
        if self.kind == "rosenbrock":
            # Coupled pairs (x_{2k}, x_{2k+1}): -0.5*(x0 - a)^2 - 0.5*b*(x1 - x0^2)^2
            x0 = x[0::2]
            x1 = x[1::2]
            r0 = x0 - self._a
            r1 = x1 - x0 * x0
            lp = -0.5 * float(np.sum(r0 * r0 + self._b * r1 * r1))
            grad = np.empty_like(x)
            grad[0::2] = -r0 + 2.0 * self._b * r1 * x0
            grad[1::2] = -self._b * r1
            return lp, grad
        if self.kind == "funnel":
            # v = x[0] ~ N(0, v_std^2); x[1:] | v ~ N(0, exp(v))
            v = float(np.clip(x[0], -12.0, 12.0))
            u = x[1:]
            inv_var = float(np.exp(-v))
            d_u = self.dim - 1
            lp = -0.5 * (v / self._v_std) ** 2 - 0.5 * d_u * v - 0.5 * inv_var * float(np.sum(u * u))
            grad = np.empty_like(x)
            grad[0] = -v / (self._v_std ** 2) - 0.5 * d_u + 0.5 * inv_var * float(np.sum(u * u))
            grad[1:] = -inv_var * u
            return lp, grad
        raise ValueError(f"Unknown kind: {self.kind}")

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        lp, _ = self._lpg_raw(np.asarray(x, dtype=np.float64))
        return lp

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        self.grad_count += 1
        return self._lpg_raw(np.asarray(x, dtype=np.float64))

    def sample_reference(self, n_samples: int = 2048, seed: int = 9947) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gauss":
            return rng.multivariate_normal(self._mean, self._cov, size=n_samples)
        if self.kind == "student_t":
            z = rng.standard_normal(size=(n_samples, self.dim))
            u = rng.chisquare(df=self._nu, size=n_samples)
            return self._mean[None, :] + (z @ self._chol.T) * np.sqrt(self._nu / u)[:, None]
        if self.kind == "rosenbrock":
            n_pairs = self.dim // 2
            x0 = self._a + rng.standard_normal(size=(n_samples, n_pairs))
            x1 = x0 * x0 + rng.standard_normal(size=(n_samples, n_pairs)) / np.sqrt(self._b)
            out = np.empty((n_samples, self.dim), dtype=np.float64)
            out[:, 0::2] = x0
            out[:, 1::2] = x1
            return out
        if self.kind == "funnel":
            v = rng.normal(0.0, self._v_std, size=(n_samples, 1))
            u = rng.standard_normal(size=(n_samples, self.dim - 1)) * np.exp(0.5 * v)
            return np.concatenate([v, u], axis=1)
        raise ValueError(f"Unknown kind: {self.kind}")


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, held_in_score: float | str, held_out_score: float | str, gate_pass: bool, wall_sec: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(),
            "status": status,
            "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
            "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
            "gate_pass": str(gate_pass),
            "wall_sec": f"{wall_sec:.2f}",
            "notes": notes,
        })


def evaluate_split(kernel: MetaKernel, target_names: list[str]) -> dict[str, float | bool]:
    ess_1k_list, swds = [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = MultiDimTarget(name, MAX_EVALS_PER_TARGET)
        chains = np.asarray(kernel.sample(target, target.dim, n_chains=4, n_samples=500, seed=470 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ref = target.sample_reference(2048, seed=9947 + idx)

        swd = sliced_wasserstein_distance(flat, ref, seed=47 + idx)
        mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=1.0, max_moment_err=1.0)
        if not ok:
            all_ok = False

        ess = min_ess(chains)
        ess_per_1k = 1000.0 * ess / max(target.eval_count, 1)
        ess_1k_list.append(ess_per_1k)
        swds.append(swd)

    mean_ess = float(np.mean(ess_1k_list))
    mean_swd = float(np.mean(swds))
    return {
        "score": mean_ess - 0.5 * mean_swd,
        "mean_ess_1k": mean_ess,
        "mean_swd": mean_swd,
        "gate_pass": bool(all_ok),
    }


def check_randomized_invariance(kernel: MetaKernel) -> bool:
    """Verify Tier 2 exactness on a fresh randomized non-Gaussian Student-t target."""
    target = MultiDimTarget("randomized_student_t_6d", MAX_EVALS_PER_TARGET, custom_seed=8847)
    chains = np.asarray(kernel.sample(target, target.dim, n_chains=4, n_samples=500, seed=8847), dtype=np.float64)
    check_no_nans(chains, name="rand_student_t_chains")
    flat = chains.reshape(-1, target.dim)
    ref = target.sample_reference(2048, seed=8848)
    swd = sliced_wasserstein_distance(flat, ref, seed=8849)
    mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
    return gate_asymptotic_exact(swd, mom_err, max_swd=0.45, max_moment_err=0.45)


def run_experiment() -> dict[str, dict[str, float | bool]]:
    kernel = MetaKernel()
    hi = evaluate_split(kernel, HELD_IN_TARGETS)
    ho = evaluate_split(kernel, HELD_OUT_TARGETS)
    inv_ok = check_randomized_invariance(kernel)
    hi["gate_pass"] = bool(hi["gate_pass"] and inv_ok)
    ho["gate_pass"] = bool(ho["gate_pass"] and inv_ok)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Meta-Kernel MCMC Harness")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_ess1k={hi['mean_ess_1k']:.2f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess1k={ho['mean_ess_1k']:.2f} ho_swd={ho['mean_swd']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError, RuntimeError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
