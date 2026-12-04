"""[IMMUTABLE] Harness for Project 27: Gauge-Quotient MCMC (T2).

Evaluates MCMC samplers on rotation/scale-symmetric bilinear and matrix-
factorization targets. Enforces exact symmetry-invariant distributional match
(SWD and moment error on invariant observables), zero NaNs, and eval budget.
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

from gauge_fixer import run_gauge_sampler

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 40_000

HELD_IN_TARGETS = ["bilinear_scale_10d"]
HELD_OUT_TARGETS = ["matrix_rot_8d"]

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


class GaugeTarget:
    """Bilinear / matrix-factorization target with exact gauge symmetry."""

    def __init__(self, name: str, max_evals: int) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        rng = np.random.default_rng(2700 + (0 if name == "bilinear_scale_10d" else 1))
        if name == "bilinear_scale_10d":
            self.dim = 10  # u in R^5, v in R^5
            u_true = rng.normal(0.0, 1.0, size=5)
            v_true = rng.normal(0.0, 1.0, size=5)
            self.y = u_true * v_true + rng.normal(0.0, 0.25, size=5)
            self.sigma_y = 0.25
            self.sigma_0 = 1.5
        elif name == "matrix_rot_8d":
            self.dim = 8  # W in R^{4 x 2}
            w_true = rng.normal(0.0, 0.8, size=(4, 2))
            self.Y = w_true @ w_true.T + rng.normal(0.0, 0.3, size=(4, 4))
            self.Y = 0.5 * (self.Y + self.Y.T)
            self.sigma_y = 0.3
            self.sigma_0 = 1.5
        else:
            raise ValueError(f"Unknown target: {name}")

    def _log_prob_and_grad_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        if self.name == "bilinear_scale_10d":
            u = x[:5]
            v = x[5:]
            resid = u * v - self.y
            inv_sy2 = 1.0 / (self.sigma_y ** 2)
            inv_s02 = 1.0 / (self.sigma_0 ** 2)
            lp = -0.5 * inv_sy2 * float(np.sum(resid ** 2)) - 0.5 * inv_s02 * float(np.sum(x ** 2))
            grad_u = -inv_sy2 * resid * v - inv_s02 * u
            grad_v = -inv_sy2 * resid * u - inv_s02 * v
            return lp, np.concatenate([grad_u, grad_v])
        w = x.reshape(4, 2)
        wwt = w @ w.T
        diff = wwt - self.Y
        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        inv_s02 = 1.0 / (self.sigma_0 ** 2)
        lp = -0.5 * inv_sy2 * float(np.sum(diff ** 2)) - 0.5 * inv_s02 * float(np.sum(w ** 2))
        # d/dW (-0.5 * ||W W^T - Y||_F^2) = -2 * (W W^T - Y) @ W
        grad_w = -2.0 * inv_sy2 * (diff @ w) - inv_s02 * w
        return lp, grad_w.reshape(-1)

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': > {self.max_evals}")
        self.eval_count += 1
        lp, _ = self._log_prob_and_grad_raw(x)
        return lp

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': > {self.max_evals}")
        self.eval_count += 1
        self.grad_count += 1
        return self._log_prob_and_grad_raw(x)

    def invariant_observable(self, theta: np.ndarray) -> np.ndarray:
        """Map (..., D) samples to gauge-invariant observables."""
        arr = np.asarray(theta, dtype=np.float64)
        if self.name == "bilinear_scale_10d":
            return arr[..., :5] * arr[..., 5:]
        w = arr.reshape(*arr.shape[:-1], 4, 2)
        wwt = np.einsum("...ik,...jk->...ij", w, w)
        iu = np.triu_indices(4)
        return wwt[..., iu[0], iu[1]]

    def reference_invariant_samples(self, n_samples: int = 1024) -> np.ndarray:
        """Generate deterministic high-precision reference draws of invariant observable."""
        rng = np.random.default_rng(9927 + (0 if self.name == "bilinear_scale_10d" else 1))
        if self.name == "bilinear_scale_10d":
            # Independent 2D pairs: fast importance-resampled grid/prior draws
            n_prop = 8000
            u = rng.normal(0.0, self.sigma_0, size=(n_prop, 5))
            v = rng.normal(0.0, self.sigma_0, size=(n_prop, 5))
            uv = u * v
            log_w = -0.5 / (self.sigma_y ** 2) * (uv - self.y[None, :]) ** 2
            out = np.empty((n_samples, 5), dtype=np.float64)
            for j in range(5):
                lw = log_w[:, j] - np.max(log_w[:, j])
                p = np.exp(lw)
                p /= np.sum(p)
                idx = rng.choice(n_prop, size=n_samples, replace=True, p=p)
                out[:, j] = uv[idx, j]
            return out
        # matrix_rot_8d: vectorized long HMC reference (8 chains x 1500 steps, fast in numpy)
        n_c = 8
        q = rng.normal(0.0, 0.7, size=(n_c, self.dim))
        eps = 0.04
        n_leap = 8
        burn = 300
        total = 550
        kept = []

        def batch_lpg(x_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            w = x_mat.reshape(-1, 4, 2)
            wwt = np.einsum("bik,bjk->bij", w, w)
            diff = wwt - self.Y[None, :, :]
            inv_sy2 = 1.0 / (self.sigma_y ** 2)
            inv_s02 = 1.0 / (self.sigma_0 ** 2)
            lp = -0.5 * inv_sy2 * np.sum(diff ** 2, axis=(1, 2)) - 0.5 * inv_s02 * np.sum(w ** 2, axis=(1, 2))
            gw = -2.0 * inv_sy2 * np.einsum("bij,bjk->bik", diff, w) - inv_s02 * w
            return lp, gw.reshape(-1, self.dim)

        lp, grad = batch_lpg(q)
        for step in range(total):
            p = rng.normal(size=q.shape)
            q_new = q.copy()
            p_new = p + 0.5 * eps * grad
            for l_idx in range(n_leap):
                q_new = q_new + eps * p_new
                lp_new, grad_new = batch_lpg(q_new)
                if l_idx < n_leap - 1:
                    p_new = p_new + eps * grad_new
            p_new = p_new + 0.5 * eps * grad_new
            log_alpha = (lp_new - 0.5 * np.sum(p_new ** 2, axis=1)) - (lp - 0.5 * np.sum(p ** 2, axis=1))
            acc = np.log(rng.uniform(size=n_c)) < log_alpha
            q[acc] = q_new[acc]
            lp[acc] = lp_new[acc]
            grad[acc] = grad_new[acc]
            if step >= burn:
                kept.append(q.copy())
        chain_arr = np.stack(kept, axis=1).reshape(-1, self.dim)
        idx = rng.choice(chain_arr.shape[0], size=n_samples, replace=False)
        return self.invariant_observable(chain_arr[idx])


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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, swds, ess_rates = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = GaugeTarget(name, MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_gauge_sampler(target, target.dim, seed=27 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C>=2, N, {target.dim}) chains, got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        inv_chains = target.invariant_observable(chains)
        check_no_nans(inv_chains, name=f"{name}_inv")
        ess_inv = min_ess(inv_chains)
        ess_per_1k = ess_inv / max(target.eval_count / 1000.0, 1e-6)

        flat_inv = inv_chains.reshape(-1, inv_chains.shape[-1])
        ref_inv = target.reference_invariant_samples(1024)
        swd_inv = sliced_wasserstein_distance(flat_inv, ref_inv, seed=270 + idx)
        mean_err = float(np.linalg.norm(np.mean(flat_inv, axis=0) - np.mean(ref_inv, axis=0)) / np.sqrt(ref_inv.shape[1]))
        std_err = float(np.linalg.norm(np.std(flat_inv, axis=0) - np.std(ref_inv, axis=0)) / np.sqrt(ref_inv.shape[1]))
        mom_err = max(mean_err, std_err)

        ok = gate_asymptotic_exact(swd_inv, mom_err, max_swd=1.5, max_moment_err=1.5)
        all_ok = all_ok and ok
        scores.append(ess_per_1k - 0.5 * swd_inv)
        swds.append(swd_inv)
        ess_rates.append(ess_per_1k)
    return {
        "score": float(np.mean(scores)),
        "mean_swd": float(np.mean(swds)),
        "mean_ess_1k": float(np.mean(ess_rates)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Gauge-Quotient MCMC Harness")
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
