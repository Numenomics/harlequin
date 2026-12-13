"""[IMMUTABLE] Harness for Project 29: Multifidelity MCMC (T2).

Evaluates 3-level multifidelity samplers (coarse cost 1, medium cost 10,
fine cost 100) with a strict <= 10,000 coarse-equivalent evaluation budget.
Includes both linear-Gaussian and non-Gaussian (Student-t / nonlinear) inverse
problems. Enforces unbiasedness across all coordinates wrt the fine-grid
posterior, bounded SWD, zero NaNs, and wall-time limits.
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
from scipy.optimize import minimize
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_finite_unbiased,
    run_with_timeout,
)
from shared.metrics import is_ess, min_ess, sliced_wasserstein_distance

from multifidelity import run_multifidelity_mcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_COST_UNITS = 10_000
LEVEL_COSTS = {0: 1, 1: 10, 2: 100}
N_REPLICATES = 8
MAX_SWD = 1.0

HELD_IN_TARGETS = ["poisson_2d_inv", "student_t_2d_inv"]
HELD_OUT_TARGETS = ["diffusion_4d_inv", "nonlinear_3d_inv"]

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

_REF_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _build_forward_matrix(n_grid: int, dim: int, seed: int) -> np.ndarray:
    """1D elliptic PDE forward operator sampled at sensor locations."""
    x = np.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    h = 1.0 / (n_grid + 1)
    lap = (2.0 * np.eye(n_grid) - np.eye(n_grid, k=1) - np.eye(n_grid, k=-1)) / (h ** 2) + 2.0 * np.eye(n_grid)
    inv_lap = np.linalg.inv(lap)
    modes = np.stack([np.sin((k + 1) * np.pi * x) for k in range(dim)], axis=1)
    sol = inv_lap @ modes
    sensors = np.linspace(0.15, 0.85, 6)
    obs_mat = np.stack([np.interp(sensors, x, sol[:, j]) for j in range(dim)], axis=1)
    rng = np.random.default_rng(seed)
    return obs_mat + 0.0 * rng.normal(size=obs_mat.shape)


class MultifidelityTarget:
    """3-fidelity Bayesian inverse problem (linear-Gaussian or non-Gaussian)."""

    def __init__(self, name: str, max_cost: int = MAX_COST_UNITS) -> None:
        self.name = name
        self.max_cost = max_cost
        self.total_cost = 0
        self.eval_counts = {0: 0, 1: 0, 2: 0}
        self.level_costs = dict(LEVEL_COSTS)

        if name == "poisson_2d_inv":
            self.dim = 2
            self.kind = "gaussian"
            seed = 2901
        elif name == "student_t_2d_inv":
            self.dim = 2
            self.kind = "student_t"
            seed = 2903
        elif name == "diffusion_4d_inv":
            self.dim = 4
            self.kind = "gaussian"
            seed = 2902
        elif name == "nonlinear_3d_inv":
            self.dim = 3
            self.kind = "nonlinear_t"
            seed = 2904
        else:
            raise ValueError(f"Unknown target: {name}")

        self.grids = {0: 6, 1: 14, 2: 32}
        self.A = {lvl: _build_forward_matrix(n_g, self.dim, seed) for lvl, n_g in self.grids.items()}
        rng = np.random.default_rng(seed)
        theta_true = rng.normal(0.0, 1.0, size=self.dim)
        self.sigma_y = 0.03
        self.sigma_0 = 1.5
        self.nu = 4.0

        if self.kind == "nonlinear_t":
            f_true = self._forward_vec(theta_true[None, :], 2)[0]
            self.y = f_true + self.sigma_y * rng.standard_t(self.nu, size=6)
        elif self.kind == "student_t":
            self.y = self.A[2] @ theta_true + self.sigma_y * rng.standard_t(self.nu, size=6)
        else:
            self.y = self.A[2] @ theta_true + rng.normal(0.0, self.sigma_y, size=6)

        if self.kind == "gaussian":
            prec = (self.A[2].T @ self.A[2]) / (self.sigma_y ** 2) + np.eye(self.dim) / (self.sigma_0 ** 2)
            self.post_cov = np.linalg.inv(prec)
            self.post_mean = self.post_cov @ (self.A[2].T @ self.y) / (self.sigma_y ** 2)
        else:
            self.post_mean, self._ref_draws = self._get_or_compute_nongaussian_ref()

    def _forward_vec(self, theta: np.ndarray, level: int) -> np.ndarray:
        """Vectorized forward map for shape (N, D) -> (N, 6)."""
        A = self.A[level]
        if self.kind == "nonlinear_t":
            # Smooth nonlinear source saturation
            eff = theta + 0.35 * np.tanh(theta)
            return eff @ A.T
        return theta @ A.T

    def _raw_log_prob_batch(self, theta: np.ndarray, level: int) -> np.ndarray:
        """Unmetered vectorized log-prob used only to build reference draws."""
        theta = np.atleast_2d(theta)
        pred = self._forward_vec(theta, level)
        resid = pred - self.y[None, :]
        inv_s02 = 1.0 / (self.sigma_0 ** 2)
        prior_lp = -0.5 * inv_s02 * np.sum(theta ** 2, axis=-1)
        if self.kind == "gaussian":
            inv_sy2 = 1.0 / (self.sigma_y ** 2)
            ll = -0.5 * inv_sy2 * np.sum(resid ** 2, axis=-1)
        else:
            # Independent Student-t(nu, scale=sigma_y) observation likelihood
            z2 = (resid / self.sigma_y) ** 2
            ll = -0.5 * (self.nu + 1.0) * np.sum(np.log1p(z2 / self.nu), axis=-1)
        return ll + prior_lp

    def _raw_log_prob_and_grad(self, th: np.ndarray, level: int) -> tuple[float, np.ndarray]:
        A = self.A[level]
        inv_s02 = 1.0 / (self.sigma_0 ** 2)
        prior_lp = -0.5 * inv_s02 * float(np.sum(th ** 2))
        prior_g = -inv_s02 * th

        if self.kind == "gaussian":
            resid = A @ th - self.y
            inv_sy2 = 1.0 / (self.sigma_y ** 2)
            lp = -0.5 * inv_sy2 * float(np.sum(resid ** 2)) + prior_lp
            grad = -inv_sy2 * (A.T @ resid) + prior_g
            return lp, grad

        if self.kind == "student_t":
            resid = A @ th - self.y
            z2 = (resid / self.sigma_y) ** 2
            lp = -0.5 * (self.nu + 1.0) * float(np.sum(np.log1p(z2 / self.nu))) + prior_lp
            # d/dr [-0.5*(nu+1)*log(1 + r^2/(nu*sy^2))] = -(nu+1)*r / (nu*sy^2 + r^2)
            d_resid = -(self.nu + 1.0) * resid / (self.nu * (self.sigma_y ** 2) + resid ** 2)
            grad = A.T @ d_resid + prior_g
            return lp, grad

        # nonlinear_t: eff = th + 0.35 * tanh(th)
        tanh_th = np.tanh(th)
        eff = th + 0.35 * tanh_th
        deff_dth = 1.0 + 0.35 * (1.0 - tanh_th ** 2)
        resid = A @ eff - self.y
        z2 = (resid / self.sigma_y) ** 2
        lp = -0.5 * (self.nu + 1.0) * float(np.sum(np.log1p(z2 / self.nu))) + prior_lp
        d_resid = -(self.nu + 1.0) * resid / (self.nu * (self.sigma_y ** 2) + resid ** 2)
        grad = (A.T @ d_resid) * deff_dth + prior_g
        return lp, grad

    def _get_or_compute_nongaussian_ref(self) -> tuple[np.ndarray, np.ndarray]:
        if self.name in _REF_CACHE:
            return _REF_CACHE[self.name]
        # High-precision Laplace-Student-t importance sampling reference on level 2
        res = minimize(
            lambda x: (-self._raw_log_prob_and_grad(x, 2)[0], -self._raw_log_prob_and_grad(x, 2)[1]),
            np.zeros(self.dim),
            jac=True,
            method="BFGS",
        )
        mode = res.x
        cov = np.asarray(res.hess_inv, dtype=np.float64)
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(self.dim)
        L = np.linalg.cholesky(cov)

        rng = np.random.default_rng(7729 + self.dim)
        n_is = 40_000
        df_prop = 5.0
        z = rng.normal(size=(n_is, self.dim))
        chi = rng.chisquare(df_prop, size=n_is)
        scale = np.sqrt(df_prop / chi)
        draws = mode[None, :] + (z * scale[:, None]) @ L.T

        # Proposal log density (up to constant)
        quad = np.sum(z ** 2, axis=-1) * (df_prop / chi)
        log_q = -0.5 * (df_prop + self.dim) * np.log1p(quad / df_prop)
        log_p = self._raw_log_prob_batch(draws, 2)
        lw = log_p - log_q
        lw -= logsumexp(lw)
        w = np.exp(lw)
        post_mean = np.sum(w[:, None] * draws, axis=0)
        idx = rng.choice(n_is, size=2048, replace=True, p=w)
        ref_draws = draws[idx]
        _REF_CACHE[self.name] = (post_mean, ref_draws)
        return post_mean, ref_draws

    def log_prob_and_grad(self, theta: np.ndarray, level: int = 2) -> tuple[float, np.ndarray]:
        if level not in self.level_costs:
            raise ValueError(f"Invalid level {level}; expected 0, 1, or 2.")
        cost = self.level_costs[level]
        if self.total_cost + cost > self.max_cost:
            raise BudgetExceededError(f"Cost budget exceeded: {self.total_cost + cost} > {self.max_cost}")
        self.total_cost += cost
        self.eval_counts[level] += 1

        th = np.asarray(theta, dtype=np.float64)
        return self._raw_log_prob_and_grad(th, level)

    def log_prob(self, theta: np.ndarray, level: int = 2) -> float:
        lp, _ = self.log_prob_and_grad(theta, level=level)
        return lp

    def sample_fine_reference(self, n_samples: int = 1024, seed: int = 9929) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gaussian":
            return rng.multivariate_normal(self.post_mean, self.post_cov, size=n_samples)
        idx = rng.choice(self._ref_draws.shape[0], size=n_samples, replace=True)
        return self._ref_draws[idx]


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
    scores, ess_costs, swds = [], [], []
    all_ok = True
    for t_idx, name in enumerate(target_names):
        ref_t = MultifidelityTarget(name, MAX_COST_UNITS)
        ref = ref_t.sample_fine_reference(1024, seed=9929 + t_idx)
        mean_ests = np.empty((N_REPLICATES, ref_t.dim), dtype=np.float64)
        rep_ess_1k = []
        rep_swd = []

        for r in range(N_REPLICATES):
            target = MultifidelityTarget(name, MAX_COST_UNITS)
            particles, log_weights, _ = run_multifidelity_mcmc(target, target.dim, seed=2900 + 10 * t_idx + r)
            particles = np.asarray(particles, dtype=np.float64)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_weights, name=f"{name}_log_weights")
            if target.total_cost > MAX_COST_UNITS:
                raise BudgetExceededError(f"Cost exceeded: {target.total_cost} > {MAX_COST_UNITS}")

            lw_norm = log_weights - logsumexp(log_weights)
            w = np.exp(lw_norm)
            check_normalized_weights(w)

            w_mean = np.sum(w[:, None] * particles, axis=0)
            mean_ests[r] = w_mean

            ess = min(is_ess(lw_norm), min_ess(particles[None, :, :]))
            ess_1k = ess / max(target.total_cost / 1000.0, 1e-6)
            rep_ess_1k.append(ess_1k)

            rng = np.random.default_rng(500 + r)
            idx = rng.choice(particles.shape[0], size=512, replace=True, p=w)
            rep_swd.append(sliced_wasserstein_distance(particles[idx], ref, seed=29 + r))

        # Check unbiasedness across all coordinates
        for d in range(ref_t.dim):
            if not gate_finite_unbiased(mean_ests[:, d].tolist(), float(ref_t.post_mean[d]), tol_sigma=3.5):
                all_ok = False
        mean_ess = float(np.mean(rep_ess_1k))
        mean_swd = float(np.mean(rep_swd))
        if mean_swd > MAX_SWD:
            all_ok = False
        scores.append(mean_ess - 0.5 * mean_swd)
        ess_costs.append(mean_ess)
        swds.append(mean_swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_1k": float(np.mean(ess_costs)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Multifidelity MCMC Harness")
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
