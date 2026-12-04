"""[IMMUTABLE] Harness for Project 62: Fourier / Intractable Convolution Bayes (T3, Functional).

Evaluates simulator-only posterior moment estimators on intractable convolution
and alpha-stable noise likelihoods (zero closed-form likelihood access).
Hard Gate: Simulator-only (no log-likelihood calls), finite positive moments,
T3 tunable stability, wall <= 10s.
Metric: -mean(mean_err + var_err).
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
from numpy.polynomial.legendre import leggauss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from fourier_bayes import estimate_fourier_bayes
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t3_tunable_stability,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_SIM_EVALS = 50_000

HELD_IN_TARGETS = ["alpha_stable_loc_2d", "conv_normal_laplace_2d"]
HELD_OUT_TARGETS = ["alpha_stable_loc_3d", "conv_skew_3d"]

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


def _sample_alpha_stable(alpha: float, scale: float, size: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Chambers-Mallows-Stuck exact symmetric alpha-stable sampler."""
    u = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=size)
    w = rng.exponential(1.0, size=size)
    t1 = np.sin(alpha * u) / (np.cos(u) ** (1.0 / alpha))
    t2 = (np.cos(u - alpha * u) / w) ** ((1.0 - alpha) / alpha)
    return scale * t1 * t2


class SimulatorOnlyTarget:
    """Intractable-likelihood convolution / alpha-stable target (simulator only)."""

    allow_likelihood: bool = False

    def __init__(self, name: str, max_sims: int = MAX_SIM_EVALS) -> None:
        self.name = name
        self.max_sims = max_sims
        self.sim_count = 0
        self.prior_std = 1.5

        rng = np.random.default_rng(6200 + sum(ord(c) for c in name))
        if name == "alpha_stable_loc_2d":
            self.dim = 2
            self.n_obs = 12
            self._true_theta = np.array([0.8, -0.6], dtype=np.float64)
            self._alpha = 1.5
            self._scale = 0.7
            self.y_obs = self._true_theta[None, :] + _sample_alpha_stable(self._alpha, self._scale, (self.n_obs, self.dim), rng)
        elif name == "conv_normal_laplace_2d":
            self.dim = 2
            self.n_obs = 14
            self._true_theta = np.array([-0.5, 0.9], dtype=np.float64)
            self._sig = 0.5
            self._b = 0.6
            self.y_obs = (
                self._true_theta[None, :]
                + rng.normal(0.0, self._sig, size=(self.n_obs, self.dim))
                + rng.laplace(0.0, self._b, size=(self.n_obs, self.dim))
            )
        elif name == "alpha_stable_loc_3d":
            self.dim = 3
            self.n_obs = 12
            self._true_theta = np.array([0.6, -0.8, 0.4], dtype=np.float64)
            self._alpha = 1.45
            self._scale = 0.65
            self.y_obs = self._true_theta[None, :] + _sample_alpha_stable(self._alpha, self._scale, (self.n_obs, self.dim), rng)
        elif name == "conv_skew_3d":
            self.dim = 3
            self.n_obs = 14
            self._true_theta = np.array([-0.7, 0.5, -0.4], dtype=np.float64)
            self._sig = 0.6
            self._rate = 1.2
            self.y_obs = (
                self._true_theta[None, :]
                + rng.normal(0.0, self._sig, size=(self.n_obs, self.dim))
                + (rng.exponential(1.0 / self._rate, size=(self.n_obs, self.dim)) - 1.0 / self._rate)
            )
        else:
            raise ValueError(f"Unknown target: {name}")

        self._ref_mean, self._ref_var = self._compute_reference_moments()

    def log_prob(self, x: np.ndarray) -> float:
        raise PermissionError("Closed-form likelihood access is forbidden (simulator-only).")

    def log_likelihood(self, x: np.ndarray) -> float:
        raise PermissionError("Closed-form likelihood access is forbidden (simulator-only).")

    def prior_log_prob(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        return -0.5 * np.sum((arr / self.prior_std) ** 2, axis=-1) - self.dim * np.log(
            self.prior_std * np.sqrt(2.0 * np.pi)
        )

    def prior_sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, self.prior_std, size=(n, self.dim))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Simulate synthetic dataset of shape (n_obs, dim) for a single theta (dim,), or (B, n_obs, dim) for (B, dim)."""
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        if single:
            th = th[None, :]
        b = th.shape[0]
        if self.sim_count + b > self.max_sims:
            raise BudgetExceededError(f"Simulation budget exceeded for '{self.name}'")
        self.sim_count += b

        if self.name in ("alpha_stable_loc_2d", "alpha_stable_loc_3d"):
            noise = _sample_alpha_stable(self._alpha, self._scale, (b, self.n_obs, self.dim), rng)
        elif self.name == "conv_normal_laplace_2d":
            noise = rng.normal(0.0, self._sig, size=(b, self.n_obs, self.dim)) + rng.laplace(
                0.0, self._b, size=(b, self.n_obs, self.dim)
            )
        else:
            noise = rng.normal(0.0, self._sig, size=(b, self.n_obs, self.dim)) + (
                rng.exponential(1.0 / self._rate, size=(b, self.n_obs, self.dim)) - 1.0 / self._rate
            )
        out = th[:, None, :] + noise
        return out[0] if single else out

    def _compute_reference_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Ground-truth reference moments via exact 1D Fourier inversion of the CF."""
        xi, wi = leggauss(48)
        t_max = 12.0
        t = 0.5 * t_max * (xi + 1.0)
        wt = 0.5 * t_max * wi

        if self.name in ("alpha_stable_loc_2d", "alpha_stable_loc_3d"):
            phi = np.exp(-np.abs(self._scale * t) ** self._alpha)
        elif self.name == "conv_normal_laplace_2d":
            phi = np.exp(-0.5 * (self._sig * t) ** 2) / (1.0 + (self._b * t) ** 2)
        else:
            phi = np.exp(-0.5 * (self._sig * t) ** 2 - 1j * t / self._rate) / (1.0 - 1j * t / self._rate)

        # Factorized across dimensions: compute 1D posterior via fine grid on [-4, 4]
        grid = np.linspace(-4.0, 4.0, 201)
        means = np.empty(self.dim, dtype=np.float64)
        vars_ = np.empty(self.dim, dtype=np.float64)
        for d in range(self.dim):
            diff = self.y_obs[:, d][None, :] - grid[:, None]  # (G, n_obs)
            # p(e) = (1/(2*pi)) * 2 * Re(sum wt * exp(-i*t*e) * phi(t))
            dens = np.real(np.sum(wt[None, None, :] * np.exp(-1j * diff[:, :, None] * t[None, None, :]) * phi[None, None, :], axis=-1)) / np.pi
            dens = np.maximum(dens, 1e-300)
            ll = np.sum(np.log(dens), axis=-1)
            lp = ll - 0.5 * (grid / self.prior_std) ** 2
            lp -= np.max(lp)
            w = np.exp(lp)
            w /= np.sum(w)
            m = float(np.sum(w * grid))
            v = float(np.sum(w * (grid - m) ** 2))
            means[d] = m
            vars_[d] = v
        return means, vars_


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
    losses: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 620 + idx + seed_offset
        target = SimulatorOnlyTarget(name)
        out = estimate_fourier_bayes(target, seed=seed)

        est_mean = np.asarray(out["mean"], dtype=np.float64).ravel()
        est_var = np.asarray(out["var"], dtype=np.float64).ravel()
        check_no_nans(est_mean, name=f"{name}_mean")
        check_no_nans(est_var, name=f"{name}_var")

        if est_mean.shape != (target.dim,) or est_var.shape != (target.dim,) or np.any(est_var <= 0.0):
            gates_ok = False
            losses.append(100.0)
            continue

        g_mean = gate_t3_tunable_stability(est_mean)
        g_var = gate_t3_tunable_stability(est_var)
        gates_ok = gates_ok and g_mean.passed and g_var.passed

        scale = np.sqrt(float(target.dim))
        mean_err = float(np.linalg.norm(est_mean - target._ref_mean) / scale)
        var_err = float(np.linalg.norm(est_var - target._ref_var) / scale)
        losses.append(mean_err + var_err)

    return {"score": -float(np.mean(losses)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 62: Fourier Bayes harness")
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
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
