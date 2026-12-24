"""[IMMUTABLE] Evaluation harness for 139_floquet_time_crystal (T2, MCMC Stream).

Evaluates MCMC samplers on rotated multi-frequency anharmonic phonon lattices
with optical-acoustic frequency gaps and non-Gaussian quartic/shear couplings.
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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from floquet_time_crystal import run_floquet_time_crystal  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 35_000

HELD_IN_TARGETS = ["anharmonic_phonon_8d", "sheared_crystal_10d"]
HELD_OUT_TARGETS = ["optical_acoustic_gap_10d", "stiff_floquet_lattice_12d"]


def _orth_matrix(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))[None, :]
    return q


class FloquetAnharmonicTarget:
    """Rotated multi-frequency anharmonic crystal target with exact reference draws."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "anharmonic_phonon_8d":
            self.dim, seed_t = 8, 12201
            self.omegas = np.geomspace(0.35, 14.0, self.dim)
            self.c4 = 0.06
            self.shear = 0.15
        elif name == "sheared_crystal_10d":
            self.dim, seed_t = 10, 12202
            self.omegas = np.geomspace(0.30, 15.0, self.dim)
            self.c4 = 0.05
            self.shear = 0.22
        elif name == "optical_acoustic_gap_10d":
            self.dim, seed_t = 10, 12203
            self.omegas = np.concatenate([np.linspace(0.30, 0.65, 5), np.linspace(11.0, 18.0, 5)])
            self.c4 = 0.06
            self.shear = 0.18
        elif name == "stiff_floquet_lattice_12d":
            self.dim, seed_t = 12, 12204
            self.omegas = np.geomspace(0.28, 16.0, self.dim)
            self.c4 = 0.05
            self.shear = 0.16
        else:
            raise ValueError(f"Unknown target: {name}")

        self.q_orth = _orth_matrix(self.dim, seed_t)
        self.shift = np.linspace(-0.8, 0.8, self.dim)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 77)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Sample normalized u_d ~ exp(-0.5 * u_d^2 - c4 * u_d^4) via high-res 1D inverse CDF, scale by 1/omega_d
        grid = np.linspace(-5.5, 5.5, 4001)
        lp_g = -0.5 * (grid**2) - self.c4 * (grid**4)
        p_g = np.exp(lp_g - logsumexp(lp_g))
        cdf = np.cumsum(p_g)
        cdf[0] = 0.0
        cdf /= cdf[-1]

        u = np.interp(rng.uniform(size=(n, self.dim)), cdf, grid)
        z = u / self.omegas[None, :]
        w = z.copy()
        w[:, 1:] = z[:, 1:] + self.shear * (z[:, :-1] ** 2 - (1.0 / (self.omegas[:-1] ** 2))[None, :]) / np.maximum(1.0, self.omegas[1:][None, :])
        return self.shift[None, :] + (w @ self.q_orth.T)

    def _lpg_batch_raw(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = (theta - self.shift[None, :]) @ self.q_orth
        z = np.empty_like(w)
        z[:, 0] = w[:, 0]
        denom_s = np.maximum(1.0, self.omegas[1:])
        base_v = 1.0 / (self.omegas[:-1] ** 2)
        for d in range(1, self.dim):
            z[:, d] = w[:, d] - (self.shear / denom_s[d - 1]) * (z[:, d - 1] ** 2 - base_v[d - 1])

        u = z * self.omegas[None, :]
        lp = np.sum(-0.5 * (u**2) - self.c4 * (u**4), axis=-1)
        grad_z = (-u - 4.0 * self.c4 * (u**3)) * self.omegas[None, :]

        grad_w = grad_z.copy()
        for d in range(self.dim - 1, 0, -1):
            grad_w[:, d - 1] += grad_w[:, d] * (-2.0 * (self.shear / denom_s[d - 1]) * z[:, d - 1])
        return lp, grad_w @ self.q_orth.T

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_1ks, swds = [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = FloquetAnharmonicTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_floquet_time_crystal(target, target.dim, seed=1220 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 6 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=6, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ess = 1.0 if np.any(np.var(chains, axis=1) < 1e-12) else min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=122 + idx)
        mom_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=4.5, max_moment_err=4.5)
        all_ok = all_ok and ok
        ess_1ks.append(ess / max(target.eval_count, 1) * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_1ks) - 1.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess1k": float(np.mean(ess_1ks)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 139_floquet_time_crystal", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
