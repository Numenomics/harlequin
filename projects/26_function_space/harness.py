"""[IMMUTABLE] Harness for Project 26: Function-Space MCMC (T2).

Evaluates function-space samplers on 1D spatial Gaussian-prior inverse problems
at both coarse (d=32) and fine (d=256) resolutions, enforcing exact detailed
balance and resolution-independence (ess(d=256) >= 0.5 * ess(d=32)).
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
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance

from func_sampler import run_pcn

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 40_000
D_COARSE = 32
D_FINE = 256

HELD_IN_TARGETS = ["pde_1d_linear_inv", "pde_1d_nonlinear_inv"]
HELD_OUT_TARGETS = ["pde_1d_bimodal_inv"]


class FunctionSpaceTarget:
    def __init__(self, name: str, dim: int, max_evals: int) -> None:
        self.name = name
        self.dim = dim
        self.max_evals = max_evals
        self.eval_count = 0

        # Orthonormal Dirichlet-Laplacian sine basis on (0, 1)
        x = np.linspace(1.0 / (dim + 1), dim / (dim + 1), dim, dtype=np.float64)
        k = np.arange(1, dim + 1, dtype=np.float64)
        self.basis = np.sqrt(2.0 / (dim + 1)) * np.sin(np.pi * np.outer(x, k))
        kappa = 2.0
        self.prior_std_modes = 1.0 / ((kappa ** 2 + (np.pi * k) ** 2) ** 0.75)

        # 8 fixed sensor locations in (0, 1)
        sensor_x = np.linspace(0.12, 0.88, 8)
        self.sensor_idx = np.clip(np.round(sensor_x * (dim + 1)).astype(int) - 1, 0, dim - 1)

        rng = np.random.default_rng(2600)
        u_true_modes = rng.normal(size=(8,)) * self.prior_std_modes[:8]
        u_true = self.basis[:, :8] @ u_true_modes
        obs_true = u_true[self.sensor_idx]
        if name == "pde_1d_linear_inv":
            self.y_obs = obs_true + rng.normal(0.0, 0.25, size=(8,))
            self.noise_std = 0.25
        elif name == "pde_1d_nonlinear_inv":
            self.y_obs = obs_true + 0.3 * (obs_true ** 2) + rng.normal(0.0, 0.25, size=(8,))
            self.noise_std = 0.25
        elif name == "pde_1d_bimodal_inv":
            self.y_obs = (obs_true ** 2) + rng.normal(0.0, 0.30, size=(8,))
            self.noise_std = 0.30
        else:
            raise ValueError(name)

    def sample_prior(self, rng: np.random.Generator) -> np.ndarray:
        z = rng.normal(size=(self.dim,)) * self.prior_std_modes
        return self.basis @ z

    def neg_log_lik_raw(self, u: np.ndarray) -> float:
        vals = u[self.sensor_idx]
        if self.name == "pde_1d_linear_inv":
            pred = vals
        elif self.name == "pde_1d_nonlinear_inv":
            pred = vals + 0.3 * (vals ** 2)
        elif self.name == "pde_1d_bimodal_inv":
            pred = vals ** 2
        else:
            raise ValueError(self.name)
        return float(0.5 * np.sum(((self.y_obs - pred) / self.noise_std) ** 2))

    def neg_log_lik(self, u: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}' (d={self.dim}): > {self.max_evals}")
        self.eval_count += 1
        return self.neg_log_lik_raw(np.asarray(u, dtype=np.float64))

    def reference_samples(self, n_ref: int = 1000) -> np.ndarray:
        rng = np.random.default_rng(9001)
        c1 = float(np.sqrt(1.0 - 0.30 ** 2))
        n_burn = 1000
        n_total = n_burn + n_ref * 3
        u = self.sample_prior(rng)
        phi = self.neg_log_lik_raw(u)
        out = np.zeros((n_ref, self.dim), dtype=np.float64)
        idx = 0
        for t in range(n_total):
            xi = self.sample_prior(rng)
            u_p = c1 * u + 0.30 * xi
            phi_p = self.neg_log_lik_raw(u_p)
            if np.log(rng.uniform()) < (phi - phi_p):
                u, phi = u_p, phi_p
            if t >= n_burn and (t - n_burn) % 3 == 0 and idx < n_ref:
                out[idx] = u
                idx += 1
        return out


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_fine_1k: list[float] = []
    swd_fine_list: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt_c = FunctionSpaceTarget(name, D_COARSE, MAX_EVALS_PER_TARGET)
        chains_c = np.asarray(run_pcn(tgt_c.neg_log_lik, tgt_c.sample_prior, D_COARSE, seed=idx), dtype=np.float64)
        check_no_nans(chains_c, name=f"{name}_coarse")
        ess_c = min_ess(chains_c)

        tgt_f = FunctionSpaceTarget(name, D_FINE, MAX_EVALS_PER_TARGET)
        chains_f = np.asarray(run_pcn(tgt_f.neg_log_lik, tgt_f.sample_prior, D_FINE, seed=idx), dtype=np.float64)
        check_no_nans(chains_f, name=f"{name}_fine")
        ess_f = min_ess(chains_f)

        # Resolution-independence gate: ess(d=256) >= 0.5 * ess(d=32)
        gates_ok = gates_ok and (ess_f >= 0.5 * ess_c)

        ref_f = tgt_f.reference_samples()
        swd_f = sliced_wasserstein_distance(chains_f.reshape(-1, D_FINE), ref_f)
        gates_ok = gates_ok and (swd_f <= 1.5)

        calls_f = max(tgt_f.eval_count, 1)
        ess_fine_1k.append(ess_f / calls_f * 1000.0)
        swd_fine_list.append(swd_f)

    score = float(np.mean(ess_fine_1k) - 0.5 * np.mean(swd_fine_list))
    return {
        "score": score,
        "mean_ess_fine_1k": float(np.mean(ess_fine_1k)),
        "mean_swd_fine": float(np.mean(swd_fine_list)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 26_function_space", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
