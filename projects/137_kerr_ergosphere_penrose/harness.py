"""[IMMUTABLE] Evaluation harness for 137_kerr_ergosphere_penrose (T2, MCMC Stream).

Evaluates MCMC samplers on high-aspect-ratio (circumference / radial-width > 100)
circulating orbital rings, paired vortices, and twisted toroidal shells where
curl-free leapfrog trajectories bounce across the narrow radial wall.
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
from kerr_ergosphere_sampler import run_kerr_ergosphere_sampler  # noqa: E402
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

HELD_IN_TARGETS = ["ergosphere_ring_6d", "double_vortex_orbit_6d"]
HELD_OUT_TARGETS = ["twisted_ergo_ring_8d", "toroidal_whirlpool_10d"]


def _make_ring_segments(dim: int, r_ring: float, sig_r: float, n_seg: int = 36) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, chols = [], []
    sig_t = 1.28 * np.pi * r_ring / n_seg
    for k in range(n_seg):
        ang = 2.0 * np.pi * k / n_seg
        mu = np.zeros(dim)
        mu[0], mu[1] = r_ring * np.cos(ang), r_ring * np.sin(ang)
        tang = np.array([-np.sin(ang), np.cos(ang)])
        rad = np.array([np.cos(ang), np.sin(ang)])
        cov = np.diag([0.55**2] * dim)
        cov[:2, :2] = (sig_t**2) * np.outer(tang, tang) + (sig_r**2) * np.outer(rad, rad)
        means.append(mu)
        chols.append(np.linalg.cholesky(cov))
    w = np.full(n_seg, 1.0 / n_seg, dtype=np.float64)
    return w, np.array(means), np.array(chols)


class SwirlingErgosphereTarget:
    """Thin high-aspect-ratio orbital ring and double-vortex targets with exact draws."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ergosphere_ring_6d":
            self.dim, self.kind, seed_t = 6, "single_ring", 12001
            self.r_ring, self.sig_r, self.twist = 2.55, 0.14, 0.45
        elif name == "double_vortex_orbit_6d":
            self.dim, self.kind, seed_t = 6, "double_ring_planes", 12002
            self.r_ring, self.sig_r, self.twist = 2.30, 0.16, 0.0
        elif name == "twisted_ergo_ring_8d":
            self.dim, self.kind, seed_t = 8, "single_ring", 12003
            self.r_ring, self.sig_r, self.twist = 2.65, 0.14, 0.55
        elif name == "toroidal_whirlpool_10d":
            self.dim, self.kind, seed_t = 10, "double_ring_planes", 12004
            self.r_ring, self.sig_r, self.twist = 2.40, 0.17, 0.35
        else:
            raise ValueError(f"Unknown target: {name}")

        w1, m1, c1 = _make_ring_segments(2, self.r_ring, self.sig_r, n_seg=36)
        self._log_w1 = np.log(w1)
        self._m1 = m1
        self._c1 = c1
        self._ic1 = np.linalg.inv(c1)
        self._icov1 = np.einsum("kji,kjl->kil", self._ic1, self._ic1)
        self._ld1 = np.sum(np.log(np.diagonal(c1, axis1=1, axis2=2)), axis=1)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 63)

    def _ring2d_lpg(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = xy[:, None, :] - self._m1[None, :, :]
        white = np.einsum("kij,nkj->nki", self._ic1, diff)
        quad = np.sum(white**2, axis=-1)
        comp_lp = self._log_w1[None, :] - np.log(2.0 * np.pi) - self._ld1[None, :] - 0.5 * quad
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        grad = np.sum(resp[:, :, None] * (-np.einsum("kij,nkj->nki", self._icov1, diff)), axis=1)
        return lp, grad

    def _sample_ring2d(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.integers(0, len(self._m1), size=n)
        z = rng.standard_normal((n, 2))
        return self._m1[idx] + np.einsum("nij,nj->ni", self._c1[idx], z)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = rng.normal(0.0, 0.55, size=(n, self.dim))
        out[:, :2] = self._sample_ring2d(rng, n)
        if self.kind == "double_ring_planes":
            out[:, 2:4] = self._sample_ring2d(rng, n)
        if self.twist > 0.0:
            # Smooth polynomial unit-Jacobian twist on last coord: x_{-1} += twist * (x0^2 - x1^2) / R^2
            out[:, -1] += self.twist * (out[:, 0] ** 2 - out[:, 1] ** 2) / (self.r_ring**2)
        return out

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp1, g1 = self._ring2d_lpg(x[:, :2])
        grad = np.zeros_like(x)
        grad[:, :2] = g1
        lp = lp1.copy()

        start_amb = 2
        if self.kind == "double_ring_planes":
            lp2, g2 = self._ring2d_lpg(x[:, 2:4])
            lp += lp2
            grad[:, 2:4] = g2
            start_amb = 4

        inv_va = 1.0 / (0.55**2)
        ln_a = -np.log(0.55 * np.sqrt(2.0 * np.pi))

        if self.twist > 0.0:
            if self.dim - 1 > start_amb:
                mid_amb = x[:, start_amb : self.dim - 1]
                lp += np.sum(-0.5 * inv_va * (mid_amb**2) + ln_a, axis=-1)
                grad[:, start_amb : self.dim - 1] = -inv_va * mid_amb
            sh = self.twist * (x[:, 0] ** 2 - x[:, 1] ** 2) / (self.r_ring**2)
            u_last = x[:, -1] - sh
            lp += -0.5 * inv_va * (u_last**2) + ln_a
            g_last = -inv_va * u_last
            grad[:, -1] = g_last
            grad[:, 0] += g_last * (-2.0 * self.twist * x[:, 0] / (self.r_ring**2))
            grad[:, 1] += g_last * (2.0 * self.twist * x[:, 1] / (self.r_ring**2))
        else:
            amb = x[:, start_amb:]
            lp += np.sum(-0.5 * inv_va * (amb**2) + ln_a, axis=-1)
            grad[:, start_amb:] = -inv_va * amb

        return lp, grad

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
        target = SwirlingErgosphereTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_kerr_ergosphere_sampler(target, target.dim, seed=1200 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 6 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=6, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ess = 1.0 if np.any(np.var(chains, axis=1) < 1e-12) else min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=120 + idx)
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 137_kerr_ergosphere_penrose", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
