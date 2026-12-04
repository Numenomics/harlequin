"""[IMMUTABLE] Harness for Project 28: Controlled Diffusions / AIS (T2).

Evaluates 32-step annealed importance samplers / controlled diffusion bridges
with Jarzynski path weights across multiple seeds, enforcing unbiased log_Z,
normalized finite weights, and distributional accuracy (SWD).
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
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance

from diffusion_bridge import run_controlled_ais

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_SEED = 25_000
N_STEPS = 32
N_PARTICLES = 128
N_SEEDS = 4

HELD_IN_TARGETS = ["bimodal_bridge_6d"]
HELD_OUT_TARGETS = ["skew_gmm_10d"]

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


class BridgeTarget:
    """Analytical GMM target with exact known log Z and reference sampler."""

    def __init__(self, name: str, max_evals: int) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        if name == "bimodal_bridge_6d":
            self.dim = 6
            self.weights = np.array([0.5, 0.5])
            self.means = np.stack([np.full(6, 1.1), np.full(6, -1.1)])
            self.stds = np.array([0.75, 0.75])
            self.true_log_z = 0.75  # explicit unnormalized offset
        elif name == "skew_gmm_10d":
            self.dim = 10
            self.weights = np.array([0.35, 0.65])
            m1 = np.linspace(0.6, 1.2, 10)
            m2 = np.linspace(-1.0, -0.5, 10)
            self.means = np.stack([m1, m2])
            self.stds = np.array([0.7, 0.85])
            self.true_log_z = -0.45
        else:
            raise ValueError(f"Unknown target: {name}")

    def _log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        # x: (B, D)
        diff = x[:, None, :] - self.means[None, :, :]  # (B, K, D)
        var = (self.stds ** 2)[None, :, None]
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.stds ** 2))
        comp_lp = -0.5 * np.sum((diff ** 2) / var, axis=-1) + log_norm[None, :] + np.log(self.weights)[None, :]
        lp = logsumexp(comp_lp, axis=-1) + self.true_log_z
        resp = np.exp(comp_lp - (lp - self.true_log_z)[:, None])  # (B, K)
        grad_comp = -diff / var
        grad = np.sum(resp[:, :, None] * grad_comp, axis=1)
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        if self.eval_count + x.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += x.shape[0]
        lp, _ = self._log_prob_and_grad_batch(x)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        if self.eval_count + x.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += x.shape[0]
        self.grad_count += x.shape[0]
        return self._log_prob_and_grad_batch(x)

    def sample_reference(self, n_samples: int = 1024, seed: int = 9928) -> np.ndarray:
        rng = np.random.default_rng(seed)
        comps = rng.choice(len(self.weights), size=n_samples, p=self.weights)
        return self.means[comps] + rng.normal(size=(n_samples, self.dim)) * self.stds[comps, None]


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
    scores, ess_ratios, std_lzs, swds = [], [], [], []
    all_ok = True
    for t_idx, name in enumerate(target_names):
        log_zs, ess_list, swd_list = [], [], []
        ref = BridgeTarget(name, MAX_EVALS_PER_SEED).sample_reference(1024, seed=9928 + t_idx)
        for s in range(N_SEEDS):
            target = BridgeTarget(name, MAX_EVALS_PER_SEED)
            particles, log_weights, log_z_hat = run_controlled_ais(
                target, target.dim, n_particles=N_PARTICLES, n_steps=N_STEPS, seed=2800 + 10 * t_idx + s
            )
            particles = np.asarray(particles, dtype=np.float64)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_weights, name=f"{name}_log_weights")
            if not np.isfinite(log_z_hat):
                raise ValueError(f"Non-finite log_z_hat: {log_z_hat}")
            if particles.shape != (N_PARTICLES, target.dim):
                raise ValueError(f"Expected ({N_PARTICLES}, {target.dim}), got {particles.shape}")

            lw_norm = log_weights - logsumexp(log_weights)
            w = np.exp(lw_norm)
            check_normalized_weights(w)

            ess = is_ess(lw_norm)
            ess_list.append(ess / N_PARTICLES)
            log_zs.append(float(log_z_hat))

            rng = np.random.default_rng(1000 + s)
            idx = rng.choice(N_PARTICLES, size=512, replace=True, p=w)
            swd = sliced_wasserstein_distance(particles[idx], ref, seed=28 + s)
            swd_list.append(swd)

            mean_err = float(np.linalg.norm(np.mean(particles[idx], axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
            if not gate_asymptotic_exact(swd, mean_err, max_swd=2.0, max_moment_err=2.0):
                all_ok = False

        unbiased_ok, _ = check_unbiased_z(log_zs, target.true_log_z, tol_sigma=3.5)
        all_ok = all_ok and unbiased_ok
        mean_ess_r = float(np.mean(ess_list))
        std_lz = float(np.std(log_zs, ddof=1))
        mean_swd = float(np.mean(swd_list))
        scores.append(mean_ess_r - 0.5 * std_lz - 0.2 * mean_swd)
        ess_ratios.append(mean_ess_r)
        std_lzs.append(std_lz)
        swds.append(mean_swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_std_lz": float(np.mean(std_lzs)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Diffusions / AIS Harness")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_stdlz={hi['mean_std_lz']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_stdlz={ho['mean_std_lz']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
