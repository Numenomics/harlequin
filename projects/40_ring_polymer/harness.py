"""[IMMUTABLE] Harness for Project 40: Ring-Polymer / Path-Integral MCMC (T2).

Evaluates Ring-Polymer / Classical HMC samplers on separated double-well /
multimodal targets. Enforces exact marginal invariance (bounded SWD and
moment error via gate_asymptotic_exact), zero NaNs, and evaluation budget.
Metric: mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd.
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
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance

from ring_polymer import run_ring_polymer_mcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["double_well_4d"]
HELD_OUT_TARGETS = ["double_well_8d"]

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


class DoubleWellTarget:
    """Symmetric separated double-well / 2-mode target with exact reference."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        if name == "double_well_4d":
            self.dim = 4
            self.sep = 1.65
            self.sigma0 = 0.6
        elif name == "double_well_8d":
            self.dim = 8
            self.sep = 1.75
            self.sigma0 = 0.6
        else:
            raise ValueError(f"Unknown target: {name}")

        self.centers = np.zeros((2, self.dim), dtype=np.float64)
        self.centers[0, 0] = -self.sep
        self.centers[1, 0] = self.sep
        self.weights = np.array([0.5, 0.5], dtype=np.float64)

    def _lpg_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        inv_v0 = 1.0 / (self.sigma0 ** 2)
        lp_left = -0.5 * inv_v0 * ((x[0] + self.sep) ** 2) - np.log(2.0)
        lp_right = -0.5 * inv_v0 * ((x[0] - self.sep) ** 2) - np.log(2.0)
        lp_x0 = float(logsumexp([lp_left, lp_right]))
        resp_l = np.exp(lp_left - lp_x0)
        resp_r = np.exp(lp_right - lp_x0)
        g0 = -inv_v0 * (resp_l * (x[0] + self.sep) + resp_r * (x[0] - self.sep))

        lp_rest = -0.5 * float(np.sum(x[1:] ** 2))
        grad = np.empty_like(x)
        grad[0] = g0
        grad[1:] = -x[1:]
        return lp_x0 + lp_rest, grad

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

    def sample_reference(self, n_samples: int = 2048, seed: int = 9940) -> np.ndarray:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=n_samples)
        out = rng.normal(0.0, 1.0, size=(n_samples, self.dim))
        out[:, 0] = signs * self.sep + rng.normal(0.0, self.sigma0, size=n_samples)
        return out


def _compute_mode_switch_rate(chains: np.ndarray, centers: np.ndarray) -> float:
    dists = np.linalg.norm(chains[:, :, None, :] - centers[None, None, :, :], axis=-1)
    labels = np.argmin(dists, axis=-1)
    return float(np.mean(labels[:, 1:] != labels[:, :-1]))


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


class _MeteredOracle:
    """Strict oracle wrapper exposing only dim, log_prob, log_prob_and_grad, and budget."""

    def __init__(self, target: DoubleWellTarget) -> None:
        self._target = target

    @property
    def dim(self) -> int:
        return self._target.dim

    @property
    def eval_count(self) -> int:
        return self._target.eval_count

    @property
    def max_evals(self) -> int:
        return self._target.max_evals

    def log_prob(self, x: np.ndarray) -> float:
        return self._target.log_prob(x)

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        return self._target.log_prob_and_grad(x)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, switch_rates, tvds, swds = [], [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = DoubleWellTarget(name, MAX_EVALS_PER_TARGET)
        oracle = _MeteredOracle(target)
        chains = np.asarray(run_ring_polymer_mcmc(oracle, n_chains=8, n_samples=200, seed=400 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ref = target.sample_reference(2048, seed=9940 + idx)

        swd = sliced_wasserstein_distance(flat, ref, seed=40 + idx)
        mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=2.0, max_moment_err=2.0)
        if not ok:
            all_ok = False

        tvd = mode_weight_tvd(flat, target.centers, target.weights)
        switch_rate = _compute_mode_switch_rate(chains, target.centers)
        score = switch_rate - 2.0 * tvd - 0.2 * swd

        scores.append(score)
        switch_rates.append(switch_rate)
        tvds.append(tvd)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_switch": float(np.mean(switch_rates)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ring-Polymer MCMC Harness")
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
            f"hi_sw={hi['mean_switch']:.3f} hi_tvd={hi['mean_tvd']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_sw={ho['mean_switch']:.3f} ho_tvd={ho['mean_tvd']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
