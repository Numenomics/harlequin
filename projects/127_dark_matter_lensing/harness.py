"""[IMMUTABLE] Evaluation harness for 127_dark_matter_lensing (T2, MCMC Stream).

Evaluates multimodal MCMC samplers on 'Galaxies in a Cosmic Void' targets:
compact luminous Gaussian galaxies separated by vast near-zero-gradient voids
(tiny cosmic background floor eps_bg = 1e-6) where local gradient flows stall.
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
from dark_matter_sampler import run_dark_matter_sampler  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 40_000

HELD_IN_TARGETS = ["cosmic_quad_6d", "filament_cluster_8d"]
HELD_OUT_TARGETS = ["einstein_cross_8d", "deep_void_6galaxy_10d"]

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


class CosmicVoidTarget:
    """Compact luminous galaxies embedded in a flat low-density cosmic void."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.eps_void = 1e-5
        self.sigma_void = 6.5

        if name == "cosmic_quad_6d":
            self.dim, seed_t = 6, 11001
            self.sigma_gal = 0.38
            self.centers = np.zeros((4, self.dim))
            self.centers[:, :2] = [[-4.2, -3.8], [-3.8, 4.4], [4.5, -4.0], [4.0, 4.1]]
            self.centers[:, 2] = [1.5, -1.5, -1.2, 1.4]
            self.weights = np.array([0.18, 0.27, 0.33, 0.22])
        elif name == "filament_cluster_8d":
            self.dim, seed_t = 8, 11002
            self.sigma_gal = 0.40
            self.centers = np.zeros((5, self.dim))
            self.centers[0, :3] = [-4.8, -2.0, 1.5]
            self.centers[1, :3] = [-1.6, 3.8, -1.5]
            self.centers[2, :3] = [0.5, -4.2, 0.8]
            self.centers[3, :3] = [3.6, 3.2, 1.6]
            self.centers[4, :3] = [4.6, -1.8, -1.8]
            self.weights = np.array([0.15, 0.25, 0.14, 0.28, 0.18])
        elif name == "einstein_cross_8d":
            self.dim, seed_t = 8, 11003
            self.sigma_gal = 0.36
            self.centers = np.zeros((5, self.dim))
            self.centers[0, :2] = [0.0, 0.0]  # Central lensing cD galaxy
            self.centers[1, :3] = [4.6, 0.4, 1.4]
            self.centers[2, :3] = [-4.6, -0.4, 1.4]
            self.centers[3, :3] = [-0.4, 4.6, -1.4]
            self.centers[4, :3] = [0.4, -4.6, -1.4]
            self.weights = np.array([0.28, 0.18, 0.18, 0.18, 0.18])
        elif name == "deep_void_6galaxy_10d":
            self.dim, seed_t = 10, 11004
            self.sigma_gal = 0.42
            self.centers = np.zeros((6, self.dim))
            ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + 0.3
            self.centers[:, 0] = 4.5 * np.cos(ang)
            self.centers[:, 1] = 4.5 * np.sin(ang)
            self.centers[:, 2] = 2.0 * np.cos(2.0 * ang)
            self.centers[:, 3] = 1.5 * np.sin(3.0 * ang)
            self.weights = np.array([0.12, 0.22, 0.16, 0.24, 0.11, 0.15])
        else:
            raise ValueError(f"Unknown target: {name}")

        self.weights = self.weights / np.sum(self.weights)
        self._log_gal_w = np.log((1.0 - self.eps_void) * self.weights)
        self._log_void_w = float(np.log(self.eps_void))
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 77)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        is_void = rng.uniform(size=n) < self.eps_void
        out = np.empty((n, self.dim), dtype=np.float64)
        n_v = int(np.sum(is_void))
        if n_v > 0:
            out[is_void] = rng.normal(0.0, self.sigma_void, size=(n_v, self.dim))
        n_g = n - n_v
        if n_g > 0:
            idx = rng.choice(len(self.weights), size=n_g, p=self.weights)
            out[~is_void] = self.centers[idx] + rng.normal(0.0, self.sigma_gal, size=(n_g, self.dim))
        return out

    def _lpg_batch_raw(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_vg = 1.0 / (self.sigma_gal**2)
        inv_vv = 1.0 / (self.sigma_void**2)
        ln_g = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma_gal**2))
        ln_v = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma_void**2))

        diff = arr[:, None, :] - self.centers[None, :, :]  # (N, K, D)
        lp_gal = self._log_gal_w[None, :] + ln_g - 0.5 * inv_vg * np.sum(diff**2, axis=-1)
        lp_void = (self._log_void_w + ln_v - 0.5 * inv_vv * np.sum(arr**2, axis=-1))[:, None]

        all_comp = np.hstack([lp_gal, lp_void])  # (N, K+1)
        lp = logsumexp(all_comp, axis=-1)
        resp = np.exp(all_comp - lp[:, None])
        grad_gal = np.sum(resp[:, :-1, None] * (-inv_vg * diff), axis=1)
        grad_void = resp[:, -1:] * (-inv_vv * arr)
        return lp, grad_gal + grad_void

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        lp, _ = self._lpg_batch_raw(np.asarray(x, dtype=np.float64)[None, :])
        return float(lp[0])

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        self.grad_count += 1
        lp, gr = self._lpg_batch_raw(np.asarray(x, dtype=np.float64)[None, :])
        return float(lp[0]), gr[0]

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


def _compute_mode_switch_rate(chains: np.ndarray, centers: np.ndarray) -> float:
    dists = np.linalg.norm(chains[:, :, None, :] - centers[None, None, :, :], axis=-1)
    labels = np.argmin(dists, axis=-1)
    return float(np.mean(labels[:, 1:] != labels[:, :-1]))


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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, switches, tvds, swds = [], [], [], []
    all_ok = True

    for idx, name in enumerate(target_names):
        target = CosmicVoidTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_dark_matter_sampler(target, target.dim, seed=1100 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 4 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=4, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=110 + idx)
        mom_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )
        tvd = mode_weight_tvd(flat, target.centers, target.weights)
        sw_rate = _compute_mode_switch_rate(chains, target.centers)
        ess = min_ess(chains)
        ess_1k = ess / max(target.eval_count, 1) * 1000.0

        ok = gate_asymptotic_exact(swd, mom_err, max_swd=6.0, max_moment_err=6.0)
        all_ok = all_ok and ok

        scores.append(sw_rate + 0.05 * ess_1k - 2.0 * tvd - 0.25 * swd)
        switches.append(sw_rate)
        tvds.append(tvd)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_switch": float(np.mean(switches)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 127_dark_matter_lensing")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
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
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["score"]),
                float(ho["score"]),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
