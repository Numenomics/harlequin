"""[IMMUTABLE] Evaluation harness for 135_holographic_ads_cft (T0, Weighted Particles).

Evaluates finite-sample unbiased partition-function and posterior particle
samplers across R = 8 independent replicates per target on ultra-sharp UV
multimodal boundary posteriors (sigma_UV ~ 0.14 - 0.18, true_log_z != 0).
Enforces T0 check_unbiased_z in Z-space alongside weight normalization and SWD.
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
from holographic_ads_cft import run_holographic_ads_sampler  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 12.0
MAX_EVALS_PER_REPLICATE = 8000
N_PARTICLES = 128
N_REPLICATES = 8

HELD_IN_TARGETS = ["uv_conformal_quartet_4d", "cft_sharp_dipole_6d"]
HELD_OUT_TARGETS = ["uv_ring_singularities_6d", "ads_boundary_octupole_8d"]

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


class BoundaryCFTTarget:
    """Unnormalized UV-sharp boundary posterior with exact analytical true_log_z."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_REPLICATE) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "uv_conformal_quartet_4d":
            self.dim, seed_t = 4, 11801
            self.sigma_uv = 0.28
            self.true_log_z = 2.35
            self.centers = np.array(
                [
                    [-2.1, -1.8, 0.6, -0.5],
                    [-1.9, 2.0, -0.6, 0.5],
                    [2.1, -2.0, -0.5, 0.6],
                    [1.9, 1.8, 0.5, -0.6],
                ]
            )
            self.weights = np.array([0.18, 0.32, 0.28, 0.22])
        elif name == "cft_sharp_dipole_6d":
            self.dim, seed_t = 6, 11802
            self.sigma_uv = 0.38
            self.true_log_z = -1.85
            self.centers = np.zeros((3, self.dim))
            self.centers[0, :3] = [-2.3, -1.5, 0.9]
            self.centers[1, :3] = [2.3, 1.5, -0.9]
            self.centers[2, :3] = [0.2, 2.2, 0.4]
            self.weights = np.array([0.38, 0.37, 0.25])
        elif name == "uv_ring_singularities_6d":
            self.dim, seed_t = 6, 11803
            self.sigma_uv = 0.33
            self.true_log_z = 1.60
            ang = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False) + 0.25
            self.centers = np.zeros((5, self.dim))
            self.centers[:, 0] = 2.2 * np.cos(ang)
            self.centers[:, 1] = 2.2 * np.sin(ang)
            self.centers[:, 2] = 0.7 * np.cos(2.0 * ang)
            self.weights = np.array([0.26, 0.14, 0.24, 0.16, 0.20])
        elif name == "ads_boundary_octupole_8d":
            self.dim, seed_t = 8, 11804
            self.sigma_uv = 0.34
            self.true_log_z = -2.40
            self.centers = np.zeros((4, self.dim))
            self.centers[0, :4] = [-2.0, -1.7, 0.8, -0.6]
            self.centers[1, :4] = [2.0, 1.7, -0.8, 0.6]
            self.centers[2, :4] = [-1.8, 1.9, -0.7, -0.5]
            self.centers[3, :4] = [1.8, -1.9, 0.7, 0.5]
            self.weights = np.array([0.30, 0.28, 0.22, 0.20])
        else:
            raise ValueError(f"Unknown target: {name}")

        self.weights = self.weights / np.sum(self.weights)
        self._log_w = np.log(self.weights)
        self.ref_samples = self._sample_exact(2000, seed=seed_t + 71)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.centers[idx] + rng.normal(0.0, self.sigma_uv, size=(n, self.dim))

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_v = 1.0 / (self.sigma_uv**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma_uv**2))
        diff = x[:, None, :] - self.centers[None, :, :]
        comp_lp = self.true_log_z + self._log_w[None, :] + log_norm - 0.5 * inv_v * np.sum(diff**2, axis=-1)
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        grad = np.sum(resp[:, :, None] * (-inv_v * diff), axis=1)
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Replicate budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Replicate budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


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
    ess_ratios, lz_rmses, swds = [], [], []
    gates_ok = True

    for idx, name in enumerate(target_names):
        rep_log_z: list[float] = []
        rep_ess: list[float] = []
        pooled_resamp: list[np.ndarray] = []

        ref_target = BoundaryCFTTarget(name, max_evals=MAX_EVALS_PER_REPLICATE)
        for rep in range(N_REPLICATES):
            target = BoundaryCFTTarget(name, max_evals=MAX_EVALS_PER_REPLICATE)
            particles, log_w, log_z_hat = run_holographic_ads_sampler(
                target, target.dim, n_particles=N_PARTICLES, seed=11800 + 100 * idx + rep
            )
            if target.eval_count > MAX_EVALS_PER_REPLICATE:
                raise BudgetExceededError(f"{name} rep {rep}: {target.eval_count} > {MAX_EVALS_PER_REPLICATE}")

            particles = np.asarray(particles, dtype=np.float64)
            log_w = np.asarray(log_w, dtype=np.float64).ravel()
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if particles.shape != (N_PARTICLES, target.dim) or log_w.shape != (N_PARTICLES,):
                raise ValueError(f"{name}: invalid particle shape")

            w_norm = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(w_norm)

            rep_log_z.append(float(log_z_hat))
            rep_ess.append(is_ess(log_w) / N_PARTICLES)

            rng = np.random.default_rng(11850 + 100 * idx + rep)
            r_idx = rng.choice(N_PARTICLES, size=150, replace=True, p=w_norm)
            pooled_resamp.append(particles[r_idx])

        # T0 Gate: finite-sample unbiasedness of Z_hat across independent replicates!
        unbiased_ok, z_score = check_unbiased_z(rep_log_z, ref_target.true_log_z, tol_sigma=3.5)
        cloud = np.vstack(pooled_resamp)
        swd = sliced_wasserstein_distance(cloud, ref_target.ref_samples, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(cloud, axis=0) - np.mean(ref_target.ref_samples, axis=0))
            / np.sqrt(ref_target.dim)
        )
        lz_rmse = float(np.sqrt(np.mean((np.array(rep_log_z) - ref_target.true_log_z) ** 2)))

        ok = unbiased_ok and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=3.0)
        gates_ok = gates_ok and ok

        ess_ratios.append(float(np.mean(rep_ess)))
        lz_rmses.append(lz_rmse)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.8 * np.mean(lz_rmses) - 0.4 * np.mean(swds))
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_lz_rmse": float(np.mean(lz_rmses)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 135_holographic_ads_cft")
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
            f"hi_ess={hi['mean_ess']:.3f} hi_lzrmse={hi['mean_lz_rmse']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_lzrmse={ho['mean_lz_rmse']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
