"""[IMMUTABLE] Evaluation harness for 130_cooper_pair_bcs (T2, Weighted Particles).

Evaluates weighted-particle / AIS samplers on symmetry-broken superconducting
vortex-ring, Josephson multi-junction, and Abrikosov flux-lattice posteriors
with exact log_Z = 0.0 and exact pushforward reference samples.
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
from cooper_pair_bcs import run_cooper_pair_bcs  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 30_000
N_PARTICLES = 512

HELD_IN_TARGETS = ["bcs_vortex_ring_6d", "josephson_junction_6d"]
HELD_OUT_TARGETS = ["abrikosov_hex_lattice_8d", "skew_phonon_pair_10d"]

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


class SuperconductingTarget:
    """Unit-Jacobian shear-warped vortex-lattice posteriors with exact log_Z = 0."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.true_log_z = 0.0

        if name == "bcs_vortex_ring_6d":
            self.dim, self.shear_kind, seed_t = 6, "quad_diff", 11301
            self.sigma = 0.48
            ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False) + 0.2
            self.centers = np.zeros((8, self.dim))
            self.centers[:, 0] = 2.3 * np.cos(ang)
            self.centers[:, 1] = 2.3 * np.sin(ang)
            self.weights = np.array([0.18, 0.08, 0.16, 0.09, 0.17, 0.08, 0.15, 0.09])
        elif name == "josephson_junction_6d":
            self.dim, self.shear_kind, seed_t = 6, "sin_phase", 11302
            self.sigma = 0.52
            self.centers = np.zeros((4, self.dim))
            self.centers[:, :2] = [[-2.3, -1.9], [-2.3, 1.9], [2.3, -1.9], [2.3, 1.9]]
            self.centers[:, 2] = [0.9, -0.9, -0.9, 0.9]
            self.weights = np.array([0.15, 0.34, 0.33, 0.18])
        elif name == "abrikosov_hex_lattice_8d":
            self.dim, self.shear_kind, seed_t = 8, "quad_diff", 11303
            self.sigma = 0.50
            self.centers = np.zeros((7, self.dim))
            ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
            self.centers[1:, 0] = 2.5 * np.cos(ang)
            self.centers[1:, 1] = 2.5 * np.sin(ang)
            self.weights = np.array([0.22, 0.16, 0.10, 0.16, 0.10, 0.16, 0.10])
        elif name == "skew_phonon_pair_10d":
            self.dim, self.shear_kind, seed_t = 10, "sin_phase", 11304
            self.sigma = 0.58
            self.centers = np.zeros((4, self.dim))
            self.centers[:, :3] = [
                [-2.2, -1.6, 1.0],
                [2.2, 1.6, -1.0],
                [-1.8, 2.0, -0.8],
                [1.8, -2.0, 0.8],
            ]
            self.weights = np.array([0.30, 0.20, 0.28, 0.22])
        else:
            raise ValueError(f"Unknown target: {name}")

        self.weights = self.weights / np.sum(self.weights)
        self._log_w = np.log(self.weights)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 66)

    def _forward_shear(self, z: np.ndarray) -> np.ndarray:
        x = z.copy()
        if self.shear_kind == "quad_diff":
            x[:, 2] = z[:, 2] + 0.32 * (z[:, 0] ** 2 - z[:, 1] ** 2)
            x[:, 3] = z[:, 3] + 0.25 * z[:, 0] * z[:, 1]
        else:
            x[:, 3] = z[:, 3] + 0.65 * np.sin(z[:, 0] + z[:, 1])
            x[:, 4] = z[:, 4] + 0.30 * (z[:, 0] ** 2 - 2.0)
        return x

    def _inverse_shear_and_vjp(self, x: np.ndarray, grad_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = x.copy()
        if self.shear_kind == "quad_diff":
            z[:, 2] = x[:, 2] - 0.32 * (x[:, 0] ** 2 - x[:, 1] ** 2)
            z[:, 3] = x[:, 3] - 0.25 * x[:, 0] * x[:, 1]
            # First recompute grad_z at z before calling VJP; helper below separates inverse & vjp
        return z, grad_z

    def _inverse_shear(self, x: np.ndarray) -> np.ndarray:
        z = x.copy()
        if self.shear_kind == "quad_diff":
            z[:, 2] = x[:, 2] - 0.32 * (x[:, 0] ** 2 - x[:, 1] ** 2)
            z[:, 3] = x[:, 3] - 0.25 * x[:, 0] * x[:, 1]
        else:
            z[:, 3] = x[:, 3] - 0.65 * np.sin(x[:, 0] + x[:, 1])
            z[:, 4] = x[:, 4] - 0.30 * (x[:, 0] ** 2 - 2.0)
        return z

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        z = self.centers[idx] + rng.normal(0.0, self.sigma, size=(n, self.dim))
        return self._forward_shear(z)

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self._inverse_shear(x)
        inv_var = 1.0 / (self.sigma**2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma**2))
        diff = z[:, None, :] - self.centers[None, :, :]
        comp_lp = self._log_w[None, :] + log_norm - 0.5 * inv_var * np.sum(diff**2, axis=-1)
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        grad_z = np.sum(resp[:, :, None] * (-inv_var * diff), axis=1)

        grad_x = grad_z.copy()
        if self.shear_kind == "quad_diff":
            grad_x[:, 0] += grad_z[:, 2] * (-0.64 * x[:, 0]) + grad_z[:, 3] * (-0.25 * x[:, 1])
            grad_x[:, 1] += grad_z[:, 2] * (0.64 * x[:, 1]) + grad_z[:, 3] * (-0.25 * x[:, 0])
        else:
            c01 = 0.65 * np.cos(x[:, 0] + x[:, 1])
            grad_x[:, 0] += grad_z[:, 3] * (-c01) + grad_z[:, 4] * (-0.60 * x[:, 0])
            grad_x[:, 1] += grad_z[:, 3] * (-c01)
        return lp, grad_x

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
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
    ess_ratios, lz_errs, swds, khats = [], [], [], []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = SuperconductingTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        particles, log_w, log_z_hat = run_cooper_pair_bcs(
            target, target.dim, n_particles=N_PARTICLES, seed=1130 + idx
        )
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        particles = np.asarray(particles, dtype=np.float64)
        log_w = np.asarray(log_w, dtype=np.float64).ravel()
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if particles.shape != (N_PARTICLES, target.dim) or log_w.shape != (N_PARTICLES,):
            raise ValueError(f"{name}: invalid particle/weight shape {particles.shape}, {log_w.shape}")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        lz_err = abs(float(log_z_hat) - target.true_log_z)

        rng = np.random.default_rng(11350 + idx)
        res_idx = rng.choice(len(particles), size=1000, replace=True, p=weights)
        swd = sliced_wasserstein_distance(particles[res_idx], target.ref_samples, seed=idx)
        mean_err = float(
            np.linalg.norm(np.average(particles, axis=0, weights=weights) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )

        ok = lz_err <= 2.0 and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=3.0)
        gates_ok = gates_ok and ok

        ess_ratios.append(ess / len(particles))
        lz_errs.append(lz_err)
        swds.append(swd)
        khats.append(k_hat)

    score = float(
        np.mean(ess_ratios)
        - 0.5 * np.mean(lz_errs)
        - 0.5 * np.mean(swds)
        - 0.1 * np.mean(np.minimum(khats, 2.0))
    )
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_lz_err": float(np.mean(lz_errs)),
        "mean_swd": float(np.mean(swds)),
        "mean_khat": float(np.mean(khats)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 130_cooper_pair_bcs")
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
            f"hi_ess={hi['mean_ess']:.3f} hi_lz={hi['mean_lz_err']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_lz={ho['mean_lz_err']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
