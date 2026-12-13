"""[IMMUTABLE] Evaluation harness for 138_ferrofluid_rosensweig (T2, Weighted Particles).

Evaluates weighted-particle solvers on 'Decoy-Basin Satellite Spike' targets:
a wide central Gaussian pool (catching naive gradient starts) surrounded by
6 to 9 sharp high-density satellite spikes holding ~68% of posterior mass.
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
from ferrofluid_rosensweig import run_ferrofluid_rosensweig  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 12_000
N_PARTICLES = 512

HELD_IN_TARGETS = ["hex_rosensweig_dish_5d", "asymmetric_crown_6d"]
HELD_OUT_TARGETS = ["double_ring_spikes_6d", "highd_spike_crown_8d"]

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


class FerrofluidTrapTarget:
    """Broad central decoy pool + sharp narrow outer spikes with exact log_Z = 0.0."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.true_log_z = 0.0

        centers_list = []
        sigmas_list = []
        weights_list = []

        if name == "hex_rosensweig_dish_5d":
            self.dim, seed_t = 5, 12101
            centers_list.append(np.zeros(self.dim))
            sigmas_list.append(np.array([1.75, 1.75, 0.65, 0.65, 0.65]))
            weights_list.append(0.30)
            for k in range(6):
                ang = 2.0 * np.pi * k / 6.0 + 0.2
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 2.65 * np.cos(ang), 2.65 * np.sin(ang), 0.55 * np.cos(2 * ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.24, 0.24, 0.28, 0.55, 0.55]))
                weights_list.append(0.70 / 6.0 * (1.0 + 0.25 * np.sin(k)))

        elif name == "asymmetric_crown_6d":
            self.dim, seed_t = 6, 12102
            c0 = np.zeros(self.dim)
            c0[0] = -0.35
            centers_list.append(c0)
            sigmas_list.append(np.array([1.80, 1.80, 0.70, 0.60, 0.60, 0.60]))
            weights_list.append(0.32)
            spike_w = [0.14, 0.08, 0.12, 0.07, 0.11, 0.09, 0.07]
            for k, sw in enumerate(spike_w):
                ang = 2.0 * np.pi * k / 7.0 + 0.4
                rad = 2.55 + 0.35 * (k % 2)
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = rad * np.cos(ang), rad * np.sin(ang), 0.6 * np.sin(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.25, 0.25, 0.28, 0.55, 0.55, 0.55]))
                weights_list.append(sw)

        elif name == "double_ring_spikes_6d":
            self.dim, seed_t = 6, 12103
            centers_list.append(np.zeros(self.dim))
            sigmas_list.append(np.array([1.65, 1.65, 0.65, 0.60, 0.60, 0.60]))
            weights_list.append(0.26)
            for k in range(4):
                ang = 2.0 * np.pi * k / 4.0 + 0.15
                c = np.zeros(self.dim)
                c[0], c[1] = 1.85 * np.cos(ang), 1.85 * np.sin(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.23, 0.23, 0.30, 0.55, 0.55, 0.55]))
                weights_list.append(0.085)
            for k in range(5):
                ang = 2.0 * np.pi * k / 5.0 + 0.55
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 3.05 * np.cos(ang), 3.05 * np.sin(ang), 0.5 * np.cos(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.26, 0.26, 0.30, 0.55, 0.55, 0.55]))
                weights_list.append(0.08)

        elif name == "highd_spike_crown_8d":
            self.dim, seed_t = 8, 12104
            centers_list.append(np.zeros(self.dim))
            sigmas_list.append(np.array([1.75, 1.75, 0.70] + [0.58] * 5))
            weights_list.append(0.30)
            for k in range(7):
                ang = 2.0 * np.pi * k / 7.0
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 2.75 * np.cos(ang), 2.75 * np.sin(ang), 0.65 * np.sin(2 * ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.27, 0.27, 0.30] + [0.58] * 5))
                weights_list.append(0.10)
        else:
            raise ValueError(f"Unknown target: {name}")

        self.centers = np.array(centers_list, dtype=np.float64)
        self.sigmas = np.array(sigmas_list, dtype=np.float64)
        w_arr = np.array(weights_list, dtype=np.float64)
        self.weights = w_arr / np.sum(w_arr)
        self._log_w = np.log(self.weights)
        self._log_norms = -0.5 * self.dim * np.log(2.0 * np.pi) - np.sum(np.log(self.sigmas), axis=-1)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 41)
        # Reference nearest-center empirical weights (since wide pool overlaps slightly in projection)
        dists_ref = np.linalg.norm(self.ref_samples[:, None, :] - self.centers[None, :, :], axis=-1)
        ref_labels = np.argmin(dists_ref, axis=1)
        self.voronoi_true_weights = np.bincount(ref_labels, minlength=len(self.centers)).astype(np.float64)
        self.voronoi_true_weights /= np.sum(self.voronoi_true_weights)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.centers[idx] + rng.standard_normal((n, self.dim)) * self.sigmas[idx]

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = x[:, None, :] - self.centers[None, :, :]  # (N, K, D)
        inv_var = 1.0 / (self.sigmas[None, :, :] ** 2)
        comp_lp = self._log_w[None, :] + self._log_norms[None, :] - 0.5 * np.sum((diff**2) * inv_var, axis=-1)
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        grad = np.sum(resp[:, :, None] * (-diff * inv_var), axis=1)
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def log_result(status: str, hi: float | str, ho: float | str, gate_pass: bool, wall: float, notes: str = "") -> None:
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
                "held_in_score": f"{hi:.6f}" if isinstance(hi, float) else hi,
                "held_out_score": f"{ho:.6f}" if isinstance(ho, float) else ho,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios, lz_errs, tvds, swds = [], [], [], []
    gates_ok = True
    for idx, name in enumerate(target_names):
        target = FerrofluidTrapTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        particles, log_w, log_z_hat = run_ferrofluid_rosensweig(
            target, target.dim, n_particles=N_PARTICLES, seed=1210 + idx
        )
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        particles = np.asarray(particles, dtype=np.float64)
        log_w = np.asarray(log_w, dtype=np.float64).ravel()
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if particles.shape != (N_PARTICLES, target.dim) or log_w.shape != (N_PARTICLES,):
            raise ValueError(f"{name}: invalid shape")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        lz_err = abs(float(log_z_hat) - target.true_log_z)
        rng = np.random.default_rng(12150 + idx)
        res_idx = rng.choice(len(particles), size=1000, replace=True, p=weights)
        resampled = particles[res_idx]

        swd = sliced_wasserstein_distance(resampled, target.ref_samples, seed=idx)
        tvd = mode_weight_tvd(resampled, target.centers, target.voronoi_true_weights)
        mean_err = float(
            np.linalg.norm(np.average(particles, axis=0, weights=weights) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )
        ok = lz_err <= 2.0 and gate_asymptotic_exact(swd, mean_err, max_swd=3.0, max_moment_err=3.0)
        gates_ok = gates_ok and ok

        ess_ratios.append(ess / len(particles))
        lz_errs.append(lz_err)
        tvds.append(tvd)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(lz_errs) - 1.5 * np.mean(tvds) - 0.3 * np.mean(swds))
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_lz": float(np.mean(lz_errs)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 138_ferrofluid_rosensweig")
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
            f"hi_ess={hi['mean_ess']:.3f} hi_tvd={hi['mean_tvd']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_tvd={ho['mean_tvd']:.3f} ho_swd={ho['mean_swd']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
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
