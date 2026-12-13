"""[IMMUTABLE] Evaluation harness for 141_mycorrhizal_barter_market (T2, Weighted Particles).

Evaluates weighted-particle solvers on 'Forest Canopy + Rare Understory Niche'
posteriors: 2 tall, tight high-density canopy giants (~20x higher peak density,
~70-72% mass) paired with 5 wider, lower-peak shade-tolerant understory niches
(~28-30% combined mass) that naive Boltzmann resampling drives to extinction.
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
from mycorrhizal_barter import run_mycorrhizal_barter  # noqa: E402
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
MAX_EVALS_PER_TARGET = 10_000
N_PARTICLES = 512

HELD_IN_TARGETS = ["canopy_orchid_forest_5d", "mineral_micro_niches_6d"]
HELD_OUT_TARGETS = ["asymmetric_biome_6d", "deep_understory_8d"]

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


class ForestBarterTarget:
    """Tall narrow canopy modes + wider lower-peak rare niches with exact log_Z = 0.0."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.true_log_z = 0.0

        centers_list = []
        sigmas_list = []
        weights_list = []

        if name == "canopy_orchid_forest_5d":
            self.dim, seed_t = 5, 12401
            # 2 Canopy giants (tight trunks, very high peak density)
            for sgn, w_c in [(-1.0, 0.37), (1.0, 0.35)]:
                c = np.zeros(self.dim)
                c[0], c[1] = sgn * 1.15, 0.20 * sgn
                centers_list.append(c)
                sigmas_list.append(np.array([0.19, 0.19, 0.24, 0.52, 0.52]))
                weights_list.append(w_c)
            # 5 Rare shade-tolerant orchid niches (~20x lower peak density, 28% total mass!)
            niche_w = [0.060, 0.055, 0.060, 0.050, 0.055]
            for k, nw in enumerate(niche_w):
                ang = 2.0 * np.pi * k / 5.0 + 0.48
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 2.95 * np.cos(ang), 2.95 * np.sin(ang), 0.75 * np.sin(2 * ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.40, 0.40, 0.44, 0.55, 0.55]))
                weights_list.append(nw)

        elif name == "mineral_micro_niches_6d":
            self.dim, seed_t = 6, 12402
            for ang_c, w_c in [(0.3, 0.36), (3.4, 0.34)]:
                c = np.zeros(self.dim)
                c[0], c[1] = 1.20 * np.cos(ang_c), 1.20 * np.sin(ang_c)
                centers_list.append(c)
                sigmas_list.append(np.array([0.20, 0.20, 0.24, 0.52, 0.52, 0.52]))
                weights_list.append(w_c)
            niche_w = [0.055, 0.045, 0.055, 0.050, 0.045, 0.050]
            for k, nw in enumerate(niche_w):
                ang = 2.0 * np.pi * k / 6.0 + 0.22
                rad = 2.85 + 0.30 * (k % 2)
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = rad * np.cos(ang), rad * np.sin(ang), 0.70 * np.cos(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.42, 0.42, 0.44, 0.55, 0.55, 0.55]))
                weights_list.append(nw)

        elif name == "asymmetric_biome_6d":
            self.dim, seed_t = 6, 12403
            # 3 Canopy trees + 5 distant phosphorus pockets
            for k, w_c in enumerate([0.26, 0.24, 0.20]):
                ang = 2.0 * np.pi * k / 3.0
                c = np.zeros(self.dim)
                c[0], c[1] = 1.05 * np.cos(ang), 1.05 * np.sin(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.19, 0.19, 0.23, 0.52, 0.52, 0.52]))
                weights_list.append(w_c)
            for k, nw in enumerate([0.070, 0.055, 0.065, 0.055, 0.055]):
                ang = 2.0 * np.pi * k / 5.0 + 0.65
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 3.05 * np.cos(ang), 3.05 * np.sin(ang), -0.65 * np.sin(ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.41, 0.41, 0.45, 0.55, 0.55, 0.55]))
                weights_list.append(nw)

        elif name == "deep_understory_8d":
            self.dim, seed_t = 8, 12404
            for sgn, w_c in [(-1.0, 0.36), (1.0, 0.34)]:
                c = np.zeros(self.dim)
                c[0], c[1] = sgn * 1.10, -0.25 * sgn
                centers_list.append(c)
                sigmas_list.append(np.array([0.20, 0.20, 0.25] + [0.54] * 5))
                weights_list.append(w_c)
            for k, nw in enumerate([0.065, 0.060, 0.060, 0.060, 0.055]):
                ang = 2.0 * np.pi * k / 5.0 + 0.35
                c = np.zeros(self.dim)
                c[0], c[1], c[2] = 2.90 * np.cos(ang), 2.90 * np.sin(ang), 0.75 * np.cos(2 * ang)
                centers_list.append(c)
                sigmas_list.append(np.array([0.42, 0.42, 0.45] + [0.56] * 5))
                weights_list.append(nw)
        else:
            raise ValueError(f"Unknown target: {name}")

        self.centers = np.array(centers_list, dtype=np.float64)
        self.sigmas = np.array(sigmas_list, dtype=np.float64)
        w_arr = np.array(weights_list, dtype=np.float64)
        self.weights = w_arr / np.sum(w_arr)
        self._log_w = np.log(self.weights)
        self._log_norms = -0.5 * self.dim * np.log(2.0 * np.pi) - np.sum(np.log(self.sigmas), axis=-1)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 47)
        dists_ref = np.linalg.norm(self.ref_samples[:, None, :] - self.centers[None, :, :], axis=-1)
        ref_labels = np.argmin(dists_ref, axis=1)
        self.voronoi_true_weights = np.bincount(ref_labels, minlength=len(self.centers)).astype(np.float64)
        self.voronoi_true_weights /= np.sum(self.voronoi_true_weights)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.centers[idx] + rng.standard_normal((n, self.dim)) * self.sigmas[idx]

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = x[:, None, :] - self.centers[None, :, :]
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
        target = ForestBarterTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        particles, log_w, log_z_hat = run_mycorrhizal_barter(
            target, target.dim, n_particles=N_PARTICLES, seed=1240 + idx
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
        rng = np.random.default_rng(12450 + idx)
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
    parser = argparse.ArgumentParser(description="Evaluate 141_mycorrhizal_barter_market")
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
