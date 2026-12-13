"""[IMMUTABLE] Evaluation harness for 133_cymatic_chladni (T4, Implicit Generator).

Evaluates implicit posterior generators that access ONLY the first-order score
oracle s(theta) = grad log p(theta) (no log_prob evaluations exposed!) under a
strict <= 1,200 score-query budget on Chladni nodal rings, cloverleafs, and
interference fringes.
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
from cymatic_chladni import generate_cymatic_samples  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_projection_generalization,
    run_with_timeout,
)
from shared.metrics import energy_distance, mmd_rbf, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_SCORE_EVALS = 1200
N_GENERATED_SAMPLES = 1000

HELD_IN_TARGETS = ["chladni_double_ring_5d", "cloverleaf_22_mode_6d"]
HELD_OUT_TARGETS = ["hexagonal_rosette_6d", "interference_fringes_8d"]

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


def _make_chladni_mixture(name: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build exact Chladni nodal patterns as smooth mixtures (exact score & draws)."""
    means, chols, weights = [], [], []

    if name == "chladni_double_ring_5d":
        dim, seed_t = 5, 11601
        # Inner ring (R=0.95, 10 nodes, weight 0.36) + Outer ring (R=2.25, 18 nodes, weight 0.64)
        for r_ring, n_seg, w_tot, sig_r in [(0.95, 10, 0.36, 0.17), (2.25, 18, 0.64, 0.20)]:
            for k in range(n_seg):
                ang = 2.0 * np.pi * k / n_seg
                mu = np.zeros(dim)
                mu[0], mu[1] = r_ring * np.cos(ang), r_ring * np.sin(ang)
                tang = np.array([-np.sin(ang), np.cos(ang)])
                rad = np.array([np.cos(ang), np.sin(ang)])
                sig_t = 1.25 * np.pi * r_ring / n_seg
                cov = np.diag([0.55**2] * dim)
                cov[:2, :2] = (sig_t**2) * np.outer(tang, tang) + (sig_r**2) * np.outer(rad, rad)
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(w_tot / n_seg)

    elif name == "cloverleaf_22_mode_6d":
        dim, seed_t = 6, 11602
        # Chladni (2,2) 4-lobe quadrupole pattern with sharp nodal cross x0=0, x1=0
        lobe_w = [0.32, 0.20, 0.28, 0.20]
        for q_idx, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            for r_sub, sig_l in [(1.25, 0.28), (1.95, 0.36)]:
                mu = np.zeros(dim)
                mu[0] = sx * r_sub * 0.78
                mu[1] = sy * r_sub * 0.78
                cov = np.diag([0.55**2] * dim)
                u_diag = np.array([sx, sy], dtype=np.float64) / np.sqrt(2.0)
                u_perp = np.array([-sy, sx], dtype=np.float64) / np.sqrt(2.0)
                cov[:2, :2] = (sig_l**2) * np.outer(u_diag, u_diag) + ((0.8 * sig_l) ** 2) * np.outer(u_perp, u_perp)
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(0.5 * lobe_w[q_idx])

    elif name == "hexagonal_rosette_6d":
        dim, seed_t = 6, 11603
        # Central antinode (w=0.22) + 6 Chladni azimuthal petals at R=2.15
        mu0 = np.zeros(dim)
        cov0 = np.diag([0.30**2, 0.30**2] + [0.55**2] * (dim - 2))
        means.append(mu0)
        chols.append(np.linalg.cholesky(cov0))
        weights.append(0.22)
        petal_w = [0.16, 0.10, 0.15, 0.11, 0.15, 0.11]
        for k in range(6):
            ang = 2.0 * np.pi * k / 6.0 + 0.18
            mu = np.zeros(dim)
            mu[0], mu[1] = 2.15 * np.cos(ang), 2.15 * np.sin(ang)
            tang = np.array([-np.sin(ang), np.cos(ang)])
            rad = np.array([np.cos(ang), np.sin(ang)])
            cov = np.diag([0.55**2] * dim)
            cov[:2, :2] = (0.42**2) * np.outer(tang, tang) + (0.24**2) * np.outer(rad, rad)
            means.append(mu)
            chols.append(np.linalg.cholesky(cov))
            weights.append(petal_w[k])

    elif name == "interference_fringes_8d":
        dim, seed_t = 8, 11604
        # 3 curved standing-wave interference fringes separated by dark nodal troughs
        fringe_y = [-1.85, 0.0, 1.85]
        fringe_w = [0.28, 0.44, 0.28]
        for y0, fw in zip(fringe_y, fringe_w):
            xs = np.linspace(-1.8, 1.8, 7)
            for xv in xs:
                mu = np.zeros(dim)
                mu[0] = xv
                mu[1] = y0 + 0.28 * np.cos(1.3 * xv)
                slope = -0.28 * 1.3 * np.sin(1.3 * xv)
                tang = np.array([1.0, slope])
                tang /= np.linalg.norm(tang)
                perp = np.array([-tang[1], tang[0]])
                cov = np.diag([0.58**2] * dim)
                cov[:2, :2] = (0.38**2) * np.outer(tang, tang) + (0.20**2) * np.outer(perp, perp)
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(fw / len(xs))
    else:
        raise ValueError(f"Unknown target: {name}")

    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= np.sum(w_arr)
    return dim, w_arr, np.array(means), np.array(chols), seed_t


class ScoreOnlyChladniTarget:
    """Score-only benchmark target: exposes ONLY score_batch(x), NO log_prob."""

    def __init__(self, name: str, max_evals: int = MAX_SCORE_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.score_count = 0

        dim, w, means, chols, seed_t = _make_chladni_mixture(name)
        self.dim = dim
        self._weights = w
        self._log_w = np.log(w)
        self._means = means
        self._chols = chols
        self._inv_chols = np.linalg.inv(chols)
        self._inv_covs = np.einsum("kji,kjl->kil", self._inv_chols, self._inv_chols)
        self._log_dets = np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)
        self.ref_samples = self._sample_exact(2000, seed=seed_t + 33)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        comp = rng.choice(len(self._weights), size=n, p=self._weights)
        z = rng.standard_normal((n, self.dim))
        return self._means[comp] + np.einsum("nij,nj->ni", self._chols[comp], z)

    def score_batch(self, x: np.ndarray) -> np.ndarray:
        """Return s(x) = grad_x log p(x) without exposing log p(x)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.score_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Score budget ({self.max_evals}) exceeded for '{self.name}'")
        self.score_count += arr.shape[0]

        diff = arr[:, None, :] - self._means[None, :, :]
        white = np.einsum("kij,nkj->nki", self._inv_chols, diff)
        quad = np.sum(white**2, axis=-1)
        comp_lp = self._log_w[None, :] - self._log_dets[None, :] - 0.5 * quad
        lp = logsumexp(comp_lp, axis=-1, keepdims=True)
        resp = np.exp(comp_lp - lp)
        comp_grad = -np.einsum("kij,nkj->nki", self._inv_covs, diff)
        return np.sum(resp[:, :, None] * comp_grad, axis=1)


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


def evaluate_split(target_names: list[str]) -> dict[str, float]:
    swds, eds, mmds = [], [], []

    for idx, name in enumerate(target_names):
        target = ScoreOnlyChladniTarget(name, max_evals=MAX_SCORE_EVALS)
        samples = np.asarray(
            generate_cymatic_samples(target, target.dim, n_samples=N_GENERATED_SAMPLES, seed=1160 + idx),
            dtype=np.float64,
        )
        if target.score_count > MAX_SCORE_EVALS:
            raise BudgetExceededError(f"{name}: {target.score_count} > {MAX_SCORE_EVALS}")
        check_no_nans(samples, name=f"{name}_samples")
        if samples.shape != (N_GENERATED_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_GENERATED_SAMPLES, target.dim)}, got {samples.shape}")

        swds.append(sliced_wasserstein_distance(samples, target.ref_samples, seed=idx))
        eds.append(energy_distance(samples, target.ref_samples, seed=idx))
        mmds.append(mmd_rbf(samples, target.ref_samples, seed=idx))

    score = float(-(np.mean(swds) + 0.5 * np.mean(eds) + 2.0 * np.mean(mmds)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_ed": float(np.mean(eds)),
        "mean_mmd": float(np.mean(mmds)),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 133_cymatic_chladni")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(
            gate_projection_generalization(hi["score"], ho["score"], min_held_out=-10.0)
            and wall <= MAX_WALL_SEC
        )
        summary = (
            f"hi_swd={hi['mean_swd']:.3f} hi_ed={hi['mean_ed']:.3f} hi_mmd={hi['mean_mmd']:.4f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_ed={ho['mean_ed']:.3f} ho_mmd={ho['mean_mmd']:.4f}"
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
