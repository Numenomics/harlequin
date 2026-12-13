"""[IMMUTABLE] Evaluation harness for 126_romanesco_phyllotaxis (T2, Tractable Density).

Evaluates gradient-free tractable-density proposals on multiscale spiral,
core-halo ring, double-crescent, and starburst posteriors under a strict
<= 1,500 log-density evaluation budget (no gradients allowed).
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
from romanesco_phyllotaxis import fit_and_sample_romanesco  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_FIT_EVALS = 1500
N_IMPORTANCE_SAMPLES = 1000

HELD_IN_TARGETS = ["spiral_rosette_4d", "core_halo_ring_6d"]
HELD_OUT_TARGETS = ["golden_crescent_6d", "multiscale_starburst_8d"]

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


def _make_aniso_gmm_components(
    name: str,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (dim, weights[K], means[K,D], chols[K,D,D], ref_seed) with exact log_Z = 0."""
    if name == "spiral_rosette_4d":
        dim, seed_t = 4, 10901
        # 3 logarithmic/Fermat spiral arms with 5 florets per arm (15 total)
        means, chols, weights = [], [], []
        for arm in range(3):
            base_ang = 2.0 * np.pi * arm / 3.0
            for j in range(5):
                r = 0.55 + 0.52 * j
                ang = base_ang + 0.48 * j
                mu = np.zeros(dim)
                mu[0] = r * np.cos(ang)
                mu[1] = r * np.sin(ang)
                mu[2] = 0.35 * np.sin(ang)
                tang = np.array([-np.sin(ang), np.cos(ang)])
                rad = np.array([np.cos(ang), np.sin(ang)])
                sig_t = 0.24 + 0.06 * j
                sig_r = 0.16 + 0.02 * j
                cov2 = (sig_t**2) * np.outer(tang, tang) + (sig_r**2) * np.outer(rad, rad)
                cov = np.diag(np.full(dim, 0.55**2))
                cov[:2, :2] = cov2
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(1.0 / (1.0 + 0.25 * j))
        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        return dim, w_arr, np.array(means), np.array(chols), seed_t

    if name == "core_halo_ring_6d":
        dim, seed_t = 6, 10902
        # Sharp central core (w=0.30, sigma=0.22) + 6 anisotropic ring satellites at R=2.35
        means, chols, weights = [], [], []
        mu_core = np.zeros(dim)
        cov_core = np.diag([0.22**2, 0.22**2, 0.35**2, 0.35**2, 0.5**2, 0.5**2])
        means.append(mu_core)
        chols.append(np.linalg.cholesky(cov_core))
        weights.append(0.30)
        ring_w = np.array([0.16, 0.09, 0.14, 0.08, 0.13, 0.10])
        for k in range(6):
            ang = 2.0 * np.pi * k / 6.0 + 0.25
            mu = np.zeros(dim)
            mu[0] = 2.35 * np.cos(ang)
            mu[1] = 2.35 * np.sin(ang)
            mu[2] = 0.5 * np.cos(2.0 * ang)
            tang = np.array([-np.sin(ang), np.cos(ang)])
            rad = np.array([np.cos(ang), np.sin(ang)])
            cov = np.diag([0.6**2] * dim)
            cov[:2, :2] = (0.48**2) * np.outer(tang, tang) + (0.20**2) * np.outer(rad, rad)
            means.append(mu)
            chols.append(np.linalg.cholesky(cov))
            weights.append(float(ring_w[k]))
        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        return dim, w_arr, np.array(means), np.array(chols), seed_t

    if name == "golden_crescent_6d":
        dim, seed_t = 6, 10903
        # Two opposing interleaved crescent arcs discretized smoothly by 12 oriented Gaussians
        means, chols, weights = [], [], []
        for arc, sign, rad_R, w_arc in [(0, 1.0, 1.9, 0.58), (1, -1.0, 2.2, 0.42)]:
            angles = np.linspace(-1.15, 1.15, 6) + (0.35 if arc == 1 else -0.2)
            for ang in angles:
                mu = np.zeros(dim)
                mu[0] = rad_R * np.sin(ang) + (0.35 if arc == 1 else -0.35)
                mu[1] = sign * (rad_R * np.cos(ang) - 1.1)
                mu[2] = 0.4 * sign * np.sin(ang)
                tang = np.array([np.cos(ang), -sign * np.sin(ang)])
                tang /= np.linalg.norm(tang)
                perp = np.array([-tang[1], tang[0]])
                cov = np.diag([0.55**2] * dim)
                cov[:2, :2] = (0.42**2) * np.outer(tang, tang) + (0.19**2) * np.outer(perp, perp)
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(w_arc / 6.0)
        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        return dim, w_arr, np.array(means), np.array(chols), seed_t

    if name == "multiscale_starburst_8d":
        dim, seed_t = 8, 10904
        # Central nucleus + 4 golden-angled radial rays at 3 scales
        means, chols, weights = [], [], []
        golden = np.pi * (3.0 - np.sqrt(5.0))
        means.append(np.zeros(dim))
        chols.append(np.linalg.cholesky(np.diag([0.25**2] * 3 + [0.55**2] * 5)))
        weights.append(0.24)
        for ray in range(4):
            ang = ray * golden * 1.7 + 0.4
            u_dir = np.zeros(dim)
            u_dir[0] = np.cos(ang)
            u_dir[1] = np.sin(ang)
            u_dir[2] = 0.35 * np.cos(ang + 1.0)
            u_dir /= np.linalg.norm(u_dir)
            for s_idx, (dist, sig_par, sig_perp) in enumerate(
                [(0.95, 0.30, 0.18), (1.85, 0.38, 0.22), (2.70, 0.46, 0.28)]
            ):
                mu = dist * u_dir
                cov = (sig_perp**2) * np.eye(dim) + (sig_par**2 - sig_perp**2) * np.outer(u_dir, u_dir)
                cov[3:, 3:] = np.diag([0.60**2] * 5)
                means.append(mu)
                chols.append(np.linalg.cholesky(cov))
                weights.append(0.76 / (12.0 * (1.0 + 0.15 * s_idx)))
        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        return dim, w_arr, np.array(means), np.array(chols), seed_t

    raise ValueError(f"Unknown target: {name}")


class RomanescoTarget:
    """Gradient-free multiscale benchmark target with strict evaluation budget."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_FIT_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.true_log_z = 0.0
        dim, w, means, chols, seed_t = _make_aniso_gmm_components(name)
        self.dim = dim
        self._weights = w
        self._log_w = np.log(w)
        self._means = means  # (K, D)
        self._chols = chols  # (K, D, D)
        self._inv_chols = np.linalg.inv(chols)  # (K, D, D)
        self._log_dets = np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 99)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        comp = rng.choice(len(self._weights), size=n, p=self._weights)
        z = rng.standard_normal((n, self.dim))
        return self._means[comp] + np.einsum("nij,nj->ni", self._chols[comp], z)

    def _raw_log_prob_batch(self, arr: np.ndarray) -> np.ndarray:
        # arr: (N, D)
        diff = arr[:, None, :] - self._means[None, :, :]  # (N, K, D)
        white = np.einsum("kij,nkj->nki", self._inv_chols, diff)  # (N, K, D)
        quad = np.sum(white**2, axis=-1)  # (N, K)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi) - self._log_dets[None, :]
        comp_lp = self._log_w[None, :] + log_norm - 0.5 * quad
        return logsumexp(comp_lp, axis=-1)

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = arr.shape[0]
        if self.eval_count + n > self.max_evals:
            raise BudgetExceededError(
                f"Fit budget ({self.max_evals}) exceeded for '{self.name}': "
                f"{self.eval_count + n} > {self.max_evals}"
            )
        self.eval_count += n
        return self._raw_log_prob_batch(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.asarray(x, dtype=np.float64)[None, :])[0])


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
    ess_ratios: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = RomanescoTarget(name, max_evals=MAX_FIT_EVALS)
        samples, log_q = fit_and_sample_romanesco(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=10900 + idx
        )
        if target.eval_count > MAX_FIT_EVALS:
            raise BudgetExceededError(f"{name}: used {target.eval_count} > {MAX_FIT_EVALS}")

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_IMPORTANCE_SAMPLES, target.dim)}, got {samples.shape}")
        if log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: expected ({N_IMPORTANCE_SAMPLES},), got {log_q.shape}")

        log_p = target._raw_log_prob_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")

        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)

        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(10950 + idx)
        res_idx = rng.choice(len(samples), size=len(samples), replace=True, p=w_norm)
        resampled = samples[res_idx]

        swd = sliced_wasserstein_distance(resampled, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(resampled, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )

        ok = (
            abs(log_z_hat - target.true_log_z) <= 2.0
            and np.isfinite(k_hat)
            and gate_asymptotic_exact(swd, mean_err, max_swd=2.0, max_moment_err=2.0)
        )
        gates_ok = gates_ok and ok

        ess_ratios.append(ess / len(samples))
        khats.append(k_hat)
        swds.append(swd)

    score = float(
        np.mean(ess_ratios)
        - 0.15 * np.mean(np.minimum(khats, 2.0))
        - 0.5 * np.mean(swds)
    )
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_khat": float(np.mean(khats)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 126_romanesco_phyllotaxis")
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
            f"hi_ess={hi['mean_ess']:.3f} hi_k={hi['mean_khat']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_k={ho['mean_khat']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
