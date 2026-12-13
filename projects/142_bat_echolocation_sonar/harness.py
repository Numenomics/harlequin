"""[IMMUTABLE] Evaluation harness for 142_bat_echolocation_sonar (T2, Tractable Density).

Evaluates gradient-free tractable-density proposals on dense-O(D)-rotated 8D-10D
curved acoustic meniscus shells and multi-target 'moth swarm' glints (exact
true_log_z = 0.0) under a strict <= 1,000 log-density evaluation budget.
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
from bat_biosonar import fit_and_sample_bat_biosonar  # noqa: E402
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
MAX_FIT_EVALS = 1000
N_IMPORTANCE_SAMPLES = 1000

HELD_IN_TARGETS = ["rotated_moth_swarm_8d", "curved_sonar_meniscus_8d"]
HELD_OUT_TARGETS = ["oblique_flutter_cluster_10d", "bistatic_arc_echoes_10d"]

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


def _haar_orth(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))[None, :]
    return q


class BatEchoTarget:
    """Dense-O(D)-rotated 8D-10D multi-glint and curved-meniscus targets (log_Z = 0)."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_FIT_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.true_log_z = 0.0

        if name == "rotated_moth_swarm_8d":
            self.dim, self.kind, seed_t = 8, "glint_mixture", 12501
        elif name == "curved_sonar_meniscus_8d":
            self.dim, self.kind, seed_t = 8, "single_meniscus", 12502
        elif name == "oblique_flutter_cluster_10d":
            self.dim, self.kind, seed_t = 10, "glint_mixture", 12503
        elif name == "bistatic_arc_echoes_10d":
            self.dim, self.kind, seed_t = 10, "double_meniscus", 12504
        else:
            raise ValueError(f"Unknown target: {name}")

        self.q_orth = _haar_orth(self.dim, seed_t)

        if self.kind == "glint_mixture":
            n_moths = 5 if self.dim == 8 else 6
            means, chols, weights = [], [], []
            for k in range(n_moths):
                ang = 2.0 * np.pi * k / n_moths + 0.35
                elev = 0.55 * np.sin(2.0 * ang)
                rad_vec = np.zeros(self.dim)
                rad_vec[0] = np.cos(ang) * np.cos(elev)
                rad_vec[1] = np.sin(ang) * np.cos(elev)
                rad_vec[2] = np.sin(elev)
                rad_vec[3] = 0.35 * np.cos(ang + 0.7)
                rad_vec /= np.linalg.norm(rad_vec)
                r_dist = 2.35 + 0.25 * (k % 2)
                mu_lat = r_dist * rad_vec

                # Thin specular range width (0.24) along rad_vec, wider transverse wings (0.54)
                sig_r, sig_t = 0.24, 0.54
                cov_lat = (sig_t**2) * np.eye(self.dim) + (sig_r**2 - sig_t**2) * np.outer(rad_vec, rad_vec)
                cov_rot = self.q_orth @ cov_lat @ self.q_orth.T
                means.append(self.q_orth @ mu_lat)
                chols.append(np.linalg.cholesky(cov_rot))
                weights.append(1.0 + 0.30 * np.sin(k + 0.4))

            w_arr = np.array(weights, dtype=np.float64)
            self._weights = w_arr / np.sum(w_arr)
            self._log_w = np.log(self._weights)
            self._means = np.array(means)
            self._chols = np.array(chols)
            self._inv_chols = np.linalg.inv(self._chols)
            self._log_dets = np.sum(np.log(np.diagonal(self._chols, axis1=1, axis2=2)), axis=1)

        self.ref_samples = self._sample_exact(2500, seed=seed_t + 59)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "glint_mixture":
            idx = rng.choice(len(self._weights), size=n, p=self._weights)
            z = rng.standard_normal((n, self.dim))
            return self._means[idx] + np.einsum("nij,nj->ni", self._chols[idx], z)

        u = rng.standard_normal((n, self.dim))
        x = np.empty_like(u)
        if self.kind == "single_meniscus":
            x[:, 0] = 1.20 * u[:, 0]
            x[:, 1] = 0.24 * u[:, 1] - 0.42 * (x[:, 0] ** 2) + 2.05
            x[:, 2] = 0.28 * u[:, 2] + 0.38 * x[:, 0] - 0.65
            x[:, 3:] = 0.58 * u[:, 3:]
        else:  # double_meniscus
            sgn = np.where(rng.uniform(size=n) < 0.55, 1.0, -1.0)
            x[:, 0] = 1.15 * u[:, 0]
            x[:, 1] = sgn * (0.25 * u[:, 1] - 0.38 * (x[:, 0] ** 2) + 1.95)
            x[:, 2] = 0.30 * u[:, 2] + 0.32 * sgn * x[:, 0]
            x[:, 3:] = 0.58 * u[:, 3:]
        return x @ self.q_orth.T

    def _raw_log_prob_batch(self, theta: np.ndarray) -> np.ndarray:
        if self.kind == "glint_mixture":
            diff = theta[:, None, :] - self._means[None, :, :]
            white = np.einsum("kij,nkj->nki", self._inv_chols, diff)
            quad = np.sum(white**2, axis=-1)
            comp = (
                self._log_w[None, :]
                - 0.5 * self.dim * np.log(2.0 * np.pi)
                - self._log_dets[None, :]
                - 0.5 * quad
            )
            return logsumexp(comp, axis=-1)

        x = theta @ self.q_orth
        if self.kind == "single_meniscus":
            u0 = x[:, 0] / 1.20
            u1 = (x[:, 1] - (-0.42 * (x[:, 0] ** 2) + 2.05)) / 0.24
            u2 = (x[:, 2] - (0.38 * x[:, 0] - 0.65)) / 0.28
            u_rest = x[:, 3:] / 0.58
            quad = u0**2 + u1**2 + u2**2 + np.sum(u_rest**2, axis=-1)
            log_j = np.log(1.20) + np.log(0.24) + np.log(0.28) + (self.dim - 3) * np.log(0.58)
            return -0.5 * quad - 0.5 * self.dim * np.log(2.0 * np.pi) - log_j

        # double_meniscus (55% +1 lobe, 45% -1 lobe)
        lps = []
        for sgn, w_lobe in [(1.0, 0.55), (-1.0, 0.45)]:
            u0 = x[:, 0] / 1.15
            u1 = (sgn * x[:, 1] - (-0.38 * (x[:, 0] ** 2) + 1.95)) / 0.25
            u2 = (x[:, 2] - 0.32 * sgn * x[:, 0]) / 0.30
            u_rest = x[:, 3:] / 0.58
            quad = u0**2 + u1**2 + u2**2 + np.sum(u_rest**2, axis=-1)
            log_j = np.log(1.15) + np.log(0.25) + np.log(0.30) + (self.dim - 3) * np.log(0.58)
            lps.append(np.log(w_lobe) - 0.5 * quad - 0.5 * self.dim * np.log(2.0 * np.pi) - log_j)
        return logsumexp(np.vstack(lps), axis=0)

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Fit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)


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
    ess_ratios, khats, swds = [], [], []
    gates_ok = True
    for idx, name in enumerate(target_names):
        target = BatEchoTarget(name, max_evals=MAX_FIT_EVALS)
        samples, log_q = fit_and_sample_bat_biosonar(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=1250 + idx
        )
        if target.eval_count > MAX_FIT_EVALS:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_FIT_EVALS}")
        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim) or log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: invalid shape")

        log_p = target._raw_log_prob_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")
        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)

        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(12550 + idx)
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
            and gate_asymptotic_exact(swd, mean_err, max_swd=2.5, max_moment_err=2.5)
        )
        gates_ok = gates_ok and ok
        ess_ratios.append(ess / len(samples))
        khats.append(k_hat)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.15 * np.mean(np.minimum(khats, 2.0)) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_khat": float(np.mean(khats)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 142_bat_echolocation_sonar")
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
            f"hi_ess={hi['mean_ess']:.3f} hi_k={hi['mean_khat']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_k={ho['mean_khat']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
