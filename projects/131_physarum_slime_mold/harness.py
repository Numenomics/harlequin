"""[IMMUTABLE] Evaluation harness for 131_physarum_slime_mold (T2, Tractable Density).

Evaluates tractable-density proposals on thin branched vascular, loop, rail-web,
and double-helix filamentary posteriors under a strict <= 1,600 evaluation cap.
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
from physarum_transport import fit_and_sample_physarum  # noqa: E402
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
MAX_FIT_EVALS = 1600
N_IMPORTANCE_SAMPLES = 1000

HELD_IN_TARGETS = ["y_junction_ridge_5d", "lemniscate_loop_6d"]
HELD_OUT_TARGETS = ["tokyo_rail_web_6d", "double_helix_tube_8d"]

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


def _tube_segment_cov(p_a: np.ndarray, p_b: np.ndarray, sig_perp: float, sig_amb: float) -> tuple[np.ndarray, np.ndarray]:
    """Build midpoint and oriented cylinder Cholesky along segment p_a -> p_b."""
    dim = len(p_a)
    mid = 0.5 * (p_a + p_b)
    seg = p_b - p_a
    seg_len = float(np.linalg.norm(seg))
    u = seg / (seg_len + 1e-12)
    sig_par = max(0.58 * seg_len, sig_perp)

    cov = (sig_amb**2) * np.eye(dim)
    cov[:3, :3] = (sig_perp**2) * np.eye(3)
    cov += (sig_par**2 - sig_perp**2) * np.outer(u, u)
    cov = 0.5 * (cov + cov.T)
    return mid, np.linalg.cholesky(cov)


def _build_filament_network(name: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Construct exact normalized filamentary vascular-tube posteriors (log_Z = 0)."""
    means, chols, weights = [], [], []

    if name == "y_junction_ridge_5d":
        dim, seed_t = 5, 11401
        for branch, ang in enumerate([0.15, 0.15 + 2.0 * np.pi / 3.0, 0.15 + 4.0 * np.pi / 3.0]):
            ts = np.linspace(0.0, 2.7, 7)
            pts = np.zeros((7, dim))
            pts[:, 0] = ts * np.cos(ang) + 0.18 * np.sin(1.4 * ts) * (-np.sin(ang))
            pts[:, 1] = ts * np.sin(ang) + 0.18 * np.sin(1.4 * ts) * np.cos(ang)
            pts[:, 2] = 0.35 * np.sin(ts + branch)
            for s in range(6):
                m, c = _tube_segment_cov(pts[s], pts[s + 1], sig_perp=0.17, sig_amb=0.52)
                means.append(m)
                chols.append(c)
                weights.append(1.0 + 0.2 * branch)

    elif name == "lemniscate_loop_6d":
        dim, seed_t = 6, 11402
        ts = np.linspace(0.0, 2.0 * np.pi, 21)
        denom = 1.0 + np.sin(ts) ** 2
        pts = np.zeros((21, dim))
        pts[:, 0] = 2.6 * np.cos(ts) / denom
        pts[:, 1] = 2.6 * np.sin(ts) * np.cos(ts) / denom
        pts[:, 2] = 0.55 * np.sin(2.0 * ts)
        for s in range(20):
            m, c = _tube_segment_cov(pts[s], pts[s + 1], sig_perp=0.18, sig_amb=0.55)
            means.append(m)
            chols.append(c)
            weights.append(1.0 + 0.35 * np.cos(ts[s]))

    elif name == "tokyo_rail_web_6d":
        dim, seed_t = 6, 11403
        hubs = np.zeros((5, dim))
        hubs[0, :3] = [0.0, 0.0, 0.0]
        hubs[1, :3] = [2.4, 1.4, 0.5]
        hubs[2, :3] = [-2.3, 1.6, -0.5]
        hubs[3, :3] = [-1.9, -2.1, 0.6]
        hubs[4, :3] = [2.1, -1.9, -0.6]
        corridors = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 3)]
        for h_a, h_b in corridors:
            sub = np.linspace(0.0, 1.0, 5)[:, None]
            pts = (1.0 - sub) * hubs[h_a][None, :] + sub * hubs[h_b][None, :]
            for s in range(4):
                m, c = _tube_segment_cov(pts[s], pts[s + 1], sig_perp=0.17, sig_amb=0.55)
                means.append(m)
                chols.append(c)
                weights.append(1.0 if h_a == 0 else 0.75)

    elif name == "double_helix_tube_8d":
        dim, seed_t = 8, 11404
        for strand, phase in [(0, 0.0), (1, np.pi)]:
            ts = np.linspace(-2.2, 2.2, 11)
            pts = np.zeros((11, dim))
            pts[:, 0] = 1.55 * np.cos(1.35 * ts + phase)
            pts[:, 1] = 1.55 * np.sin(1.35 * ts + phase)
            pts[:, 2] = ts
            for s in range(10):
                m, c = _tube_segment_cov(pts[s], pts[s + 1], sig_perp=0.20, sig_amb=0.58)
                means.append(m)
                chols.append(c)
                weights.append(0.58 if strand == 0 else 0.42)
    else:
        raise ValueError(f"Unknown target: {name}")

    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= np.sum(w_arr)
    return dim, w_arr, np.array(means), np.array(chols), seed_t


class PhysarumTarget:
    """Thin filamentary vascular-network target with strict <= 1,600 budget."""

    def __init__(self, name: str, max_evals: int = MAX_FIT_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.true_log_z = 0.0

        dim, w, means, chols, seed_t = _build_filament_network(name)
        self.dim = dim
        self._weights = w
        self._log_w = np.log(w)
        self._means = means
        self._chols = chols
        self._inv_chols = np.linalg.inv(chols)
        self._inv_covs = np.einsum("kji,kjl->kil", self._inv_chols, self._inv_chols)
        self._log_dets = np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)
        self.ref_samples = self._sample_exact(2500, seed=seed_t + 44)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        comp = rng.choice(len(self._weights), size=n, p=self._weights)
        z = rng.standard_normal((n, self.dim))
        return self._means[comp] + np.einsum("nij,nj->ni", self._chols[comp], z)

    def _raw_lpg_batch(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = arr[:, None, :] - self._means[None, :, :]
        white = np.einsum("kij,nkj->nki", self._inv_chols, diff)
        quad = np.sum(white**2, axis=-1)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi) - self._log_dets[None, :]
        comp_lp = self._log_w[None, :] + log_norm - 0.5 * quad
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        comp_grad = -np.einsum("kij,nkj->nki", self._inv_covs, diff)
        grad = np.sum(resp[:, :, None] * comp_grad, axis=1)
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Fit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._raw_lpg_batch(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Fit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._raw_lpg_batch(arr)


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
    ess_ratios, khats, swds = [], [], []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = PhysarumTarget(name, max_evals=MAX_FIT_EVALS)
        samples, log_q = fit_and_sample_physarum(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=1140 + idx
        )
        if target.eval_count > MAX_FIT_EVALS:
            raise BudgetExceededError(f"{name}: used {target.eval_count} > {MAX_FIT_EVALS}")

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim) or log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: invalid shape {samples.shape}, {log_q.shape}")

        log_p, _ = target._raw_lpg_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")

        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)

        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(11450 + idx)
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
    parser = argparse.ArgumentParser(description="Evaluate 131_physarum_slime_mold")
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
