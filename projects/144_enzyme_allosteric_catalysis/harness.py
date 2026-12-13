"""[IMMUTABLE] Evaluation harness for 144_enzyme_allosteric_catalysis (T2, MCMC Stream).

Evaluates MCMC samplers on shape-mismatched multimodal posteriors combining
orthogonal high-aspect-ratio (8:1 to 9:1) cigars and non-Gaussian curved banana
wells separated by deep (> 20 nat) free-energy barriers.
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
from enzyme_catalysis_sampler import run_enzyme_catalysis_sampler  # noqa: E402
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

HELD_IN_TARGETS = ["orthogonal_cigars_banana_5d", "crossed_saddles_6d"]
HELD_OUT_TARGETS = ["allosteric_quartet_6d", "highd_induced_fit_8d"]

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


def _rot2d(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class ShapeMismatchTarget:
    """Multimodal mixture of orthogonal tilted cigars + exact curved banana well."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        gauss_means = []
        gauss_chols = []
        comp_weights = []

        if name == "orthogonal_cigars_banana_5d":
            self.dim, seed_t = 5, 12701
            # Mode 0: Vertical-tilted 8.5:1 cigar at (-2.55, -0.55)
            # Mode 1: Horizontal-tilted 8.5:1 cigar at (+2.55, -0.55)
            for sx, ang, w_m in [(-1.0, 18.0, 0.36), (1.0, 108.0, 0.34)]:
                mu = np.zeros(self.dim)
                mu[0], mu[1] = sx * 2.55, -0.55
                r2 = _rot2d(ang)
                cov = np.diag([0.55**2] * self.dim)
                cov[:2, :2] = r2 @ np.diag([0.15**2, 1.25**2]) @ r2.T
                gauss_means.append(mu)
                gauss_chols.append(np.linalg.cholesky(cov))
                comp_weights.append(w_m)
            # Banana well at (0.0, +2.35), weight 0.30
            self.banana_center = np.zeros(self.dim)
            self.banana_center[0], self.banana_center[1] = 0.0, 2.35
            self.banana_scales = np.array([0.95, 0.19] + [0.55] * (self.dim - 2))
            self.banana_bend = 0.42
            comp_weights.append(0.30)

        elif name == "crossed_saddles_6d":
            self.dim, seed_t = 6, 12702
            specs = [
                (-2.50, 0.0, 12.0, 0.15, 1.20, 0.28),
                (2.50, 0.0, 102.0, 0.15, 1.20, 0.26),
                (0.0, -2.55, 55.0, 0.16, 1.15, 0.22),
            ]
            for x0, y0, ang, s_min, s_maj, wm in specs:
                mu = np.zeros(self.dim)
                mu[0], mu[1], mu[2] = x0, y0, 0.35 * np.sign(x0 - y0)
                r2 = _rot2d(ang)
                cov = np.diag([0.55**2] * self.dim)
                cov[:2, :2] = r2 @ np.diag([s_min**2, s_maj**2]) @ r2.T
                gauss_means.append(mu)
                gauss_chols.append(np.linalg.cholesky(cov))
                comp_weights.append(wm)
            self.banana_center = np.zeros(self.dim)
            self.banana_center[0], self.banana_center[1] = 0.0, 2.45
            self.banana_scales = np.array([0.92, 0.19] + [0.55] * (self.dim - 2))
            self.banana_bend = -0.45
            comp_weights.append(0.24)

        elif name == "allosteric_quartet_6d":
            self.dim, seed_t = 6, 12703
            specs = [
                (-2.60, -0.70, -22.0, 0.14, 1.25, 0.32),
                (2.60, -0.70, 68.0, 0.15, 1.22, 0.24),
                (0.15, -2.65, 135.0, 0.16, 1.10, 0.20),
            ]
            for x0, y0, ang, s_min, s_maj, wm in specs:
                mu = np.zeros(self.dim)
                mu[0], mu[1], mu[2] = x0, y0, -0.30 * np.sign(x0)
                r2 = _rot2d(ang)
                cov = np.diag([0.54**2] * self.dim)
                cov[:2, :2] = r2 @ np.diag([s_min**2, s_maj**2]) @ r2.T
                gauss_means.append(mu)
                gauss_chols.append(np.linalg.cholesky(cov))
                comp_weights.append(wm)
            self.banana_center = np.zeros(self.dim)
            self.banana_center[0], self.banana_center[1] = -0.10, 2.40
            self.banana_scales = np.array([0.95, 0.20] + [0.54] * (self.dim - 2))
            self.banana_bend = 0.40
            comp_weights.append(0.24)

        elif name == "highd_induced_fit_8d":
            self.dim, seed_t = 8, 12704
            specs = [
                (-2.55, -0.60, 25.0, 0.16, 1.20, 0.35),
                (2.55, -0.60, 115.0, 0.16, 1.20, 0.35),
            ]
            for x0, y0, ang, s_min, s_maj, wm in specs:
                mu = np.zeros(self.dim)
                mu[0], mu[1], mu[2] = x0, y0, 0.40 * np.sign(x0)
                r2 = _rot2d(ang)
                cov = np.diag([0.56**2] * self.dim)
                cov[:2, :2] = r2 @ np.diag([s_min**2, s_maj**2]) @ r2.T
                gauss_means.append(mu)
                gauss_chols.append(np.linalg.cholesky(cov))
                comp_weights.append(wm)
            self.banana_center = np.zeros(self.dim)
            self.banana_center[0], self.banana_center[1] = 0.0, 2.40
            self.banana_scales = np.array([0.92, 0.20] + [0.56] * (self.dim - 2))
            self.banana_bend = 0.42
            comp_weights.append(0.30)
        else:
            raise ValueError(f"Unknown target: {name}")

        w_arr = np.array(comp_weights, dtype=np.float64)
        self.weights = w_arr / np.sum(w_arr)
        self._log_w = np.log(self.weights)
        self._g_means = np.array(gauss_means, dtype=np.float64)
        self._g_chols = np.array(gauss_chols, dtype=np.float64)
        self._g_ichols = np.linalg.inv(self._g_chols)
        self._g_icovs = np.einsum("kji,kjl->kil", self._g_ichols, self._g_ichols)
        self._g_logdets = np.sum(np.log(np.diagonal(self._g_chols, axis1=1, axis2=2)), axis=1)
        self.centers = np.vstack([self._g_means, self.banana_center[None, :]])

        self.ref_samples = self._sample_exact(2500, seed=seed_t + 83)
        d_ref = np.linalg.norm(self.ref_samples[:, None, :] - self.centers[None, :, :], axis=-1)
        lbl = np.argmin(d_ref, axis=1)
        vw = np.bincount(lbl, minlength=len(self.centers)).astype(np.float64)
        self.voronoi_true_weights = vw / np.sum(vw)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        k_tot = len(self.weights)
        n_g = len(self._g_means)
        comp = rng.choice(k_tot, size=n, p=self.weights)
        out = np.empty((n, self.dim), dtype=np.float64)

        g_mask = comp < n_g
        if np.any(g_mask):
            c_sub = comp[g_mask]
            z = rng.standard_normal((int(np.sum(g_mask)), self.dim))
            out[g_mask] = self._g_means[c_sub] + np.einsum("nij,nj->ni", self._g_chols[c_sub], z)

        b_mask = ~g_mask
        if np.any(b_mask):
            nb = int(np.sum(b_mask))
            u = rng.standard_normal((nb, self.dim))
            xb = self.banana_center[None, :] + u * self.banana_scales[None, :]
            xb[:, 1] += self.banana_bend * (u[:, 0] ** 2 - 1.0)
            out[b_mask] = xb
        return out

    def _lpg_batch_raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = x.shape[0]
        n_g = len(self._g_means)
        norm_c = -0.5 * self.dim * np.log(2.0 * np.pi)

        # Gaussian cigar components
        diff = x[:, None, :] - self._g_means[None, :, :]
        white = np.einsum("kij,nkj->nki", self._g_ichols, diff)
        quad_g = np.sum(white**2, axis=-1)
        lp_g = self._log_w[None, :n_g] + norm_c - self._g_logdets[None, :] - 0.5 * quad_g
        grad_g = -np.einsum("kij,nkj->nki", self._g_icovs, diff)

        # Curved banana component (exact unit-shear pushforward)
        s = self.banana_scales
        dx = x - self.banana_center[None, :]
        u0 = dx[:, 0] / s[0]
        shift1 = self.banana_bend * (u0**2 - 1.0)
        u1 = (dx[:, 1] - shift1) / s[1]
        u_rest = dx[:, 2:] / s[None, 2:]
        quad_b = u0**2 + u1**2 + np.sum(u_rest**2, axis=-1)
        lp_b = self._log_w[-1] + norm_c - float(np.sum(np.log(s))) - 0.5 * quad_b

        grad_b = np.empty((n, self.dim), dtype=np.float64)
        grad_b[:, 1] = -u1 / s[1]
        grad_b[:, 0] = -u0 / s[0] + (-u1 / s[1]) * (-2.0 * self.banana_bend * u0 / s[0])
        grad_b[:, 2:] = -u_rest / s[None, 2:]

        comp_lp = np.column_stack([lp_g, lp_b])
        comp_grad = np.concatenate([grad_g, grad_b[:, None, :]], axis=1)
        lp = logsumexp(comp_lp, axis=-1)
        resp = np.exp(comp_lp - lp[:, None])
        grad = np.sum(resp[:, :, None] * comp_grad, axis=1)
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
    ess_1ks, swds, tvds = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = ShapeMismatchTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_enzyme_catalysis_sampler(target, target.dim, seed=1270 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 6 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=6, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ess = 1.0 if np.any(np.var(chains, axis=1) < 1e-12) else min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=127 + idx)
        tvd = mode_weight_tvd(flat, target.centers, target.voronoi_true_weights)
        mom_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=4.5, max_moment_err=4.5)
        all_ok = all_ok and ok
        ess_1ks.append(ess / max(target.eval_count, 1) * 1000.0)
        swds.append(swd)
        tvds.append(tvd)

    score = float(np.mean(ess_1ks) - 2.0 * np.mean(swds) - 3.0 * np.mean(tvds))
    return {
        "score": score,
        "mean_ess1k": float(np.mean(ess_1ks)),
        "mean_swd": float(np.mean(swds)),
        "mean_tvd": float(np.mean(tvds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 144_enzyme_allosteric_catalysis")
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
            f"hi_ess1k={hi['mean_ess1k']:.3f} hi_tvd={hi['mean_tvd']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess1k={ho['mean_ess1k']:.3f} ho_tvd={ho['mean_tvd']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
