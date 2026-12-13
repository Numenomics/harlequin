"""[IMMUTABLE] Evaluation harness for 140_pythagorean_polyrhythm (T0, Functional).

Evaluates finite-sample unbiased (T0) functional integrators across R = 8
independent replicates per target under a tiny <= 320 evaluation budget per
replicate on non-zero log_Z rotated anharmonic and skewed posteriors.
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
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from pythagorean_polyrhythm import estimate_polyrhythm_functionals  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_unbiased_z,
    gate_tunable_stability,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_REPLICATE = 320
N_REPLICATES = 8

HELD_IN_TARGETS = ["harmonic_fifth_5d", "pythagorean_comma_6d"]
HELD_OUT_TARGETS = ["overtone_quartic_7d", "polyrhythm_skew_8d"]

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


def _orth(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


class PolyrhythmFunctionalTarget:
    """Rotated + sheared non-Gaussian target with exact non-zero true_log_z."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_REPLICATE) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "harmonic_fifth_5d":
            self.dim, seed_t, self.offset_lz = 5, 12301, 1.75
            self.a = np.array([1.0, 1.8, 2.7, 1.4, 2.2])
            self.tilt = np.array([0.45, -0.35, 0.25, -0.40, 0.30])
            self.c4 = np.full(self.dim, 0.10)
            self.shear = 0.22
        elif name == "pythagorean_comma_6d":
            self.dim, seed_t, self.offset_lz = 6, 12302, -2.15
            self.a = np.array([0.9, 1.5, 2.4, 3.1, 1.3, 2.0])
            self.tilt = np.array([0.55, -0.45, 0.30, -0.25, 0.40, -0.35])
            self.c4 = np.full(self.dim, 0.11)
            self.shear = 0.20
        elif name == "overtone_quartic_7d":
            self.dim, seed_t, self.offset_lz = 7, 12303, 2.40
            self.a = np.linspace(0.95, 3.2, self.dim)
            self.tilt = np.linspace(0.50, -0.40, self.dim)
            self.c4 = np.full(self.dim, 0.10)
            self.shear = 0.21
        elif name == "polyrhythm_skew_8d":
            self.dim, seed_t, self.offset_lz = 8, 12304, -1.65
            self.a = np.linspace(0.85, 3.0, self.dim)
            self.tilt = np.array([0.50, -0.40, 0.35, -0.30, 0.45, -0.25, 0.30, -0.20])
            self.c4 = np.full(self.dim, 0.09)
            self.shear = 0.18
        else:
            raise ValueError(f"Unknown target: {name}")

        self.q_orth = _orth(self.dim, seed_t)
        self.true_log_z, self.true_mean, self.true_var = self._compute_truth(seed_t)

    def _compute_truth(self, seed_t: int) -> tuple[float, np.ndarray, np.ndarray]:
        gh_x, gh_w = hermgauss(101)
        log_gh_w = np.log(gh_w)
        lz_tot = float(self.offset_lz)

        n_mc = 60_000
        rng = np.random.default_rng(seed_t + 555)
        z_draws = np.empty((n_mc, self.dim), dtype=np.float64)
        grid = np.linspace(-6.0, 6.0, 4001)

        for d in range(self.dim):
            ab = 0.5 * self.a[d]
            zn = np.sqrt(2.0 / ab) * gh_x
            rem = -0.5 * (self.a[d] - ab) * (zn**2) + self.tilt[d] * zn - self.c4[d] * (zn**4)
            lz_tot += float(0.5 * np.log(2.0 / ab) + logsumexp(log_gh_w + rem))

            lp_g = -0.5 * self.a[d] * (grid**2) + self.tilt[d] * grid - self.c4[d] * (grid**4)
            pg = np.exp(lp_g - logsumexp(lp_g))
            cdf = np.cumsum(pg)
            cdf[0] = 0.0
            cdf /= cdf[-1]
            uq = (np.arange(n_mc, dtype=np.float64) + rng.uniform(size=n_mc)) / n_mc
            rng.shuffle(uq)
            z_draws[:, d] = np.interp(uq, cdf, grid)

        w = z_draws.copy()
        w[:, 1:] = z_draws[:, 1:] + self.shear * (z_draws[:, :-1] ** 2 - 1.0)
        th = w @ self.q_orth.T
        return lz_tot, np.mean(th, axis=0), np.var(th, axis=0)

    def _lpg_batch_raw(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = theta @ self.q_orth
        z = np.empty_like(w)
        z[:, 0] = w[:, 0]
        for d in range(1, self.dim):
            z[:, d] = w[:, d] - self.shear * (z[:, d - 1] ** 2 - 1.0)

        lp = self.offset_lz + np.sum(
            -0.5 * self.a[None, :] * (z**2) + self.tilt[None, :] * z - self.c4[None, :] * (z**4),
            axis=-1,
        )
        grad_z = -self.a[None, :] * z + self.tilt[None, :] - 4.0 * self.c4[None, :] * (z**3)
        grad_w = grad_z.copy()
        for d in range(self.dim - 1, 0, -1):
            grad_w[:, d - 1] += grad_w[:, d] * (-2.0 * self.shear * z[:, d - 1])
        return lp, grad_w @ self.q_orth.T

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
    tot_errs, lz_rmses = [], []
    gates_ok = True
    for idx, name in enumerate(target_names):
        ref_t = PolyrhythmFunctionalTarget(name, max_evals=MAX_EVALS_PER_REPLICATE)
        rep_lz = []
        rep_m_err = []
        rep_v_err = []

        for rep in range(N_REPLICATES):
            t = PolyrhythmFunctionalTarget(name, max_evals=MAX_EVALS_PER_REPLICATE)
            out = estimate_polyrhythm_functionals(t, t.dim, seed=12300 + 100 * idx + rep)
            if t.eval_count > MAX_EVALS_PER_REPLICATE:
                raise BudgetExceededError(f"{name}: {t.eval_count} > {MAX_EVALS_PER_REPLICATE}")

            lz_h = float(out["log_z"])
            m_h = np.asarray(out["mean"], dtype=np.float64)
            v_h = np.asarray(out["var"], dtype=np.float64)
            check_no_nans(np.array([lz_h]), name=f"{name}_lz")
            check_no_nans(m_h, name=f"{name}_mean")
            check_no_nans(v_h, name=f"{name}_var")
            if m_h.shape != (t.dim,) or v_h.shape != (t.dim,) or np.any(v_h <= 0.0):
                raise ValueError(f"{name}: invalid moment output")

            gates_ok = gates_ok and gate_tunable_stability(m_h) and gate_tunable_stability(v_h)
            rep_lz.append(lz_h)
            rep_m_err.append(float(np.sqrt(np.mean((m_h - ref_t.true_mean) ** 2))))
            rep_v_err.append(float(np.sqrt(np.mean((v_h - ref_t.true_var) ** 2))))

        unb_ok, _ = check_unbiased_z(rep_lz, ref_t.true_log_z, tol_sigma=3.5)
        gates_ok = gates_ok and unb_ok

        lz_rmse = float(np.sqrt(np.mean((np.array(rep_lz) - ref_t.true_log_z) ** 2)))
        tot = lz_rmse + float(np.mean(rep_m_err)) + float(np.mean(rep_v_err))
        tot_errs.append(tot)
        lz_rmses.append(lz_rmse)

    return {
        "score": float(-np.mean(tot_errs)),
        "mean_err": float(np.mean(tot_errs)),
        "mean_lz_rmse": float(np.mean(lz_rmses)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 140_pythagorean_polyrhythm")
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
            f"hi_err={hi['mean_err']:.4f} hi_lzrmse={hi['mean_lz_rmse']:.4f} "
            f"ho_err={ho['mean_err']:.4f} ho_lzrmse={ho['mean_lz_rmse']:.4f}"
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
