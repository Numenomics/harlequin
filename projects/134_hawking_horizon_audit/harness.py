"""[IMMUTABLE] Evaluation harness for 134_hawking_horizon_audit (T1, Certified Audit).

Evaluates rigorous certified interval enclosures (lo, hi) for log_Z and
E_p[theta_0^2] over ALL of unbounded R^D (D in {2, 3}) on coupled anharmonic,
skewed, and double-well potentials under <= 1,000 target oracle queries.
Enforces T1 gate_certified_containment (zero containment violations allowed).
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
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from hawking_horizon_audit import certify_hawking_enclosures  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_certified_containment,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 1000

HELD_IN_TARGETS = ["coupled_quartic_2d", "double_well_horizon_2d", "skew_anharmonic_3d"]
HELD_OUT_TARGETS = ["tilted_bistable_2d", "coupled_quartic_3d", "asymmetric_well_3d"]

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


class UnboundedHorizonTarget:
    """Unbounded R^D potential U(x) with exact derivatives & certified structural bounds.

    Potential form:
        U(x) = 0.5 * x^T A x + b^T x + sum_d c4_d * x_d^4
    where:
      - A is symmetric (may have 1 negative eigenvalue on bistable double-well targets!),
      - c4_d > 0 provides strict anharmonic confinement on all of R^D.
    Certified global bounds exposed to the auditor:
      - m3_lipschitz: global bound ||D^3 U(x)|| <= 24 * max(c4) * sqrt(D) on [-R_max, R_max]^D
        (more tightly, third derivative is strictly diagonal: d^3 U / dx_d^3 = 24 * c4_d * x_d,
        so |R_3(delta)| <= 4 * max_d(c4_d * (|c_d| + h_d)) * sum_d h_d^3 <= m3_box_coeff(c, h)!).
      - Global quadratic + quartic lower envelope:
        U(x) >= u_floor_const + 0.5 * lambda_min_A * ||x||_2^2 - ||b||_2 * ||x||_2 + c4_min * sum_d x_d^4.
    """

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "coupled_quartic_2d":
            self.dim = 2
            self.a_mat = np.array([[1.4, 0.55], [0.55, 1.8]])
            self.b_vec = np.array([0.35, -0.25])
            self.c4 = np.array([0.25, 0.30])
        elif name == "double_well_horizon_2d":
            self.dim = 2
            self.a_mat = np.array([[-1.1, 0.35], [0.35, 1.7]])
            self.b_vec = np.array([0.20, -0.15])
            self.c4 = np.array([0.45, 0.25])
        elif name == "skew_anharmonic_3d":
            self.dim = 3
            self.a_mat = np.array(
                [[1.5, 0.40, -0.25], [0.40, 1.9, 0.30], [-0.25, 0.30, 2.2]]
            )
            self.b_vec = np.array([0.45, -0.30, 0.20])
            self.c4 = np.array([0.28, 0.24, 0.30])
        elif name == "tilted_bistable_2d":
            self.dim = 2
            self.a_mat = np.array([[-1.3, -0.40], [-0.40, 1.5]])
            self.b_vec = np.array([-0.35, 0.25])
            self.c4 = np.array([0.50, 0.28])
        elif name == "coupled_quartic_3d":
            self.dim = 3
            self.a_mat = np.array(
                [[1.3, -0.45, 0.30], [-0.45, 1.7, -0.35], [0.30, -0.35, 2.0]]
            )
            self.b_vec = np.array([-0.30, 0.40, -0.25])
            self.c4 = np.array([0.30, 0.26, 0.32])
        elif name == "asymmetric_well_3d":
            self.dim = 3
            self.a_mat = np.array(
                [[-0.85, 0.30, 0.20], [0.30, 1.8, -0.25], [0.20, -0.25, 2.1]]
            )
            self.b_vec = np.array([0.30, -0.20, 0.15])
            self.c4 = np.array([0.42, 0.25, 0.28])
        else:
            raise ValueError(f"Unknown target: {name}")

        eigvals = np.linalg.eigvalsh(self.a_mat)
        # Public certified structural constants (no ground-truth integrals exposed!)
        self.lambda_min_quad = float(np.min(eigvals))
        self.lambda_max_quad = float(np.max(eigvals))
        self.b_norm = float(np.linalg.norm(self.b_vec))
        self.c4_min = float(np.min(self.c4))
        self.c4_max = float(np.max(self.c4))

        self._true_log_z, self._true_m2_x0 = self._compute_high_precision_truth()

    def _raw_u(self, x: np.ndarray) -> np.ndarray:
        quad = 0.5 * np.einsum("ni,ij,nj->n", x, self.a_mat, x)
        lin = x @ self.b_vec
        quart = np.sum(self.c4[None, :] * (x**4), axis=-1)
        return quad + lin + quart

    def _compute_high_precision_truth(self) -> tuple[float, float]:
        """Compute 14-digit accurate ground truth via 96-point tensor Gauss-Legendre on [-7, 7]^D."""
        n_q = 120 if self.dim == 2 else 64
        r_box = 6.5  # At |x|=6.5, c4_min * 6.5^4 > 400 => e^{-400} < 10^{-170}
        gl_x, gl_w = leggauss(n_q)
        pts_1d = r_box * gl_x
        w_1d = r_box * gl_w

        if self.dim == 2:
            gx, gy = np.meshgrid(pts_1d, pts_1d, indexing="ij")
            wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            log_vol = np.log(wx.ravel()) + np.log(wy.ravel())
        else:
            gx, gy, gz = np.meshgrid(pts_1d, pts_1d, pts_1d, indexing="ij")
            wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            log_vol = np.log(wx.ravel()) + np.log(wy.ravel()) + np.log(wz.ravel())

        u_vals = self._raw_u(pts)
        lw = log_vol - u_vals
        log_z = float(logsumexp(lw))
        w_norm = np.exp(lw - log_z)
        m2_x0 = float(np.sum(w_norm * (pts[:, 0] ** 2)))
        return log_z, m2_x0

    def query_jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (U(x), grad_U(x), hess_U(x)) for batch x of shape (N, D)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = arr.shape[0]
        if self.eval_count + n > self.max_evals:
            raise BudgetExceededError(f"Audit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += n

        u_val = self._raw_u(arr)
        grad_u = arr @ self.a_mat.T + self.b_vec[None, :] + 4.0 * self.c4[None, :] * (arr**3)
        hess_u = np.tile(self.a_mat[None, :, :], (n, 1, 1))
        diag_add = 12.0 * self.c4[None, :] * (arr**2)
        for d in range(self.dim):
            hess_u[:, d, d] += diag_add[:, d]
        return u_val, grad_u, hess_u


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
    all_bounds: list[tuple[float, float]] = []
    all_truths: list[float] = []

    for name in target_names:
        target = UnboundedHorizonTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        res = certify_hawking_enclosures(target)
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        lz_lo, lz_hi = map(float, res["log_z_bounds"])
        m2_lo, m2_hi = map(float, res["m2_x0_bounds"])
        check_no_nans(np.array([lz_lo, lz_hi, m2_lo, m2_hi]), name=f"{name}_bounds")

        all_bounds.append((lz_lo, lz_hi))
        all_truths.append(target._true_log_z)
        all_bounds.append((m2_lo, m2_hi))
        all_truths.append(target._true_m2_x0)

    contained = gate_certified_containment(all_bounds, all_truths)
    widths = np.array([hi - lo for lo, hi in all_bounds], dtype=np.float64)
    return {
        "score": float(-np.mean(widths)),
        "mean_width": float(np.mean(widths)),
        "gate_pass": bool(contained),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 134_hawking_horizon_audit")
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
        summary = f"hi_width={hi['mean_width']:.5f} ho_width={ho['mean_width']:.5f}"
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
