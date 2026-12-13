"""[IMMUTABLE] Evaluation harness for 145_spider_tensegrity_pluck (T1, Certified Audit).

Evaluates rigorous certified interval enclosures (lo, hi) for log_Z and
E_p[x_0] on oblique high-stiffness (28:1 to 52:1 anisotropy tilted at 30-56 deg)
convex anharmonic ridge potentials on [-3.5, 3.5]^2 under <= 600 jet queries.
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
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_certified_containment,
    run_with_timeout,
)
from spider_tensegrity_audit import certify_tensegrity_enclosures  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 600

HELD_IN_TARGETS = ["diagonal_silk_ridge_38deg", "prestressed_quartic_47deg", "offcenter_dragline_32deg"]
HELD_OUT_TARGETS = ["steep_viscid_ridge_54deg", "asymmetric_hub_41deg", "razor_tensegrity_36deg"]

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


def _rot2(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class ObliqueTensegrityTarget:
    """Globally convex oblique high-stiffness ridge potential on [-R, R]^2.

    U(x) = 0.5 * (x - x0)^T A (x - x0) + b^T x + c4 * ||x - x0||_2^4 + ct * (w^T (x - x0))^4
    where A = Q diag(lam_soft, lam_stiff) Q^T >> 0, c4 > 0, ct >= 0.
    Because A >> 0 and ||r||^4, (w^T r)^4 are convex, U(x) is globally convex
    on all of R^2 (target.is_convex = True).
    """

    is_convex: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.dim = 2
        self.box_radius = 3.5
        self.max_evals = max_evals
        self.eval_count = 0

        if name == "diagonal_silk_ridge_38deg":
            deg, lam_soft, lam_stiff = 38.0, 0.75, 32.0
            self.x0 = np.array([0.35, -0.25])
            self.b_vec = np.array([-0.40, 0.25])
            self.c4, self.ct = 0.10, 0.08
            self.w_vec = np.array([0.8, 0.6])
        elif name == "prestressed_quartic_47deg":
            deg, lam_soft, lam_stiff = 47.0, 0.85, 42.0
            self.x0 = np.array([-0.45, 0.30])
            self.b_vec = np.array([0.55, -0.35])
            self.c4, self.ct = 0.14, 0.10
            self.w_vec = np.array([-0.6, 0.8])
        elif name == "offcenter_dragline_32deg":
            deg, lam_soft, lam_stiff = 32.0, 0.65, 28.0
            self.x0 = np.array([0.65, 0.40])
            self.b_vec = np.array([-0.30, -0.45])
            self.c4, self.ct = 0.09, 0.06
            self.w_vec = np.array([0.7, -0.7])
        elif name == "steep_viscid_ridge_54deg":
            deg, lam_soft, lam_stiff = 54.0, 0.80, 46.0
            self.x0 = np.array([-0.30, -0.50])
            self.b_vec = np.array([0.45, 0.30])
            self.c4, self.ct = 0.12, 0.09
            self.w_vec = np.array([0.5, 0.866])
        elif name == "asymmetric_hub_41deg":
            deg, lam_soft, lam_stiff = 41.0, 0.70, 36.0
            self.x0 = np.array([0.55, -0.45])
            self.b_vec = np.array([-0.50, 0.40])
            self.c4, self.ct = 0.11, 0.12
            self.w_vec = np.array([0.707, 0.707])
        elif name == "razor_tensegrity_36deg":
            deg, lam_soft, lam_stiff = 36.0, 0.90, 50.0
            self.x0 = np.array([-0.55, 0.20])
            self.b_vec = np.array([0.35, -0.55])
            self.c4, self.ct = 0.13, 0.08
            self.w_vec = np.array([-0.8, 0.6])
        else:
            raise ValueError(f"Unknown target: {name}")

        q = _rot2(deg)
        self.a_mat = q @ np.diag([lam_soft, lam_stiff]) @ q.T
        self._true_log_z, self._true_m1_x0 = self._compute_high_precision_truth()

    def _raw_u(self, x: np.ndarray) -> np.ndarray:
        r = x - self.x0[None, :]
        quad = 0.5 * np.einsum("ni,ij,nj->n", r, self.a_mat, r)
        lin = x @ self.b_vec
        r2 = np.sum(r**2, axis=-1)
        wr = r @ self.w_vec
        return quad + lin + self.c4 * (r2**2) + self.ct * (wr**4)

    def _compute_high_precision_truth(self) -> tuple[float, float]:
        """160x160 Gauss-Legendre tensor quadrature on [-R, R]^2 (15-digit exact)."""
        gl_x, gl_w = leggauss(160)
        pts_1d = self.box_radius * gl_x
        w_1d = self.box_radius * gl_w
        gx, gy = np.meshgrid(pts_1d, pts_1d, indexing="ij")
        wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        log_vol = np.log(wx.ravel()) + np.log(wy.ravel())
        lw = log_vol - self._raw_u(pts)
        log_z = float(logsumexp(lw))
        w_norm = np.exp(lw - log_z)
        m1_x0 = float(np.sum(w_norm * pts[:, 0]))
        return log_z, m1_x0

    def box_quadratic_remainder_bound(self, center: np.ndarray, half_widths: np.ndarray) -> float:
        """Certified upper bound on 0.5 * (x - c)^T H(xi) (x - c) over [c - h, c + h]."""
        c = np.asarray(center, dtype=np.float64)
        h = np.asarray(half_widths, dtype=np.float64)
        r_max_vec = np.abs(c - self.x0) + h
        r2_max = float(np.sum(r_max_vec**2))
        wr_max = float(np.sum(np.abs(self.w_vec) * r_max_vec))
        # On box, |H_{ij}(xi)| <= |A_{ij}| + 4*c4*r2_max*(delta_ij + 2*r_max_i*r_max_j/r2_max) + 12*ct*wr_max^2*|w_i*w_j|
        h_abs = (
            np.abs(self.a_mat)
            + 4.0 * self.c4 * (r2_max * np.eye(2) + 2.0 * np.outer(r_max_vec, r_max_vec))
            + 12.0 * self.ct * (wr_max**2) * np.outer(np.abs(self.w_vec), np.abs(self.w_vec))
        )
        return float(0.5 * (h @ h_abs @ h))

    def query_jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (U(x), grad_U(x), hess_U(x)) for batch x of shape (N, 2)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = arr.shape[0]
        if self.eval_count + n > self.max_evals:
            raise BudgetExceededError(f"Audit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += n

        r = arr - self.x0[None, :]
        r2 = np.sum(r**2, axis=-1)
        wr = r @ self.w_vec
        u_val = self._raw_u(arr)
        grad_u = (
            r @ self.a_mat.T
            + self.b_vec[None, :]
            + 4.0 * self.c4 * r2[:, None] * r
            + 4.0 * self.ct * (wr[:, None] ** 3) * self.w_vec[None, :]
        )
        hess_u = (
            self.a_mat[None, :, :]
            + 4.0 * self.c4 * (r2[:, None, None] * np.eye(2)[None, :, :] + 2.0 * np.einsum("ni,nj->nij", r, r))
            + 12.0 * self.ct * (wr[:, None, None] ** 2) * np.outer(self.w_vec, self.w_vec)[None, :, :]
        )
        return u_val, grad_u, hess_u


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
    all_bounds: list[tuple[float, float]] = []
    all_truths: list[float] = []

    for name in target_names:
        target = ObliqueTensegrityTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        res = certify_tensegrity_enclosures(target)
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        lz_lo, lz_hi = map(float, res["log_z_bounds"])
        m1_lo, m1_hi = map(float, res["m1_x0_bounds"])
        check_no_nans(np.array([lz_lo, lz_hi, m1_lo, m1_hi]), name=f"{name}_bounds")

        all_bounds.append((lz_lo, lz_hi))
        all_truths.append(target._true_log_z)
        all_bounds.append((m1_lo, m1_hi))
        all_truths.append(target._true_m1_x0)

    contained = gate_certified_containment(all_bounds, all_truths)
    widths = np.array([hi - lo for lo, hi in all_bounds], dtype=np.float64)
    return {
        "score": float(-np.mean(widths)),
        "mean_width": float(np.mean(widths)),
        "gate_pass": bool(contained),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 145_spider_tensegrity_pluck")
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
        summary = f"hi_width={hi['mean_width']:.5f} ho_width={ho['mean_width']:.5f}"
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
