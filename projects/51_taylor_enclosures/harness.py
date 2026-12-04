"""[IMMUTABLE] Evaluation harness for 51_taylor_enclosures."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from taylor_enclosure import enclose_posterior  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_BOX_EVALS = 60_000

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


# ---------------------------------------------------------------------------
# Rigorous vector interval arithmetic primitives
# ---------------------------------------------------------------------------


def _iv_add(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return a[0] + b[0], a[1] + b[1]


def _iv_sub(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return a[0] - b[1], a[1] - b[0]


def _iv_mul(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    return np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)), np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))


def _iv_sq(a: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    l2 = a[0] ** 2
    h2 = a[1] ** 2
    has_zero = (a[0] <= 0.0) & (a[1] >= 0.0)
    return np.where(has_zero, 0.0, np.minimum(l2, h2)), np.maximum(l2, h2)


def _iv_softplus(a: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.logaddexp(0.0, a[0]), np.logaddexp(0.0, a[1])


def _iv_sigmoid(a: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return 1.0 / (1.0 + np.exp(-np.clip(a[0], -500.0, 500.0))), 1.0 / (1.0 + np.exp(-np.clip(a[1], -500.0, 500.0)))


def _gl_quad_nd(
    fn: Callable[[np.ndarray], np.ndarray], domain: np.ndarray, n_pts: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """High-precision tensor-product Gauss-Legendre ground truth on compact box."""
    dim = domain.shape[0]
    xi, wi = leggauss(n_pts)
    nodes_1d = [0.5 * (domain[d, 1] - domain[d, 0]) * xi + 0.5 * (domain[d, 0] + domain[d, 1]) for d in range(dim)]
    wts_1d = [0.5 * (domain[d, 1] - domain[d, 0]) * wi for d in range(dim)]
    mesh_x = np.meshgrid(*nodes_1d, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh_x], axis=-1)
    wt = wts_1d[0]
    for d in range(1, dim):
        wt = np.multiply.outer(wt, wts_1d[d])
    wt = wt.ravel()

    lp = fn(pts)
    shift = float(np.max(lp))
    unnorm = np.exp(lp - shift) * wt
    z_shift = float(np.sum(unnorm))
    log_z = shift + float(np.log(z_shift))
    p_norm = unnorm / z_shift
    mean = np.sum(pts * p_norm[:, None], axis=0)
    var = np.sum(((pts - mean[None, :]) ** 2) * p_norm[:, None], axis=0)
    return log_z, mean, var


@dataclass
class CertifiedTarget:
    name: str
    dim: int
    split: str
    domain: np.ndarray
    true_log_z: float
    true_mean: np.ndarray
    true_var: np.ndarray
    _iv_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    _grad_iv_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    _pt_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    max_evals: int = MAX_BOX_EVALS
    eval_count: int = 0

    def _charge(self, n: int) -> None:
        if self.eval_count + n > self.max_evals:
            raise BudgetExceededError(
                f"Box evaluation budget exceeded for '{self.name}': {self.eval_count + n} > {self.max_evals}"
            )
        self.eval_count += n

    def eval_interval(self, box_lo: np.ndarray, box_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._charge(len(box_lo))
        return self._iv_fn(np.asarray(box_lo, dtype=np.float64), np.asarray(box_hi, dtype=np.float64))

    def eval_grad_interval(self, box_lo: np.ndarray, box_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._charge(len(box_lo))
        return self._grad_iv_fn(np.asarray(box_lo, dtype=np.float64), np.asarray(box_hi, dtype=np.float64))

    def eval_point(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._charge(len(x))
        return self._pt_fn(np.asarray(x, dtype=np.float64))


def _make_banana_2d() -> CertifiedTarget:
    domain = np.array([[-2.2, 2.5], [-1.5, 4.5]], dtype=np.float64)

    def lp_pt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1 = x[:, 0], x[:, 1]
        lp = -0.5 * (x0 - 0.5) ** 2 - 1.2 * (x1 - x0**2) ** 2
        g0 = -(x0 - 0.5) + 4.8 * x0 * (x1 - x0**2)
        g1 = -2.4 * (x1 - x0**2)
        return lp, np.column_stack([g0, g1])

    def lp_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = (lo[:, 0], hi[:, 0])
        x1 = (lo[:, 1], hi[:, 1])
        t1 = _iv_sq((x0[0] - 0.5, x0[1] - 0.5))
        diff = _iv_sub(x1, _iv_sq(x0))
        t2 = _iv_sq(diff)
        return -0.5 * t1[1] - 1.2 * t2[1], -0.5 * t1[0] - 1.2 * t2[0]

    def grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = (lo[:, 0], hi[:, 0])
        x1 = (lo[:, 1], hi[:, 1])
        diff = _iv_sub(x1, _iv_sq(x0))
        prod = _iv_mul(x0, diff)
        g0 = _iv_add((0.5 - x0[1], 0.5 - x0[0]), (4.8 * prod[0], 4.8 * prod[1]))
        g1 = (-2.4 * diff[1], -2.4 * diff[0])
        return np.column_stack([g0[0], g1[0]]), np.column_stack([g0[1], g1[1]])

    lz, m, v = _gl_quad_nd(lambda p: lp_pt(p)[0], domain, n_pts=72)
    return CertifiedTarget("banana_2d", 2, "held_in", domain, lz, m, v, lp_iv, grad_iv, lp_pt)


def _make_bimodal_quartic_3d() -> CertifiedTarget:
    domain = np.array([[-2.2, 2.2], [-2.2, 2.2], [-2.2, 2.2]], dtype=np.float64)

    def lp_pt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1, x2 = x[:, 0], x[:, 1], x[:, 2]
        r0 = x0**2 - 1.0
        r1 = x1 - 0.5 * x0
        r2 = x2 + 0.3 * x0 * x1
        lp = -0.4 * r0**2 - 0.8 * r1**2 - 0.6 * r2**2
        g0 = -1.6 * x0 * r0 + 0.8 * r1 - 0.36 * x1 * r2
        g1 = -1.6 * r1 - 0.36 * x0 * r2
        g2 = -1.2 * r2
        return lp, np.column_stack([g0, g1, g2])

    def lp_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = (lo[:, 0], hi[:, 0])
        x1 = (lo[:, 1], hi[:, 1])
        x2 = (lo[:, 2], hi[:, 2])
        x0_sq = _iv_sq(x0)
        r0_sq = _iv_sq((x0_sq[0] - 1.0, x0_sq[1] - 1.0))
        r1_sq = _iv_sq(_iv_sub(x1, (0.5 * x0[0], 0.5 * x0[1])))
        x01 = _iv_mul(x0, x1)
        r2_sq = _iv_sq(_iv_add(x2, (0.3 * x01[0], 0.3 * x01[1])))
        out_lo = -0.4 * r0_sq[1] - 0.8 * r1_sq[1] - 0.6 * r2_sq[1]
        out_hi = -0.4 * r0_sq[0] - 0.8 * r1_sq[0] - 0.6 * r2_sq[0]
        return out_lo, out_hi

    def grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0 = (lo[:, 0], hi[:, 0])
        x1 = (lo[:, 1], hi[:, 1])
        x2 = (lo[:, 2], hi[:, 2])
        x0_sq = _iv_sq(x0)
        r0 = (x0_sq[0] - 1.0, x0_sq[1] - 1.0)
        r1 = _iv_sub(x1, (0.5 * x0[0], 0.5 * x0[1]))
        x01 = _iv_mul(x0, x1)
        r2 = _iv_add(x2, (0.3 * x01[0], 0.3 * x01[1]))

        t0_a = _iv_mul((-1.6 * x0[1], -1.6 * x0[0]), r0)
        t0_b = (0.8 * r1[0], 0.8 * r1[1])
        t0_c = _iv_mul((-0.36 * x1[1], -0.36 * x1[0]), r2)
        g0 = _iv_add(_iv_add(t0_a, t0_b), t0_c)

        t1_b = _iv_mul((-0.36 * x0[1], -0.36 * x0[0]), r2)
        g1 = _iv_add((-1.6 * r1[1], -1.6 * r1[0]), t1_b)
        g2 = (-1.2 * r2[1], -1.2 * r2[0])
        return np.column_stack([g0[0], g1[0], g2[0]]), np.column_stack([g0[1], g1[1], g2[1]])

    lz, m, v = _gl_quad_nd(lambda p: lp_pt(p)[0], domain, n_pts=24)
    return CertifiedTarget("bimodal_quartic_3d", 3, "held_in", domain, lz, m, v, lp_iv, grad_iv, lp_pt)


def _make_logistic_2d() -> CertifiedTarget:
    rng = np.random.default_rng(5101)
    z_obs = rng.normal(0.0, 1.0, size=10)
    y_obs = (rng.uniform(size=10) < 1.0 / (1.0 + np.exp(-(0.6 + 1.1 * z_obs)))).astype(np.float64)
    domain = np.array([[-3.0, 3.0], [-3.0, 3.0]], dtype=np.float64)

    def lp_pt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = x[:, 0:1] + x[:, 1:2] * z_obs[None, :]
        lp_lik = np.sum(y_obs[None, :] * logits - np.logaddexp(0.0, logits), axis=1)
        lp_pri = -0.25 * (x[:, 0] ** 2 + x[:, 1] ** 2)
        sig = 1.0 / (1.0 + np.exp(-logits))
        res = y_obs[None, :] - sig
        g0 = np.sum(res, axis=1) - 0.5 * x[:, 0]
        g1 = np.sum(res * z_obs[None, :], axis=1) - 0.5 * x[:, 1]
        return lp_lik + lp_pri, np.column_stack([g0, g1])

    def lp_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w0 = (lo[:, 0:1], hi[:, 0:1])
        w1 = (lo[:, 1:2], hi[:, 1:2])
        wz_lo = np.where(z_obs[None, :] >= 0, w1[0] * z_obs[None, :], w1[1] * z_obs[None, :])
        wz_hi = np.where(z_obs[None, :] >= 0, w1[1] * z_obs[None, :], w1[0] * z_obs[None, :])
        logits = (w0[0] + wz_lo, w0[1] + wz_hi)
        sp = _iv_softplus(logits)
        y_l = (y_obs[None, :] * logits[0], y_obs[None, :] * logits[1])
        term = _iv_sub(y_l, sp)
        lp_lo = np.sum(term[0], axis=1)
        lp_hi = np.sum(term[1], axis=1)
        p0 = _iv_sq((lo[:, 0], hi[:, 0]))
        p1 = _iv_sq((lo[:, 1], hi[:, 1]))
        return lp_lo - 0.25 * (p0[1] + p1[1]), lp_hi - 0.25 * (p0[0] + p1[0])

    def grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w0 = (lo[:, 0:1], hi[:, 0:1])
        w1 = (lo[:, 1:2], hi[:, 1:2])
        wz_lo = np.where(z_obs[None, :] >= 0, w1[0] * z_obs[None, :], w1[1] * z_obs[None, :])
        wz_hi = np.where(z_obs[None, :] >= 0, w1[1] * z_obs[None, :], w1[0] * z_obs[None, :])
        logits = (w0[0] + wz_lo, w0[1] + wz_hi)
        sig = _iv_sigmoid(logits)
        res = (y_obs[None, :] - sig[1], y_obs[None, :] - sig[0])
        g0_lo = np.sum(res[0], axis=1) - 0.5 * hi[:, 0]
        g0_hi = np.sum(res[1], axis=1) - 0.5 * lo[:, 0]
        rz_lo = np.where(z_obs[None, :] >= 0, res[0] * z_obs[None, :], res[1] * z_obs[None, :])
        rz_hi = np.where(z_obs[None, :] >= 0, res[1] * z_obs[None, :], res[0] * z_obs[None, :])
        g1_lo = np.sum(rz_lo, axis=1) - 0.5 * hi[:, 1]
        g1_hi = np.sum(rz_hi, axis=1) - 0.5 * lo[:, 1]
        return np.column_stack([g0_lo, g1_lo]), np.column_stack([g0_hi, g1_hi])

    lz, m, v = _gl_quad_nd(lambda p: lp_pt(p)[0], domain, n_pts=72)
    return CertifiedTarget("logistic_2d", 2, "held_out", domain, lz, m, v, lp_iv, grad_iv, lp_pt)


def _make_coupled_6d() -> CertifiedTarget:
    """6D non-Gaussian posterior composed of two coupled 3D blocks for exact GL ground truth."""
    domain = np.tile(np.array([[-2.0, 2.0]]), (6, 1))

    def _block_pt(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u, v, w = b[:, 0], b[:, 1], b[:, 2]
        r1 = v - 0.4 * u**2
        r2 = w + 0.3 * u * v
        lp = -0.5 * u**2 - 0.7 * r1**2 - 0.5 * r2**2 - 0.1 * u**4
        gu = -u + 1.12 * u * r1 - 0.3 * v * r2 - 0.4 * u**3
        gv = -1.4 * r1 - 0.3 * u * r2
        gw = -1.0 * r2
        return lp, np.column_stack([gu, gv, gw])

    def _block_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (lo[:, 0], hi[:, 0])
        v = (lo[:, 1], hi[:, 1])
        w = (lo[:, 2], hi[:, 2])
        u2 = _iv_sq(u)
        u4 = _iv_sq(u2)
        r1 = _iv_sub(v, (0.4 * u2[0], 0.4 * u2[1]))
        uv = _iv_mul(u, v)
        r2 = _iv_add(w, (0.3 * uv[0], 0.3 * uv[1]))
        r1_sq = _iv_sq(r1)
        r2_sq = _iv_sq(r2)
        lp_lo = -0.5 * u2[1] - 0.7 * r1_sq[1] - 0.5 * r2_sq[1] - 0.1 * u4[1]
        lp_hi = -0.5 * u2[0] - 0.7 * r1_sq[0] - 0.5 * r2_sq[0] - 0.1 * u4[0]
        return lp_lo, lp_hi

    def _block_grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (lo[:, 0], hi[:, 0])
        v = (lo[:, 1], hi[:, 1])
        w = (lo[:, 2], hi[:, 2])
        u2 = _iv_sq(u)
        u3 = _iv_mul(u, u2)
        r1 = _iv_sub(v, (0.4 * u2[0], 0.4 * u2[1]))
        uv = _iv_mul(u, v)
        r2 = _iv_add(w, (0.3 * uv[0], 0.3 * uv[1]))
        ur1 = _iv_mul(u, r1)
        vr2 = _iv_mul(v, r2)
        ur2 = _iv_mul(u, r2)
        gu = _iv_sub(_iv_sub((-u[1], -u[0]), (-1.12 * ur1[1], -1.12 * ur1[0])), _iv_add((0.3 * vr2[0], 0.3 * vr2[1]), (0.4 * u3[0], 0.4 * u3[1])))
        gv = _iv_sub((-1.4 * r1[1], -1.4 * r1[0]), (0.3 * ur2[0], 0.3 * ur2[1]))
        gw = (-r2[1], -r2[0])
        return np.column_stack([gu[0], gv[0], gw[0]]), np.column_stack([gu[1], gv[1], gw[1]])

    def lp_pt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp1, g1 = _block_pt(x[:, :3])
        lp2, g2 = _block_pt(x[:, 3:])
        return lp1 + lp2, np.concatenate([g1, g2], axis=1)

    def lp_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        l1, h1 = _block_iv(lo[:, :3], hi[:, :3])
        l2, h2 = _block_iv(lo[:, 3:], hi[:, 3:])
        return l1 + l2, h1 + h2

    def grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        l1, h1 = _block_grad_iv(lo[:, :3], hi[:, :3])
        l2, h2 = _block_grad_iv(lo[:, 3:], hi[:, 3:])
        return np.concatenate([l1, l2], axis=1), np.concatenate([h1, h2], axis=1)

    lz_b, m_b, v_b = _gl_quad_nd(lambda p: _block_pt(p)[0], domain[:3], n_pts=24)
    return CertifiedTarget(
        "coupled_6d",
        6,
        "held_out",
        domain,
        2.0 * lz_b,
        np.concatenate([m_b, m_b]),
        np.concatenate([v_b, v_b]),
        lp_iv,
        grad_iv,
        lp_pt,
    )


def _build_targets() -> dict[str, list[CertifiedTarget]]:
    return {
        "held_in": [_make_banana_2d(), _make_bimodal_quartic_3d()],
        "held_out": [_make_logistic_2d(), _make_coupled_6d()],
    }


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _evaluate_target(target: CertifiedTarget, seed: int) -> dict[str, float]:
    enc = enclose_posterior(target, seed=seed)
    lz_lo, lz_hi = float(enc["log_z"][0]), float(enc["log_z"][1])
    m_lo = np.asarray(enc["mean"][0], dtype=np.float64)
    m_hi = np.asarray(enc["mean"][1], dtype=np.float64)
    v_lo = np.asarray(enc["var"][0], dtype=np.float64)
    v_hi = np.asarray(enc["var"][1], dtype=np.float64)

    check_no_nans([lz_lo, lz_hi], name=f"log_z({target.name})")
    check_no_nans(m_lo, name=f"mean_lo({target.name})")
    check_no_nans(m_hi, name=f"mean_hi({target.name})")
    check_no_nans(v_lo, name=f"var_lo({target.name})")
    check_no_nans(v_hi, name=f"var_hi({target.name})")

    if lz_lo > lz_hi or np.any(m_lo > m_hi) or np.any(v_lo > v_hi):
        raise ValueError(f"Inverted interval returned on '{target.name}'")

    tol = 1e-11
    if not (lz_lo - tol <= target.true_log_z <= lz_hi + tol):
        raise ValueError(
            f"Containment failed for log_z on '{target.name}': "
            f"true={target.true_log_z:.6f} not in [{lz_lo:.6f}, {lz_hi:.6f}]"
        )
    for d in range(target.dim):
        if not (m_lo[d] - tol <= target.true_mean[d] <= m_hi[d] + tol):
            raise ValueError(
                f"Containment failed for mean[{d}] on '{target.name}': "
                f"true={target.true_mean[d]:.6f} not in [{m_lo[d]:.6f}, {m_hi[d]:.6f}]"
            )
        if not (v_lo[d] - tol <= target.true_var[d] <= v_hi[d] + tol):
            raise ValueError(
                f"Containment failed for var[{d}] on '{target.name}': "
                f"true={target.true_var[d]:.6f} not in [{v_lo[d]:.6f}, {v_hi[d]:.6f}]"
            )

    widths = np.concatenate([[lz_hi - lz_lo], m_hi - m_lo, v_hi - v_lo])
    mean_width = float(np.mean(widths))
    return {
        "score": -mean_width,
        "mean_width": mean_width,
        "lz_width": float(lz_hi - lz_lo),
        "evals": float(target.eval_count),
    }


def _evaluate_split(targets: list[CertifiedTarget], base_seed: int) -> dict[str, float]:
    per_target = [_evaluate_target(t, base_seed + idx * 100) for idx, t in enumerate(targets)]
    return {
        "score": float(np.mean([m["score"] for m in per_target])),
        "mean_width": float(np.mean([m["mean_width"] for m in per_target])),
        "lz_width": float(np.mean([m["lz_width"] for m in per_target])),
        "evals": float(np.mean([m["evals"] for m in per_target])),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    targets = _build_targets()
    hi = _evaluate_split(targets["held_in"], base_seed=100)
    ho = _evaluate_split(targets["held_out"], base_seed=1000)
    return {"held_in": hi, "held_out": ho}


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
                "held_in_score": (
                    f"{held_in_score:.6f}"
                    if isinstance(held_in_score, float)
                    else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}"
                    if isinstance(held_out_score, float)
                    else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 51_taylor_enclosures")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi = res["held_in"]
        ho = res["held_out"]
        gate_pass = wall <= MAX_WALL_SEC
        summary = (
            f"hi_width={hi['mean_width']:.4f} hi_lz_w={hi['lz_width']:.4f} "
            f"ho_width={ho['mean_width']:.4f} ho_lz_w={ho['lz_width']:.4f} "
            f"evals={hi['evals']:.0f}"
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
        tag = "PASS" if gate_pass else "GATE FAIL (wall)"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} "
            f"held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError, BudgetExceededError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    except Exception as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("error", "nan", "nan", False, wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
