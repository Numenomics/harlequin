"""[IMMUTABLE] Harness for Project 21: Manifold & Billiards MCMC (T2).

Evaluates constrained samplers on implicit manifolds c(theta) = 0 with hard
inequality boundaries g(theta) >= 0, enforcing exact constraint satisfaction
(||c(theta)|| < 1e-6, g(theta) >= -1e-6) and moment/SWD accuracy.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance

from manifold_sampler import run_manifold_hmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 120_000

HELD_IN_TARGETS = ["sphere_5d_cap", "torus_3d_wedge"]
HELD_OUT_TARGETS = ["ellipsoid_4d_box"]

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


class ManifoldTarget:
    def __init__(self, name: str, dim: int, max_evals: int) -> None:
        self.name = name
        self.dim = dim
        self.max_evals = max_evals
        self.eval_count = 0

    def _tick(self) -> None:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': > {self.max_evals}")
        self.eval_count += 1

    def c_val(self, x: np.ndarray) -> float:
        if self.name == "sphere_5d_cap":
            return float(0.5 * (np.sum(x ** 2) - 1.0))
        if self.name == "torus_3d_wedge":
            R, r = 2.0, 0.7
            rho = np.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-16)
            return float((rho - R) ** 2 + x[2] ** 2 - r ** 2)
        if self.name == "ellipsoid_4d_box":
            a = np.array([1.0, 1.5, 0.8, 1.2])
            return float(0.5 * (np.sum((x / a) ** 2) - 1.0))
        raise ValueError(self.name)

    def grad_c(self, x: np.ndarray) -> np.ndarray:
        if self.name == "sphere_5d_cap":
            return x.copy()
        if self.name == "torus_3d_wedge":
            R = 2.0
            rho = np.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-16)
            fac = 2.0 * (rho - R) / rho
            return np.array([fac * x[0], fac * x[1], 2.0 * x[2]], dtype=np.float64)
        if self.name == "ellipsoid_4d_box":
            a = np.array([1.0, 1.5, 0.8, 1.2])
            return x / (a ** 2)
        raise ValueError(self.name)

    def g_val(self, x: np.ndarray) -> float:
        if self.name == "sphere_5d_cap":
            return float(x[0] + 0.3)
        if self.name == "torus_3d_wedge":
            return float(x[0] + 0.5)
        if self.name == "ellipsoid_4d_box":
            return float(x[0] + 0.4)
        raise ValueError(self.name)

    def grad_g(self, x: np.ndarray) -> np.ndarray:
        g = np.zeros_like(x)
        g[0] = 1.0
        return g

    def _raw_log_prob(self, x: np.ndarray) -> float:
        if self.name == "sphere_5d_cap":
            return float(2.5 * x[1] + 1.0 * x[2] ** 2)
        if self.name == "torus_3d_wedge":
            return float(1.5 * x[2] - 0.5 * x[1] ** 2)
        if self.name == "ellipsoid_4d_box":
            return float(2.0 * x[1] * x[2] + 0.8 * x[0])
        raise ValueError(self.name)

    def log_prob(self, x: np.ndarray) -> float:
        self._tick()
        return self._raw_log_prob(x)

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        self._tick()
        if self.name == "sphere_5d_cap":
            return np.array([0.0, 2.5, 2.0 * x[2], 0.0, 0.0], dtype=np.float64)
        if self.name == "torus_3d_wedge":
            return np.array([0.0, -x[1], 1.5], dtype=np.float64)
        if self.name == "ellipsoid_4d_box":
            return np.array([0.8, 2.0 * x[2], 2.0 * x[1], 0.0], dtype=np.float64)
        raise ValueError(self.name)

    def init_point(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "sphere_5d_cap":
            x = rng.normal(size=(5,))
            x[0] = abs(x[0]) + 0.2
            return x / np.linalg.norm(x)
        if self.name == "torus_3d_wedge":
            phi = rng.uniform(-0.8, 0.8)
            psi = rng.uniform(-np.pi, np.pi)
            R, r = 2.0, 0.7
            return np.array([(R + r * np.cos(psi)) * np.cos(phi), (R + r * np.cos(psi)) * np.sin(phi), r * np.sin(psi)])
        if self.name == "ellipsoid_4d_box":
            a = np.array([1.0, 1.5, 0.8, 1.2])
            x = rng.normal(size=(4,))
            x[0] = abs(x[0]) + 0.2
            x /= np.linalg.norm(x)
            return a * x
        raise ValueError(self.name)

    def reference_samples(self, n_ref: int = 2000) -> np.ndarray:
        rng = np.random.default_rng(4242)
        m = 25000
        if self.name == "sphere_5d_cap":
            z = rng.normal(size=(m, 5))
            pts = z / np.linalg.norm(z, axis=1, keepdims=True)
            pts = pts[pts[:, 0] + 0.3 >= 0.0]
            log_w = 2.5 * pts[:, 1] + 1.0 * pts[:, 2] ** 2
        elif self.name == "torus_3d_wedge":
            phi = rng.uniform(0.0, 2.0 * np.pi, size=(m,))
            psi = rng.uniform(0.0, 2.0 * np.pi, size=(m,))
            R, r = 2.0, 0.7
            pts = np.stack([(R + r * np.cos(psi)) * np.cos(phi), (R + r * np.cos(psi)) * np.sin(phi), r * np.sin(psi)], axis=1)
            mask = pts[:, 0] + 0.5 >= 0.0
            pts = pts[mask]
            jac = R + r * np.cos(psi[mask])
            log_w = np.log(jac) + 1.5 * pts[:, 2] - 0.5 * pts[:, 1] ** 2
        elif self.name == "ellipsoid_4d_box":
            a = np.array([1.0, 1.5, 0.8, 1.2])
            z = rng.normal(size=(m, 4))
            u = z / np.linalg.norm(z, axis=1, keepdims=True)
            pts = u * a[None, :]
            pts = pts[pts[:, 0] + 0.4 >= 0.0]
            area_fac = np.linalg.norm(pts / (a[None, :] ** 2), axis=1)
            log_w = np.log(area_fac) + 2.0 * pts[:, 1] * pts[:, 2] + 0.8 * pts[:, 0]
        else:
            raise ValueError(self.name)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)
        idx = rng.choice(len(pts), size=n_ref, replace=True, p=w)
        return pts[idx]


def _build_target(name: str) -> ManifoldTarget:
    dims = {"sphere_5d_cap": 5, "torus_3d_wedge": 3, "ellipsoid_4d_box": 4}
    return ManifoldTarget(name, dims[name], MAX_EVALS_PER_TARGET)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, hi: float | str, ho: float | str, gate_pass: bool, wall: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow(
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
    ess_per_1k: list[float] = []
    swds: list[float] = []
    max_c_err = 0.0
    min_g_val = float("inf")
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt = _build_target(name)
        ref = tgt.reference_samples()
        chains = np.asarray(run_manifold_hmc(tgt, seed=idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, tgt.dim)
        c_errs = np.array([abs(tgt.c_val(x)) for x in flat])
        g_vals = np.array([tgt.g_val(x) for x in flat])
        max_c_err = max(max_c_err, float(np.max(c_errs)))
        min_g_val = min(min_g_val, float(np.min(g_vals)))

        gates_ok = gates_ok and (np.max(c_errs) < 1e-6) and (np.min(g_vals) >= -1e-6)

        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref)
        gates_ok = gates_ok and (swd <= 1.5)

        calls = max(tgt.eval_count, 1)
        ess_per_1k.append(ess / calls * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "max_c_err": max_c_err,
        "min_g_val": min_g_val,
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifold & Billiards Harness")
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
            f"hi_ess1k={hi['mean_ess_per_1k']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess1k={ho['mean_ess_per_1k']:.3f} ho_swd={ho['mean_swd']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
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
