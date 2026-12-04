"""[IMMUTABLE] Evaluation harness for 94_feynman_bayes (T4, Functional).

Evaluates 1-loop Laplace vs higher-loop Feynman-diagrammatic / perturbative
approximations returning dict(log_Z, mean, var) on moderately non-Gaussian
4D-10D targets with exact quadrature ground truth.
Hard Gate: Valid finite estimates, positive variance, wall <= 1.0s per model.
Metric: -mean(err_logz + err_mean + err_var).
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

from feynman_bayes import estimate_feynman_bayes  # noqa: E402
from shared.gates import TimeoutError, check_no_nans, run_with_timeout  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 30.0
MAX_WALL_PER_MODEL_SEC = 1.0

HELD_IN_TARGETS = ["quartic_4d", "skew_cubic_6d"]
HELD_OUT_TARGETS = ["quartic_8d", "skew_quartic_10d"]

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


class NonGaussianTarget:
    """Moderately non-Gaussian 4D-10D target with exact quadrature truth."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.eval_count = 0

        if name == "quartic_4d":
            self.dim = 4
            self.prec = np.array([1.2, 1.8, 2.4, 3.0])
            self.y = np.array([0.8, -0.6, 0.5, -0.9])
            self.c3 = np.zeros(self.dim)
            self.c4 = np.array([0.12, 0.15, 0.10, 0.18])
        elif name == "skew_cubic_6d":
            self.dim = 6
            self.prec = np.linspace(1.5, 3.0, self.dim)
            self.y = np.linspace(-0.7, 0.7, self.dim)
            self.c3 = np.array([0.18, -0.15, 0.20, -0.12, 0.16, -0.18])
            self.c4 = np.full(self.dim, 0.10)
        elif name == "quartic_8d":
            self.dim = 8
            self.prec = np.linspace(1.0, 2.8, self.dim)
            self.y = np.linspace(0.9, -0.8, self.dim)
            self.c3 = np.zeros(self.dim)
            self.c4 = np.linspace(0.08, 0.20, self.dim)
        elif name == "skew_quartic_10d":
            self.dim = 10
            self.prec = np.linspace(1.2, 3.2, self.dim)
            self.y = np.linspace(-0.8, 0.8, self.dim)
            self.c3 = np.array([0.15 * ((-1) ** i) for i in range(self.dim)])
            self.c4 = np.linspace(0.09, 0.18, self.dim)
        else:
            raise ValueError(f"Unknown target: {name}")

        self.true_log_z, self.true_mean, self.true_var = self._exact_quadrature()

    def _exact_quadrature(self) -> tuple[float, np.ndarray, np.ndarray]:
        xs, ws = np.polynomial.hermite_e.hermegauss(61)
        log_w_std = np.log(ws) - 0.5 * np.log(2.0 * np.pi)
        log_z = 0.0
        means = np.zeros(self.dim)
        vars_ = np.zeros(self.dim)
        for d in range(self.dim):
            scale = 1.0 / np.sqrt(self.prec[d])
            x_grid = self.y[d] + xs * scale
            # log p(x) = -0.5 * prec * (x - y)^2 - c3 * x^3 - c4 * x^4
            # Subtract Gaussian proposal log N(x | y, scale^2) = -0.5*xs^2 - 0.5*log(2*pi*scale^2)
            lw = log_w_std + np.log(scale) + 0.5 * np.log(2.0 * np.pi) - self.c3[d] * (x_grid**3) - self.c4[d] * (x_grid**4)
            m = float(np.max(lw))
            w = np.exp(lw - m)
            z_d = float(np.sum(w))
            p = w / z_d
            log_z += m + np.log(z_d)
            mu_d = float(np.sum(p * x_grid))
            means[d] = mu_d
            vars_[d] = float(np.sum(p * ((x_grid - mu_d) ** 2)))
        return log_z, means, vars_

    def log_prob(self, x: np.ndarray) -> float:
        self.eval_count += 1
        arr = np.asarray(x, dtype=np.float64)
        return float(
            -0.5 * np.sum(self.prec * ((arr - self.y) ** 2))
            - np.sum(self.c3 * (arr**3))
            - np.sum(self.c4 * (arr**4))
        )

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.eval_count += 1
        arr = np.asarray(x, dtype=np.float64)
        lp = float(
            -0.5 * np.sum(self.prec * ((arr - self.y) ** 2))
            - np.sum(self.c3 * (arr**3))
            - np.sum(self.c4 * (arr**4))
        )
        grad = -self.prec * (arr - self.y) - 3.0 * self.c3 * (arr**2) - 4.0 * self.c4 * (arr**3)
        return lp, grad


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
    errs: list[float] = []
    err_lz_list: list[float] = []
    err_m_list: list[float] = []
    err_v_list: list[float] = []
    gates_ok = True

    for name in target_names:
        target = NonGaussianTarget(name)
        t_m0 = time.perf_counter()
        out = estimate_feynman_bayes(target, target.dim)
        model_wall = time.perf_counter() - t_m0

        log_z = float(out["log_Z"])
        mean = np.asarray(out["mean"], dtype=np.float64)
        var = np.asarray(out["var"], dtype=np.float64)

        check_no_nans(np.array([log_z]), name=f"{name}_log_Z")
        check_no_nans(mean, name=f"{name}_mean")
        check_no_nans(var, name=f"{name}_var")
        if mean.shape != (target.dim,) or var.shape != (target.dim,):
            raise ValueError(f"{name}: expected shape ({target.dim},), got {mean.shape}, {var.shape}")
        if not np.all(var > 0.0):
            gates_ok = False
        if model_wall > MAX_WALL_PER_MODEL_SEC:
            gates_ok = False

        err_logz = abs(log_z - target.true_log_z)
        err_mean = float(np.linalg.norm(mean - target.true_mean) / np.sqrt(target.dim))
        err_var = float(np.linalg.norm(var - target.true_var) / np.sqrt(target.dim))
        errs.append(err_logz + err_mean + err_var)
        err_lz_list.append(err_logz)
        err_m_list.append(err_mean)
        err_v_list.append(err_var)

    score = -float(np.mean(errs))
    return {
        "score": score,
        "err_logz": float(np.mean(err_lz_list)),
        "err_mean": float(np.mean(err_m_list)),
        "err_var": float(np.mean(err_v_list)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 94_feynman_bayes")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"])
        summary = (
            f"hi_lz={hi['err_logz']:.4f} hi_m={hi['err_mean']:.4f} hi_v={hi['err_var']:.4f} "
            f"ho_lz={ho['err_logz']:.4f} ho_m={ho['err_mean']:.4f} ho_v={ho['err_var']:.4f}"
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
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
