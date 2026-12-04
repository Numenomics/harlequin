"""[IMMUTABLE] Harness for Project 76: Pade Continuation (T4, Functional).

Evaluates high-temperature-only (beta <= 0.35) analytic continuation of
log_Z, posterior mean, and posterior variance to beta = 1.0.
Hard Gate: Strictly beta <= 0.35 for all target queries, finite log_Z & moments,
wall <= 10s.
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

from pade_continuation import estimate_pade_continuation
from shared.gates import PhaseViolationError, TimeoutError, check_no_nans, run_with_timeout

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_BETA_ALLOWED = 0.35

HELD_IN_TARGETS = ["conjugate_gaussian_4d", "skew_student_2d"]
HELD_OUT_TARGETS = ["conjugate_gaussian_8d", "anharmonic_4d"]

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


class TemperedTarget:
    """Tempered target p_beta(x) propto p0(x) * L(x)^beta with strict beta <= 0.35 gate."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.max_beta_queried = 0.0

        if name == "conjugate_gaussian_4d":
            self.dim = 4
            self.prior_var = 2.0
            self.lik_prec = np.array([1.0, 2.0, 3.0, 4.0])
            self.y_obs = np.array([1.2, -0.8, 0.5, -1.1])
            self.kind = "gaussian"
        elif name == "conjugate_gaussian_8d":
            self.dim = 8
            self.prior_var = 1.8
            self.lik_prec = np.linspace(0.8, 3.5, self.dim)
            self.y_obs = np.linspace(-1.0, 1.0, self.dim)
            self.kind = "gaussian"
        elif name == "skew_student_2d":
            self.dim = 2
            self.prior_var = 1.5
            self.lik_prec = np.array([1.5, 2.5])
            self.y_obs = np.array([0.9, -0.7])
            self.skew = 0.25
            self.kind = "anharmonic"
        elif name == "anharmonic_4d":
            self.dim = 4
            self.prior_var = 1.5
            self.lik_prec = np.array([1.0, 1.5, 2.0, 2.5])
            self.y_obs = np.array([0.8, -0.6, 0.4, -0.9])
            self.skew = 0.20
            self.kind = "anharmonic"
        else:
            raise ValueError(f"Unknown target: {name}")

        self.log_z_prior = 0.0
        self.true_log_z, self.true_mean, self.true_var = self._compute_exact_beta1()

    def _compute_exact_beta1(self) -> tuple[float, np.ndarray, np.ndarray]:
        if self.kind == "gaussian":
            prior_prec = 1.0 / self.prior_var
            post_prec = prior_prec + self.lik_prec
            post_var = 1.0 / post_prec
            post_mean = post_var * (self.lik_prec * self.y_obs)
            # log Z = sum_d [-0.5*log(prior_var*post_prec) - 0.5*lik_prec*y^2 + 0.5*post_mean^2/post_var]
            log_z = float(
                np.sum(
                    -0.5 * np.log(self.prior_var * post_prec)
                    - 0.5 * self.lik_prec * (self.y_obs**2)
                    + 0.5 * (post_mean**2) * post_prec
                )
            )
            return log_z, post_mean, post_var

        # Factorized 1D Gauss-Hermite exact quadrature per dimension for anharmonic target
        xs, ws = np.polynomial.hermite_e.hermegauss(41)
        x_grid = xs * np.sqrt(self.prior_var)
        log_w_prior = np.log(ws) - 0.5 * np.log(2.0 * np.pi)
        log_z = 0.0
        means = np.zeros(self.dim)
        vars_ = np.zeros(self.dim)
        for d in range(self.dim):
            ll = -0.5 * self.lik_prec[d] * ((x_grid - self.y_obs[d]) ** 2) - self.skew * (x_grid**4) * 0.05
            lw = log_w_prior + ll
            m = float(np.max(lw))
            w = np.exp(lw - m)
            z_d = float(np.sum(w))
            p = w / z_d
            log_z += m + np.log(z_d)
            mu_d = float(np.sum(p * x_grid))
            means[d] = mu_d
            vars_[d] = float(np.sum(p * ((x_grid - mu_d) ** 2)))
        return log_z, means, vars_

    def query_high_temp(self, beta: float, n_samples: int = 1500, seed: int = 0) -> dict[str, np.ndarray | float]:
        if beta < 0.0 or beta > MAX_BETA_ALLOWED + 1e-12:
            raise PhaseViolationError(
                f"High-temperature gate violated on '{self.name}': beta={beta:.4f} > {MAX_BETA_ALLOWED}"
            )
        self.max_beta_queried = max(self.max_beta_queried, float(beta))
        rng = np.random.default_rng(seed)

        # Importance sampling from prior N(0, prior_var * I) at high temperature beta <= 0.35
        x = rng.normal(0.0, np.sqrt(self.prior_var), size=(n_samples, self.dim))
        ll = -0.5 * np.sum(self.lik_prec[None, :] * ((x - self.y_obs[None, :]) ** 2), axis=-1)
        if self.kind == "anharmonic":
            ll = ll - self.skew * 0.05 * np.sum(x**4, axis=-1)
        lw = beta * ll
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)

        mean = np.sum(w[:, None] * x, axis=0)
        var = np.sum(w[:, None] * ((x - mean[None, :]) ** 2), axis=0)
        mean_ll = float(np.sum(w * ll))
        return {"mean": mean, "var": var, "mean_log_lik": mean_ll}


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
    err_logzs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tt = TemperedTarget(name)
        out = estimate_pade_continuation(tt, tt.dim, seed=7600 + idx)
        log_z = float(out["log_Z"])
        mean = np.asarray(out["mean"], dtype=np.float64)
        var = np.asarray(out["var"], dtype=np.float64)

        check_no_nans(mean, name=f"{name}_mean")
        check_no_nans(var, name=f"{name}_var")
        if not np.isfinite(log_z):
            raise ValueError(f"{name}: non-finite log_Z")
        if tt.max_beta_queried > MAX_BETA_ALLOWED + 1e-12:
            raise PhaseViolationError(f"{name}: beta gate violated ({tt.max_beta_queried})")

        err_logz = float(abs(log_z - tt.true_log_z))
        err_mean = float(np.sqrt(np.mean((mean - tt.true_mean) ** 2)))
        err_var = float(np.sqrt(np.mean((var - tt.true_var) ** 2)))
        err_logzs.append(err_logz)
        errs.append(err_logz + err_mean + err_var)

        gates_ok = gates_ok and np.isfinite(err_logz) and np.isfinite(err_mean) and np.isfinite(err_var)

    return {
        "score": float(-np.mean(errs)),
        "mean_err_logz": float(np.mean(err_logzs)),
        "mean_total_err": float(np.mean(errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pade Continuation Harness")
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
            f"hi_logz_err={hi['mean_err_logz']:.4f} hi_tot={hi['mean_total_err']:.4f} "
            f"ho_logz_err={ho['mean_err_logz']:.4f} ho_tot={ho['mean_total_err']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (PhaseViolationError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
