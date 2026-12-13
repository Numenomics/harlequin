"""[IMMUTABLE] Evaluation harness for 128_quark_chromodynamics (T2, MCMC Stream).

Evaluates MCMC samplers on extreme multiscale curved funnels, twisted valleys,
and pinched hourglass posteriors where curvature varies by 10^4 across space.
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
from quark_qcd_sampler import run_quark_qcd_sampler  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 45_000

HELD_IN_TARGETS = ["curved_funnel_8d", "twisted_flux_tube_10d"]
HELD_OUT_TARGETS = ["curved_funnel_12d", "pinched_hourglass_10d"]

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


class QuarkGeometryTarget:
    """Multiscale funnel, flux-tube, and pinched-hourglass targets with exact draws."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "curved_funnel_8d":
            self.dim, self.kind, seed_t = 8, "curved_funnel", 11101
            self.sig_v = 2.1
            self.bend = 0.25
        elif name == "twisted_flux_tube_10d":
            self.dim, self.kind, seed_t = 10, "flux_tube", 11102
            self.stiff = np.array([8.0, 14.0, 20.0, 26.0, 32.0])
        elif name == "curved_funnel_12d":
            self.dim, self.kind, seed_t = 12, "curved_funnel", 11103
            self.sig_v = 2.0
            self.bend = 0.22
        elif name == "pinched_hourglass_10d":
            self.dim, self.kind, seed_t = 10, "hourglass", 11104
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_exact(2500, seed=seed_t + 55)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "curved_funnel":
            v = self.sig_v * rng.standard_normal((n, 1))
            scale = np.exp(0.5 * v)
            x1 = self.bend * (v**2 - self.sig_v**2) + scale * rng.standard_normal((n, 1))
            x_rest = scale * rng.standard_normal((n, self.dim - 2))
            return np.hstack([v, x1, x_rest])
        if self.kind == "flux_tube":
            pairs = self.dim // 2
            x_even = 0.8 + 1.15 * rng.standard_normal((n, pairs))
            x_odd = x_even**2 - 1.3 + (1.0 / np.sqrt(self.stiff))[None, :] * rng.standard_normal((n, pairs))
            out = np.empty((n, self.dim), dtype=np.float64)
            out[:, 0::2] = x_even
            out[:, 1::2] = x_odd
            return out
        # hourglass: z0 ~ 0.5 N(-2.0, 1.0^2) + 0.5 N(2.0, 1.0^2),
        # z_{1:} ~ N(0, (0.18 + 0.42 * |z0|)^2) -> pinched throat at z0 = 0!
        signs = rng.choice([-1.0, 1.0], size=(n, 1))
        z0 = 2.0 * signs + 1.0 * rng.standard_normal((n, 1))
        sig_perp = 0.18 + 0.42 * np.sqrt(z0**2 + 0.04)
        z_rest = sig_perp * rng.standard_normal((n, self.dim - 1))
        return np.hstack([z0, z_rest])

    def _lpg_batch_raw(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d = arr.shape
        if self.kind == "curved_funnel":
            v = np.clip(arr[:, 0], -14.0, 14.0)
            x1 = arr[:, 1]
            xr = arr[:, 2:]
            sv2 = self.sig_v**2
            mu1 = self.bend * (v**2 - sv2)
            r1 = x1 - mu1
            inv_var = np.exp(-v)
            sq_sum = r1**2 + np.sum(xr**2, axis=-1)

            lp_v = -0.5 * (v**2) / sv2 - np.log(self.sig_v * np.sqrt(2.0 * np.pi))
            lp_x = -0.5 * sq_sum * inv_var - 0.5 * (d - 1) * (v + np.log(2.0 * np.pi))
            lp = lp_v + lp_x

            grad = np.empty_like(arr)
            dmu1_dv = 2.0 * self.bend * v
            grad[:, 0] = -v / sv2 + r1 * dmu1_dv * inv_var + 0.5 * sq_sum * inv_var - 0.5 * (d - 1)
            grad[:, 1] = -r1 * inv_var
            grad[:, 2:] = -xr * inv_var[:, None]
            return lp, grad

        if self.kind == "flux_tube":
            xe = arr[:, 0::2]
            xo = arr[:, 1::2]
            s_even = 1.15
            res_e = (xe - 0.8) / (s_even**2)
            diff_o = xo - (xe**2 - 1.3)
            b = self.stiff[None, :]
            lp = (
                -0.5 * np.sum(((xe - 0.8) / s_even) ** 2, axis=-1)
                - 0.5 * np.sum(b * (diff_o**2), axis=-1)
            )
            grad = np.empty_like(arr)
            grad[:, 0::2] = -res_e + 2.0 * xe * b * diff_o
            grad[:, 1::2] = -b * diff_o
            return lp, grad

        # hourglass
        z0 = arr[:, 0]
        zr = arr[:, 1:]
        lp0_a = -0.5 * ((z0 + 2.0) ** 2) - 0.5 * np.log(2.0 * np.pi) + np.log(0.5)
        lp0_b = -0.5 * ((z0 - 2.0) ** 2) - 0.5 * np.log(2.0 * np.pi) + np.log(0.5)
        comp0 = np.vstack([lp0_a, lp0_b])
        lp0 = logsumexp(comp0, axis=0)
        w_a = np.exp(lp0_a - lp0)
        grad_z0_prior = -(w_a * (z0 + 2.0) + (1.0 - w_a) * (z0 - 2.0))

        s_base = np.sqrt(z0**2 + 0.04)
        sig = 0.18 + 0.42 * s_base
        dsig_dz0 = 0.42 * z0 / s_base
        r2 = np.sum(zr**2, axis=-1)
        lp_r = -0.5 * r2 / (sig**2) - (d - 1) * np.log(sig * np.sqrt(2.0 * np.pi))
        lp = lp0 + lp_r

        grad = np.empty_like(arr)
        grad[:, 0] = grad_z0_prior + (r2 / (sig**3) - (d - 1) / sig) * dsig_dz0
        grad[:, 1:] = -zr / ((sig**2)[:, None])
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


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
    ess_1ks, swds = [], []
    all_ok = True

    for idx, name in enumerate(target_names):
        target = QuarkGeometryTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_quark_qcd_sampler(target, target.dim, seed=1110 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 6 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=6, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ess = 1.0 if np.any(np.var(chains, axis=1) < 1e-12) else min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=111 + idx)
        mom_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )

        ok = gate_asymptotic_exact(swd, mom_err, max_swd=4.5, max_moment_err=4.5)
        all_ok = all_ok and ok

        ess_1ks.append(ess / max(target.eval_count, 1) * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_1ks) - 1.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess1k": float(np.mean(ess_1ks)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 128_quark_chromodynamics")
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
            f"hi_ess1k={hi['mean_ess1k']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess1k={ho['mean_ess1k']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
