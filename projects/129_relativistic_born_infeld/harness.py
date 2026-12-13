"""[IMMUTABLE] Evaluation harness for 129_relativistic_born_infeld (T2, MCMC Stream).

Evaluates MCMC samplers on stiff super-Gaussian quartic/sextic canyons and
heavy-tail Cauchy / sextic-wall hybrids where Newtonian leapfrog trajectories
suffer superluminal gradient explosions.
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
from scipy.special import gammaln

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from relativistic_hmc import run_relativistic_hmc  # noqa: E402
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
MAX_EVALS_PER_TARGET = 40_000

HELD_IN_TARGETS = ["quartic_canyon_8d", "quartic_funnel_8d"]
HELD_OUT_TARGETS = ["quartic_canyon_12d", "cauchy_sextic_hybrid_10d"]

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


def _sample_gen_normal(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    power: float,
) -> np.ndarray:
    """Exact i.i.d. draw from p(z) proportional to exp(-|z|^power)."""
    g = rng.gamma(shape=1.0 / power, scale=1.0, size=shape)
    signs = rng.choice([-1.0, 1.0], size=shape)
    return signs * (g ** (1.0 / power))


def _log_norm_gen_normal(scale: np.ndarray | float, power: float) -> np.ndarray | float:
    """Log normalizing constant of p(x) = (power / (2*scale*Gamma(1/power))) exp(-(|x|/scale)^power)."""
    return np.log(power) - np.log(2.0 * scale) - gammaln(1.0 / power)


class StiffRelativisticTarget:
    """Super-Gaussian quartic/sextic walls and Cauchy-sextic hybrids with exact draws."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "quartic_canyon_8d":
            self.dim, self.kind, seed_t = 8, "quartic_canyon", 11201
            self.s_even = 1.35
            self.s_odd = 0.24
        elif name == "quartic_funnel_8d":
            self.dim, self.kind, seed_t = 8, "quartic_funnel", 11202
            self.s_v = 1.65
        elif name == "quartic_canyon_12d":
            self.dim, self.kind, seed_t = 12, "quartic_canyon", 11203
            self.s_even = 1.30
            self.s_odd = 0.22
        elif name == "cauchy_sextic_hybrid_10d":
            self.dim, self.kind, seed_t = 10, "cauchy_sextic", 11204
            self.nu = 2.4
            self.s_wall = 0.28
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_exact(2500, seed=seed_t + 88)

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "quartic_canyon":
            pairs = self.dim // 2
            xe = self.s_even * _sample_gen_normal(rng, (n, pairs), power=4.0)
            xo = 0.45 * (xe**2 - 1.0) + self.s_odd * _sample_gen_normal(rng, (n, pairs), power=4.0)
            out = np.empty((n, self.dim), dtype=np.float64)
            out[:, 0::2] = xe
            out[:, 1::2] = xo
            return out
        if self.kind == "quartic_funnel":
            v = self.s_v * _sample_gen_normal(rng, (n, 1), power=4.0)
            sx = np.exp(0.45 * v)
            xr = sx * _sample_gen_normal(rng, (n, self.dim - 1), power=4.0)
            return np.hstack([v, xr])
        # cauchy_sextic: even coords ~ Student-t(nu=2.4, scale=1.2),
        # odd coords ~ sextic wall GenNormal(mean=0.30*atan_or_linear(xe), scale=0.28, power=6)
        pairs = self.dim // 2
        xe = 1.2 * rng.standard_t(df=self.nu, size=(n, pairs))
        shift = 0.35 * xe
        xo = shift + self.s_wall * _sample_gen_normal(rng, (n, pairs), power=6.0)
        out = np.empty((n, self.dim), dtype=np.float64)
        out[:, 0::2] = xe
        out[:, 1::2] = xo
        return out

    def _lpg_batch_raw(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr_c = np.clip(arr, -1e4, 1e4)
        if self.kind == "quartic_canyon":
            xe = arr_c[:, 0::2]
            xo = arr_c[:, 1::2]
            ue = xe / self.s_even
            shift = 0.45 * (xe**2 - 1.0)
            uo = (xo - shift) / self.s_odd

            lp = (
                np.sum(-(ue**4) + _log_norm_gen_normal(self.s_even, 4.0), axis=-1)
                + np.sum(-(uo**4) + _log_norm_gen_normal(self.s_odd, 4.0), axis=-1)
            )
            grad = np.empty_like(arr)
            grad_uo = -4.0 * (uo**3) / self.s_odd
            grad[:, 0::2] = -4.0 * (ue**3) / self.s_even - grad_uo * (0.90 * xe)
            grad[:, 1::2] = grad_uo
            return lp, grad

        if self.kind == "quartic_funnel":
            d = self.dim
            v = np.clip(arr_c[:, 0], -12.0, 12.0)
            xr = arr_c[:, 1:]
            uv = v / self.s_v
            sx = np.exp(0.45 * v)
            ux = xr / sx[:, None]
            ux4 = ux**4

            lp_v = -(uv**4) + _log_norm_gen_normal(self.s_v, 4.0)
            lp_x = np.sum(-ux4, axis=-1) + (d - 1) * (
                np.log(4.0) - np.log(2.0) - gammaln(0.25) - 0.45 * v
            )
            lp = lp_v + lp_x
            grad = np.empty_like(arr)
            # d/dv (-sum (xr * exp(-0.45 v))^4 - 0.45*(d-1)*v) = 1.80 * sum(ux^4) - 0.45*(d-1)
            grad[:, 0] = -4.0 * (uv**3) / self.s_v + 1.80 * np.sum(ux4, axis=-1) - 0.45 * (d - 1)
            grad[:, 1:] = -4.0 * (ux**3) / sx[:, None]
            return lp, grad

        # cauchy_sextic
        xe = arr_c[:, 0::2]
        xo = arr_c[:, 1::2]
        s_t = 1.2
        ut = xe / s_t
        nu = self.nu
        lp_t = (
            gammaln(0.5 * (nu + 1.0))
            - gammaln(0.5 * nu)
            - 0.5 * np.log(nu * np.pi)
            - np.log(s_t)
            - 0.5 * (nu + 1.0) * np.log1p((ut**2) / nu)
        )
        grad_xe_t = -(nu + 1.0) * ut / (s_t * (nu + ut**2))

        uw = (xo - 0.35 * xe) / self.s_wall
        lp_w = -(uw**6) + _log_norm_gen_normal(self.s_wall, 6.0)
        grad_xo = -6.0 * (uw**5) / self.s_wall

        lp = np.sum(lp_t + lp_w, axis=-1)
        grad = np.empty_like(arr)
        grad[:, 0::2] = grad_xe_t - 0.35 * grad_xo
        grad[:, 1::2] = grad_xo
        return lp, grad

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
        target = StiffRelativisticTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_relativistic_hmc(target, target.dim, seed=1120 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 6 or chains.shape[2] != target.dim:
            raise ValueError(f"{name}: expected (C>=6, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ess = 1.0 if np.any(np.var(chains, axis=1) < 1e-12) else min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, seed=112 + idx)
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
    parser = argparse.ArgumentParser(description="Evaluate 129_relativistic_born_infeld")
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
