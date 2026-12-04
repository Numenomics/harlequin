"""[IMMUTABLE] Harness for Project 33: Thermodynamic / Analog Hardware Sampling (T3).

Evaluates Langevin/thermodynamic samplers running strictly through an immutable
6-bit quantized, 5%-mismatched analog hardware simulator. Enforces hardware-only
execution, T3 bounded stability, zero NaNs, and SWD + variance error.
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
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from thermo_sampler import run_thermo_sampler

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_HW_CALLS = 15_000

HELD_IN_TARGETS = ["thermo_gauss_8d"]
HELD_OUT_TARGETS = ["thermo_quartic_6d"]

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


def _quantize_6bit(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    levels = 63.0  # 6-bit: 64 discrete levels (0..63)
    clipped = np.clip(arr, lo, hi)
    scaled = (clipped - lo) / (hi - lo) * levels
    q = np.round(scaled) / levels * (hi - lo) + lo
    return q


class AnalogThermoHardware:
    """Immutable 6-bit quantized, 5%-mismatched analog hardware simulator."""

    def __init__(self, name: str, max_calls: int = MAX_HW_CALLS, seed: int = 3300) -> None:
        self.name = name
        self.max_calls = max_calls
        self.call_count = 0
        self._rng = np.random.default_rng(seed)

        if name == "thermo_gauss_8d":
            self.dim = 8
            rng_p = np.random.default_rng(3301)
        elif name == "thermo_quartic_6d":
            self.dim = 6
            rng_p = np.random.default_rng(3302)
        else:
            raise ValueError(f"Unknown target: {name}")

        q_mat, _ = np.linalg.qr(rng_p.normal(size=(self.dim, self.dim)))
        eigs = np.geomspace(0.5, 2.5, self.dim)
        self._cov = q_mat @ np.diag(eigs) @ q_mat.T
        self._prec = np.linalg.inv(self._cov)

        # Fixed 5% analog device mismatch (gain & offset per channel)
        self._gain_mismatch = 1.0 + rng_p.uniform(-0.05, 0.05, size=self.dim)
        self._offset_mismatch = rng_p.uniform(-0.05, 0.05, size=self.dim)

    def _true_grad(self, x: np.ndarray) -> np.ndarray:
        g = -(x @ self._prec)
        if self.name == "thermo_quartic_6d":
            g = g - 0.16 * (x ** 3)
        return g

    def analog_grad(self, x_batch: np.ndarray) -> np.ndarray:
        """6-bit quantized, 5%-mismatched analog force/gradient readout."""
        arr = np.atleast_2d(np.asarray(x_batch, dtype=np.float64))
        if self.call_count + 1 > self.max_calls:
            raise BudgetExceededError(f"Hardware call budget exceeded: > {self.max_calls}")
        self.call_count += 1

        x_q = _quantize_6bit(arr, -6.0, 6.0)
        g_ideal = self._true_grad(x_q)
        g_mismatch = g_ideal * self._gain_mismatch[None, :] + self._offset_mismatch[None, :]
        g_noisy = g_mismatch + self._rng.normal(0.0, 0.03, size=g_mismatch.shape)
        return _quantize_6bit(g_noisy, -12.0, 12.0)

    def sample_reference(self, n_samples: int = 1024, seed: int = 9933) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "thermo_gauss_8d":
            return rng.multivariate_normal(np.zeros(self.dim), self._cov, size=n_samples)
        # Fast vectorized HMC reference for 6D quartic target
        n_c = 8
        q = rng.normal(0.0, 0.8, size=(n_c, self.dim))
        eps = 0.08
        n_leap = 6

        def lpg(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lp = -0.5 * np.sum((z @ self._prec) * z, axis=-1) - 0.04 * np.sum(z ** 4, axis=-1)
            gr = -(z @ self._prec) - 0.16 * (z ** 3)
            return lp, gr

        lp, grad = lpg(q)
        kept = []
        for step in range(400):
            p = rng.normal(size=q.shape)
            qn = q.copy()
            pn = p + 0.5 * eps * grad
            for lf in range(n_leap):
                qn = qn + eps * pn
                lpn, gn = lpg(qn)
                if lf < n_leap - 1:
                    pn = pn + eps * gn
            pn = pn + 0.5 * eps * gn
            la = (lpn - 0.5 * np.sum(pn ** 2, axis=1)) - (lp - 0.5 * np.sum(p ** 2, axis=1))
            acc = np.log(rng.uniform(size=n_c)) < la
            q[acc], lp[acc], grad[acc] = qn[acc], lpn[acc], gn[acc]
            if step >= 150:
                kept.append(q.copy())
        flat = np.stack(kept, axis=1).reshape(-1, self.dim)
        idx = rng.choice(flat.shape[0], size=n_samples, replace=False)
        return flat[idx]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, held_in_score: float | str, held_out_score: float | str, gate_pass: bool, wall_sec: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(),
            "status": status,
            "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
            "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
            "gate_pass": str(gate_pass),
            "wall_sec": f"{wall_sec:.2f}",
            "notes": notes,
        })


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, swds, var_errs = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        hw = AnalogThermoHardware(name, MAX_HW_CALLS, seed=3300 + idx)
        chains = np.asarray(run_thermo_sampler(hw, hw.dim, seed=330 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if hw.call_count <= 0:
            raise RuntimeError("Sampler bypassed the AnalogThermoHardware simulator (call_count == 0).")
        if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[2] != hw.dim:
            raise ValueError(f"Expected (C>=2, N, {hw.dim}), got {chains.shape}")

        ok = gate_tunable_stability(chains, max_abs=1e4)
        all_ok = all_ok and ok

        flat = chains.reshape(-1, hw.dim)
        ref = hw.sample_reference(1024, seed=9933 + idx)
        swd = sliced_wasserstein_distance(flat, ref, seed=33 + idx)
        var_est = np.var(flat, axis=0)
        var_ref = np.var(ref, axis=0)
        var_err = float(np.mean(np.abs(var_est - var_ref) / np.maximum(var_ref, 1e-6)))

        scores.append(-(swd + 0.5 * var_err))
        swds.append(swd)
        var_errs.append(var_err)

    return {
        "score": float(np.mean(scores)),
        "mean_swd": float(np.mean(swds)),
        "mean_var_err": float(np.mean(var_errs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Thermo Hardware Sampling Harness")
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
            f"hi_swd={hi['mean_swd']:.3f} hi_verr={hi['mean_var_err']:.3f} "
            f"ho_swd={ho['mean_swd']:.3f} ho_verr={ho['mean_var_err']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError, RuntimeError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
