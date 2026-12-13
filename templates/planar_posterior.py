"""Common weighted-particle experiment for projects 146–161."""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp, softmax

from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance

SIDE = 128
PILOT = 256
DRAWS = 2048
TIMEOUT = 20
ROOT = Path(__file__).resolve().parents[1]


def grid(side):
    """Cell centers in row-major (x, y) order, with x the slow index."""
    return (np.indices((side, side)).reshape(2, -1).T + 0.5) / side


def range_fix(x):
    r = np.linalg.norm(x - [0.46, 0.51], axis=1)
    return -0.5 * ((r - 0.31) / 0.034) ** 2 + 1.8 * (x[:, 0] - 1)


def phase_alias(x):
    a, b = x.T
    return 3 * np.cos(2 * np.pi * (3 * a + b)) - 0.5 * ((b - a**2 - 0.1) / 0.09) ** 2


def two_beacons(x):
    left = np.linalg.norm(x - [0.14, 0.43], axis=1)
    right = np.linalg.norm(x - [0.85, 0.56], axis=1)
    return -0.5 * (((left - 0.49) / 0.032) ** 2 + ((right - 0.43) / 0.047) ** 2)


def ambiguous_trace(x):
    a, b = x.T
    wave = 0.28 * np.sin(2 * np.pi * (a + 0.08))
    rising = -0.5 * ((b - 0.5 - wave) / 0.029) ** 2
    reflected = -0.5 * ((b - 0.5 + wave) / 0.029) ** 2
    return np.logaddexp(np.log(0.7) + rising, np.log(0.3) + reflected)


HELD_IN = (range_fix, phase_alias)
HELD_OUT = (two_beacons, ambiguous_trace)


def fit_proposal(fit, log_prob):
    """Expose only counted point queries. Freeze a full-support proposal before IS."""
    calls = 0

    def probe(points):
        nonlocal calls
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not np.all((points >= 0) & (points <= 1))
        ):
            raise ValueError("Expected (n, 2) probes in the unit square")
        calls += len(points)
        if calls > PILOT:
            raise BudgetExceededError(f"Pilot used {calls} of {PILOT} allowed queries")
        return log_prob(points)

    logits = np.asarray(fit(probe, grid(SIDE)))
    if logits.shape != (SIDE**2,):
        raise ValueError("Return one log mass per cell")
    check_no_nans(logits, "log masses")
    mass = 0.95 * softmax(logits) + 0.05 / logits.size
    check_normalized_weights(mass)
    return mass, calls


def sample(mass, log_prob, rng):
    """Jitter within the selected cells and correct against the continuous target."""
    ids = rng.choice(mass.size, DRAWS, p=mass)
    cells = np.column_stack(np.unravel_index(ids, (SIDE, SIDE)))
    points = (cells + rng.random((DRAWS, 2))) / SIDE
    log_w = log_prob(points) - np.log(mass[ids] * SIDE**2)
    check_no_nans(log_w, "log weights")
    return points, log_w, float(logsumexp(log_w) - np.log(DRAWS))


def histogram(probe, points):
    values = probe(grid(16)).reshape(16, 16)
    return values[tuple((points * 16).astype(int).T)]


def cubic(probe, points):
    axis = (np.arange(16) + 0.5) / 16
    spline = RectBivariateSpline(axis, axis, probe(grid(16)).reshape(16, 16))
    return spline.ev(*points.T)


def reference(log_prob, side=512):
    """Independent midpoint quadrature, including subcell variation."""
    points = grid(side)
    values = log_prob(points)
    weights = softmax(values)
    ratio = side // SIDE
    mass = weights.reshape(SIDE, ratio, SIDE, ratio).sum(axis=(1, 3)).ravel()
    ids = np.random.default_rng(42).choice(len(points), DRAWS, p=weights)
    return mass, float(logsumexp(values) - np.log(len(values))), points[ids]


def evaluate(fit, target):
    mass, calls = fit_proposal(fit, target)
    truth, log_z, ref = reference(target)
    tv = 0.5 * np.abs(truth - mass).sum()
    scores = []
    passed = True
    for seed in range(3):
        rng = np.random.default_rng(seed)
        points, log_w, estimate = sample(mass, target, rng)
        weights = softmax(log_w)
        check_normalized_weights(weights)
        draws = points[rng.choice(DRAWS, DRAWS, p=weights)]
        swd = sliced_wasserstein_distance(draws, ref, seed=seed)
        mean_err = np.linalg.norm(weights @ points - ref.mean(axis=0))
        error = abs(estimate - log_z)
        k = pareto_khat(log_w)
        ess = is_ess(log_w) / DRAWS
        passed &= (
            gate_asymptotic_exact(swd, mean_err, 0.10, 0.08)
            and error <= 0.15
            and np.isfinite(k)
        )
        scores.append((ess, swd, error, k))
    ess, swd, error, k = np.mean(scores, axis=0)
    print(
        f"{target.__name__:18} pilot={calls} TV={tv:.4f} ESS/N={ess:.4f} "
        f"SWD={swd:.4f} |ΔlogZ|={error:.4f} k={k:.3f} pass={passed}"
    )
    return ess - tv - 0.2 * swd - 0.5 * error, tv, ess, passed


def run(fit, held_in_only):
    scores, notes = [], []
    passed = True
    for targets in (HELD_IN,) if held_in_only else (HELD_IN, HELD_OUT):
        rows = [evaluate(fit, target) for target in targets]
        score, tv, ess, _ = np.mean(rows, axis=0)
        scores.append(score)
        notes.append(f"TV={tv:.4f} ESS/N={ess:.4f}")
        passed &= all(row[-1] for row in rows)
    return scores, passed, " | ".join(notes)


def main(fit, directory):
    parser = argparse.ArgumentParser(description=fit.__doc__)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--baseline", action="store_true", help="16 × 16 histogram")
    controls.add_argument(
        "--cubic", action="store_true", help="Bicubic log-density control"
    )
    parser.add_argument("--held-in-only", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--notes", "--desc", default="")
    args = parser.parse_args()
    method = histogram if args.baseline else cubic if args.cubic else fit
    start = time.perf_counter()
    try:
        scores, passed, notes = run_with_timeout(
            run, TIMEOUT, method, args.held_in_only
        )
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        scores, passed, notes = [], False, str(exc)
    wall = time.perf_counter() - start
    status = "baseline" if args.baseline else "ok"
    if args.cubic or args.held_in_only:
        status = "test"
    if not passed:
        status = "gate_fail"
    summary = " | ".join(filter(None, (method.__name__, args.notes, notes)))
    fields = [f"{s:.6f}" for s in scores] + [""] * (2 - len(scores))
    print(
        f"[{status}] held_in={fields[0]} held_out={fields[1]} wall={wall:.2f}s | {summary}"
    )
    if not args.no_log:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        )
        path = directory / "results.tsv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            if stream.tell() == 0:
                writer.writerow(
                    [
                        "timestamp",
                        "git_commit",
                        "status",
                        "held_in_score",
                        "held_out_score",
                        "gate_pass",
                        "wall_sec",
                        "notes",
                    ]
                )
            writer.writerow(
                [
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    sha.strip(),
                    status,
                    *fields,
                    passed,
                    f"{wall:.2f}",
                    summary,
                ]
            )
    if not passed:
        raise SystemExit(1)
