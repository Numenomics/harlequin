"""Evaluation harness for 118_windowed_sticky_zigzag (issue #16).

Checks
  1. Philox-4x32-10 against published known-answer vectors; uniform moments.
  2. Certified bounds: lattice bound equals the exact supremum found by
     enumerating the corners of the N(i) box; logistic per-datum bound is
     never below a sampled supremum; both gradients match finite differences
     of an independently coded potential.
  3. Separable spike-and-slab (analytic truth): inclusion p, slab N(0, sigma^2),
     Exp(kappa) stuck spells, no reflection while stuck, velocity restored.
  4. Bit identity: the windowed scheduler (Phase 1 + causal rounds) against the
     independent sequential event-queue sampler, on a 256 x 256 lattice and on
     a sparse logistic target with large neighbourhoods; zero bound violations.
     Negative control: the same comparison with the causality test switched
     off must fail.
  5. Chromatic Gibbs baseline: its conditional atom probability against dense
     quadrature of the full lattice potential.
  6. Coupled lattice: windowed sticky Zig-Zag inclusion probabilities against a
     long chromatic Gibbs reference.

Scores (higher is better, Zig-Zag PoC row; chromatic Gibbs at matched wall
time is the baseline row):
  held_in  = -|mean inclusion - p| on the separable target
  held_out = -RMSE of per-pixel inclusion vs the long Gibbs reference on the
             coupled 10 x 10 lattice
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import BudgetExceededError, check_no_nans, run_with_timeout  # noqa: E402
from shared.gates import TimeoutError as GateTimeoutError  # noqa: E402

from windowed_sticky_zigzag import (  # noqa: E402
    REFLECT,
    STICK,
    UNSTICK,
    LatticeTarget,
    SeparableGaussianTarget,
    SparseLogisticTarget,
    bitwise_identical,
    chromatic_gibbs_lattice,
    delta0,
    philox4x32_10,
    philox_uniforms,
    sequential_sticky_zigzag,
    windowed_sticky_zigzag,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 1500.0
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score",
              "gate_pass", "wall_sec", "notes"]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status, held_in, held_out, gate_pass, wall_sec, notes="") -> None:
    write_header = not RESULTS_FILE.exists()
    fmt = lambda x: f"{x:.6f}" if isinstance(x, float) else x  # noqa: E731
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "git_commit": _git_short_sha(), "status": status,
                    "held_in_score": fmt(held_in), "held_out_score": fmt(held_out),
                    "gate_pass": str(gate_pass), "wall_sec": f"{wall_sec:.2f}",
                    "notes": " ".join(str(notes).split())})


def run_check(checks: list[dict], name: str, passed: bool, details: str) -> None:
    checks.append({"name": name, "passed": bool(passed), "details": details})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}", flush=True)


def synthetic_image(n: int, seed: int = 161) -> np.ndarray:
    """Heart-shaped blob of height 3 on zero background plus N(0, 0.5) noise."""
    R, C = np.indices((n, n))
    u1, u2 = C / n * 9.0 - 4.5, R / n * 9.0 - 4.1
    mask = u1**2 + (1.25 * u2 - 0.5 * np.abs(u1) ** 0.5) ** 2 < 1.0
    return (3.0 * mask).ravel() + np.random.default_rng(seed).normal(0.0, math.sqrt(0.5), n * n)


def checkerboard_v(n: int) -> np.ndarray:
    R, C = np.indices((n, n))
    return np.where((R + C) % 2 == 0, 1.0, -1.0).ravel()


# ---------------------------------------------------------------------------
# 1. RNG
# ---------------------------------------------------------------------------


def check_philox(checks):
    kat = [  # Random123 philox4x32_10 known-answer tests
        ([0, 0, 0, 0], [0, 0], [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]),
        ([0xFFFFFFFF] * 4, [0xFFFFFFFF] * 2, [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD]),
        ([0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344], [0xA4093822, 0x299F31D0],
         [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1]),
    ]
    ok_kat = all(philox4x32_10(c, k) == out for c, k, out in kat)
    u = np.array([philox_uniforms(2026, 1, i % 97, i // 97, 0) for i in range(20000)]).ravel()
    ok_mom = abs(u.mean() - 0.5) < 4 * math.sqrt(1 / 12 / u.size) and abs(u.var() - 1 / 12) < 0.003
    run_check(checks, "philox_known_answers_and_moments", ok_kat and ok_mom and np.all((u > 0) & (u < 1)),
              f"KAT={ok_kat} mean={u.mean():.4f} var={u.var():.5f} n={u.size}")


# ---------------------------------------------------------------------------
# 2. Certified bounds and gradients
# ---------------------------------------------------------------------------


def _logistic_psi(A, y, sigma0, x):
    eta = A @ x
    return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + x @ x / (2 * sigma0**2))


def check_bounds(checks):
    rng = np.random.default_rng(12)
    lat = LatticeTarget(n=6, y=rng.normal(size=36))
    worst_gap, worst_fd = 0.0, 0.0
    for _ in range(200):
        xc = rng.normal(scale=0.5, size=36)
        w = rng.uniform(0.01, 0.3)
        i = int(rng.integers(36))
        nb = lat.neighbors[i]
        sup = 0.0
        for corner in itertools.product((-w, w), repeat=len(nb)):
            x = xc.copy()
            x[nb] += corner
            sup = max(sup, abs(lat.grad_i(i, x)))
        worst_gap = max(worst_gap, abs(lat.grad_bound_i(i, xc - w, xc + w) - sup))
        e = np.zeros(36)
        e[i] = 1e-6
        fd = (lat.psi(xc + e) - lat.psi(xc - e)) / 2e-6
        worst_fd = max(worst_fd, abs(fd - lat.grad_i(i, xc)))
    run_check(checks, "lattice_bound_is_exact_supremum", worst_gap < 1e-9 and worst_fd < 1e-5,
              f"max |bound - corner sup|={worst_gap:.1e}; max |grad - finite diff|={worst_fd:.1e}")

    A = rng.normal(size=(40, 10)) * (rng.random((40, 10)) < 0.35)
    y = rng.integers(0, 2, 40).astype(float)
    lg = SparseLogisticTarget(A=A, y=y, sigma0=5.0)
    n_viol, worst_fd = 0, 0.0
    for _ in range(100):
        xc = rng.normal(scale=0.5, size=10)
        w = rng.uniform(0.01, 0.3)
        i = int(rng.integers(10))
        bound = lg.grad_bound_i(i, xc - w, xc + w)
        samples = xc + rng.uniform(-w, w, size=(200, 10))
        samples = np.vstack([samples, xc + rng.choice([-w, w], size=(56, 10))])
        n_viol += max(abs(lg.grad_i(i, s)) for s in samples) > bound + 1e-12
        e = np.zeros(10)
        e[i] = 1e-6
        fd = (_logistic_psi(A, y, 5.0, xc + e) - _logistic_psi(A, y, 5.0, xc - e)) / 2e-6
        worst_fd = max(worst_fd, abs(fd - lg.grad_i(i, xc)))
    run_check(checks, "logistic_per_datum_bound_sound", n_viol == 0 and worst_fd < 1e-5,
              f"violations={n_viol}/100 boxes x 256 points; max |grad - finite diff|={worst_fd:.1e}")


# ---------------------------------------------------------------------------
# 3. Separable analytic target
# ---------------------------------------------------------------------------


def _coordinate_path(events, x0, v0, grid):
    """Position of one coordinate on a time grid, rebuilt from its events."""
    x, v, t, stuck, out, e = x0, v0, 0.0, False, [], 0
    for g in grid:
        while e < len(events) and events[e].time <= g:
            ev = events[e]
            t, x = ev.time, ev.x_after
            stuck = ev.kind == STICK
            v = ev.v_after
            e += 1
        out.append(0.0 if stuck else x + v * (g - t))
    return np.array(out)


def check_separable(checks, T: float) -> dict:
    p, sigma, d = 0.3, 1.0, 4
    tgt = SeparableGaussianTarget(dim=d, sigma=sigma, p_inclusion=p)
    v0 = np.array([1.0, -1.0, 1.0, -1.0])
    res = windowed_sticky_zigzag(tgt, np.full(d, 0.3), v0, T, delta=0.1, key=2718)
    incl = 1.0 - res.stuck_time / T
    ev0 = [e for e in res.sorted_events() if e.coord == 0]
    xs = _coordinate_path(ev0, 0.3, 1.0, np.linspace(0.0, T, int(T * 20) + 1))
    slab = xs[xs != 0.0]
    check_no_nans(slab, name="slab")
    ks = stats.kstest(slab / sigma, "norm").statistic
    run_check(checks, "separable_inclusion_and_slab", abs(incl.mean() - p) < 0.03
              and abs(slab.var() - sigma**2) < 0.12 and ks < 0.04,
              f"inclusion={incl.mean():.4f} (p={p}) per-coord max err={np.abs(incl - p).max():.4f} "
              f"slab mean={slab.mean():.3f} var={slab.var():.3f} KS={ks:.4f} T={T:g}")

    durations, ok_mech, last_stick = [], True, {}
    for e in res.sorted_events():
        if e.kind == STICK:
            last_stick[e.coord] = e
        elif e.kind == UNSTICK:
            s = last_stick.pop(e.coord)
            durations.append(e.time - s.time)
            ok_mech &= e.v_after == s.v_after
        elif e.kind == REFLECT:
            ok_mech &= e.coord not in last_stick
    durations = np.array(durations)
    kp = stats.kstest(durations * tgt.kappa[0], "expon").pvalue
    run_check(checks, "sticky_mechanics", ok_mech and kp > 1e-3,
              f"{len(durations)} stuck spells, mean={durations.mean():.3f} (1/kappa={1 / tgt.kappa[0]:.3f}) "
              f"KS p={kp:.3f}; no reflection while stuck and velocity restored: {ok_mech}")
    return {"incl_err": float(abs(incl.mean() - p)), "wall": res.wall_sec, "kappa": float(tgt.kappa[0])}


# ---------------------------------------------------------------------------
# 4. Bit identity
# ---------------------------------------------------------------------------


def _identity(checks, name, target, x0, v0, t_end, delta, key) -> dict:
    a = windowed_sticky_zigzag(target, x0, v0, t_end, delta, key)
    b = sequential_sticky_zigzag(target, x0, v0, t_end, delta, key)
    ok, msg = bitwise_identical(a, b)
    viol = a.n_bound_violations + b.n_bound_violations
    kinds = a.kind_counts()
    run_check(checks, name, ok and viol == 0 and len(a.events) > 0,
              f"{msg}; d={target.dim} kinds={kinds} candidates={a.n_candidates} bound_violations={viol} "
              f"windows={a.n_windows} rounds={a.n_rounds} ({a.n_rounds / a.n_windows:.1f}/window) "
              f"events safe in round 1={a.n_first_round} wall windowed={a.wall_sec:.1f}s sequential={b.wall_sec:.1f}s")
    return {"n_events": len(a.events), "rounds_per_window": a.n_rounds / a.n_windows,
            "wall_w": a.wall_sec, "wall_s": b.wall_sec, "ok": ok}


def check_bit_identity(checks, n_big: int) -> dict:
    lat = LatticeTarget(n=n_big, y=synthetic_image(n_big))
    x0 = np.zeros(lat.dim)
    lam0 = np.median([lat.grad_bound_i(i, x0 - 0.05, x0 + 0.05) for i in range(0, lat.dim, 97)])
    print(f"  Delta_0 = 1/(nu lam_bar) with nu=5, median lam_bar={lam0:.2f}: {delta0(5, lam0):.4f}; using 0.05")
    big = _identity(checks, f"bit_identical_lattice_{n_big}x{n_big}", lat, x0, checkerboard_v(n_big),
                    0.1, 0.05, 2026)

    rng = np.random.default_rng(13)
    A = rng.normal(size=(40, 12)) * (rng.random((40, 12)) < 0.3)
    lg = SparseLogisticTarget(A=A, y=rng.integers(0, 2, 40).astype(float), sigma0=5.0, kappa_value=1.0)
    _identity(checks, "bit_identical_sparse_logistic", lg, rng.normal(scale=0.3, size=12),
              np.where(np.arange(12) % 2 == 0, 1.0, -1.0), 30.0, 0.05, 7)

    small = LatticeTarget(n=32, y=synthetic_image(32))
    v32 = checkerboard_v(32)
    a = windowed_sticky_zigzag(small, np.zeros(1024), v32, 0.5, 0.05, 11, causal=False)
    b = sequential_sticky_zigzag(small, np.zeros(1024), v32, 0.5, 0.05, 11)
    ok, msg = bitwise_identical(a, b)
    run_check(checks, "negative_control_non_causal_rounds_detected", not ok,
              f"rounds without the neighbour test: {msg}")
    return big


# ---------------------------------------------------------------------------
# 5-6. Chromatic Gibbs baseline and coupled lattice
# ---------------------------------------------------------------------------


def check_gibbs_conditional(checks):
    rng = np.random.default_rng(17)
    lat = LatticeTarget(n=6, y=rng.normal(size=36) + 1.0, kappa_value=0.4)
    worst = 0.0
    for i in (0, 7, 20):
        x = rng.normal(scale=0.5, size=36)
        grid = np.linspace(-6, 6, 24001)
        psi = np.empty_like(grid)
        for g, xi in enumerate(grid):
            x[i] = xi
            psi[g] = lat.psi(x)
        x[i] = 0.0
        psi0 = lat.psi(x)
        slab = np.trapezoid(np.exp(-(psi - psi0)), grid)
        p_quad = (1 / lat.kappa[i]) / (1 / lat.kappa[i] + slab)
        # the atom probability chromatic_gibbs_lattice uses
        a = lat.diag(i)
        b = lat.y_vec[i] * lat.inv_s2 + lat.c1 * sum(x[k] for k in lat.nbrs[i])
        log_slab = 0.5 * math.log(2 * math.pi / a) + b * b / (2 * a)
        p_formula = 1 / (1 + math.exp(log_slab + math.log(lat.kappa[i])))
        worst = max(worst, abs(p_quad - p_formula))
    draws = chromatic_gibbs_lattice(lat, np.zeros(36), 4000, seed=3)
    run_check(checks, "gibbs_conditional_matches_quadrature", worst < 1e-6 and np.all(np.isfinite(draws)),
              f"max |p_atom(formula) - p_atom(quadrature of full Psi)|={worst:.1e}")


def check_coupled_lattice(checks, T: float, ref_sweeps: int) -> dict:
    n = 10
    lat = LatticeTarget(n=n, y=synthetic_image(n, seed=5), kappa_value=0.5)
    ref = chromatic_gibbs_lattice(lat, np.zeros(lat.dim), ref_sweeps, seed=99)
    p_ref = np.mean(ref[ref_sweeps // 10:] != 0.0, axis=0)

    zz = windowed_sticky_zigzag(lat, np.zeros(lat.dim), checkerboard_v(n), T, 0.05, key=31)
    p_zz = 1.0 - zz.stuck_time / T
    # Gibbs at the same wall time as the Zig-Zag run
    t0 = time.perf_counter()
    chromatic_gibbs_lattice(lat, np.zeros(lat.dim), 2000, seed=1)
    rate = 2000 / (time.perf_counter() - t0)
    sweeps = max(100, int(rate * zz.wall_sec))
    gb = chromatic_gibbs_lattice(lat, np.zeros(lat.dim), sweeps, seed=7)
    p_gb = np.mean(gb[sweeps // 10:] != 0.0, axis=0)

    rmse_zz = float(np.sqrt(np.mean((p_zz - p_ref) ** 2)))
    rmse_gb = float(np.sqrt(np.mean((p_gb - p_ref) ** 2)))
    run_check(checks, "coupled_lattice_inclusion_matches_gibbs_reference",
              abs(p_zz.mean() - p_ref.mean()) < 0.03 and rmse_zz < 0.1 and zz.n_bound_violations == 0,
              f"mean inclusion ZZ={p_zz.mean():.4f} ref={p_ref.mean():.4f}; per-pixel RMSE ZZ={rmse_zz:.4f} "
              f"(T={T:g}, {len(zz.events)} events, {zz.wall_sec:.1f}s) vs Gibbs at same wall "
              f"{rmse_gb:.4f} ({sweeps} sweeps); reference {ref_sweeps} sweeps")
    return {"rmse_zz": rmse_zz, "rmse_gibbs": rmse_gb, "wall": zz.wall_sec, "sweeps": sweeps}


def separable_gibbs_baseline(kappa: float, wall: float) -> float:
    """Chromatic Gibbs on the separable target (c1 = c2 = 0, y = 0) at a given wall time."""
    lat = LatticeTarget(n=2, y=np.zeros(4), sigma2=1.0, c1=0.0, c2=0.0, kappa_value=kappa)
    t0 = time.perf_counter()
    chromatic_gibbs_lattice(lat, np.zeros(4), 2000, seed=1)
    sweeps = max(100, int(2000 / (time.perf_counter() - t0) * wall))
    draws = chromatic_gibbs_lattice(lat, np.zeros(4), sweeps, seed=2)
    return float(abs(np.mean(draws[sweeps // 10:] != 0.0) - 0.3))


def check_budget(checks):
    class Budgeted:
        def __init__(self, base, cap):
            self.base, self.cap, self.calls = base, cap, 0
            self.dim, self.kappa, self.neighbors = base.dim, base.kappa, base.neighbors

        def _tick(self):
            self.calls += 1
            if self.calls > self.cap:
                raise BudgetExceededError(f"{self.calls} > {self.cap}")

        def grad_i(self, i, x):
            self._tick()
            return self.base.grad_i(i, x)

        def grad_bound_i(self, i, lo, hi):
            self._tick()
            return self.base.grad_bound_i(i, lo, hi)

    raised = False
    try:
        windowed_sticky_zigzag(Budgeted(SeparableGaussianTarget(dim=4), 20), np.full(4, 0.3),
                               np.ones(4), 5.0, 0.05, 0)
    except BudgetExceededError:
        raised = True
    run_check(checks, "evaluation_budget_enforced", raised, "BudgetExceededError at 20 target calls")


# ---------------------------------------------------------------------------


def run_experiment(quick: bool) -> dict:
    checks: list[dict] = []
    check_philox(checks)
    check_bounds(checks)
    sep = check_separable(checks, T=600.0 if quick else 4000.0)
    big = check_bit_identity(checks, n_big=64 if quick else 256)
    check_gibbs_conditional(checks)
    lat = check_coupled_lattice(checks, T=40.0 if quick else 400.0, ref_sweeps=20000 if quick else 200000)
    check_budget(checks)
    sep["gibbs_incl_err"] = separable_gibbs_baseline(sep["kappa"], sep["wall"])
    return {"checks": checks, "sep": sep, "big": big, "lat": lat}


def main() -> None:
    ap = argparse.ArgumentParser(description="118_windowed_sticky_zigzag harness")
    ap.add_argument("--status", default="keep")
    ap.add_argument("--desc", "--notes", dest="notes", default="")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--quick", action="store_true", help="small sizes for smoke tests (not for results)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, quick=args.quick)
    except (BudgetExceededError, GateTimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0
    checks, sep, big, lat = res["checks"], res["sep"], res["big"], res["lat"]
    n_pass = sum(c["passed"] for c in checks)
    gate_pass = n_pass == len(checks)
    summary = (f"checks={n_pass}/{len(checks)} bit_identical_256={big['ok']} events={big['n_events']} "
               f"rounds/window={big['rounds_per_window']:.1f} wall windowed/sequential="
               f"{big['wall_w']:.1f}/{big['wall_s']:.1f}s | separable incl err ZZ={sep['incl_err']:.4f} "
               f"Gibbs={sep['gibbs_incl_err']:.4f} | lattice RMSE ZZ={lat['rmse_zz']:.4f} "
               f"Gibbs={lat['rmse_gibbs']:.4f} at {lat['wall']:.1f}s")
    print(f"\n{n_pass}/{len(checks)} checks passed; wall={wall:.1f}s\n{summary}")
    if not args.no_log:
        log_result("baseline", -sep["gibbs_incl_err"], -lat["rmse_gibbs"], gate_pass, wall,
                   f"two-colour chromatic Gibbs at the Zig-Zag's wall time | {summary}")
        log_result(args.status if gate_pass else "gate_fail", -sep["incl_err"], -lat["rmse_zz"], gate_pass,
                   wall, f"{args.notes} | windowed sticky Zig-Zag | {summary}".strip(" |"))
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
