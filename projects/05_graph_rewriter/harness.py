"""[IMMUTABLE] Benchmark harness for 05_graph_rewriter (T2, MCMC Stream, Oracle L1)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from rewriter import build_bijection  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_t3_tunable_stability,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0

HELD_IN_TARGETS = ["neals_funnel_10d", "eight_schools"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "hier_logistic"]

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


def _verify_change_of_variables(target, forward_fn, inverse_fn, logdet_fn, seed: int) -> bool:
    """Verify exact invertibility on R^d (bulk + tail points) and exact jacfwd log-det."""
    rng = np.random.default_rng(1000 + seed)
    bulk_pts = rng.normal(0.0, 0.8, size=(4, target.dim))
    tail_pts = rng.normal(0.0, 6.0, size=(4, target.dim))
    extreme_pos = np.full((1, target.dim), 20.0, dtype=np.float64)
    extreme_neg = np.full((1, target.dim), -20.0, dtype=np.float64)
    test_pts = np.concatenate([bulk_pts, tail_pts, extreme_pos, extreme_neg], axis=0)

    jac_fn = jax.jit(jax.jacfwd(inverse_fn))
    lp_fn = jax.jit(target.log_prob)

    for idx, pt in enumerate(test_pts):
        theta = jnp.asarray(pt, dtype=jnp.float64)
        z = forward_fn(theta)
        if not bool(jnp.all(jnp.isfinite(z))):
            return False
        theta_rec = inverse_fn(z)
        if not bool(jnp.all(jnp.isfinite(theta_rec))):
            return False
        if not np.allclose(np.asarray(theta_rec), np.asarray(theta), atol=1e-7, rtol=1e-7):
            return False

        _, true_logdet = jnp.linalg.slogdet(jac_fn(z))
        rep_logdet = logdet_fn(z)
        if not (bool(jnp.isfinite(true_logdet)) and bool(jnp.isfinite(rep_logdet))):
            return False
        if abs(float(rep_logdet) - float(true_logdet)) >= 1e-6:
            return False

        # On bulk points also verify full log-density equivalence
        if idx < len(bulk_pts):
            lp_orig = float(lp_fn(theta))
            lp_new_plus_det = float(lp_fn(theta_rec) + rep_logdet - true_logdet)
            if not (np.isfinite(lp_orig) and np.isfinite(lp_new_plus_det)):
                return False
            if abs(lp_orig - lp_new_plus_det) >= 1e-6:
                return False
    return True


def _fixed_vanilla_hmc(
    log_p_z_fn,
    inverse_fn,
    dim: int,
    seed: int,
    n_chains: int = 2,
    n_steps: int = 300,
    n_leapfrog: int = 5,
    step_size: float = 0.05,
) -> np.ndarray:
    """Fixed, unadapted vanilla HMC baseline in rewritten z-space."""
    rng = np.random.default_rng(seed)
    vag_fn = jax.jit(jax.value_and_grad(log_p_z_fn))
    inv_vmap = jax.jit(jax.vmap(inverse_fn))

    chains_z = np.zeros((n_chains, n_steps, dim), dtype=np.float64)
    for c in range(n_chains):
        z = jnp.asarray(rng.normal(0.0, 0.5, size=(dim,)), dtype=jnp.float64)
        lp, g = vag_fn(z)
        for t in range(n_steps):
            p = jnp.asarray(rng.normal(size=(dim,)), dtype=jnp.float64)
            k0 = 0.5 * float(jnp.sum(p**2))
            z_prop, p_prop, lp_prop, g_prop = z, p, lp, g
            p_prop = p_prop + 0.5 * step_size * jnp.clip(g_prop, -1e3, 1e3)
            for l_step in range(n_leapfrog):
                z_prop = z_prop + step_size * p_prop
                lp_prop, g_prop = vag_fn(z_prop)
                if l_step < n_leapfrog - 1:
                    p_prop = p_prop + step_size * jnp.clip(g_prop, -1e3, 1e3)
            p_prop = p_prop + 0.5 * step_size * jnp.clip(g_prop, -1e3, 1e3)
            k1 = 0.5 * float(jnp.sum(p_prop**2))
            log_alpha = (float(lp_prop) - k1) - (float(lp) - k0)
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                z, lp, g = z_prop, lp_prop, g_prop
            chains_z[c, t] = np.asarray(z, dtype=np.float64)

    chains_theta = np.stack([np.asarray(inv_vmap(jnp.asarray(chains_z[c]))) for c in range(n_chains)], axis=0)
    return chains_theta


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_sec: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        forward_fn, inverse_fn, logdet_fn = build_bijection(target.log_prob, target.dim)

        cov_ok = _verify_change_of_variables(target, forward_fn, inverse_fn, logdet_fn, seed=idx)
        if not cov_ok:
            raise ValueError(f"{name}: failed exact change-of-variables / surjectivity check (< 1e-6)")

        def log_p_z(z: jnp.ndarray, _lp=target.log_prob, _inv=inverse_fn, _ld=logdet_fn) -> jnp.ndarray:
            return _lp(_inv(z)) + _ld(z)

        t0 = time.perf_counter()
        chains = _fixed_vanilla_hmc(log_p_z, inverse_fn, target.dim, seed=idx)
        dt = max(time.perf_counter() - t0, 1e-4)

        check_no_nans(chains, name=f"{name}_chains")
        gates_ok = gates_ok and gate_t3_tunable_stability(chains).passed
        ess = min_ess(chains)
        ess_per_sec.append(ess / dt)
        swds.append(sliced_wasserstein_distance(chains.reshape(-1, target.dim), ref))

    score = float(np.mean(ess_per_sec))
    return {
        "score": score,
        "mean_ess_per_sec": score,
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="05_graph_rewriter Harness")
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
            f"hi_ess_s={hi['mean_ess_per_sec']:.2f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess_s={ho['mean_ess_per_sec']:.2f} ho_swd={ho['mean_swd']:.3f}"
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
