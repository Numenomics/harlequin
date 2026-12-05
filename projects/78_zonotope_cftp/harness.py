"""[IMMUTABLE] Evaluation harness for 78_zonotope_cftp."""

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

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402
from zonotope_cftp import sample_zonotope_cftp, step_operator  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 250_000
N_DRAWS = 32
N_UNBIASED_SEEDS = 8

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


def _make_rotated_gaussian(name: str, dim: int, seed: int, split: str) -> tuple[Target, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.geomspace(0.5, 3.0, dim)
    prec = q @ np.diag(eigs) @ q.T
    cov = q @ np.diag(1.0 / eigs) @ q.T
    mu = rng.normal(0.0, 0.5, size=dim)

    prec_j = jnp.asarray(prec)
    mu_j = jnp.asarray(mu)

    def log_prob(theta: jax.Array) -> jax.Array:
        d = theta - mu_j
        return -0.5 * (d @ prec_j @ d)

    ref = rng.multivariate_normal(mu, cov, size=2000)
    return Target(name=name, dim=dim, split=split, log_prob=log_prob), ref  # type: ignore[arg-type]


def _make_ridge_logistic(split: str) -> tuple[Target, np.ndarray]:
    rng = np.random.default_rng(123)
    n_obs, dim = 40, 4
    x_data = rng.standard_normal((n_obs, dim))
    true_w = np.array([0.8, -0.6, 0.4, -0.3])
    logits = x_data @ true_w
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_data = rng.binomial(1, probs).astype(np.float64)

    x_j = jnp.asarray(x_data)
    y_j = jnp.asarray(y_data)
    lam = 1.5

    def log_prob(theta: jax.Array) -> jax.Array:
        eta = x_j @ theta
        ll = jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))
        prior = -0.5 * lam * jnp.sum(theta**2)
        return ll + prior

    # Fast vectorized MALA reference for 4D ridge logistic
    vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
    q = jnp.zeros((200, dim))
    key = jax.random.PRNGKey(0)
    h = 0.04
    for _ in range(300):
        key, k1, k2 = jax.random.split(key, 3)
        lp, g = vg(q)
        mean_f = q + 0.5 * h * g
        q_p = mean_f + jnp.sqrt(h) * jax.random.normal(k1, q.shape)
        lp_p, g_p = vg(q_p)
        mean_r = q_p + 0.5 * h * g_p
        lq_f = -0.5 * jnp.sum((q_p - mean_f) ** 2, axis=1) / h
        lq_r = -0.5 * jnp.sum((q - mean_r) ** 2, axis=1) / h
        acc = jnp.log(jax.random.uniform(k2, (200,))) < (lp_p + lq_r - lp - lq_f)
        q = jnp.where(acc[:, None], q_p, q)
    ref = np.asarray(q, dtype=np.float64)
    # Repeat/jitter? 200 independent chains after 300 MALA steps gives 200 iid draws; run 8 more thinned steps for 1600 draws
    draws = [ref]
    for _ in range(7):
        for _ in range(10):
            key, k1, k2 = jax.random.split(key, 3)
            lp, g = vg(q)
            mean_f = q + 0.5 * h * g
            q_p = mean_f + jnp.sqrt(h) * jax.random.normal(k1, q.shape)
            lp_p, g_p = vg(q_p)
            mean_r = q_p + 0.5 * h * g_p
            lq_f = -0.5 * jnp.sum((q_p - mean_f) ** 2, axis=1) / h
            lq_r = -0.5 * jnp.sum((q - mean_r) ** 2, axis=1) / h
            acc = jnp.log(jax.random.uniform(k2, (200,))) < (lp_p + lq_r - lp - lq_f)
            q = jnp.where(acc[:, None], q_p, q)
        draws.append(np.asarray(q, dtype=np.float64))
    ref_all = np.concatenate(draws, axis=0)
    return Target(name="ridge_logistic_4d", dim=dim, split=split, log_prob=log_prob), ref_all  # type: ignore[arg-type]


def _make_quartic_tilted_gaussian(dim: int, split: str) -> tuple[Target, np.ndarray]:
    rng = np.random.default_rng(77)
    eigs = np.geomspace(0.8, 2.5, dim)
    eigs_j = jnp.asarray(eigs)

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(eigs_j * (theta**2)) - 0.03 * (jnp.sum(theta**2) ** 2)

    vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
    q = jnp.zeros((200, dim))
    key = jax.random.PRNGKey(1)
    h = 0.03
    draws = []
    for step in range(250):
        key, k1, k2 = jax.random.split(key, 3)
        lp, g = vg(q)
        mean_f = q + 0.5 * h * g
        q_p = mean_f + jnp.sqrt(h) * jax.random.normal(k1, q.shape)
        lp_p, g_p = vg(q_p)
        mean_r = q_p + 0.5 * h * g_p
        lq_f = -0.5 * jnp.sum((q_p - mean_f) ** 2, axis=1) / h
        lq_r = -0.5 * jnp.sum((q - mean_r) ** 2, axis=1) / h
        acc = jnp.log(jax.random.uniform(k2, (200,))) < (lp_p + lq_r - lp - lq_f)
        q = jnp.where(acc[:, None], q_p, q)
        if step >= 150 and step % 10 == 0:
            draws.append(np.asarray(q, dtype=np.float64))
    ref_all = np.concatenate(draws, axis=0)
    return Target(name=f"quartic_gauss_{dim}d", dim=dim, split=split, log_prob=log_prob), ref_all  # type: ignore[arg-type]


def _build_targets(split: str) -> list[tuple[Target, np.ndarray]]:
    if split == "held_in":
        return [
            _make_rotated_gaussian("rot_gauss_4d", 4, seed=10, split="held_in"),
            _make_rotated_gaussian("rot_gauss_8d", 8, seed=20, split="held_in"),
            _make_ridge_logistic("held_in"),
        ]
    return [
        _make_rotated_gaussian("aniso_gauss_6d", 6, seed=30, split="held_out"),
        _make_quartic_tilted_gaussian(6, split="held_out"),
    ]


def _verify_containment(target: Target, res: dict, seed: int) -> bool:
    """Verify set-containment soundness: random points in B_{-T} map inside B_0."""
    certs = res.get("certificates", [])
    if not certs:
        return False
    step_size = float(res["step_size"])
    rng = np.random.default_rng(seed)
    ct_check = CountedTarget(target, max_evals=100_000)

    for cert in certs[:2]:
        c_init = np.asarray(cert["c_init"], dtype=np.float64)
        r_init = float(cert["r_init"])
        c_final = np.asarray(cert["c_final"], dtype=np.float64)
        r_final = float(cert["r_final"])
        xis = np.asarray(cert["xis"], dtype=np.float64)

        # Sample 3 random points strictly inside the initial ball B(c_init, r_init)
        for _ in range(3):
            u = rng.standard_normal(target.dim)
            u /= np.linalg.norm(u) + 1e-12
            rad = r_init * (rng.uniform(0.1, 0.95) ** (1.0 / target.dim))
            x = c_init + rad * u
            for t in range(len(xis)):
                x = step_operator(ct_check, x, xis[t], step_size)
            dist = float(np.linalg.norm(x - c_final))
            if not np.isfinite(dist) or dist > r_final + 1e-6:
                return False
    return ct_check.total_calls > 0


def evaluate_split(split: str) -> dict[str, float | bool]:
    targets = _build_targets(split)
    mean_horizons: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for t_idx, (target, ref) in enumerate(targets):
        all_draws: list[np.ndarray] = []
        seed_means: list[float] = []
        target_horizons: list[float] = []

        for s in range(N_UNBIASED_SEEDS):
            ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
            res = sample_zonotope_cftp(ct, target.dim, n_draws=N_DRAWS, seed=100 * t_idx + s)
            draws = np.asarray(res["draws"], dtype=np.float64)
            horizons = np.asarray(res["horizons"], dtype=np.float64)
            check_no_nans(draws, name=f"{target.name}_draws")
            check_no_nans(horizons, name=f"{target.name}_horizons")
            if draws.shape != (N_DRAWS, target.dim):
                raise ValueError(f"{target.name}: expected {(N_DRAWS, target.dim)}, got {draws.shape}")

            if s == 0:
                gates_ok = gates_ok and _verify_containment(target, res, seed=900 + t_idx)

            all_draws.append(draws)
            seed_means.append(float(np.mean(draws[:, 0])))
            target_horizons.append(float(np.mean(horizons)))

        pooled = np.concatenate(all_draws, axis=0)
        swd = sliced_wasserstein_distance(pooled, ref, seed=t_idx)
        true_m0 = float(np.mean(ref[:, 0]))
        unbiased_gate = gate_t0_finite_unbiased(seed_means, true_m0, tol_sigma=3.5)
        gates_ok = gates_ok and unbiased_gate.passed and (swd <= 1.5)

        mean_horizons.append(float(np.mean(target_horizons)))
        swds.append(swd)

    score = float(-np.mean(np.log1p(mean_horizons)) - 2.0 * np.mean(swds))
    return {
        "score": score,
        "mean_horizon": float(np.mean(mean_horizons)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split("held_in"),
        "held_out": evaluate_split("held_out"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 78_zonotope_cftp")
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
            f"hi_T={hi['mean_horizon']:.1f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_T={ho['mean_horizon']:.1f} ho_swd={ho['mean_swd']:.4f}"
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
