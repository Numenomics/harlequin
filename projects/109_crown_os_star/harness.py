"""[IMMUTABLE] Evaluation harness for 109_crown_os_star (Tier 0 Exact via Verification Bounds)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from crown_os_star import sample_crown_os_star  # noqa: E402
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

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 120.0
MAX_WALL_SEC = 60.0
MAX_EVALS_PER_TARGET = 500_000
N_DRAWS = 48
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


@dataclass(frozen=True)
class DecomposedTarget:
    """Target decomposed as log p_tilde(x) = i(x) + o(x) with Gaussian base i(x) and o(x) <= m_global."""

    target: Target
    o_fn: Callable[[jax.Array], jax.Array]
    i_mu: np.ndarray
    i_sigma: np.ndarray
    m_global: float
    ref_draws: np.ndarray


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


def _gauss_base_log_prob(x: jax.Array, mu: jax.Array, sigma: jax.Array) -> jax.Array:
    return jnp.sum(-0.5 * ((x - mu) / sigma) ** 2 - 0.5 * jnp.log(2.0 * jnp.pi * (sigma**2)))


def _mala_reference(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int,
    n_chains: int = 256,
    n_burn: int = 250,
    n_keep: int = 8,
    thin: int = 12,
    step_size: float = 0.04,
) -> np.ndarray:
    vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    q = 0.5 * jax.random.normal(k0, (n_chains, dim), dtype=jnp.float64)
    h = float(step_size)

    def _step(q_cur, k_step):
        k1, k2 = jax.random.split(k_step)
        lp, g = vg(q_cur)
        mean_f = q_cur + 0.5 * h * g
        q_p = mean_f + jnp.sqrt(h) * jax.random.normal(k1, q_cur.shape, dtype=jnp.float64)
        lp_p, g_p = vg(q_p)
        mean_r = q_p + 0.5 * h * g_p
        lq_f = -0.5 * jnp.sum((q_p - mean_f) ** 2, axis=1) / h
        lq_r = -0.5 * jnp.sum((q_cur - mean_r) ** 2, axis=1) / h
        acc = jnp.log(jax.random.uniform(k2, (n_chains,), dtype=jnp.float64)) < (lp_p + lq_r - lp - lq_f)
        return jnp.where(acc[:, None], q_p, q_cur)

    for _ in range(n_burn):
        key, ks = jax.random.split(key)
        q = _step(q, ks)

    draws = []
    for _ in range(n_keep):
        for _ in range(thin):
            key, ks = jax.random.split(key)
            q = _step(q, ks)
        draws.append(np.asarray(q, dtype=np.float64))
    return np.concatenate(draws, axis=0)


def _make_gmm_target(name: str, dim: int, centers: np.ndarray, tau: float, seed: int, split: str) -> DecomposedTarget:
    """Multimodal non-log-concave Gaussian mixture under N(0, sigma_0^2 I) prior."""
    sigma0 = 1.0
    i_mu = np.zeros(dim, dtype=np.float64)
    i_sigma = np.full(dim, sigma0, dtype=np.float64)
    i_mu_j = jnp.asarray(i_mu)
    i_sigma_j = jnp.asarray(i_sigma)
    centers_j = jnp.asarray(centers, dtype=jnp.float64)
    k_comp = centers.shape[0]
    inv_2tau2 = 0.5 / (tau**2)

    def o_fn(x: jax.Array) -> jax.Array:
        # Pure JAX primitives: broadcast, sub, integer_pow(y=2), reduce_sum, mul, exp, log
        diff = x[None, :] - centers_j
        quad = jnp.sum(diff**2, axis=1)
        terms = jnp.exp(-inv_2tau2 * quad)
        return jnp.log(jnp.sum(terms) / float(k_comp))

    def log_prob(x: jax.Array) -> jax.Array:
        return _gauss_base_log_prob(x, i_mu_j, i_sigma_j) + o_fn(x)

    # Exact analytical posterior is a Gaussian mixture:
    # N(0, sigma0^2 I) * exp(-||x - c_k||^2 / (2 tau^2))
    prec_post = (1.0 / (sigma0**2)) + (1.0 / (tau**2))
    var_post = 1.0 / prec_post
    std_post = float(np.sqrt(var_post))
    post_means = centers * (var_post / (tau**2))
    # Component marginal weights proportional to exp(-||c_k||^2 / (2*(sigma0^2 + tau^2)))
    log_w = -0.5 * np.sum(centers**2, axis=1) / (sigma0**2 + tau**2)
    w = np.exp(log_w - np.max(log_w))
    w /= np.sum(w)

    rng = np.random.default_rng(seed)
    n_ref = 2048
    comp_idx = rng.choice(k_comp, size=n_ref, p=w)
    ref = post_means[comp_idx] + std_post * rng.standard_normal((n_ref, dim))

    return DecomposedTarget(
        target=Target(name=name, dim=dim, split=split, log_prob=log_prob),  # type: ignore[arg-type]
        o_fn=o_fn,
        i_mu=i_mu,
        i_sigma=i_sigma,
        m_global=0.0,
        ref_draws=ref,
    )


def _make_logistic_target(name: str, dim: int, n_obs: int, seed: int, split: str) -> DecomposedTarget:
    rng = np.random.default_rng(seed)
    x_data = rng.normal(0.0, 0.5 / np.sqrt(dim), size=(n_obs, dim))
    w_true = rng.normal(0.0, 0.6, size=dim)
    probs = 1.0 / (1.0 + np.exp(-(x_data @ w_true)))
    y_data = rng.binomial(1, probs).astype(np.float64)
    signed_x = (1.0 - 2.0 * y_data)[:, None] * x_data

    i_mu = np.zeros(dim, dtype=np.float64)
    i_sigma = np.ones(dim, dtype=np.float64)
    i_mu_j = jnp.asarray(i_mu)
    i_sigma_j = jnp.asarray(i_sigma)
    sx_j = jnp.asarray(signed_x, dtype=jnp.float64)

    def o_fn(theta: jax.Array) -> jax.Array:
        # -sum log(1 + exp((1 - 2y) x^T theta)) <= 0 globally
        eta = sx_j @ theta
        return -jnp.sum(jnp.log1p(jnp.exp(eta)))

    def log_prob(theta: jax.Array) -> jax.Array:
        return _gauss_base_log_prob(theta, i_mu_j, i_sigma_j) + o_fn(theta)

    ref = _mala_reference(log_prob, dim, seed=seed + 1000, step_size=0.08)
    return DecomposedTarget(
        target=Target(name=name, dim=dim, split=split, log_prob=log_prob),  # type: ignore[arg-type]
        o_fn=o_fn,
        i_mu=i_mu,
        i_sigma=i_sigma,
        m_global=0.0,
        ref_draws=ref,
    )


def _make_student_t_reg_target(name: str, dim: int, n_obs: int, seed: int, split: str) -> DecomposedTarget:
    rng = np.random.default_rng(seed)
    x_data = rng.normal(0.0, 0.45 / np.sqrt(dim), size=(n_obs, dim))
    w_true = rng.normal(0.0, 0.5, size=dim)
    y_data = x_data @ w_true + rng.normal(0.0, 0.7, size=n_obs)
    nu = 4.0
    scale = 0.8

    i_mu = np.zeros(dim, dtype=np.float64)
    i_sigma = np.ones(dim, dtype=np.float64)
    i_mu_j = jnp.asarray(i_mu)
    i_sigma_j = jnp.asarray(i_sigma)
    x_j = jnp.asarray(x_data, dtype=jnp.float64)
    y_j = jnp.asarray(y_data, dtype=jnp.float64)
    inv_denom = 1.0 / (nu * (scale**2))
    coeff = -0.5 * (nu + 1.0)

    def o_fn(theta: jax.Array) -> jax.Array:
        resid = y_j - (x_j @ theta)
        return coeff * jnp.sum(jnp.log1p((resid**2) * inv_denom))

    def log_prob(theta: jax.Array) -> jax.Array:
        return _gauss_base_log_prob(theta, i_mu_j, i_sigma_j) + o_fn(theta)

    ref = _mala_reference(log_prob, dim, seed=seed + 2000, step_size=0.06)
    return DecomposedTarget(
        target=Target(name=name, dim=dim, split=split, log_prob=log_prob),  # type: ignore[arg-type]
        o_fn=o_fn,
        i_mu=i_mu,
        i_sigma=i_sigma,
        m_global=0.0,
        ref_draws=ref,
    )


def _make_small_bnn_target(name: str, seed: int, split: str) -> DecomposedTarget:
    """16D 1-hidden-layer tanh BNN posterior: 2 -> 4 (8 W1 + 4 b1 + 4 W2 = 16D)."""
    dim = 16
    n_obs = 6
    rng = np.random.default_rng(seed)
    u_data = rng.normal(0.0, 0.8, size=(n_obs, 2))
    w_true = rng.normal(0.0, 0.4, size=dim)

    u_j = jnp.asarray(u_data, dtype=jnp.float64)
    inv_2sig2 = 0.5 / (0.8**2)

    def _mlp_pred(theta: jax.Array) -> jax.Array:
        w1 = jnp.reshape(theta[:8], (2, 4))
        b1 = theta[8:12]
        w2 = theta[12:16]
        h = jnp.tanh(u_j @ w1 + b1[None, :])
        return h @ w2

    y_clean = np.asarray(_mlp_pred(jnp.asarray(w_true)), dtype=np.float64)
    y_data = y_clean + rng.normal(0.0, 0.8, size=n_obs)
    y_j = jnp.asarray(y_data, dtype=jnp.float64)

    i_mu = np.zeros(dim, dtype=np.float64)
    i_sigma = np.full(dim, 0.5, dtype=np.float64)
    i_mu_j = jnp.asarray(i_mu)
    i_sigma_j = jnp.asarray(i_sigma)

    def o_fn(theta: jax.Array) -> jax.Array:
        pred = _mlp_pred(theta)
        return -inv_2sig2 * jnp.sum((y_j - pred) ** 2)

    def log_prob(theta: jax.Array) -> jax.Array:
        return _gauss_base_log_prob(theta, i_mu_j, i_sigma_j) + o_fn(theta)

    ref = _mala_reference(log_prob, dim, seed=seed + 3000, step_size=0.025)
    return DecomposedTarget(
        target=Target(name=name, dim=dim, split=split, log_prob=log_prob),  # type: ignore[arg-type]
        o_fn=o_fn,
        i_mu=i_mu,
        i_sigma=i_sigma,
        m_global=0.0,
        ref_draws=ref,
    )


def _build_targets(split: str) -> list[DecomposedTarget]:
    if split == "held_in":
        c2 = np.zeros((2, 8), dtype=np.float64)
        c2[0, 0], c2[1, 0] = -2.4, 2.4
        return [
            _make_gmm_target("bimodal_gmm_8d", 8, c2, tau=1.0, seed=11, split="held_in"),
            _make_logistic_target("logistic_reg_10d", 10, n_obs=6, seed=22, split="held_in"),
            _make_student_t_reg_target("student_t_reg_12d", 12, n_obs=6, seed=33, split="held_in"),
        ]
    c3 = np.zeros((3, 10), dtype=np.float64)
    c3[0, 0], c3[2, 0] = -2.4, 2.4
    c3[1, 1] = 2.4
    return [
        _make_gmm_target("trimodal_mix_10d", 10, c3, tau=1.0, seed=44, split="held_out"),
        _make_small_bnn_target("small_tanh_bnn_16d", seed=55, split="held_out"),
    ]


def _verify_envelope_soundness(dt: DecomposedTarget, res: dict, seed: int) -> tuple[bool, int]:
    """Verify certified upper-bound soundness: a_k^T x + c_k >= o(x) on 100% of probed points."""
    boxes = res.get("boxes")
    if boxes is None:
        return False, 1
    l_boxes = np.asarray(boxes["l"], dtype=np.float64)
    u_boxes = np.asarray(boxes["u"], dtype=np.float64)
    a_boxes = np.asarray(boxes["a"], dtype=np.float64)
    c_boxes = np.asarray(boxes["c"], dtype=np.float64)

    if l_boxes.ndim != 2 or l_boxes.shape[0] == 0:
        return False, 1
    if not (
        np.all(np.isfinite(l_boxes))
        and np.all(np.isfinite(u_boxes))
        and np.all(np.isfinite(a_boxes))
        and np.all(np.isfinite(c_boxes))
    ):
        return False, 1

    k_total, dim = l_boxes.shape
    rng = np.random.default_rng(seed)
    n_check = min(k_total, 48)
    box_ids = rng.choice(k_total, size=n_check, replace=False)

    o_vmap = jax.jit(jax.vmap(dt.o_fn))
    n_probe = 32
    violations = 0
    for bid in box_ids:
        lo, hi = l_boxes[bid], u_boxes[bid]
        a_k, c_k = a_boxes[bid], float(c_boxes[bid])
        if np.any(lo > hi + 1e-12):
            return False, 1
        # Mix of uniform interior points, midpoint, and random corners
        u_pts = rng.uniform(lo, hi, size=(n_probe - 2, dim))
        mid = 0.5 * (lo + hi)[None, :]
        corner_mask = rng.integers(0, 2, size=(1, dim))
        corner = np.where(corner_mask == 0, lo[None, :], hi[None, :])
        pts = np.concatenate([u_pts, mid, corner], axis=0)
        o_vals = np.asarray(o_vmap(jnp.asarray(pts)), dtype=np.float64)
        ub_vals = pts @ a_k + c_k
        violations += int(np.sum(ub_vals < o_vals - 1e-10))
    return violations == 0, violations


def evaluate_split(split: str) -> dict[str, float | bool]:
    targets = _build_targets(split)
    splits_per_draw: list[float] = []
    props_per_draw: list[float] = []
    swds: list[float] = []
    gates_ok = True
    total_violations = 0

    t0 = time.perf_counter()
    for t_idx, dt in enumerate(targets):
        all_draws: list[np.ndarray] = []
        seed_means: list[float] = []
        t_splits: list[float] = []
        t_props: list[float] = []

        for s in range(N_UNBIASED_SEEDS):
            ct = CountedTarget(dt.target, max_evals=MAX_EVALS_PER_TARGET)
            res = sample_crown_os_star(
                ct,
                dt.o_fn,
                dt.i_mu,
                dt.i_sigma,
                dt.m_global,
                n_draws=N_DRAWS,
                seed=100 * t_idx + s,
            )
            draws = np.asarray(res["draws"], dtype=np.float64)
            check_no_nans(draws, name=f"{dt.target.name}_draws")
            if draws.shape != (N_DRAWS, dt.target.dim):
                raise ValueError(
                    f"{dt.target.name}: expected {(N_DRAWS, dt.target.dim)}, got {draws.shape}"
                )

            if "envelope_violations" not in res:
                gates_ok = False
                total_violations += 1
            else:
                prop_viol = int(res["envelope_violations"])
                if prop_viol != 0:
                    gates_ok = False
                    total_violations += max(prop_viol, 1)

            if s == 0:
                sound_ok, viol = _verify_envelope_soundness(dt, res, seed=900 + t_idx)
                gates_ok = gates_ok and sound_ok
                total_violations += viol

            all_draws.append(draws)
            seed_means.append(float(np.mean(draws[:, 0])))
            t_splits.append(float(res["n_splits"]) / float(N_DRAWS))
            t_props.append(float(res["n_proposals"]) / float(N_DRAWS))

        pooled = np.concatenate(all_draws, axis=0)
        swd = sliced_wasserstein_distance(pooled, dt.ref_draws, seed=t_idx)
        true_m0 = float(np.mean(dt.ref_draws[:, 0]))
        unbiased_gate = gate_t0_finite_unbiased(seed_means, true_m0, tol_sigma=3.5)
        gates_ok = gates_ok and unbiased_gate.passed and (swd <= 1.0)

        splits_per_draw.append(float(np.mean(t_splits)))
        props_per_draw.append(float(np.mean(t_props)))
        swds.append(swd)

    split_wall = time.perf_counter() - t0
    score = float(
        -np.mean(np.log1p(splits_per_draw))
        - 0.5 * np.mean(np.log1p(props_per_draw))
        - 0.05 * split_wall
    )
    return {
        "score": score,
        "mean_splits": float(np.mean(splits_per_draw)),
        "mean_props": float(np.mean(props_per_draw)),
        "mean_swd": float(np.mean(swds)),
        "violations": float(total_violations),
        "wall_sec": float(split_wall),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split("held_in"),
        "held_out": evaluate_split("held_out"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 109_crown_os_star")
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
            f"hi_splits={hi['mean_splits']:.2f} hi_props={hi['mean_props']:.2f} "
            f"hi_swd={hi['mean_swd']:.4f} hi_viol={int(hi['violations'])} "
            f"ho_splits={ho['mean_splits']:.2f} ho_props={ho['mean_props']:.2f} "
            f"ho_swd={ho['mean_swd']:.4f} ho_viol={int(ho['violations'])}"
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
