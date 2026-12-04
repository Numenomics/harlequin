"""[IMMUTABLE] Evaluation harness for 16_branchless_nested."""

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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from constrained_kernel import evolve_particles  # noqa: E402
from shared.gates import TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from shared.metrics import sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0

N_LIVE = 128
K_DELETE = 8
N_OUTER = 140
N_MCMC_STEPS = 12
MAX_LOG_Z_ERR_GATE = 1.5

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
class NestedProblem:
    name: str
    dim: int
    split: str
    log_prior_batch: Callable[[jax.Array], jax.Array]
    log_lik_batch: Callable[[jax.Array], jax.Array]
    log_z_true: float
    exact_posterior: Callable[[np.random.Generator, int], np.ndarray]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _std_normal_log_prior_batch(theta: jax.Array) -> jax.Array:
    d = theta.shape[-1]
    return -0.5 * jnp.sum(theta**2, axis=-1) - 0.5 * d * jnp.log(2.0 * jnp.pi)


def _make_gaussian_problem(
    name: str,
    dim: int,
    split: str,
    mu_np: np.ndarray,
    cov_lik_np: np.ndarray,
) -> NestedProblem:
    mu = jnp.asarray(mu_np, dtype=jnp.float64)
    inv_cov_lik = jnp.asarray(np.linalg.inv(cov_lik_np), dtype=jnp.float64)
    _, logdet_lik = np.linalg.slogdet(cov_lik_np)
    log_norm_lik = -0.5 * dim * np.log(2.0 * np.pi) - 0.5 * float(logdet_lik)

    def log_lik_batch(theta: jax.Array) -> jax.Array:
        diff = theta - mu[None, :]
        quad = jnp.sum((diff @ inv_cov_lik) * diff, axis=-1)
        return log_norm_lik - 0.5 * quad

    # Marginal Z = N(mu; 0, I + cov_lik)
    cov_marg = np.eye(dim) + cov_lik_np
    _, logdet_marg = np.linalg.slogdet(cov_marg)
    inv_marg = np.linalg.inv(cov_marg)
    log_z_true = float(
        -0.5 * dim * np.log(2.0 * np.pi)
        - 0.5 * logdet_marg
        - 0.5 * (mu_np @ inv_marg @ mu_np)
    )

    # Exact posterior: N(mu_post, cov_post)
    prec_post = np.eye(dim) + np.linalg.inv(cov_lik_np)
    cov_post = np.linalg.inv(prec_post)
    mu_post = cov_post @ (np.linalg.inv(cov_lik_np) @ mu_np)
    chol_post = np.linalg.cholesky(cov_post)

    def exact_posterior(rng: np.random.Generator, n: int) -> np.ndarray:
        return mu_post[None, :] + rng.standard_normal((n, dim)) @ chol_post.T

    return NestedProblem(
        name=name,
        dim=dim,
        split=split,
        log_prior_batch=_std_normal_log_prior_batch,
        log_lik_batch=log_lik_batch,
        log_z_true=log_z_true,
        exact_posterior=exact_posterior,
    )


def _make_gmm_problem(
    name: str,
    dim: int,
    split: str,
    centers_np: np.ndarray,
    weights_np: np.ndarray,
    sigma_lik: float,
) -> NestedProblem:
    centers = jnp.asarray(centers_np, dtype=jnp.float64)
    log_w = jnp.asarray(np.log(weights_np), dtype=jnp.float64)
    inv_var = 1.0 / (sigma_lik**2)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi * sigma_lik**2)

    def log_lik_batch(theta: jax.Array) -> jax.Array:
        # theta: (N, D), centers: (K, D) -> (N, K)
        diff = theta[:, None, :] - centers[None, :, :]
        comp = -0.5 * inv_var * jnp.sum(diff**2, axis=-1) + log_norm
        return jax.scipy.special.logsumexp(log_w[None, :] + comp, axis=-1)

    # Marginal Z_k = N(mu_k; 0, (1 + sigma_lik^2) I)
    var_marg = 1.0 + sigma_lik**2
    log_zk = (
        np.log(weights_np)
        - 0.5 * dim * np.log(2.0 * np.pi * var_marg)
        - 0.5 * np.sum(centers_np**2, axis=-1) / var_marg
    )
    log_z_true = float(logsumexp(log_zk))

    # Exact posterior is GMM with post_w proportional to Z_k, post_mu = mu_k / (1 + sigma_lik^2), post_var = sigma_lik^2 / (1 + sigma_lik^2)
    post_w = np.exp(log_zk - log_z_true)
    post_scale = 1.0 / var_marg
    post_std = np.sqrt(sigma_lik**2 / var_marg)

    def exact_posterior(rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(len(centers_np), size=n, p=post_w)
        return post_scale * centers_np[idx] + post_std * rng.standard_normal((n, dim))

    return NestedProblem(
        name=name,
        dim=dim,
        split=split,
        log_prior_batch=_std_normal_log_prior_batch,
        log_lik_batch=log_lik_batch,
        log_z_true=log_z_true,
        exact_posterior=exact_posterior,
    )


def _make_rosenbrock_4d_problem() -> NestedProblem:
    dim = 4
    sigma_b = 0.35
    scale_a = 0.7
    log_norm = -0.5 * np.log(2.0 * np.pi * sigma_b**2)

    def log_lik_batch(theta: jax.Array) -> jax.Array:
        x_even = theta[:, 0::2]
        x_odd = theta[:, 1::2]
        mean_odd = scale_a * (x_even**2 - 1.0)
        lp = -0.5 * ((x_odd - mean_odd) / sigma_b) ** 2 + log_norm
        return jnp.sum(lp, axis=-1)

    # Exact marginal Z per 2D pair via Gauss-Hermite quadrature over x_even ~ N(0, 1)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(64)
    x_even_nodes = np.sqrt(2.0) * gh_x
    w_nodes = gh_w / np.sqrt(np.pi)
    var_marg = 1.0 + sigma_b**2
    m_nodes = scale_a * (x_even_nodes**2 - 1.0)
    pair_z = np.sum(
        w_nodes
        * np.exp(-0.5 * np.log(2.0 * np.pi * var_marg) - 0.5 * (m_nodes**2) / var_marg)
    )
    log_z_true = float(2.0 * np.log(pair_z))

    def exact_posterior(rng: np.random.Generator, n: int) -> np.ndarray:
        # Rejection/importance resample from prior * likelihood analytically per pair
        n_cand = max(40000, n * 10)
        x_even = rng.standard_normal((n_cand, 2))
        m = scale_a * (x_even**2 - 1.0)
        # Marginal weight over x_odd ~ N(0, 1)
        log_w = -0.5 * (m**2) / var_marg
        log_w_pair = np.sum(log_w, axis=-1)
        w = np.exp(log_w_pair - logsumexp(log_w_pair))
        idx = rng.choice(n_cand, size=n, replace=True, p=w)
        xe = x_even[idx]
        # Exact conditional x_odd | x_even is N(m / var_marg, sigma_b^2 / var_marg)
        post_mean_odd = scale_a * (xe**2 - 1.0) / var_marg
        post_std_odd = np.sqrt(sigma_b**2 / var_marg)
        xo = post_mean_odd + post_std_odd * rng.standard_normal((n, 2))
        out = np.empty((n, 4), dtype=np.float64)
        out[:, 0::2] = xe
        out[:, 1::2] = xo
        return out

    return NestedProblem(
        name="rosenbrock_4d",
        dim=dim,
        split="held_in",
        log_prior_batch=_std_normal_log_prior_batch,
        log_lik_batch=log_lik_batch,
        log_z_true=log_z_true,
        exact_posterior=exact_posterior,
    )


def _build_problems() -> list[NestedProblem]:
    # Held-in
    p_gauss_6d = _make_gaussian_problem(
        "gauss_6d",
        6,
        "held_in",
        np.array([0.8, -0.6, 0.5, -0.4, 0.3, -0.2], dtype=np.float64),
        (0.5**2) * np.eye(6),
    )
    centers_4 = np.array(
        [[-1.8, -1.8, 0.0, 0.0], [-1.8, 1.8, 0.0, 0.0], [1.8, -1.8, 0.0, 0.0], [1.8, 1.8, 0.0, 0.0]],
        dtype=np.float64,
    )
    p_gmm4 = _make_gmm_problem(
        "gmm_4mode_4d",
        4,
        "held_in",
        centers_4,
        np.array([0.2, 0.3, 0.25, 0.25], dtype=np.float64),
        sigma_lik=0.35,
    )
    p_rosen = _make_rosenbrock_4d_problem()

    # Held-out
    rng_ho = np.random.default_rng(1600)
    q_ho, _ = np.linalg.qr(rng_ho.standard_normal((8, 8)))
    eigs_ho = np.array([0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], dtype=np.float64) ** 2
    cov_ho = q_ho @ np.diag(eigs_ho) @ q_ho.T
    p_aniso_8d = _make_gaussian_problem(
        "aniso_gauss_8d",
        8,
        "held_out",
        np.full(8, 0.45, dtype=np.float64),
        cov_ho,
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    centers_6 = np.zeros((6, 4), dtype=np.float64)
    centers_6[:, 0] = 2.0 * np.cos(angles)
    centers_6[:, 1] = 2.0 * np.sin(angles)
    p_gmm6 = _make_gmm_problem(
        "gmm_6mode_4d",
        4,
        "held_out",
        centers_6,
        np.full(6, 1.0 / 6.0, dtype=np.float64),
        sigma_lik=0.35,
    )
    return [p_gauss_6d, p_gmm4, p_rosen, p_aniso_8d, p_gmm6]


PROBLEMS = _build_problems()


def _run_nested_sampling(prob: NestedProblem, seed: int) -> dict[str, float]:
    key = jax.random.PRNGKey(seed)
    k_init, key = jax.random.split(key)
    particles = jax.random.normal(k_init, (N_LIVE, prob.dim), dtype=jnp.float64)
    log_liks = prob.log_lik_batch(particles)

    dead_points = []
    dead_log_l = []
    dead_log_dx = []

    log_x = 0.0
    for outer in range(N_OUTER):
        ll_np = np.asarray(log_liks, dtype=np.float64)
        order = np.argsort(ll_np)
        worst_idx = order[:K_DELETE]
        surv_idx = order[K_DELETE:]

        p_np = np.asarray(particles, dtype=np.float64)
        for j, idx in enumerate(worst_idx):
            log_x_next = log_x - 1.0 / float(N_LIVE)
            # Trapezoidal prior mass width
            log_dx = float(logsumexp([log_x, log_x_next]) - np.log(2.0) - np.log(N_LIVE))
            # Exact volume slice: exp(log_x) - exp(log_x_next)
            log_dx = float(log_x + np.log1p(-np.exp(-1.0 / float(N_LIVE))))
            dead_points.append(p_np[idx].copy())
            dead_log_l.append(float(ll_np[idx]))
            dead_log_dx.append(log_dx)
            log_x = log_x_next

        l_star = float(ll_np[worst_idx[-1]])
        key, k_rep, k_ev = jax.random.split(key, 3)
        rep_choices = jax.random.choice(k_rep, jnp.asarray(surv_idx), shape=(K_DELETE,), replace=True)
        particles_rep = particles.at[jnp.asarray(worst_idx)].set(particles[rep_choices])
        log_liks_rep = log_liks.at[jnp.asarray(worst_idx)].set(log_liks[rep_choices])

        # Adaptive step scale heuristic passed to kernel
        step_scale = jnp.asarray(0.5 * np.exp(log_x / prob.dim), dtype=jnp.float64)
        step_scale = jnp.clip(step_scale, 0.05, 1.0)

        new_particles, new_log_liks = evolve_particles(
            particles_rep,
            log_liks_rep,
            prob.log_prior_batch,
            prob.log_lik_batch,
            jnp.asarray(l_star, dtype=jnp.float64),
            step_scale,
            N_MCMC_STEPS,
            k_ev,
        )
        new_p_np = np.asarray(new_particles, dtype=np.float64)
        new_ll_np = np.asarray(new_log_liks, dtype=np.float64)
        if new_p_np.shape != (N_LIVE, prob.dim):
            raise ValueError(f"Expected shape {(N_LIVE, prob.dim)}, got {new_p_np.shape}")
        check_no_nans(new_p_np, name=f"{prob.name}_particles")
        check_no_nans(new_ll_np, name=f"{prob.name}_log_liks")

        # Verify true likelihood contour invariance
        true_ll = np.asarray(prob.log_lik_batch(new_particles), dtype=np.float64)
        if np.any(true_ll <= l_star - 1e-12):
            n_viol = int(np.sum(true_ll <= l_star - 1e-12))
            raise ValueError(
                f"Contour violation on {prob.name} iter {outer}: {n_viol} particles <= L_star"
            )

        particles = new_particles
        log_liks = prob.log_lik_batch(new_particles)

    # Add remaining live points
    p_np = np.asarray(particles, dtype=np.float64)
    ll_np = np.asarray(log_liks, dtype=np.float64)
    log_dx_rem = log_x - np.log(float(N_LIVE))
    for i in range(N_LIVE):
        dead_points.append(p_np[i].copy())
        dead_log_l.append(float(ll_np[i]))
        dead_log_dx.append(float(log_dx_rem))

    log_w = np.asarray(dead_log_l) + np.asarray(dead_log_dx)
    log_z_hat = float(logsumexp(log_w))
    log_z_err = abs(log_z_hat - prob.log_z_true)

    # Posterior resampling for SWD
    w = np.exp(log_w - log_z_hat)
    w /= np.sum(w)
    rng = np.random.default_rng(seed)
    pts_arr = np.asarray(dead_points, dtype=np.float64)
    post_idx = rng.choice(len(pts_arr), size=2000, replace=True, p=w)
    post_samples = pts_arr[post_idx]
    ref_samples = prob.exact_posterior(np.random.default_rng(seed + 999), 4000)

    swd = sliced_wasserstein_distance(post_samples, ref_samples, n_projections=128, seed=42)
    return {"log_z_err": log_z_err, "swd": swd, "log_z_hat": log_z_hat}


def _evaluate_split(split: str, base_seed: int) -> dict[str, float]:
    probs = [p for p in PROBLEMS if p.split == split]
    metrics = [_run_nested_sampling(p, base_seed + i * 37) for i, p in enumerate(probs)]
    mean_err = float(np.mean([m["log_z_err"] for m in metrics]))
    mean_swd = float(np.mean([m["swd"] for m in metrics]))
    if mean_err > MAX_LOG_Z_ERR_GATE:
        raise ValueError(
            f"{split} mean |log_Z_hat - log_Z_true| = {mean_err:.4f} > {MAX_LOG_Z_ERR_GATE:.2f}"
        )
    return {
        "score": -(mean_err + mean_swd),
        "log_z_err": mean_err,
        "swd": mean_swd,
    }


def run_experiment() -> dict[str, dict[str, float]]:
    hi = _evaluate_split("held_in", base_seed=1600)
    ho = _evaluate_split("held_out", base_seed=2600)
    return {"held_in": hi, "held_out": ho}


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 16_branchless_nested")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi = res["held_in"]
        ho = res["held_out"]
        gate_pass = wall <= MAX_WALL_SEC
        summary = (
            f"hi_z_err={hi['log_z_err']:.4f} hi_swd={hi['swd']:.4f} "
            f"ho_z_err={ho['log_z_err']:.4f} ho_swd={ho['swd']:.4f}"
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
        tag = "PASS" if gate_pass else "GATE FAIL (wall)"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} "
            f"held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    except Exception as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("error", "nan", "nan", False, wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
