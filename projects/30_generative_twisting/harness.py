"""[IMMUTABLE] Harness for Project 30: Generative Twisting / Twisted SMC (T2).

Evaluates 32-particle Diffusion Posterior Sampling (DPS) / Twisted SMC
conditioned on an analytical Gaussian-mixture pretrained prior and linear
Gaussian observations. Enforces strictly 32 particles, normalized weights,
zero NaNs, and bounded SWD / moment error vs the exact analytical posterior.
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
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance

from twister import run_twisted_smc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
N_PARTICLES = 32
N_SEEDS = 3

HELD_IN_TARGETS = ["gmm_linear_6d"]
HELD_OUT_TARGETS = ["gmm_linear_10d"]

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


class TwistedGMMTarget:
    """Pretrained GMM prior + linear Gaussian observation with exact GMM posterior."""

    def __init__(self, name: str) -> None:
        self.name = name
        if name == "gmm_linear_6d":
            self.dim = 6
            self.obs_dim = 3
            n_comp = 4
            seed = 3001
        elif name == "gmm_linear_10d":
            self.dim = 10
            self.obs_dim = 5
            n_comp = 6
            seed = 3002
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed)
        self.prior_weights = np.full(n_comp, 1.0 / n_comp)
        self.prior_means = rng.uniform(-1.5, 1.5, size=(n_comp, self.dim))
        self.prior_stds = np.full(n_comp, 0.7)

        self.A = rng.normal(0.0, 1.0 / np.sqrt(self.dim), size=(self.obs_dim, self.dim))
        self.sigma_y = 0.35
        x_true = self.prior_means[0] + rng.normal(0.0, self.prior_stds[0], size=self.dim)
        self.y = self.A @ x_true + rng.normal(0.0, self.sigma_y, size=self.obs_dim)

        # Exact analytical GMM posterior
        self._compute_exact_posterior()

    def _compute_exact_posterior(self) -> None:
        n_comp = len(self.prior_weights)
        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        ata = self.A.T @ self.A
        aty = self.A.T @ self.y

        post_means = []
        post_covs = []
        log_z_k = []
        for k in range(n_comp):
            s2 = self.prior_stds[k] ** 2
            inv_s2 = 1.0 / s2
            prec_k = ata * inv_sy2 + np.eye(self.dim) * inv_s2
            cov_k = np.linalg.inv(prec_k)
            mu_0 = self.prior_means[k]
            mu_k = cov_k @ (aty * inv_sy2 + mu_0 * inv_s2)

            # Marginal likelihood N(y; A mu_0, sigma_y^2 I + s2 A A^T)
            cov_y = (self.sigma_y ** 2) * np.eye(self.obs_dim) + s2 * (self.A @ self.A.T)
            diff_y = self.y - self.A @ mu_0
            sign, logdet = np.linalg.slogdet(cov_y)
            assert sign > 0
            ll_k = -0.5 * (self.obs_dim * np.log(2.0 * np.pi) + logdet + float(diff_y @ np.linalg.solve(cov_y, diff_y)))
            log_z_k.append(np.log(self.prior_weights[k]) + ll_k)
            post_means.append(mu_k)
            post_covs.append(cov_k)

        log_z_arr = np.asarray(log_z_k)
        self.post_weights = np.exp(log_z_arr - logsumexp(log_z_arr))
        self.post_means = np.stack(post_means, axis=0)
        self.post_covs = np.stack(post_covs, axis=0)

    def prior_score_and_tweedie(self, x_t: np.ndarray, alpha_t: float, sigma_t: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact score nabla_{x_t} log p_t(x_t) and Tweedie denoiser E[x_0 | x_t]."""
        x_t = np.asarray(x_t, dtype=np.float64)
        means_t = alpha_t * self.prior_means  # (K, D)
        vars_t = (alpha_t ** 2) * (self.prior_stds ** 2) + (sigma_t ** 2)  # (K,)
        diff = x_t[:, None, :] - means_t[None, :, :]  # (B, K, D)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * vars_t)
        comp_lp = -0.5 * np.sum((diff ** 2) / vars_t[None, :, None], axis=-1) + log_norm[None, :] + np.log(self.prior_weights)[None, :]
        lse = logsumexp(comp_lp, axis=-1, keepdims=True)
        resp = np.exp(comp_lp - lse)
        score = np.sum(resp[:, :, None] * (-diff / vars_t[None, :, None]), axis=1)
        x0_hat = (x_t + (sigma_t ** 2) * score) / max(alpha_t, 1e-6)
        return score, x0_hat

    def log_prior(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        diff = x[:, None, :] - self.prior_means[None, :, :]
        vars_0 = self.prior_stds ** 2
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * vars_0)
        comp_lp = -0.5 * np.sum((diff ** 2) / vars_0[None, :, None], axis=-1) + log_norm[None, :] + np.log(self.prior_weights)[None, :]
        return logsumexp(comp_lp, axis=-1)

    def log_likelihood(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        resid = x @ self.A.T - self.y[None, :]
        return -0.5 / (self.sigma_y ** 2) * np.sum(resid ** 2, axis=-1)

    def log_likelihood_and_grad(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        resid = x @ self.A.T - self.y[None, :]
        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        ll = -0.5 * inv_sy2 * np.sum(resid ** 2, axis=-1)
        grad = -inv_sy2 * (resid @ self.A)
        return ll, grad

    def sample_posterior_reference(self, n_samples: int = 1024, seed: int = 9930) -> np.ndarray:
        rng = np.random.default_rng(seed)
        comps = rng.choice(len(self.post_weights), size=n_samples, p=self.post_weights)
        out = np.empty((n_samples, self.dim), dtype=np.float64)
        for k in range(len(self.post_weights)):
            mask = comps == k
            cnt = int(np.sum(mask))
            if cnt > 0:
                out[mask] = rng.multivariate_normal(self.post_means[k], self.post_covs[k], size=cnt)
        return out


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
    scores, ess_ratios, swds = [], [], []
    all_ok = True
    for t_idx, name in enumerate(target_names):
        target = TwistedGMMTarget(name)
        ref = target.sample_posterior_reference(1024, seed=9930 + t_idx)
        for s in range(N_SEEDS):
            particles, log_weights = run_twisted_smc(target, target.dim, n_particles=N_PARTICLES, seed=3000 + 10 * t_idx + s)
            particles = np.asarray(particles, dtype=np.float64)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_weights, name=f"{name}_log_weights")
            if particles.shape != (N_PARTICLES, target.dim):
                raise ValueError(f"Expected strictly ({N_PARTICLES}, {target.dim}) particles, got {particles.shape}")

            lw_norm = log_weights - logsumexp(log_weights)
            w = np.exp(lw_norm)
            check_normalized_weights(w)

            ess_r = is_ess(lw_norm) / float(N_PARTICLES)
            rng = np.random.default_rng(700 + s)
            idx = rng.choice(N_PARTICLES, size=512, replace=True, p=w)
            swd = sliced_wasserstein_distance(particles[idx], ref, seed=30 + s)
            mom_err = float(np.linalg.norm(np.mean(particles[idx], axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

            ok = gate_asymptotic_exact(swd, mom_err, max_swd=2.0, max_moment_err=2.0)
            all_ok = all_ok and ok
            scores.append(ess_r - 0.5 * swd)
            ess_ratios.append(ess_r)
            swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generative Twisting / SMC Harness")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_swd={ho['mean_swd']:.3f}"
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
