"""[IMMUTABLE] Evaluation harness for 92_lanczos_pm_mcmc (T2, MCMC Stream).

Evaluates exact Cholesky and pseudo-marginal / Stochastic Lanczos Quadrature
MCMC samplers on spatial GP hyperparameter posteriors (n_obs = 96..128).
Hard Gate: Strictly unbiased / bounded SWD & moment error vs exact GP posterior,
zero NaNs, wall <= 10s.
Metric: min_ess_per_1k_matvecs - 0.5 * swd.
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lanczos_pm_mcmc import run_chains  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_MATVECS_PER_TARGET = 400_000

N_CHAINS = 4
N_WARMUP = 150
N_SAMPLES = 250

HELD_IN_TARGETS = ["gp_spatial_96", "gp_spatial_128"]
HELD_OUT_TARGETS = ["gp_spatial_3p_112"]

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


class SpatialGPTarget:
    """Spatial GP hyperparameter posterior with metered matvec + exact Cholesky."""

    def __init__(self, name: str, max_matvecs: int = MAX_MATVECS_PER_TARGET) -> None:
        self.name = name
        self.max_matvecs = max_matvecs
        self.matvec_count = 0
        self.matvec_calls = 0
        self.exact_eval_count = 0
        self.eval_count = 0
        self._cached_theta_bytes: bytes | None = None
        self._cached_k: np.ndarray | None = None

        if name == "gp_spatial_96":
            self.n_obs, self.dim, seed_t = 96, 2, 9201
            true_theta = np.array([-0.2, 0.3, -1.1])
        elif name == "gp_spatial_128":
            self.n_obs, self.dim, seed_t = 128, 2, 9202
            true_theta = np.array([0.1, 0.2, -1.1])
        elif name == "gp_spatial_3p_112":
            self.n_obs, self.dim, seed_t = 112, 3, 9203
            true_theta = np.array([0.0, 0.25, -1.0])
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        self.coords = rng.uniform(-2.0, 2.0, size=(self.n_obs, 2))
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.sq_dist = np.sum(diff**2, axis=-1)
        self.fixed_log_noise = float(true_theta[2])

        k_true = self._kernel_matrix(true_theta[: self.dim])
        l_true = np.linalg.cholesky(k_true)
        self.y = l_true @ rng.normal(size=self.n_obs)
        self.prior_std = 1.2
        self.ref_samples = self._sample_exact_posterior(1500, seed=seed_t + 50)

    def _kernel_matrix(self, theta: np.ndarray) -> np.ndarray:
        ell = np.exp(np.clip(theta[0], -4.0, 4.0))
        sf2 = np.exp(2.0 * np.clip(theta[1], -4.0, 4.0))
        log_sn = theta[2] if self.dim == 3 else self.fixed_log_noise
        sn2 = np.exp(2.0 * np.clip(log_sn, -5.0, 2.0)) + 1e-4
        return sf2 * np.exp(-0.5 * self.sq_dist / (ell**2)) + sn2 * np.eye(self.n_obs)

    def _get_kernel(self, theta: np.ndarray) -> np.ndarray:
        t_arr = np.ascontiguousarray(theta, dtype=np.float64)
        key = t_arr.tobytes()
        if self._cached_theta_bytes != key:
            self._cached_k = self._kernel_matrix(t_arr)
            self._cached_theta_bytes = key
        return self._cached_k  # type: ignore[return-value]

    def _exact_log_post(self, theta: np.ndarray) -> float:
        lp_prior = -0.5 * float(np.sum((theta / self.prior_std) ** 2))
        k_mat = self._get_kernel(theta)
        c_fac, low = cho_factor(k_mat, lower=True, check_finite=False)
        alpha = cho_solve((c_fac, low), self.y, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac))))
        ll = -0.5 * float(self.y @ alpha) - 0.5 * logdet - 0.5 * self.n_obs * np.log(2.0 * np.pi)
        return lp_prior + ll

    def _sample_exact_posterior(self, n: int, seed: int) -> np.ndarray:
        """Exact posterior reference draws via Laplace-Student-t importance sampling."""
        rng = np.random.default_rng(seed)
        res = minimize(
            lambda x: -self._exact_log_post(x),
            np.zeros(self.dim, dtype=np.float64),
            method="BFGS",
            options={"maxiter": 60},
        )
        mu = np.asarray(res.x, dtype=np.float64)
        # Finite-difference Hessian at MAP
        eps = 1e-3
        h_mat = np.zeros((self.dim, self.dim), dtype=np.float64)
        f0 = self._exact_log_post(mu)
        for i in range(self.dim):
            ei = np.zeros(self.dim)
            ei[i] = eps
            fp = self._exact_log_post(mu + ei)
            fm = self._exact_log_post(mu - ei)
            h_mat[i, i] = -(fp - 2.0 * f0 + fm) / (eps * eps)
            for j in range(i + 1, self.dim):
                ej = np.zeros(self.dim)
                ej[j] = eps
                fpp = self._exact_log_post(mu + ei + ej)
                fpm = self._exact_log_post(mu + ei - ej)
                fmp = self._exact_log_post(mu - ei + ej)
                fmm = self._exact_log_post(mu - ei - ej)
                val = -(fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
                h_mat[i, j] = h_mat[j, i] = val
        evals, evecs = np.linalg.eigh(0.5 * (h_mat + h_mat.T))
        evals = np.maximum(evals, 0.25)
        cov = evecs @ np.diag(2.25 / evals) @ evecs.T
        chol = np.linalg.cholesky(cov)
        inv_cov = evecs @ np.diag(evals / 2.25) @ evecs.T
        _, logdet_cov = np.linalg.slogdet(cov)

        df = 5.0
        n_cand = 3000
        z = rng.normal(size=(n_cand, self.dim)) @ chol.T
        chi2 = rng.chisquare(df, size=(n_cand, 1))
        cand = mu[None, :] + z / np.sqrt(chi2 / df)

        diff = cand - mu[None, :]
        quad = np.sum((diff @ inv_cov) * diff, axis=-1)
        log_q = (
            gammaln(0.5 * (df + self.dim))
            - gammaln(0.5 * df)
            - 0.5 * self.dim * np.log(df * np.pi)
            - 0.5 * logdet_cov
            - 0.5 * (df + self.dim) * np.log1p(quad / df)
        )
        lps = np.array([self._exact_log_post(c) for c in cand])
        log_w = lps - log_q
        w = np.exp(log_w - logsumexp(log_w))
        idx = rng.choice(n_cand, size=n, replace=True, p=w)
        return cand[idx]

    def _charge_matvecs(self, m: int) -> None:
        if self.matvec_count + m > self.max_matvecs:
            raise BudgetExceededError(f"Matvec budget exceeded for '{self.name}'")
        self.matvec_count += m

    def matvec(self, theta: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Compute K(theta) @ v and charge 1 matvec per vector column."""
        v_arr = np.asarray(v, dtype=np.float64)
        n_vecs = 1 if v_arr.ndim == 1 else v_arr.shape[1]
        self._charge_matvecs(n_vecs)
        self.matvec_calls += n_vecs
        k_mat = self._get_kernel(np.asarray(theta, dtype=np.float64))
        return k_mat @ v_arr

    def log_prior(self, theta: np.ndarray) -> float:
        self.eval_count += 1
        t = np.asarray(theta, dtype=np.float64)
        return -0.5 * float(np.sum((t / self.prior_std) ** 2))

    def log_prob(self, theta: np.ndarray) -> float:
        """Exact Cholesky log-posterior (charges n_obs matvecs for O(n^3) factor)."""
        self._charge_matvecs(self.n_obs)
        self.exact_eval_count += 1
        self.eval_count += 1
        return self._exact_log_post(np.asarray(theta, dtype=np.float64))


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
    ess_per_1k: list[float] = []
    swds: list[float] = []
    matvec_totals: list[int] = []
    exact_totals: list[int] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = SpatialGPTarget(name)
        chains = run_chains(
            target,
            target.dim,
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_samples=N_SAMPLES,
            seed=9200 + idx,
        )
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.shape != (N_CHAINS, N_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_CHAINS, N_SAMPLES, target.dim)}, got {chains.shape}")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )

        gates_ok = gates_ok and gate_tunable_stability(flat)
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=1.0, max_moment_err=0.5)
        # Verify exactness (mean & variance within tolerance of exact reference) and matvec usage
        ref_std = np.std(target.ref_samples, axis=0)
        est_std = np.std(flat, axis=0)
        std_rel_err = float(np.max(np.abs(est_std - ref_std) / np.maximum(ref_std, 1e-6)))
        gates_ok = (
            gates_ok
            and (std_rel_err <= 0.35)
            and (target.matvec_calls > 0)
            and (target.exact_eval_count == 0)
        )
        matvecs = max(target.matvec_count, 1)
        ess_per_1k.append(ess / matvecs * 1000.0)
        swds.append(swd)
        matvec_totals.append(target.matvec_count)
        exact_totals.append(target.exact_eval_count)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "mean_matvecs": float(np.mean(matvec_totals)),
        "exact_calls": int(sum(exact_totals)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 92_lanczos_pm_mcmc")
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
            f"hi_ess1k={hi['mean_ess_per_1k']:.3f} hi_swd={hi['mean_swd']:.4f} hi_mv={int(hi['mean_matvecs'])} "
            f"ho_ess1k={ho['mean_ess_per_1k']:.3f} ho_swd={ho['mean_swd']:.4f} ho_mv={int(ho['mean_matvecs'])} "
            f"exact={int(hi['exact_calls']) + int(ho['exact_calls'])}"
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
