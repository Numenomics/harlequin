"""Comprehensive CPU benchmark & verification harness for Track C (Numenomics/harlequin#85).

Follows ONTOLOGY.md (mcmc_stream, Tier T2 for Variant 1B / RGO exact, Tier T3 for
Variant 1A unadjusted), templates/harness_mcmc_stream.py, and shared/gates.py
(CountedTarget, gate_asymptotic_exact, gate_tunable_stability, check_no_nans).

Experiments executed:
  1. Harlequin Standard Gate Check (CountedTarget on shared/targets.py + smooth targets)
  2. Exact Pathwise Seed-Covariance Reduction (zero-bias moments, W2, KS, variance reduction,
     and multi-probe Picard ablation on quadratic, quartic, and Rosenbrock potentials)
  3. Target Invariance & Exactness Checks (Variant 1B Gauss-Legendre & Lobatto IIIA-IIIB,
     and Variant 1A + Recursive Variance-Halving RGO De-Smoothing)
  4. Recursive Variance-Halving RGO vs Direct Rejection RGO vs Short MH-HMC Cleanup (d=32, 128)
  5. Head-to-Head Scaling Benchmark on Preconditioned Smooth Targets
     (kappa in {1, 2, 5, 10}, d in {32, 128, 512}; Correlated Gaussian + Rotated Quartic)
  6. Expensive Realistic Oracle Parallel Wall-Clock Benchmark (0.5ms-2.0ms via ThreadPoolExecutor)
  7. Mandatory Negative Controls:
     - NC1: Ill-conditioned unpreconditioned crossover (kappa in {100, 1000})
     - NC2: Non-smooth / funnel / heavy-tail (Neal's funnel d=10, Student-t_3 & student_t_10d)
     - NC3: Cheap low-d baseline (d=10) oracle-latency break-even sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import ks_2samp, wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(PROJECT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import shared  # noqa: F401
from shared.gates import (
    CountedTarget,
    check_no_nans,
    gate_asymptotic_exact,
    gate_tunable_stability,
)
from shared.metrics import min_ess, sliced_wasserstein_distance
from shared.targets import get_target

from method import (
    OracleAdapter,
    m_probe_smoothed_grad,
    moment_z_scores,
    rgo_desmooth_direct_rejection,
    rgo_desmooth_hmc_cleanup,
    rgo_desmooth_variance_halving,
    run_leapfrog_hmc,
    run_nuts,
    run_picard_collocation_1b,
    run_picard_hmc_1a,
    split_rhat,
)

RESULTS_FILE = PROJECT_DIR / "results.tsv"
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


def safe_min_ess(chains: np.ndarray) -> float:
    """Wrapper around shared.metrics.min_ess that returns 0.0 for stuck/constant chains."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    flat = arr.reshape(-1, arr.shape[-1])
    if not np.all(np.isfinite(flat)) or float(np.min(np.var(flat, axis=0))) < 1e-12:
        return 0.0
    return float(min_ess(arr))


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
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


# ---------------------------------------------------------------------------
# Synthetic Analytical Targets with Exact Ground Truth
# ---------------------------------------------------------------------------


@dataclass
class SyntheticTarget:
    name: str
    dim: int
    kappa: float
    L: float
    mu: float
    true_mean: np.ndarray
    true_var: np.ndarray
    vg_fn: Any
    batch_vg_fn: Any
    sample_ref: Any


def make_correlated_gaussian(d: int, kappa: float, seed: int = 0) -> SyntheticTarget:
    """Rotated anisotropic Gaussian with precision eigenvalues in [1/kappa, 1.0] (L=1, mu=1/kappa)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lam = np.geomspace(1.0 / kappa, 1.0, d)
    P = (Q * lam[None, :]) @ Q.T
    cov = (Q * (1.0 / lam)[None, :]) @ Q.T
    true_mean = np.zeros(d, dtype=np.float64)
    true_var = np.diag(cov).copy()
    std_z = np.sqrt(1.0 / lam)

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        Px = P @ x
        return 0.5 * float(np.dot(x, Px)), Px

    def batch_vg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        PX = X @ P.T
        vs = 0.5 * np.sum(X * PX, axis=-1)
        return vs, PX

    def sample_ref(n: int, s: int = 999) -> np.ndarray:
        r = np.random.default_rng(s)
        z = r.standard_normal((n, d)) * std_z[None, :]
        return z @ Q.T

    return SyntheticTarget(
        name=f"corr_gauss_d{d}_k{kappa:g}",
        dim=d,
        kappa=float(kappa),
        L=1.0,
        mu=1.0 / float(kappa),
        true_mean=true_mean,
        true_var=true_var,
        vg_fn=vg,
        batch_vg_fn=batch_vg,
        sample_ref=sample_ref,
    )


def _exact_1d_quartic_stats(lam: float, alpha: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact 1D variance and CDF table for p(z) propto exp(-0.5 lam z^2 - 0.25 alpha z^4)."""
    # Integrate on [-R, R] with fine grid
    R = min(20.0, max(8.0, 6.0 / math.sqrt(max(lam, 1e-4))))
    grid = np.linspace(-R, R, 4001)
    log_p = -0.5 * lam * (grid**2) - 0.25 * alpha * (grid**4)
    log_p -= np.max(log_p)
    p = np.exp(log_p)
    dx = grid[1] - grid[0]
    Z = float(np.trapezoid(p, grid))
    p /= Z
    var = float(np.trapezoid((grid**2) * p, grid))
    cdf = np.cumsum(0.5 * (p[:-1] + p[1:]) * dx)
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    return var, grid, cdf


def make_rotated_quartic(
    d: int, kappa: float, alpha: float = 0.08, seed: int = 1
) -> SyntheticTarget:
    """Densely rotated strongly log-concave quartic target V(x) = sum_i (lam_i z_i^2/2 + alpha z_i^4/4)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lam = np.geomspace(1.0 / kappa, 1.0, d)

    # Exact 1D marginals along eigenbasis
    z_vars = np.empty(d, dtype=np.float64)
    cdfs = []
    grids = []
    for i in range(d):
        v_i, g_i, c_i = _exact_1d_quartic_stats(float(lam[i]), alpha)
        z_vars[i] = v_i
        grids.append(g_i)
        cdfs.append(c_i)

    cov = (Q * z_vars[None, :]) @ Q.T
    true_mean = np.zeros(d, dtype=np.float64)
    true_var = np.diag(cov).copy()

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        z = Q.T @ x
        z2 = z * z
        v = float(np.sum(0.5 * lam * z2 + 0.25 * alpha * z2 * z2))
        gz = lam * z + alpha * z * z2
        return v, Q @ gz

    def batch_vg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = X @ Q
        Z2 = Z * Z
        vs = np.sum(0.5 * lam[None, :] * Z2 + 0.25 * alpha * Z2 * Z2, axis=-1)
        GZ = lam[None, :] * Z + alpha * Z * Z2
        return vs, GZ @ Q.T

    def sample_ref(n: int, s: int = 999) -> np.ndarray:
        r = np.random.default_rng(s)
        U = r.uniform(0.0, 1.0, size=(n, d))
        Z = np.empty((n, d), dtype=np.float64)
        for i in range(d):
            Z[:, i] = np.interp(U[:, i], cdfs[i], grids[i])
        return Z @ Q.T

    return SyntheticTarget(
        name=f"rot_quartic_d{d}_k{kappa:g}",
        dim=d,
        kappa=float(kappa),
        L=1.0 + 3.0 * alpha,  # typical local curvature near mode
        mu=1.0 / float(kappa),
        true_mean=true_mean,
        true_var=true_var,
        vg_fn=vg,
        batch_vg_fn=batch_vg,
        sample_ref=sample_ref,
    )


def make_student_t3_target(d: int = 10) -> SyntheticTarget:
    """Multivariate Student-t with nu=3 degrees of freedom (heavy tails, finite variance = 3 * Sigma)."""
    nu = 3.0
    rho = 0.4
    idx = np.arange(d)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    inv_cov = np.linalg.inv(cov)
    chol = np.linalg.cholesky(cov)
    true_var = np.diag(cov) * (nu / (nu - 2.0))

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        ix = inv_cov @ x
        quad = float(np.dot(x, ix))
        v = 0.5 * (nu + d) * math.log1p(quad / nu)
        g = ((nu + d) / (nu + quad)) * ix
        return v, g

    def batch_vg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        IX = X @ inv_cov.T
        quad = np.sum(X * IX, axis=-1)
        vs = 0.5 * (nu + d) * np.log1p(quad / nu)
        gs = ((nu + d) / (nu + quad))[:, None] * IX
        return vs, gs

    def sample_ref(n: int, s: int = 999) -> np.ndarray:
        r = np.random.default_rng(s)
        z = r.standard_normal((n, d)) @ chol.T
        u = r.chisquare(nu, size=(n, 1))
        return z / np.sqrt(u / nu)

    return SyntheticTarget(
        name=f"student_t3_d{d}",
        dim=d,
        kappa=4.0,
        L=2.0,
        mu=0.1,
        true_mean=np.zeros(d),
        true_var=true_var,
        vg_fn=vg,
        batch_vg_fn=batch_vg,
        sample_ref=sample_ref,
    )


# ---------------------------------------------------------------------------
# Experiment 1: Exact Pathwise Seed-Covariance Reduction Verification
# ---------------------------------------------------------------------------


def run_exp_seed_covariance_reduction() -> dict[str, Any]:
    print("\n=== Experiment 1: Exact Pathwise Seed-Covariance Reduction ===")
    rng = np.random.default_rng(2026)
    d = 6
    r = 0.6
    n_mc = 4000
    x_true = np.array([0.8, -0.6, 0.5, -0.4, 0.7, -0.3], dtype=np.float64)

    potentials = {}
    A_diag = np.linspace(0.6, 2.0, d)
    potentials["quadratic"] = lambda x: (0.5 * float(x @ (A_diag * x)), A_diag * x)
    potentials["quartic"] = lambda x: (
        0.5 * float(np.sum(x**2)) + 0.25 * float(np.sum(x**4)),
        x + x**3,
    )

    def _rosen(x: np.ndarray) -> tuple[float, np.ndarray]:
        b = 5.0
        x0, x1 = x[0::2], x[1::2]
        v = 0.5 * float(np.sum((x0 - 1.0) ** 2 + b * (x1 - x0**2) ** 2))
        g = np.empty_like(x)
        g[0::2] = (x0 - 1.0) - 2.0 * b * x0 * (x1 - x0**2)
        g[1::2] = b * (x1 - x0**2)
        return v, g

    potentials["rosenbrock"] = _rosen

    rows = []
    for pname, vg in potentials.items():
        for m in (2, 4):
            n = r / (2.0 * math.sqrt(m))  # exact boundary n = r / (2 D_s)
            oracle = OracleAdapter(dim=d, vg_fn=vg)
            exact_q = np.empty((n_mc, d))
            down_q = np.empty((n_mc, d))
            naive_q = np.empty((n_mc, d))
            for i in range(n_mc):
                exact_q[i] = m_probe_smoothed_grad(oracle, x_true, r, m, rng, 0.0, False)
                down_q[i] = m_probe_smoothed_grad(
                    oracle, x_true + n * rng.standard_normal(d), r, m, rng, n, True
                )
                naive_q[i] = m_probe_smoothed_grad(
                    oracle, x_true + n * rng.standard_normal(d), r, m, rng, n, False
                )

            se_m = np.sqrt(np.var(exact_q, axis=0, ddof=1) / n_mc + np.var(down_q, axis=0, ddof=1) / n_mc)
            z_mean_down = float(np.max(np.abs(np.mean(down_q, axis=0) - np.mean(exact_q, axis=0)) / se_m))
            se_n = np.sqrt(np.var(exact_q, axis=0, ddof=1) / n_mc + np.var(naive_q, axis=0, ddof=1) / n_mc)
            z_mean_naive = float(np.max(np.abs(np.mean(naive_q, axis=0) - np.mean(exact_q, axis=0)) / se_n))

            ks_down_min_p = min(float(ks_2samp(exact_q[:, j], down_q[:, j]).pvalue) for j in range(d))
            ks_naive_min_p = min(float(ks_2samp(exact_q[:, j], naive_q[:, j]).pvalue) for j in range(d))
            w2_down = float(np.mean([wasserstein_distance(exact_q[:, j], down_q[:, j]) for j in range(d)]))
            w2_naive = float(np.mean([wasserstein_distance(exact_q[:, j], naive_q[:, j]) for j in range(d)]))

            var_exact = float(np.sum(np.var(exact_q, axis=0, ddof=1)))
            var_down = float(np.sum(np.var(down_q, axis=0, ddof=1)))
            var_naive = float(np.sum(np.var(naive_q, axis=0, ddof=1)))
            var_red_pct = 100.0 * (1.0 - var_down / var_naive)

            row = {
                "potential": pname,
                "m": m,
                "n": n,
                "z_mean_down": round(z_mean_down, 3),
                "z_mean_naive": round(z_mean_naive, 3),
                "ks_min_p_down": round(ks_down_min_p, 4),
                "ks_min_p_naive": round(ks_naive_min_p, 6),
                "w1_down": round(w2_down, 5),
                "w1_naive": round(w2_naive, 5),
                "var_ratio_down_vs_exact": round(var_down / var_exact, 4),
                "var_ratio_naive_vs_exact": round(var_naive / var_exact, 4),
                "var_reduction_pct": round(var_red_pct, 2),
            }
            rows.append(row)
            print(
                f"  {pname:10s} m={m} | z_mean(down={z_mean_down:.2f}, naive={z_mean_naive:.2f}) | "
                f"KS_min_p(down={ks_down_min_p:.3f}, naive={ks_naive_min_p:.4g}) | "
                f"var/exact(down={var_down/var_exact:.3f}, naive={var_naive/var_exact:.3f}) | "
                f"var_red={var_red_pct:.1f}%"
            )

    # Multi-probe Picard ablation on rotated quartic d=16, kappa=4
    tgt = make_rotated_quartic(16, kappa=4.0, alpha=0.08, seed=10)
    ref = tgt.sample_ref(2000, s=11)
    ablation = []
    for m in (2, 4):
        for use_down in (False, True):
            oracle = OracleAdapter(dim=tgt.dim, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
            # Evaluate Variant 1A with smoothing eta=0.16 (r=0.4) and center_noise_std=0.08 (for downdate ablation)
            res = run_picard_hmc_1a(
                oracle,
                x0=rng.standard_normal((2, tgt.dim)),
                n_steps=400,
                burn_in=100,
                h=0.5,
                eta=0.16,
                J=6,
                prox_steps=1,
                m_probes=m,
                use_seed_downdate=use_down,
                center_noise_std=0.4 / (2.0 * math.sqrt(m)) if use_down else 0.0,
                seed=77,
            )
            ess = safe_min_ess(res.chains)
            swd = sliced_wasserstein_distance(res.chains.reshape(-1, tgt.dim), ref)
            ablation.append({
                "m": m,
                "use_downdate": use_down,
                "ess": round(ess, 1),
                "evals_per_ess": round(res.grad_evals / max(ess, 1e-6), 1),
                "swd": round(swd, 4),
            })
            print(
                f"  Picard-1A m={m} downdate={str(use_down):5s} | ESS={ess:.1f}, "
                f"evals/ESS={res.grad_evals/max(ess,1e-6):.1f}, SWD={swd:.4f}"
            )
    return {"exact_absorption": rows, "picard_multiprobe_ablation": ablation}


# ---------------------------------------------------------------------------
# Experiment 2: Target Invariance & Exactness Suite
# ---------------------------------------------------------------------------


def run_exp_target_invariance() -> dict[str, Any]:
    print("\n=== Experiment 2: Target Invariance & Exactness (d=16, kappa=4) ===")
    results: dict[str, Any] = {}
    for tgt in (
        make_correlated_gaussian(16, kappa=4.0, seed=21),
        make_rotated_quartic(16, kappa=4.0, alpha=0.08, seed=22),
    ):
        ref = tgt.sample_ref(4000, s=100)
        rng = np.random.default_rng(30)
        x0 = rng.standard_normal((4, tgt.dim))
        rows = []

        # Variant 1B: Gauss-Legendre J=3 & J=5, Lobatto IIIA-IIIB J=3 & J=5
        for scheme, J, h, n_macro, max_sw in [
            ("gauss_legendre", 3, 0.9, 2, 8),
            ("gauss_legendre", 5, 1.3, 2, 8),
            ("lobatto_iiia_iiib", 3, 0.9, 2, 8),
            ("lobatto_iiia_iiib", 5, 1.3, 2, 8),
        ]:
            oracle = OracleAdapter(dim=tgt.dim, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
            res = run_picard_collocation_1b(
                oracle,
                x0=x0,
                n_steps=600,
                burn_in=150,
                h=h,
                n_macro_steps=n_macro,
                scheme=scheme,  # type: ignore[arg-type]
                J=J,
                max_sweeps=max_sw,
                tol=1e-8,
                rev_tol=1e-6,
                jitter=0.15,
                check_reversibility=True,
                seed=42,
            )
            rhat = split_rhat(res.chains)
            ess = safe_min_ess(res.chains)
            z_m, z_v = moment_z_scores(res.chains, tgt.true_mean, tgt.true_var)
            swd = sliced_wasserstein_distance(res.chains.reshape(-1, tgt.dim), ref)
            row = {
                "method": f"1B_{scheme}_J{J}",
                "rhat": round(rhat, 4),
                "z_mean": round(z_m, 3),
                "z_var": round(z_v, 3),
                "swd": round(swd, 4),
                "accept": round(res.accept_rate, 4),
                "fwd_fail": round(res.fwd_fail_rate, 4),
                "rev_fail": round(res.rev_fail_rate, 4),
                "ess": round(ess, 1),
            }
            rows.append(row)
            print(
                f"  [{tgt.name}] {row['method']:25s} | Rhat={rhat:.4f} |z_m|={z_m:.2f} "
                f"|z_v|={z_v:.2f} SWD={swd:.4f} acc={res.accept_rate:.3f}"
            )

        # Variant 1A alone (0-step vs 1-step vs 3-step prox) + Variant 1A + RGO de-smoothing
        for prox_steps in (0, 1, 3):
            oracle = OracleAdapter(dim=tgt.dim, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
            res_1a = run_picard_hmc_1a(
                oracle,
                x0=x0,
                n_steps=600,
                burn_in=150,
                h=0.55,
                eta=0.12,
                J=6,
                prox_steps=prox_steps,
                seed=42,
            )
            rhat = split_rhat(res_1a.chains)
            z_m, z_v = moment_z_scores(res_1a.chains, tgt.true_mean, tgt.true_var)
            swd = sliced_wasserstein_distance(res_1a.chains.reshape(-1, tgt.dim), ref)
            emp_var = float(np.mean(np.var(res_1a.chains.reshape(-1, tgt.dim), axis=0, ddof=1)))
            true_var_mean = float(np.mean(tgt.true_var))
            row = {
                "method": f"1A_J6_eta0.12_prox{prox_steps}",
                "rhat": round(rhat, 4),
                "z_mean": round(z_m, 3),
                "z_var": round(z_v, 3),
                "swd": round(swd, 4),
                "var_bias_pct": round(100.0 * (emp_var - true_var_mean) / true_var_mean, 2),
            }
            rows.append(row)
            print(
                f"  [{tgt.name}] {row['method']:25s} | Rhat={rhat:.4f} |z_m|={z_m:.2f} "
                f"|z_v|={z_v:.2f} SWD={swd:.4f} var_bias={row['var_bias_pct']:+.1f}%"
            )

            # De-smooth thinned 1A draws with prox_steps=1 using Variance-Halving RGO
            if prox_steps == 1:
                y_thinned = res_1a.chains[:, ::6, :].reshape(-1, tgt.dim)  # 400 draws
                o_rgo = OracleAdapter(dim=tgt.dim, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
                res_rgo = rgo_desmooth_variance_halving(
                    o_rgo,
                    y_samples=y_thinned,
                    a0=0.12,
                    a_base=0.03,
                    L_est=tgt.L,
                    mu_lb=tgt.mu,
                    steps_per_level=5,
                    J=4,
                    prox_steps=1,
                    base_sampler="rejection",
                    seed=99,
                )
                rgo_chains = res_rgo.samples.reshape(4, -1, tgt.dim)
                rhat_r = split_rhat(rgo_chains)
                z_mr, z_vr = moment_z_scores(rgo_chains, tgt.true_mean, tgt.true_var)
                swd_r = sliced_wasserstein_distance(res_rgo.samples, ref)
                emp_var_r = float(np.mean(np.var(res_rgo.samples, axis=0, ddof=1)))
                row_r = {
                    "method": "1A_prox1_+_RGO_desmooth",
                    "rhat": round(rhat_r, 4),
                    "z_mean": round(z_mr, 3),
                    "z_var": round(z_vr, 3),
                    "swd": round(swd_r, 4),
                    "var_bias_pct": round(100.0 * (emp_var_r - true_var_mean) / true_var_mean, 2),
                    "rgo_evals_per_draw": round(res_rgo.grad_evals / len(y_thinned), 1),
                }
                rows.append(row_r)
                print(
                    f"  [{tgt.name}] {row_r['method']:25s} | Rhat={rhat_r:.4f} |z_m|={z_mr:.2f} "
                    f"|z_v|={z_vr:.2f} SWD={swd_r:.4f} var_bias={row_r['var_bias_pct']:+.1f}% "
                    f"(+{row_r['rgo_evals_per_draw']:.0f} evals/draw)"
                )

        results[tgt.name] = rows
    return results


# ---------------------------------------------------------------------------
# Experiment 3: Recursive Variance-Halving RGO Benchmark (d in {32, 128})
# ---------------------------------------------------------------------------


def run_exp_rgo_desmoothing() -> list[dict[str, Any]]:
    print("\n=== Experiment 3: Variance-Halving RGO vs Direct Rejection vs MH-HMC Cleanup ===")
    rows = []
    rng = np.random.default_rng(55)
    for d in (32, 128):
        tgt = make_correlated_gaussian(d, kappa=5.0, seed=40 + d)
        ref = tgt.sample_ref(2000, s=200 + d)
        a0 = 0.25
        n_draws = 120
        X_exact = tgt.sample_ref(n_draws, s=300 + d)
        Y_smooth = X_exact + math.sqrt(a0) * rng.standard_normal((n_draws, d))
        true_v = float(np.mean(tgt.true_var))
        smooth_v = float(np.mean(np.var(Y_smooth, axis=0, ddof=1)))
        swd_smooth = sliced_wasserstein_distance(Y_smooth, ref)
        print(
            f"  d={d} input Y~pi*N(0,{a0}I): mean_var={smooth_v:.3f} (true={true_v:.3f}, "
            f"bias={100*(smooth_v-true_v)/true_v:+.1f}%), SWD={swd_smooth:.4f}"
        )

        # 1. Recursive Variance-Halving RGO (rejection base: a_base ~ 1/(L*d))
        a_base_rej = min(a0 * 0.5, 1.5 / (max(tgt.L - tgt.mu, 0.1) * d))
        o1 = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_vh = rgo_desmooth_variance_halving(
            o1,
            Y_smooth,
            a0=a0,
            a_base=a_base_rej,
            L_est=tgt.L,
            mu_lb=tgt.mu,
            steps_per_level=5,
            J=4,
            prox_steps=1,
            base_sampler="rejection",
            max_rejection_proposals=200,
            seed=1,
        )

        # 2. Recursive Variance-Halving RGO (MH-RGO base: shallower recursion a_base=a0/4)
        o2 = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_vh_mh = rgo_desmooth_variance_halving(
            o2,
            Y_smooth,
            a0=a0,
            a_base=a0 / 4.0,
            L_est=tgt.L,
            mu_lb=tgt.mu,
            steps_per_level=5,
            J=4,
            prox_steps=1,
            base_sampler="mh_rgo",
            seed=2,
        )

        # 3. Direct RGO Rejection at a0
        o3 = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_dir = rgo_desmooth_direct_rejection(
            o3,
            Y_smooth,
            a0=a0,
            L_est=tgt.L,
            mu_lb=tgt.mu,
            max_proposals=200,
            seed=3,
        )

        # 4. Short exact MH-HMC cleanup targeting RGO pi_{a0, Y} (properly tuned to ~80-90% acc)
        o4 = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_hmc = rgo_desmooth_hmc_cleanup(
            o4,
            Y_smooth,
            a0=a0,
            n_hmc_steps=6,
            step_size=1.0 * (d ** -0.25) / math.sqrt(tgt.L + 1.0 / a0),
            n_leapfrog=4,
            target_rgo=True,
            seed=4,
        )

        for label, res in [
            ("VH-RGO (rejection base)", r_vh),
            ("VH-RGO (MH-RGO base)", r_vh_mh),
            ("Direct RGO Rejection", r_dir),
            ("Short MH-HMC (RGO)", r_hmc),
        ]:
            emp_v = float(np.mean(np.var(res.samples, axis=0, ddof=1)))
            vbias = 100.0 * (emp_v - true_v) / true_v
            swd = sliced_wasserstein_distance(res.samples, ref)
            row = {
                "d": d,
                "method": label,
                "levels": round(res.mean_levels, 1),
                "evals_per_draw": round(res.grad_evals / n_draws, 1),
                "depth_per_draw": round(res.batch_depth / n_draws, 1),
                "var_bias_pct": round(vbias, 2),
                "swd": round(swd, 4),
                "base_acc": round(res.base_accept_rate, 4),
                "fallback_rate": round(res.fallback_rate, 3),
            }
            rows.append(row)
            print(
                f"    {label:24s} | lvls={res.mean_levels:.1f} evals/draw={row['evals_per_draw']:6.1f} "
                f"depth/draw={row['depth_per_draw']:5.1f} | var_bias={vbias:+6.2f}% SWD={swd:.4f} "
                f"acc={res.base_accept_rate:.3f} fb={res.fallback_rate:.2f}"
            )
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: Head-to-Head Scaling on Preconditioned Smooth Targets
# ---------------------------------------------------------------------------


def _run_head_to_head_target(
    tgt: SyntheticTarget,
    n_chains: int = 2,
    n_steps: int = 350,
    burn_in: int = 80,
    seed: int = 100,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    x0 = tgt.sample_ref(n_chains, s=seed + 1)  # warm-started near stationary scale (post-warmup regime)
    ref = tgt.sample_ref(1500, s=seed + 2)
    T_opt = 1.45 * math.sqrt(tgt.kappa) / math.sqrt(tgt.L)
    d = tgt.dim

    rows = []

    # 1. Leapfrog HMC (tuned to ~75-85% accept with O(d^{-1/4}) step size)
    eps_lf = min(0.85, 1.35 * (d ** -0.25)) / math.sqrt(tgt.L)
    L_lf = max(2, int(round(T_opt / eps_lf)))
    o_lf = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
    r_lf = run_leapfrog_hmc(
        o_lf, x0=x0, n_steps=n_steps, burn_in=burn_in, step_size=eps_lf, n_leapfrog=L_lf, jitter=0.15, seed=seed
    )
    ess_lf = safe_min_ess(r_lf.chains)
    swd_lf = sliced_wasserstein_distance(r_lf.chains.reshape(-1, d), ref)
    rows.append({
        "target": tgt.name,
        "d": d,
        "kappa": tgt.kappa,
        "method": f"Leapfrog_HMC(L={L_lf})",
        "ess": round(ess_lf, 1),
        "evals_per_ess": round(r_lf.grad_evals / max(ess_lf, 1e-6), 2),
        "depth_per_ess": round(r_lf.batch_depth / max(ess_lf, 1e-6), 2),
        "fwd_depth_per_ess": round(r_lf.batch_depth / max(ess_lf, 1e-6), 2),
        "accept": round(r_lf.accept_rate, 3),
        "swd": round(swd_lf, 4),
        "rhat": round(split_rhat(r_lf.chains), 4),
    })

    # 2. Multinomial NUTS (dual-averaging warmup frozen during sampling)
    o_nuts = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
    r_nuts = run_nuts(
        o_nuts,
        x0=x0,
        n_steps=n_steps,
        burn_in=burn_in,
        adapt_steps=burn_in,
        step_size=eps_lf,
        max_tree_depth=7,
        seed=seed,
    )
    ess_nuts = safe_min_ess(r_nuts.chains)
    swd_nuts = sliced_wasserstein_distance(r_nuts.chains.reshape(-1, d), ref)
    rows.append({
        "target": tgt.name,
        "d": d,
        "kappa": tgt.kappa,
        "method": "NUTS",
        "ess": round(ess_nuts, 1),
        "evals_per_ess": round(r_nuts.grad_evals / max(ess_nuts, 1e-6), 2),
        "depth_per_ess": round(r_nuts.batch_depth / max(ess_nuts, 1e-6), 2),
        "fwd_depth_per_ess": round(r_nuts.batch_depth / max(ess_nuts, 1e-6), 2),
        "accept": round(r_nuts.accept_rate, 3),
        "swd": round(swd_nuts, 4),
        "rhat": round(split_rhat(r_nuts.chains), 4),
    })

    # 3. Variant 1B: Gauss-Legendre J=3 and J=5, Lobatto J=4 (exact MH + reversibility guard)
    for scheme, J, h_base in [("gauss_legendre", 3, 1.05), ("gauss_legendre", 5, 1.45), ("lobatto_iiia_iiib", 4, 1.25)]:
        h_1b = h_base / math.sqrt(tgt.L)
        n_macro = max(1, int(round(T_opt / h_1b)))
        h_actual = T_opt / n_macro
        if h_actual > h_base * 1.15 / math.sqrt(tgt.L):
            n_macro += 1
            h_actual = T_opt / n_macro
        o_1b = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_1b = run_picard_collocation_1b(
            o_1b,
            x0=x0,
            n_steps=n_steps,
            burn_in=burn_in,
            h=h_actual,
            n_macro_steps=n_macro,
            scheme=scheme,  # type: ignore[arg-type]
            J=J,
            max_sweeps=8,
            tol=1e-6,
            rev_tol=1e-4,
            jitter=0.12,
            check_reversibility=True,
            seed=seed,
        )
        ess_1b = safe_min_ess(r_1b.chains)
        swd_1b = sliced_wasserstein_distance(r_1b.chains.reshape(-1, d), ref)
        fwd_frac = r_1b.forward_grad_evals / max(r_1b.grad_evals, 1)
        rows.append({
            "target": tgt.name,
            "d": d,
            "kappa": tgt.kappa,
            "method": f"1B_{scheme[:2].upper()}_J{J}(M={n_macro})",
            "ess": round(ess_1b, 1),
            "evals_per_ess": round(r_1b.grad_evals / max(ess_1b, 1e-6), 2),
            "depth_per_ess": round(r_1b.batch_depth / max(ess_1b, 1e-6), 2),
            "fwd_depth_per_ess": round((r_1b.batch_depth * fwd_frac) / max(ess_1b, 1e-6), 2),
            "accept": round(r_1b.accept_rate, 3),
            "swd": round(swd_1b, 4),
            "rhat": round(split_rhat(r_1b.chains), 4),
            "mean_sweeps": round(r_1b.mean_sweeps_per_step, 2),
        })

    # 4. Variant 1A: Depth-2 Chebyshev-Lobatto J=6 (unadjusted T3, prox=0 and prox=1)
    for prox in (0, 1):
        eta_1a = 0.04 / tgt.L
        h_1a = min(0.75, 0.9 / (tgt.kappa ** 0.15)) / math.sqrt(tgt.L)
        o_1a = OracleAdapter(dim=d, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_1a = run_picard_hmc_1a(
            o_1a,
            x0=x0,
            n_steps=n_steps,
            burn_in=burn_in,
            h=h_1a,
            eta=eta_1a,
            J=6,
            gamma=math.sqrt(tgt.mu),
            prox_steps=prox,
            seed=seed,
        )
        ess_1a = safe_min_ess(r_1a.chains)
        swd_1a = sliced_wasserstein_distance(r_1a.chains.reshape(-1, d), ref)
        rows.append({
            "target": tgt.name,
            "d": d,
            "kappa": tgt.kappa,
            "method": f"1A_CL_J6_p{prox}",
            "ess": round(ess_1a, 1),
            "evals_per_ess": round(r_1a.grad_evals / max(ess_1a, 1e-6), 2),
            "depth_per_ess": round(r_1a.batch_depth / max(ess_1a, 1e-6), 2),
            "fwd_depth_per_ess": round(r_1a.batch_depth / max(ess_1a, 1e-6), 2),
            "accept": 1.0,
            "swd": round(swd_1a, 4),
            "rhat": round(split_rhat(r_1a.chains), 4),
        })

    return rows


def run_exp_scaling_preconditioned() -> list[dict[str, Any]]:
    print("\n=== Experiment 4: Head-to-Head Scaling (Preconditioned Smooth Targets) ===")
    all_rows: list[dict[str, Any]] = []
    # Correlated Gaussian: kappa in {1, 2, 5, 10}, d in {32, 128, 512}
    grid = [
        ("gauss", 32, 1.0),
        ("gauss", 32, 2.0),
        ("gauss", 32, 5.0),
        ("gauss", 32, 10.0),
        ("gauss", 128, 5.0),
        ("gauss", 128, 10.0),
        ("gauss", 512, 5.0),
        ("quartic", 32, 5.0),
        ("quartic", 128, 5.0),
        ("quartic", 512, 5.0),
    ]
    for idx, (kind, d, kappa) in enumerate(grid):
        tgt = (
            make_correlated_gaussian(d, kappa, seed=100 + idx)
            if kind == "gauss"
            else make_rotated_quartic(d, kappa, alpha=0.06, seed=200 + idx)
        )
        n_steps = 300 if d <= 128 else 220
        burn_in = 80 if d <= 128 else 60
        rows = _run_head_to_head_target(tgt, n_chains=2, n_steps=n_steps, burn_in=burn_in, seed=300 + idx)
        all_rows.extend(rows)
        print(f"  Target: {tgt.name}")
        for r in rows:
            print(
                f"    {r['method']:20s} | ESS={r['ess']:6.1f} | evals/ESS={r['evals_per_ess']:6.1f} | "
                f"depth/ESS={r['depth_per_ess']:5.1f} (fwd={r['fwd_depth_per_ess']:5.1f}) | "
                f"acc={r['accept']:.3f} SWD={r['swd']:.4f}"
            )
    # Also include d=1024 anisotropic quartic (kappa=5) to locate high-d crossover cleanly
    d_hi = 1024
    lam_hi = np.geomspace(1.0 / 5.0, 1.0, d_hi)
    alpha_hi = 0.06
    z_vars_hi = np.array([_exact_1d_quartic_stats(float(li), alpha_hi)[0] for li in lam_hi])
    grids_hi = []
    cdfs_hi = []
    for li in lam_hi:
        _, gi, ci = _exact_1d_quartic_stats(float(li), alpha_hi)
        grids_hi.append(gi)
        cdfs_hi.append(ci)

    def _vg_hi(x: np.ndarray) -> tuple[float, np.ndarray]:
        x2 = x * x
        return float(np.sum(0.5 * lam_hi * x2 + 0.25 * alpha_hi * x2 * x2)), lam_hi * x + alpha_hi * x * x2

    def _bvg_hi(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X2 = X * X
        return (
            np.sum(0.5 * lam_hi[None, :] * X2 + 0.25 * alpha_hi * X2 * X2, axis=-1),
            lam_hi[None, :] * X + alpha_hi * X * X2,
        )

    def _ref_hi(n: int, s: int = 999) -> np.ndarray:
        r = np.random.default_rng(s)
        U = r.uniform(0.0, 1.0, size=(n, d_hi))
        Z = np.empty((n, d_hi), dtype=np.float64)
        for i in range(d_hi):
            Z[:, i] = np.interp(U[:, i], cdfs_hi[i], grids_hi[i])
        return Z

    tgt_1024 = SyntheticTarget(
        name="aniso_quartic_d1024_k5",
        dim=d_hi,
        kappa=5.0,
        L=1.0 + 3.0 * alpha_hi,
        mu=0.2,
        true_mean=np.zeros(d_hi),
        true_var=z_vars_hi,
        vg_fn=_vg_hi,
        batch_vg_fn=_bvg_hi,
        sample_ref=_ref_hi,
    )
    rows_1024 = _run_head_to_head_target(tgt_1024, n_chains=2, n_steps=200, burn_in=50, seed=400)
    all_rows.extend(rows_1024)
    print(f"  Target: {tgt_1024.name}")
    for r in rows_1024:
        print(
            f"    {r['method']:20s} | ESS={r['ess']:6.1f} | evals/ESS={r['evals_per_ess']:6.1f} | "
            f"depth/ESS={r['depth_per_ess']:5.1f} (fwd={r['fwd_depth_per_ess']:5.1f}) | "
            f"acc={r['accept']:.3f} SWD={r['swd']:.4f}"
        )
    return all_rows


# ---------------------------------------------------------------------------
# Experiment 5: Expensive Realistic Oracle Parallel Wall-Clock Benchmark
# ---------------------------------------------------------------------------


def run_exp_expensive_oracle_wallclock() -> dict[str, Any]:
    print("\n=== Experiment 5: Expensive Oracle Real Parallel Wall-Clock Benchmark ===")
    # 5A: Realistic synthetic stiff-ODE / dense-GP latency oracle (d=32, kappa=5) at 1.0ms/eval
    tgt = make_rotated_quartic(32, kappa=5.0, alpha=0.06, seed=500)
    x0 = tgt.sample_ref(2, s=501)
    latency_s = 0.001  # 1.0 ms per gradient evaluation (GIL-releasing sleep modeling C++ ODE/GP)

    def delayed_vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        time.sleep(latency_s)
        return tgt.vg_fn(x)

    wall_rows = []
    n_steps = 80
    burn_in = 20

    # Leapfrog HMC (serial)
    eps_lf = 1.35 * (32 ** -0.25)
    L_lf = max(2, int(round(1.45 * math.sqrt(5.0) / eps_lf)))
    o_lf = OracleAdapter(dim=32, vg_fn=delayed_vg)
    r_lf = run_leapfrog_hmc(o_lf, x0=x0, n_steps=n_steps, burn_in=burn_in, step_size=eps_lf, n_leapfrog=L_lf, jitter=0.15, seed=502)
    ess_lf = safe_min_ess(r_lf.chains)
    wall_rows.append({
        "oracle": "quartic_d32_k5_1ms",
        "method": f"Leapfrog_HMC(L={L_lf})",
        "wall_sec": round(r_lf.wall_sec, 3),
        "ess": round(ess_lf, 1),
        "ess_per_sec": round(ess_lf / max(r_lf.wall_sec, 1e-6), 2),
        "evals_per_ess": round(r_lf.grad_evals / max(ess_lf, 1e-6), 1),
        "depth_per_ess": round(r_lf.batch_depth / max(ess_lf, 1e-6), 1),
    })

    # NUTS (serial)
    o_nuts = OracleAdapter(dim=32, vg_fn=delayed_vg)
    r_nuts = run_nuts(o_nuts, x0=x0, n_steps=n_steps, burn_in=burn_in, adapt_steps=burn_in, step_size=eps_lf, max_tree_depth=6, seed=502)
    ess_nuts = safe_min_ess(r_nuts.chains)
    wall_rows.append({
        "oracle": "quartic_d32_k5_1ms",
        "method": "NUTS",
        "wall_sec": round(r_nuts.wall_sec, 3),
        "ess": round(ess_nuts, 1),
        "ess_per_sec": round(ess_nuts / max(r_nuts.wall_sec, 1e-6), 2),
        "evals_per_ess": round(r_nuts.grad_evals / max(ess_nuts, 1e-6), 1),
        "depth_per_ess": round(r_nuts.batch_depth / max(ess_nuts, 1e-6), 1),
    })

    # Variant 1B (J=5 Gauss-Legendre, parallel via ThreadPoolExecutor(max_workers=5))
    # Run BOTH with exact reverse check (T2) and contraction-certified forward-only (for comparison)
    for check_rev, tag in [(True, "1B_GL_J5_par_rev"), (False, "1B_GL_J5_par_fwd_only")]:
        with ThreadPoolExecutor(max_workers=5) as ex:
            o_1b = OracleAdapter(dim=32, vg_fn=delayed_vg, executor=ex)
            r_1b = run_picard_collocation_1b(
                o_1b,
                x0=x0,
                n_steps=n_steps,
                burn_in=burn_in,
                h=1.45,
                n_macro_steps=2,
                scheme="gauss_legendre",
                J=5,
                max_sweeps=7,
                tol=1e-7,
                rev_tol=1e-5,
                jitter=0.12,
                check_reversibility=check_rev,
                seed=502,
            )
        ess_1b = safe_min_ess(r_1b.chains)
        wall_rows.append({
            "oracle": "quartic_d32_k5_1ms",
            "method": tag,
            "wall_sec": round(r_1b.wall_sec, 3),
            "ess": round(ess_1b, 1),
            "ess_per_sec": round(ess_1b / max(r_1b.wall_sec, 1e-6), 2),
            "evals_per_ess": round(r_1b.grad_evals / max(ess_1b, 1e-6), 1),
            "depth_per_ess": round(r_1b.batch_depth / max(ess_1b, 1e-6), 1),
        })

    # Variant 1A (J=6 Chebyshev-Lobatto, prox=0, parallel via ThreadPoolExecutor(max_workers=6))
    with ThreadPoolExecutor(max_workers=6) as ex:
        o_1a = OracleAdapter(dim=32, vg_fn=delayed_vg, executor=ex)
        r_1a = run_picard_hmc_1a(
            o_1a,
            x0=x0,
            n_steps=n_steps,
            burn_in=burn_in,
            h=0.7,
            eta=0.04,
            J=6,
            gamma=math.sqrt(tgt.mu),
            prox_steps=0,
            seed=502,
        )
    ess_1a = safe_min_ess(r_1a.chains)
    wall_rows.append({
        "oracle": "quartic_d32_k5_1ms",
        "method": "1A_CL_J6_p0_par",
        "wall_sec": round(r_1a.wall_sec, 3),
        "ess": round(ess_1a, 1),
        "ess_per_sec": round(ess_1a / max(r_1a.wall_sec, 1e-6), 2),
        "evals_per_ess": round(r_1a.grad_evals / max(ess_1a, 1e-6), 1),
        "depth_per_ess": round(r_1a.batch_depth / max(ess_1a, 1e-6), 1),
    })

    for row in wall_rows:
        print(
            f"  [{row['oracle']}] {row['method']:22s} | wall={row['wall_sec']:5.2f}s "
            f"ESS={row['ess']:5.1f} | ESS/s={row['ess_per_sec']:6.2f} | depth/ESS={row['depth_per_ess']:5.1f}"
        )

    # 5B: Real Laplace-preconditioned Lotka-Volterra ODE posterior (d=4, real solve_ivp RK45!)
    t_obs = np.linspace(0.5, 4.0, 12)

    def _lv_rhs(t: float, y: np.ndarray, a: float, b: float, c: float, dd: float) -> list[float]:
        return [a * y[0] - b * y[0] * y[1], dd * y[0] * y[1] - c * y[1]]

    true_p = np.array([1.0, 0.4, 0.8, 0.3])
    sol_true = solve_ivp(
        _lv_rhs, (0.0, 4.0), [1.5, 1.0], args=tuple(true_p), t_eval=t_obs, method="RK45", rtol=1e-6, atol=1e-8
    )
    rng_lv = np.random.default_rng(88)
    obs_sigma = 0.25
    y_obs = sol_true.y + obs_sigma * rng_lv.standard_normal(sol_true.y.shape)

    def _lv_v_raw(u: np.ndarray) -> float:
        pp = true_p * np.exp(0.15 * np.clip(u, -5.0, 5.0))
        sol = solve_ivp(
            _lv_rhs, (0.0, 4.0), [1.5, 1.0], args=tuple(pp), t_eval=t_obs, method="RK45", rtol=1e-6, atol=1e-8
        )
        if not sol.success or sol.y.shape != y_obs.shape:
            return 1e8
        resid = (sol.y - y_obs) / obs_sigma
        return 0.5 * float(np.sum(resid**2)) + 0.5 * float(np.dot(u, u))

    # Laplace preconditioning at u_map (via BFGS + finite-diff Hessian Cholesky)
    from scipy.optimize import minimize

    opt = minimize(_lv_v_raw, np.zeros(4), method="BFGS", options={"gtol": 1e-4, "maxiter": 40})
    u_map = opt.x.copy()
    eps_h = 1e-3
    H_map = np.zeros((4, 4), dtype=np.float64)
    v_map = _lv_v_raw(u_map)
    for i in range(4):
        ei = np.zeros(4)
        ei[i] = eps_h
        H_map[i, i] = (_lv_v_raw(u_map + ei) - 2.0 * v_map + _lv_v_raw(u_map - ei)) / (eps_h**2)
        for j in range(i + 1, 4):
            ej = np.zeros(4)
            ej[j] = eps_h
            val = (
                _lv_v_raw(u_map + ei + ej)
                - _lv_v_raw(u_map + ei - ej)
                - _lv_v_raw(u_map - ei + ej)
                + _lv_v_raw(u_map - ei - ej)
            ) / (4.0 * eps_h**2)
            H_map[i, j] = H_map[j, i] = val
    eigvals_h, eigvecs_h = np.linalg.eigh(H_map)
    eigvals_h = np.maximum(eigvals_h, 0.5)
    # Whitening transform u = u_map + W z so Hessian wrt z at mode is I_4 (preconditioned kappa ~ 1!)
    W_lap = (eigvecs_h * (1.0 / np.sqrt(eigvals_h))[None, :]) @ eigvecs_h.T

    def lv_vg(z: np.ndarray) -> tuple[float, np.ndarray]:
        u = u_map + W_lap @ z
        v0 = _lv_v_raw(u)
        eps_fd = 1e-4
        g_z = np.empty(4, dtype=np.float64)
        for j in range(4):
            zp = z.copy()
            zp[j] += eps_fd
            zm = z.copy()
            zm[j] -= eps_fd
            g_z[j] = (_lv_v_raw(u_map + W_lap @ zp) - _lv_v_raw(u_map + W_lap @ zm)) / (2.0 * eps_fd)
        return v0, g_z

    lv_rows = []
    x0_lv = rng_lv.standard_normal((2, 4)) * 0.5
    o_lv_lf = OracleAdapter(dim=4, vg_fn=lv_vg)
    r_lv_lf = run_leapfrog_hmc(o_lv_lf, x0=x0_lv, n_steps=45, burn_in=10, step_size=0.4, n_leapfrog=4, jitter=0.1, seed=1)
    ess_lv_lf = safe_min_ess(r_lv_lf.chains)
    lv_rows.append({
        "oracle": "lotka_volterra_ode_d4_laplace",
        "method": "Leapfrog_HMC(L=4)",
        "wall_sec": round(r_lv_lf.wall_sec, 3),
        "ess": round(ess_lv_lf, 1),
        "ess_per_sec": round(ess_lv_lf / max(r_lv_lf.wall_sec, 1e-6), 2),
        "accept": round(r_lv_lf.accept_rate, 3),
    })

    for check_rev, tag in [(True, "1B_GL_J3_par_rev"), (False, "1B_GL_J3_par_fwd")]:
        with ThreadPoolExecutor(max_workers=3) as ex:
            o_lv_1b = OracleAdapter(dim=4, vg_fn=lv_vg, executor=ex)
            r_lv_1b = run_picard_collocation_1b(
                o_lv_1b, x0=x0_lv, n_steps=45, burn_in=10, h=1.1, n_macro_steps=1,
                scheme="gauss_legendre", J=3, max_sweeps=6, tol=1e-5, rev_tol=1e-4,
                check_reversibility=check_rev, seed=1
            )
        ess_lv_1b = safe_min_ess(r_lv_1b.chains)
        lv_rows.append({
            "oracle": "lotka_volterra_ode_d4_laplace",
            "method": tag,
            "wall_sec": round(r_lv_1b.wall_sec, 3),
            "ess": round(ess_lv_1b, 1),
            "ess_per_sec": round(ess_lv_1b / max(r_lv_1b.wall_sec, 1e-6), 2),
            "accept": round(r_lv_1b.accept_rate, 3),
        })
    for row in lv_rows:
        print(
            f"  [{row['oracle']}] {row['method']:22s} | wall={row['wall_sec']:5.2f}s "
            f"ESS={row['ess']:5.1f} | ESS/s={row['ess_per_sec']:6.2f} acc={row['accept']:.3f}"
        )

    return {"synthetic_1ms_oracle": wall_rows, "lotka_volterra_ode": lv_rows}


# ---------------------------------------------------------------------------
# Experiment 6: Mandatory Negative Controls (NC1, NC2, NC3)
# ---------------------------------------------------------------------------


def run_exp_negative_controls() -> dict[str, Any]:
    print("\n=== Experiment 6: Mandatory Negative Controls ===")
    out: dict[str, Any] = {}

    # --- NC1: Ill-conditioned unpreconditioned target (kappa in {100, 1000}, d=32) ---
    print("  [NC1] Ill-conditioned unpreconditioned crossover (d=32, kappa in {10, 100, 1000}):")
    nc1_rows = []
    for kappa in (10.0, 100.0, 1000.0):
        tgt = make_correlated_gaussian(32, kappa=kappa, seed=600 + int(kappa))
        x0 = tgt.sample_ref(2, s=601)
        ref = tgt.sample_ref(1500, s=602)
        T_opt = min(25.0, 1.45 * math.sqrt(kappa))
        eps_lf = 1.35 * (32 ** -0.25)
        L_lf = max(2, int(round(T_opt / eps_lf)))

        # Leapfrog HMC
        o_lf = OracleAdapter(dim=32, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_lf = run_leapfrog_hmc(o_lf, x0=x0, n_steps=250, burn_in=50, step_size=eps_lf, n_leapfrog=L_lf, jitter=0.15, seed=603)
        ess_lf = safe_min_ess(r_lf.chains)

        # Variant 1B (GL J=5, exact MH + rev guard)
        n_macro = max(1, int(round(T_opt / 1.4)))
        h_1b = T_opt / n_macro
        o_1b = OracleAdapter(dim=32, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_1b = run_picard_collocation_1b(
            o_1b, x0=x0, n_steps=250, burn_in=50, h=h_1b, n_macro_steps=n_macro,
            scheme="gauss_legendre", J=5, max_sweeps=8, tol=1e-7, rev_tol=1e-5, jitter=0.12, seed=603
        )
        ess_1b = safe_min_ess(r_1b.chains)

        # Variant 1A (J=6, prox=0; h must stay <= 0.7 for stability when L=1, so mixing slows as kappa!)
        o_1a = OracleAdapter(dim=32, vg_fn=tgt.vg_fn, batch_vg_fn=tgt.batch_vg_fn)
        r_1a = run_picard_hmc_1a(
            o_1a, x0=x0, n_steps=600, burn_in=100, h=0.65, eta=0.04, J=6,
            gamma=math.sqrt(tgt.mu), prox_steps=0, seed=603
        )
        ess_1a = safe_min_ess(r_1a.chains)

        for label, evals, depth, ess, acc, swd in [
            (f"Leapfrog_HMC(L={L_lf})", r_lf.grad_evals, r_lf.batch_depth, ess_lf, r_lf.accept_rate, sliced_wasserstein_distance(r_lf.chains.reshape(-1, 32), ref)),
            (f"1B_GL_J5(M={n_macro})", r_1b.grad_evals, r_1b.batch_depth, ess_1b, r_1b.accept_rate, sliced_wasserstein_distance(r_1b.chains.reshape(-1, 32), ref)),
            ("1A_CL_J6_p0", r_1a.grad_evals, r_1a.batch_depth, ess_1a, 1.0, sliced_wasserstein_distance(r_1a.chains.reshape(-1, 32), ref)),
        ]:
            row = {
                "kappa": kappa,
                "method": label,
                "ess": round(ess, 1),
                "evals_per_ess": round(evals / max(ess, 1e-6), 1),
                "depth_per_ess": round(depth / max(ess, 1e-6), 1),
                "accept": round(acc, 3),
                "swd": round(swd, 4),
            }
            nc1_rows.append(row)
            print(
                f"    kappa={kappa:6.0f} {label:20s} | ESS={ess:5.1f} evals/ESS={row['evals_per_ess']:7.1f} "
                f"depth/ESS={row['depth_per_ess']:6.1f} acc={acc:.3f} SWD={swd:.4f}"
            )
    out["nc1_ill_conditioned"] = nc1_rows

    # --- NC2: Non-smooth / funnel / heavy-tail (Neal's funnel d=10, Student-t_3 d=10) ---
    print("  [NC2] Non-smooth / Funnel / Heavy-Tail (Neal's funnel d=10, Student-t_3 d=10):")
    nc2_rows = []
    # Neal's funnel 10d from shared/targets.py using CountedTarget
    funnel = get_target("neals_funnel_10d")
    import jax
    ref_funnel = np.asarray(funnel.exact_sample(jax.random.PRNGKey(700), 3000))
    x0_funnel = ref_funnel[:2].copy()
    x0_funnel[:, 0] = np.array([-2.0, 1.0])  # exercise funnel neck & mouth

    # Variant 1A on Neal's funnel (expect severe smoothing bias / divergences!)
    ct_f1a = CountedTarget(funnel, max_evals=100_000)
    o_f1a = OracleAdapter(dim=10, counted_target=ct_f1a)
    r_f1a = run_picard_hmc_1a(o_f1a, x0=x0_funnel, n_steps=300, burn_in=100, h=0.25, eta=0.05, J=4, prox_steps=0, seed=701)
    v_1a = r_f1a.chains[:, :, 0].ravel()
    nc2_rows.append({
        "target": "neals_funnel_10d",
        "method": "1A_CL_J4_eta0.05",
        "v_mean": round(float(np.mean(v_1a)), 3),
        "v_std": round(float(np.std(v_1a)), 3),
        "true_v_std": 3.0,
        "divergences": r_f1a.divergences,
        "swd": round(sliced_wasserstein_distance(r_f1a.chains.reshape(-1, 10), ref_funnel), 4),
        "accept": 1.0,
        "fwd_fail": 0.0,
        "rev_fail": 0.0,
    })

    # Variant 1B on Neal's funnel (reversibility guard cleanly rejects neck failures!)
    ct_f1b = CountedTarget(funnel, max_evals=120_000)
    o_f1b = OracleAdapter(dim=10, counted_target=ct_f1b)
    r_f1b = run_picard_collocation_1b(
        o_f1b, x0=x0_funnel, n_steps=300, burn_in=100, h=0.35, n_macro_steps=2,
        scheme="gauss_legendre", J=3, max_sweeps=6, tol=1e-7, rev_tol=1e-5, check_reversibility=True, seed=701
    )
    v_1b = r_f1b.chains[:, :, 0].ravel()
    nc2_rows.append({
        "target": "neals_funnel_10d",
        "method": "1B_GL_J3_rev_guard",
        "v_mean": round(float(np.mean(v_1b)), 3),
        "v_std": round(float(np.std(v_1b)), 3),
        "true_v_std": 3.0,
        "divergences": 0,
        "swd": round(sliced_wasserstein_distance(r_f1b.chains.reshape(-1, 10), ref_funnel), 4),
        "accept": round(r_f1b.accept_rate, 3),
        "fwd_fail": round(r_f1b.fwd_fail_rate, 3),
        "rev_fail": round(r_f1b.rev_fail_rate, 3),
    })

    # Student-t_3 d=10
    st3 = make_student_t3_target(10)
    ref_st3 = st3.sample_ref(4000, s=710)
    x0_st3 = st3.sample_ref(4, s=711)
    true_st3_var = float(np.mean(st3.true_var))

    for eta_s in (0.05, 0.25):
        o_s1a = OracleAdapter(dim=10, vg_fn=st3.vg_fn, batch_vg_fn=st3.batch_vg_fn)
        r_s1a = run_picard_hmc_1a(o_s1a, x0=x0_st3, n_steps=500, burn_in=150, h=0.45, eta=eta_s, J=6, prox_steps=1, seed=712)
        flat = r_s1a.chains.reshape(-1, 10)
        emp_v = float(np.mean(np.var(flat, axis=0, ddof=1)))
        q95_emp = float(np.mean(np.quantile(np.abs(flat), 0.95, axis=0)))
        q95_ref = float(np.mean(np.quantile(np.abs(ref_st3), 0.95, axis=0)))
        nc2_rows.append({
            "target": "student_t3_d10",
            "method": f"1A_CL_J6_eta{eta_s}",
            "var_bias_pct": round(100.0 * (emp_v - true_st3_var) / true_st3_var, 2),
            "q95_bias_pct": round(100.0 * (q95_emp - q95_ref) / q95_ref, 2),
            "divergences": r_s1a.divergences,
            "swd": round(sliced_wasserstein_distance(flat, ref_st3), 4),
            "accept": 1.0,
            "fwd_fail": 0.0,
            "rev_fail": 0.0,
        })

    o_s1b = OracleAdapter(dim=10, vg_fn=st3.vg_fn, batch_vg_fn=st3.batch_vg_fn)
    r_s1b = run_picard_collocation_1b(
        o_s1b, x0=x0_st3, n_steps=500, burn_in=150, h=0.85, n_macro_steps=2,
        scheme="gauss_legendre", J=3, max_sweeps=7, tol=1e-7, rev_tol=1e-5, jitter=0.12, check_reversibility=True, seed=712
    )
    flat_1b = r_s1b.chains.reshape(-1, 10)
    emp_v_1b = float(np.mean(np.var(flat_1b, axis=0, ddof=1)))
    q95_emp_1b = float(np.mean(np.quantile(np.abs(flat_1b), 0.95, axis=0)))
    q95_ref = float(np.mean(np.quantile(np.abs(ref_st3), 0.95, axis=0)))
    nc2_rows.append({
        "target": "student_t3_d10",
        "method": "1B_GL_J3_rev_guard",
        "var_bias_pct": round(100.0 * (emp_v_1b - true_st3_var) / true_st3_var, 2),
        "q95_bias_pct": round(100.0 * (q95_emp_1b - q95_ref) / q95_ref, 2),
        "divergences": 0,
        "swd": round(sliced_wasserstein_distance(flat_1b, ref_st3), 4),
        "accept": round(r_s1b.accept_rate, 3),
        "fwd_fail": round(r_s1b.fwd_fail_rate, 3),
        "rev_fail": round(r_s1b.rev_fail_rate, 3),
    })

    for row in nc2_rows:
        print(f"    {row}")
    out["nc2_funnel_heavytail"] = nc2_rows

    # --- NC3: Low-d (d=10) Oracle-Latency Break-Even Sweep ---
    print("  [NC3] Low-d (d=10, kappa=5) Oracle-Latency Break-Even Sweep:")
    tgt10 = make_rotated_quartic(10, kappa=5.0, alpha=0.06, seed=800)
    x0_10 = tgt10.sample_ref(2, s=801)
    nc3_rows = []
    # Measure exact ESS/depth once (independent of latency), then measure real ThreadPool wall-clock at each latency
    latencies_us = [0, 50, 200, 500, 1000, 2000]
    for lat_us in latencies_us:
        lat_s = lat_us * 1e-6
        n_st = 150 if lat_us <= 200 else 60
        burn = 30 if lat_us <= 200 else 15

        def _vg_lat(x: np.ndarray, _lat: float = lat_s) -> tuple[float, np.ndarray]:
            if _lat > 0.0:
                time.sleep(_lat)
            return tgt10.vg_fn(x)

        eps_lf = 1.35 * (10 ** -0.25)
        L_lf = max(2, int(round(1.45 * math.sqrt(5.0) / eps_lf)))

        o_lf = OracleAdapter(dim=10, vg_fn=_vg_lat)
        r_lf = run_leapfrog_hmc(o_lf, x0=x0_10, n_steps=n_st, burn_in=burn, step_size=eps_lf, n_leapfrog=L_lf, jitter=0.15, seed=802)
        ess_lf = safe_min_ess(r_lf.chains)

        with ThreadPoolExecutor(max_workers=5) as ex:
            o_1b_rev = OracleAdapter(dim=10, vg_fn=_vg_lat, executor=ex if lat_us > 0 else None)
            r_1b_rev = run_picard_collocation_1b(
                o_1b_rev, x0=x0_10, n_steps=n_st, burn_in=burn, h=1.45, n_macro_steps=2,
                scheme="gauss_legendre", J=5, max_sweeps=7, tol=1e-7, rev_tol=1e-5, jitter=0.12,
                check_reversibility=True, seed=802
            )
            ess_1b_rev = safe_min_ess(r_1b_rev.chains)

            o_1b_fwd = OracleAdapter(dim=10, vg_fn=_vg_lat, executor=ex if lat_us > 0 else None)
            r_1b_fwd = run_picard_collocation_1b(
                o_1b_fwd, x0=x0_10, n_steps=n_st, burn_in=burn, h=1.45, n_macro_steps=2,
                scheme="gauss_legendre", J=5, max_sweeps=7, tol=1e-7, rev_tol=1e-5, jitter=0.12,
                check_reversibility=False, seed=802
            )
            ess_1b_fwd = safe_min_ess(r_1b_fwd.chains)

        with ThreadPoolExecutor(max_workers=6) as ex:
            o_1a = OracleAdapter(dim=10, vg_fn=_vg_lat, executor=ex if lat_us > 0 else None)
            r_1a = run_picard_hmc_1a(
                o_1a, x0=x0_10, n_steps=n_st, burn_in=burn, h=0.7, eta=0.04, J=6,
                gamma=math.sqrt(tgt10.mu), prox_steps=0, seed=802
            )
            ess_1a = safe_min_ess(r_1a.chains)

        row = {
            "latency_us": lat_us,
            "lf_ess_per_s": round(ess_lf / max(r_lf.wall_sec, 1e-6), 1),
            "1b_rev_ess_per_s": round(ess_1b_rev / max(r_1b_rev.wall_sec, 1e-6), 1),
            "1b_fwd_ess_per_s": round(ess_1b_fwd / max(r_1b_fwd.wall_sec, 1e-6), 1),
            "1a_ess_per_s": round(ess_1a / max(r_1a.wall_sec, 1e-6), 1),
            "ratio_1b_rev_vs_lf": round((ess_1b_rev / max(r_1b_rev.wall_sec, 1e-6)) / max(ess_lf / max(r_lf.wall_sec, 1e-6), 1e-9), 3),
            "ratio_1b_fwd_vs_lf": round((ess_1b_fwd / max(r_1b_fwd.wall_sec, 1e-6)) / max(ess_lf / max(r_lf.wall_sec, 1e-6), 1e-9), 3),
            "ratio_1a_vs_lf": round((ess_1a / max(r_1a.wall_sec, 1e-6)) / max(ess_lf / max(r_lf.wall_sec, 1e-6), 1e-9), 3),
        }
        nc3_rows.append(row)
        print(
            f"    lat={lat_us:4d}us | ESS/s: LF={row['lf_ess_per_s']:7.1f} | "
            f"1B_rev={row['1b_rev_ess_per_s']:7.1f} ({row['ratio_1b_rev_vs_lf']:.2f}x) | "
            f"1B_fwd={row['1b_fwd_ess_per_s']:7.1f} ({row['ratio_1b_fwd_vs_lf']:.2f}x) | "
            f"1A={row['1a_ess_per_s']:7.1f} ({row['ratio_1a_vs_lf']:.2f}x)"
        )
    out["nc3_latency_sweep"] = nc3_rows
    return out


# ---------------------------------------------------------------------------
# Harlequin Standard Gate Evaluation (mcmc_stream, T2 / T3)
# ---------------------------------------------------------------------------


def run_harlequin_gates() -> dict[str, Any]:
    """Run ONTOLOGY.md mcmc_stream gate checks with strict CountedTarget budgeting."""
    print("\n=== Harlequin Standard Ontology Gates (mcmc_stream, T2 / T3) ===")
    import jax

    # Held-in: smooth preconditioned quartic d=16 (via CountedTarget-style metered oracle)
    # Held-out: student_t_10d from shared/targets.py via CountedTarget
    hi_tgt = make_rotated_quartic(16, kappa=4.0, alpha=0.06, seed=900)
    hi_ref = hi_tgt.sample_ref(2000, s=901)
    o_hi = OracleAdapter(dim=16, vg_fn=hi_tgt.vg_fn, batch_vg_fn=hi_tgt.batch_vg_fn, max_evals=150_000)
    r_hi = run_picard_collocation_1b(
        o_hi, x0=hi_tgt.sample_ref(2, s=902), n_steps=350, burn_in=80, h=1.2, n_macro_steps=2,
        scheme="gauss_legendre", J=5, max_sweeps=8, tol=1e-7, rev_tol=1e-5, jitter=0.12, seed=903
    )
    check_no_nans(r_hi.chains, "held_in_1b")
    hi_flat = r_hi.chains.reshape(-1, 16)
    hi_ess = safe_min_ess(r_hi.chains)
    hi_swd = sliced_wasserstein_distance(hi_flat, hi_ref)
    hi_merr = float(np.linalg.norm(np.mean(hi_flat, axis=0) - hi_tgt.true_mean) / math.sqrt(16))
    hi_gate = gate_tunable_stability(hi_flat) and gate_asymptotic_exact(hi_swd, hi_merr, max_swd=2.0, max_moment_err=2.0)
    hi_ess1k = hi_ess / max(o_hi.grad_evals, 1) * 1000.0
    hi_score = hi_ess1k - 0.5 * hi_swd

    # Held-out: student_t_10d via Harlequin CountedTarget
    ho_tgt = get_target("student_t_10d")
    ho_ref = np.asarray(ho_tgt.exact_sample(jax.random.PRNGKey(910), 2000))
    ct_ho = CountedTarget(ho_tgt, max_evals=150_000)
    o_ho = OracleAdapter(dim=ho_tgt.dim, counted_target=ct_ho)
    r_ho = run_picard_collocation_1b(
        o_ho, x0=ho_ref[:2], n_steps=300, burn_in=80, h=0.8, n_macro_steps=2,
        scheme="gauss_legendre", J=3, max_sweeps=7, tol=1e-7, rev_tol=1e-5, jitter=0.12, seed=911
    )
    check_no_nans(r_ho.chains, "held_out_1b")
    ho_flat = r_ho.chains.reshape(-1, ho_tgt.dim)
    ho_ess = safe_min_ess(r_ho.chains)
    ho_swd = sliced_wasserstein_distance(ho_flat, ho_ref)
    ho_merr = float(np.linalg.norm(np.mean(ho_flat, axis=0) - np.mean(ho_ref, axis=0)) / math.sqrt(ho_tgt.dim))
    ho_gate = gate_tunable_stability(ho_flat) and gate_asymptotic_exact(ho_swd, ho_merr, max_swd=2.0, max_moment_err=2.0)
    ho_ess1k = ho_ess / max(ct_ho.total_calls, 1) * 1000.0
    ho_score = ho_ess1k - 0.5 * ho_swd

    # Also check T3 stability gate for Variant 1A on student_t_10d via CountedTarget
    ct_ho_1a = CountedTarget(ho_tgt, max_evals=50_000)
    o_ho_1a = OracleAdapter(dim=ho_tgt.dim, counted_target=ct_ho_1a)
    r_ho_1a = run_picard_hmc_1a(
        o_ho_1a, x0=ho_ref[:2], n_steps=200, burn_in=50, h=0.35, eta=0.05, J=4, prox_steps=1, seed=912
    )
    t3_gate = gate_tunable_stability(r_ho_1a.chains)

    gate_pass = bool(hi_gate and ho_gate and t3_gate)
    print(
        f"  [GATES] T2_hi={hi_gate} (ess1k={hi_ess1k:.2f}, swd={hi_swd:.4f}) | "
        f"T2_ho={ho_gate} (ess1k={ho_ess1k:.2f}, swd={ho_swd:.4f}, calls={ct_ho.total_calls}) | "
        f"T3_1A={t3_gate} -> ALL_PASS={gate_pass}"
    )
    return {
        "held_in_score": hi_score,
        "held_out_score": ho_score,
        "hi_ess1k": hi_ess1k,
        "hi_swd": hi_swd,
        "ho_ess1k": ho_ess1k,
        "ho_swd": ho_swd,
        "gate_pass": gate_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Harlequin #85 Picard HMC & Seed-Covariance Reduction Harness")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--notes", "--desc", dest="notes", default="full_suite", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to dump full JSON results")
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    summary["gates"] = run_harlequin_gates()
    summary["exp1_seed_covariance"] = run_exp_seed_covariance_reduction()
    summary["exp2_target_invariance"] = run_exp_target_invariance()
    summary["exp3_rgo_desmoothing"] = run_exp_rgo_desmoothing()
    summary["exp4_scaling_preconditioned"] = run_exp_scaling_preconditioned()
    summary["exp5_expensive_oracle"] = run_exp_expensive_oracle_wallclock()
    summary["exp6_negative_controls"] = run_exp_negative_controls()
    wall = time.perf_counter() - t0
    summary["total_wall_sec"] = round(wall, 2)

    g = summary["gates"]
    notes = (
        f"{args.notes} | hi_ess1k={g['hi_ess1k']:.2f} hi_swd={g['hi_swd']:.4f} "
        f"ho_ess1k={g['ho_ess1k']:.2f} ho_swd={g['ho_swd']:.4f}"
    )
    if not args.no_log:
        log_result(
            args.status if g["gate_pass"] else "gate_fail",
            float(g["held_in_score"]),
            float(g["held_out_score"]),
            bool(g["gate_pass"]),
            wall,
            notes,
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tag = "PASS" if g["gate_pass"] else "GATE FAIL"
    print(f"\n[{tag}] Full Track C (#85) benchmark completed in {wall:.2f}s | {notes}")
    if not g["gate_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
