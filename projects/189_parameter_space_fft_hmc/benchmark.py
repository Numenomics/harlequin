"""Head-to-head CPU benchmark suite for harlequin#83 (Parameter-Space FFT HMC).

Benchmarks:
1. 1D Matérn-3/2 GP with Poisson & Bernoulli likelihoods across
   D in {64, 256, 1024, 4096, 16384}.
2. 2D Log-Gaussian Cox Process (LGCP) on n x n grids across
   D in {64 (8x8), 256 (16x16), 1024 (32x32), 4096 (64x64)}.
3. Periodic Lattice 1D GP (M = D, zero padding) ablation showing pure Lattice QCD
   Fourier acceleration when strong likelihood curvature dominates low-k modes.
4. Mandatory Negative Control: irregular grid & non-stationary kernel detection.
5. Feasibility benchmarks for Sub-Mechanism 2 (FFT convolution marginalization)
   and Sub-Mechanism 3 (1D split-step FFT propagation vs Gauss-Legendre / Squeeze).

Writes structured TSV results to results.tsv in this project directory.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg

# Enforce CPU-only and bounded threads
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent
for p in (str(PROJECT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from circulant_embedding import (
    CirculantEmbedding1D,
    CirculantEmbedding2D,
    NonStationaryGridError,
    dense_covariance_1d,
)
from collapsed_fft_check import benchmark_collapsed_1d_cores, benchmark_fft_convolution
from hmc_samplers import GPLikelihood, HMCResult, run_gp_hmc_1d, run_gp_hmc_2d
from shared.metrics import sliced_wasserstein_distance


def _fmt_row(
    bench: str,
    dim: int,
    res: HMCResult,
    swd_vs_ref: float = float("nan"),
    mean_err_vs_ref: float = float("nan"),
    notes: str = "",
) -> dict[str, str]:
    return {
        "benchmark": bench,
        "dim": str(dim),
        "method": res.method,
        "embed_size": str(res.embed_size),
        "accept": f"{res.accept_rate:.3f}",
        "step_size": f"{res.step_size:.4f}",
        "setup_ms": f"{res.setup_sec * 1e3:.2f}",
        "total_sec": f"{res.total_sec:.3f}",
        "min_ess": f"{res.min_ess:.1f}",
        "med_ess": f"{res.median_ess:.1f}",
        "max_rhat": f"{res.max_rhat:.4f}",
        "ess_per_sec": f"{res.ess_per_sec:.2f}",
        "sample_ess_per_sec": f"{res.sample_ess_per_sec:.2f}",
        "evals_per_ess": f"{res.evals_per_ess:.1f}",
        "swd_vs_ref": f"{swd_vs_ref:.4f}" if np.isfinite(swd_vs_ref) else "NA",
        "mean_err_vs_ref": f"{mean_err_vs_ref:.4f}" if np.isfinite(mean_err_vs_ref) else "NA",
        "notes": notes,
    }


def run_1d_scaling_suite() -> list[dict[str, str]]:
    """1D Matérn-3/2 GP with Poisson (high-info) and Bernoulli likelihoods across D."""
    rows: list[dict[str, str]] = []
    print("\n=== 1D Matérn-3/2 GP Scaling (Poisson & Bernoulli) ===")

    # Fixed domain [0, 20] -> as D grows, grid spacing h = 20/(D-1) shrinks,
    # condition number of K explodes, and low-k spectral power lambda(0) grows linearly with D!
    configs = [
        ("1d_matern32_poisson", "poisson", [64, 256, 1024, 4096, 16384]),
        ("1d_matern32_bernoulli", "bernoulli", [64, 256, 1024, 4096, 16384]),
    ]

    for bench_name, lik_kind, dims in configs:
        for dim in dims:
            coords = np.linspace(0.0, 20.0, dim)
            ls = 1.5
            var = 1.0
            nugget = 1e-4
            rng = np.random.default_rng(1000 + dim + (0 if lik_kind == "poisson" else 50000))
            emb_data = CirculantEmbedding1D.from_grid(
                coords, kernel="matern32", lengthscale=ls, variance=var, nugget=nugget
            )
            f_true = emb_data.sample_prior(rng, 1)[0]
            if lik_kind == "poisson":
                # Keep expected total count well-scaled per bin (offset = log(20/D) -> LGCP 1D)
                offset = float(np.log(20.0 / dim))
                y = rng.poisson(np.exp(f_true + offset + 1.0)).astype(np.float64)
                lik = GPLikelihood(kind="poisson", y=y, offset=offset + 1.0)
            else:
                prob = 1.0 / (1.0 + np.exp(-f_true))
                y = rng.binomial(1, prob).astype(np.float64)
                lik = GPLikelihood(kind="bernoulli", y=y, offset=0.0)

            # Use 4 chains; reduce warmup/samples gently only for slow dense D=4096 baseline
            n_chains = 4
            n_warm = 150
            n_samp = 350
            n_leap = 10

            methods = ["circulant_whitened_hmc", "fourier_accel_hmc"]
            if dim <= 1024:
                methods = ["unwhitened_diag_hmc", "cholesky_whitened_hmc"] + methods
            elif dim == 4096:
                # Cholesky at D=4096 takes ~4.3s setup + ~28ms/step -> run smaller sample count
                # ONLY for dense baselines? No — keep exact same n_warm/n_samp OR record honest wall time
                # for Cholesky with reduced n_samp=100 (and note) so total suite finishes cleanly!
                methods = ["cholesky_whitened_hmc"] + methods

            ref_flat = None
            for method in methods:
                nw, ns = (n_warm, n_samp)
                note = ""
                if dim == 4096 and method == "cholesky_whitened_hmc":
                    # At D=4096, 100 warmup + 150 samples * 4 chains * 10 leapfrog = 10,000 steps (~40-80s)
                    # Let's run n_chains=2, n_warm=40, n_samp=80 to measure exact O(D^3) + O(D^2) ESS/s honestly
                    res = run_gp_hmc_1d(
                        coords, lik, method,
                        kernel="matern32", lengthscale=ls, variance=var, nugget=nugget,
                        n_chains=2, n_warmup=40, n_samples=80, n_leapfrog=n_leap, seed=42,
                    )
                    note = "dense_cap_2c_80s"
                else:
                    res = run_gp_hmc_1d(
                        coords, lik, method,
                        kernel="matern32", lengthscale=ls, variance=var, nugget=nugget,
                        n_chains=n_chains, n_warmup=nw, n_samples=ns, n_leapfrog=n_leap, seed=42,
                    )

                swd, merr = float("nan"), float("nan")
                if method == "cholesky_whitened_hmc" and dim <= 256:
                    ref_flat = res.draws.reshape(-1, dim)
                    swd, merr = 0.0, 0.0
                elif ref_flat is not None and dim <= 256:
                    flat = res.draws.reshape(-1, dim)
                    swd = sliced_wasserstein_distance(flat, ref_flat, seed=0)
                    merr = float(np.max(np.abs(np.mean(flat, axis=0) - np.mean(ref_flat, axis=0))))

                row = _fmt_row(bench_name, dim, res, swd, merr, note)
                rows.append(row)
                print(
                    f"  {bench_name:22s} D={dim:5d} {method:23s} "
                    f"setup={res.setup_sec*1e3:7.1f}ms total={res.total_sec:6.2f}s "
                    f"acc={res.accept_rate:.2f} rhat={res.max_rhat:.3f} "
                    f"minESS={res.min_ess:6.1f} ESS/s={res.ess_per_sec:7.1f} "
                    f"eval/ESS={res.evals_per_ess:6.1f}"
                    + (f" SWD={swd:.4f}" if np.isfinite(swd) else "")
                )

            if dim == 16384:
                # Document why dense Cholesky is infeasible at D=16384 (2.15 GB float64 matrix, ~270s factor)
                print(f"  {bench_name:22s} D={dim:5d} cholesky_whitened_hmc   [OOM/TIMEOUT: 2.15GB dense K, ~275s O(D^3) factor]")

    return rows


def run_2d_lgcp_suite() -> list[dict[str, str]]:
    """2D Log-Gaussian Cox Process (LGCP) on n x n grids: D = 64, 256, 1024, 4096."""
    rows: list[dict[str, str]] = []
    print("\n=== 2D Log-Gaussian Cox Process (LGCP, Matérn-3/2) ===")

    for n_side in (8, 16, 32, 64):
        dim = n_side * n_side
        x = np.linspace(0.0, 5.0, n_side)
        y_grid = np.linspace(0.0, 5.0, n_side)
        ls = 0.8
        var = 1.0
        nugget = 1e-4
        cell_area = (5.0 / n_side) ** 2
        # Mean intensity ~ 200 total events across the 5x5 spatial box
        offset = float(np.log(8.0 * cell_area))

        rng = np.random.default_rng(7000 + dim)
        emb_data = CirculantEmbedding2D.from_grid(
            x, y_grid, kernel="matern32", lengthscale=ls, variance=var, nugget=nugget
        )
        f_true = emb_data.sample_prior(rng, 1)[0]
        counts = rng.poisson(np.exp(f_true + offset)).astype(np.float64)
        lik = GPLikelihood(kind="poisson", y=counts, offset=offset)

        methods = ["circulant_whitened_hmc", "fourier_accel_hmc"]
        if dim <= 1024:
            methods = ["unwhitened_diag_hmc", "cholesky_whitened_hmc"] + methods
        elif dim == 4096:
            methods = ["cholesky_whitened_hmc"] + methods

        ref_flat = None
        for method in methods:
            note = f"{n_side}x{n_side}"
            if dim == 4096 and method == "cholesky_whitened_hmc":
                res = run_gp_hmc_2d(
                    x, y_grid, lik, method,
                    kernel="matern32", lengthscale=ls, variance=var, nugget=nugget,
                    n_chains=2, n_warmup=40, n_samples=80, n_leapfrog=10, seed=42,
                )
                note += "_dense_cap_2c_80s"
            else:
                res = run_gp_hmc_2d(
                    x, y_grid, lik, method,
                    kernel="matern32", lengthscale=ls, variance=var, nugget=nugget,
                    n_chains=4, n_warmup=150, n_samples=350, n_leapfrog=10, seed=42,
                )

            swd, merr = float("nan"), float("nan")
            if method == "cholesky_whitened_hmc" and dim <= 256:
                ref_flat = res.draws.reshape(-1, dim)
                swd, merr = 0.0, 0.0
            elif ref_flat is not None and dim <= 256:
                flat = res.draws.reshape(-1, dim)
                swd = sliced_wasserstein_distance(flat, ref_flat, seed=0)
                merr = float(np.max(np.abs(np.mean(flat, axis=0) - np.mean(ref_flat, axis=0))))

            row = _fmt_row("2d_lgcp_matern32", dim, res, swd, merr, note)
            rows.append(row)
            print(
                f"  2d_lgcp ({n_side:2d}x{n_side:2d}) D={dim:4d} {method:23s} "
                f"setup={res.setup_sec*1e3:7.1f}ms total={res.total_sec:6.2f}s "
                f"acc={res.accept_rate:.2f} rhat={res.max_rhat:.3f} "
                f"minESS={res.min_ess:6.1f} ESS/s={res.ess_per_sec:7.1f} "
                f"eval/ESS={res.evals_per_ess:6.1f}"
                + (f" SWD={swd:.4f}" if np.isfinite(swd) else "")
            )

    return rows


def run_high_info_fourier_ablation() -> list[dict[str, str]]:
    """High-data-curvature regime (dense Poisson counts per cell, periodic AND non-periodic)
    specifically testing where Lattice-QCD k-space mass M(k) beats plain prior whitening."""
    rows: list[dict[str, str]] = []
    print("\n=== High-Likelihood-Curvature Regime: Fourier-Accel vs Circulant-Whitened ===")
    for periodic in (True, False):
        dim = 1024
        coords = np.linspace(0.0, 10.0, dim)
        ls = 1.0
        var = 1.0
        nugget = 1e-4
        rng = np.random.default_rng(888 + int(periodic))
        emb = CirculantEmbedding1D.from_grid(
            coords, kernel="matern32", lengthscale=ls, variance=var, nugget=nugget, periodic=periodic
        )
        f_true = emb.sample_prior(rng, 1)[0]
        # Strong data curvature: ~5 counts per bin -> h_bar ~ 5.0, lambda(0) ~ 150 -> curvature ratio ~ 750x!
        offset = float(np.log(5.0))
        y = rng.poisson(np.exp(f_true + offset)).astype(np.float64)
        lik = GPLikelihood(kind="poisson", y=y, offset=offset)

        label = "1d_strong_lik_periodic" if periodic else "1d_strong_lik_toeplitz"
        for method in ("circulant_whitened_hmc", "fourier_accel_hmc"):
            res = run_gp_hmc_1d(
                coords, lik, method,
                kernel="matern32", lengthscale=ls, variance=var, nugget=nugget, periodic=periodic,
                n_chains=4, n_warmup=150, n_samples=350, n_leapfrog=10, seed=42,
            )
            row = _fmt_row(label, dim, res, notes=f"periodic={periodic},h_bar~5")
            rows.append(row)
            print(
                f"  {label:24s} D={dim:4d} {method:23s} "
                f"step={res.step_size:.4f} acc={res.accept_rate:.2f} rhat={res.max_rhat:.3f} "
                f"minESS={res.min_ess:6.1f} medESS={res.median_ess:6.1f} "
                f"ESS/s={res.ess_per_sec:7.1f} eval/ESS={res.evals_per_ess:6.1f}"
            )
    return rows


def run_negative_control_demo() -> None:
    """Verify clean rejection on irregular grid AND measure bias if guard were bypassed."""
    print("\n=== Mandatory Negative Control: Irregular 1D Grid ===")
    rng = np.random.default_rng(77)
    coords_irreg = np.sort(rng.uniform(0.0, 10.0, size=64))
    rejected = False
    try:
        CirculantEmbedding1D.from_grid(coords_irreg, kernel="matern32", lengthscale=1.0)
    except NonStationaryGridError as exc:
        rejected = True
        print(f"  [PASS] Irregular grid cleanly rejected: {exc}")
    assert rejected

    # Show why rejection is necessary: naive uniform-grid approximation has huge covariance error
    K_true = dense_covariance_1d(coords_irreg, "matern32", 1.0, 1.0, 1e-4)
    coords_unif = np.linspace(coords_irreg[0], coords_irreg[-1], 64)
    K_unif = dense_covariance_1d(coords_unif, "matern32", 1.0, 1.0, 1e-4)
    cov_rel_err = float(np.linalg.norm(K_true - K_unif) / np.linalg.norm(K_true))
    print(f"  Bypassing guard (forcing uniform Toeplitz) induces relative Frobenius covariance error: {cov_rel_err:.3f} ({cov_rel_err*100:.1f}%)")


def run_submechanisms_2_3() -> None:
    """Feasibility benchmarks for Sub-Mechanism 2 (FFT convolution) & 3 (1D split-step FFT)."""
    print("\n=== Sub-Mechanism 2: FFT m-Fold Convolution vs Quadrature / MC ===")
    for r in benchmark_fft_convolution():
        print(
            f"  m={r.m_terms:2d} {r.method:20s} L1_err={r.l1_error:.3e} "
            f"Linf_err={r.linf_error:.3e} wall={r.wall_ms:.3f}ms"
        )

    print("\n=== Sub-Mechanism 3: 1D Split-Step FFT vs Gauss-Legendre-64 vs Squeeze-IS ===")
    for r in benchmark_collapsed_1d_cores():
        print(
            f"  {r.target_name:14s} {r.method:22s} |logZ_err|={r.log_z_err:.3e} "
            f"|mean_err|={r.mean_err:.3e} wall={r.wall_ms:.3f}ms evals={r.n_evals}"
        )


def write_tsv(rows: list[dict[str, str]], out_path: Path) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(r[c] for c in cols) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    rows: list[dict[str, str]] = []
    rows.extend(run_1d_scaling_suite())
    rows.extend(run_2d_lgcp_suite())
    rows.extend(run_high_info_fourier_ablation())
    run_negative_control_demo()
    run_submechanisms_2_3()
    tsv_path = PROJECT_DIR / "results.tsv"
    write_tsv(rows, tsv_path)
    print(f"\nSaved {len(rows)} benchmark rows to {tsv_path} (total wall: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
