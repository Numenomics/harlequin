"""Head-to-head CPU benchmark suite for harlequin#84 (Newton-Basis RBF & Skew-t Surrogates).

Benchmarks:
1. Dimension-Wall Mapping (d in {2, 4, 8, 16, 32, 64}) for Exact Delayed-Acceptance HMC
   driven by free HMC warmup (theta, log_pi, grad) pairs on NonlinearODETarget:
   - standard_hmc (baseline)
   - quad_laplace_da_hmc (quadratic warmup Laplace ablation)
   - value_newton_gauss_da_hmc (value-only Pazouki-Schaback Newton RBF)
   - hermite_newton_gauss_da_hmc (full Hermite-Newton Gaussian RBF)
   - hermite_newton_t_da_hmc (full Hermite-Newton Student-t RBF)
2. Dimension-Wall Mapping (d in {2, 4, 8, 16, 32, 64}) for Cross-Fitted Zero-Variance
   Stein Control Variates:
   - poly_zv_cv (Linear + Diagonal-Quadratic Stein CV)
   - newton_rbf_stein_cv (Pazouki-Schaback Newton-Basis RBF Stein CV)
3. Student-t-Dominated 3rd-Order Skewness Taylor/Edgeworth Proposal on Exact IS & IMH:
   - Gaussian Laplace vs Student-t Laplace vs Skew-t 3rd-Order Edgeworth
     (+ naive Gaussian Edgeworth negative-density diagnostic!)
   - Across skew_normal (1D, 4D), log_gamma (1D, 4D), rosenbrock (2D, 4D), hier_funnel (2D, 4D).

Writes structured TSV results to results.tsv in this project directory.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent
for p in (str(PROJECT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from da_hmc_and_stein import (
    NonlinearODETarget,
    evaluate_stein_control_variates,
    run_delayed_acceptance_hmc,
    run_standard_hmc_with_warmup_capture,
)
from newton_rbf import HermiteNewtonSurrogate
from shared.metrics import sliced_wasserstein_distance
from skew_t_edgeworth import LaplaceProposal, evaluate_proposal_is_imh, make_skew_targets


def run_da_hmc_and_stein_dimension_wall() -> list[dict[str, str]]:
    """Map the exact dimension wall across d in {2, 4, 8, 16, 32, 64}."""
    rows: list[dict[str, str]] = []
    print("\n=== Probe 2.1/2.2: Exact DA-HMC & Stein ZV-CV Dimension Wall (d = 2..64) ===")

    dims = [2, 4, 8, 16, 32, 64]
    for dim in dims:
        target = NonlinearODETarget.create(dim=dim, n_ode_steps=16, seed=42)
        n_chains = 4
        n_warmup = 120
        n_samples = 400
        n_leapfrog = 10

        # 1) Standard HMC baseline (captures free warmup pairs!)
        hmc_res, m_vec, eps = run_standard_hmc_with_warmup_capture(
            target, n_chains=n_chains, n_warmup=n_warmup, n_samples=n_samples, n_leapfrog=n_leapfrog, seed=42
        )
        ref_flat = hmc_res.draws.reshape(-1, dim)
        init_states = hmc_res.draws[:, 0, :]

        rows.append({
            "suite": "da_hmc_dim_wall",
            "target": f"nonlinear_ode_{dim}d",
            "dim": str(dim),
            "method": "standard_hmc",
            "metric_a": f"s2_acc=1.000",
            "metric_b": f"ov_acc={hmc_res.overall_accept:.3f}",
            "min_ess": f"{hmc_res.min_ess:.1f}",
            "evals_per_ess": f"{hmc_res.evals_per_ess:.1f}",
            "ess_per_sec": f"{hmc_res.ess_per_sec:.1f}",
            "eff_ess_s_5ms": f"{hmc_res.eff_ess_per_sec_5ms:.2f}",
            "swd_or_vrf": "0.0000",
            "fit_ms": "0.0",
            "notes": f"grad_evals={hmc_res.sample_grad_evals}",
        })
        print(
            f"\n  [d={dim:2d}] standard_hmc               "
            f"acc={hmc_res.overall_accept:.2f} minESS={hmc_res.min_ess:6.1f} "
            f"eval/ESS={hmc_res.evals_per_ess:6.1f} ESS/s={hmc_res.ess_per_sec:7.1f} "
            f"ESS/s@5ms={hmc_res.eff_ess_per_sec_5ms:6.2f}"
        )

        # Keep Hermite matrix size K*(d+1) reasonable at high d so fit_sec stays realistic
        k_val = 40
        k_herm = 28 if dim <= 8 else (20 if dim <= 16 else (16 if dim <= 32 else 12))

        surrogate_specs = [
            ("quad_laplace_da_hmc", "quadratic_only", "gaussian", 0),
            ("value_newton_gauss_da_hmc", "value_newton", "gaussian", k_val),
            ("hermite_newton_gauss_da_hmc", "hermite_newton", "gaussian", k_herm),
            ("hermite_newton_t_da_hmc", "hermite_newton", "student_t", k_herm),
        ]

        for name, mode, kernel, k_max in surrogate_specs:
            surr = HermiteNewtonSurrogate.fit_from_warmup(
                hmc_res.warmup_thetas,
                hmc_res.warmup_logps,
                hmc_res.warmup_grads,
                mode=mode,  # type: ignore[arg-type]
                kernel=kernel,  # type: ignore[arg-type]
                max_centers=k_max,
                nugget=1e-4,
            )
            da_res = run_delayed_acceptance_hmc(
                target, surr, name, init_states, m_vec, eps,
                n_samples=n_samples, n_leapfrog=n_leapfrog, seed=99,
            )
            swd = float(sliced_wasserstein_distance(da_res.draws.reshape(-1, dim), ref_flat, seed=0))
            speedup_eval = 0.0 if not np.isfinite(da_res.evals_per_ess) else (hmc_res.evals_per_ess / max(da_res.evals_per_ess, 1e-12))
            eval_ess_str = "inf" if not np.isfinite(da_res.evals_per_ess) else f"{da_res.evals_per_ess:.1f}"
            rows.append({
                "suite": "da_hmc_dim_wall",
                "target": f"nonlinear_ode_{dim}d",
                "dim": str(dim),
                "method": name,
                "metric_a": f"s2_acc={da_res.stage2_accept:.3f}",
                "metric_b": f"ov_acc={da_res.overall_accept:.3f}",
                "min_ess": f"{da_res.min_ess:.1f}",
                "evals_per_ess": eval_ess_str,
                "ess_per_sec": f"{da_res.ess_per_sec:.1f}",
                "eff_ess_s_5ms": f"{da_res.eff_ess_per_sec_5ms:.2f}",
                "swd_or_vrf": f"{swd:.4f}",
                "fit_ms": f"{da_res.fit_sec*1e3:.1f}",
                "notes": f"eval_gain={speedup_eval:.2f}x,K={len(surr.centers_u)}",
            })
            print(
                f"  [d={dim:2d}] {name:27s} "
                f"s2={da_res.stage2_accept:.2f} ov={da_res.overall_accept:.2f} "
                f"minESS={da_res.min_ess:6.1f} eval/ESS={eval_ess_str:>6s} "
                f"({speedup_eval:4.2f}x) ESS/s@5ms={da_res.eff_ess_per_sec_5ms:6.2f} "
                f"SWD={swd:.3f} fit={da_res.fit_sec*1e3:5.1f}ms"
            )

        # 2) Cross-fitted Zero-Variance Stein Control Variates on standard_hmc draws+grads
        assert hmc_res.grads is not None
        cv_list = evaluate_stein_control_variates(
            hmc_res.draws, hmc_res.grads, hmc_res.warmup_thetas, max_rbf_centers=32
        )
        for cv in cv_list:
            rows.append({
                "suite": "stein_zv_cv_dim_wall",
                "target": f"nonlinear_ode_{dim}d",
                "dim": str(dim),
                "method": cv.method,
                "metric_a": f"raw_var={cv.raw_var_mean:.5f}",
                "metric_b": f"cv_var={cv.cv_var_mean:.5f}",
                "min_ess": "NA",
                "evals_per_ess": "NA",
                "ess_per_sec": "NA",
                "eff_ess_s_5ms": "NA",
                "swd_or_vrf": f"VRF={cv.vrf:.2f}x",
                "fit_ms": f"{cv.cv_overhead_ms:.1f}",
                "notes": "cross_fitted_2fold",
            })
            print(
                f"  [d={dim:2d}] SteinCV {cv.method:20s} "
                f"VRF={cv.vrf:6.2f}x  raw_var={cv.raw_var_mean:.5f} -> cv_var={cv.cv_var_mean:.5f} "
                f"overhead={cv.cv_overhead_ms:5.1f}ms"
            )

    return rows


def run_skew_t_edgeworth_suite() -> list[dict[str, str]]:
    """Benchmark Student-t-dominated 3rd-order skewness proposal vs Gaussian & Student-t Laplace."""
    rows: list[dict[str, str]] = []
    print("\n=== Probe 2.3: Student-t-Dominated 3rd-Order Skewness Edgeworth (Exact IS & IMH) ===")

    targets = make_skew_targets()
    rng_diag = np.random.default_rng(0)

    for tgt in targets:
        # Negative control diagnostic: naive Gaussian Edgeworth negative density fraction
        p_naive = LaplaceProposal.fit(tgt.log_prob, tgt.dim, "naive_gaussian_edgeworth", init=tgt.init_point)
        neg_frac = p_naive.negative_density_fraction(rng_diag, n=10000)

        print(f"\n  Target: {tgt.name} (d={tgt.dim})  [naive Gaussian Edgeworth negative-density frac = {neg_frac*100:.1f}%]")
        for kind in ("gaussian_laplace", "student_t_laplace", "skew_t_edgeworth"):
            prop = LaplaceProposal.fit(tgt.log_prob, tgt.dim, kind, init=tgt.init_point, nu=5.0, delta=0.08, gamma_damp=0.25)
            res = evaluate_proposal_is_imh(tgt, prop, n_is=8000, n_imh=4000, seed=42)
            rows.append({
                "suite": "skew_t_edgeworth",
                "target": tgt.name,
                "dim": str(tgt.dim),
                "method": kind,
                "metric_a": f"khat={res.pareto_khat:.3f}",
                "metric_b": f"imh_acc={res.imh_accept:.3f}",
                "min_ess": f"{res.is_ess_frac*8000:.1f}",
                "evals_per_ess": f"{1.0/max(res.is_ess_frac, 1e-12):.2f}",
                "ess_per_sec": "NA",
                "eff_ess_s_5ms": "NA",
                "swd_or_vrf": f"SWD={res.swd:.4f}",
                "fit_ms": "NA",
                "notes": f"is_ess_frac={res.is_ess_frac:.3f},logZ_err={res.log_z_err:.4f},naive_neg={neg_frac:.3f}",
            })
            print(
                f"    {kind:20s} khat={res.pareto_khat:6.3f} "
                f"IS-ESS={res.is_ess_frac*100:5.1f}%  IMH_acc={res.imh_accept*100:5.1f}%  "
                f"|logZ_err|={res.log_z_err:.4f}  SWD={res.swd:.4f}"
            )

    return rows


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
    rows.extend(run_da_hmc_and_stein_dimension_wall())
    rows.extend(run_skew_t_edgeworth_suite())
    tsv_path = PROJECT_DIR / "results.tsv"
    write_tsv(rows, tsv_path)
    print(f"\nSaved {len(rows)} benchmark rows to {tsv_path} (total wall: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
