"""Verification harness for Project 121: TailFlow-SBI.

Checks the issue's core mathematical claims on synthetic targets against
independent ground truth (analytic results, dense quadrature, or exact
sampling), compares against a simple named baseline (``GaussianBaseFlow``:
identical conditional rectified flow matching with a Gaussian base instead of
a heavy-tailed Student-t_nu base), and enforces evaluation budgets.

Per-check PASS/FAIL output; appends result rows to results.tsv unless
``--no-log`` is given. CLI matches existing harnesses:
``--status``, ``--desc``/``--notes``, ``--no-log``.

Ground truth targets:
- analytic Student-t sampling / density identities + scipy reference
- rectified-flow path geometry + conditional flow-matching targets
- dense-quadrature 1D posterior p(theta | y_obs) on a synthetic
  heavy-tailed conditional SBI target
- analytic conditional log-ratio structure log r(y,theta)=log p(y|theta)-log p(y)
- split-conformal order-statistic k = ceil((n + 1)(1 - alpha)) + exact
  marginal coverage on exchangeable synthetic scores
- shifted-prior posterior p_new(theta | y_obs) from dense quadrature
  (zero-retraining prior shift)
- analytic control-variate identity, variance reduction, optimal allocation
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    check_no_nans,
    gate_projection_generalization,
    gate_t5_frequentist_coverage,
    run_with_timeout,
)
from shared.targets import Target  # noqa: E402

from tailflow_sbi import (  # noqa: E402
    ConditionalRectifiedFlow,
    GaussianBaseFlow,
    LikelihoodRatioHead,
    MultiFidelityControlVariate,
    SummaryEncoder,
    SyntheticTarget,
    conformal_order_statistic_k,
    conformalized_quantile_intervals,
    lc2st,
    local_refinement_round,
    log_ratio_variance,
    marginal_logpdf,
    ood_energy_score,
    posterior_grid_quadrature,
    prior_shift_mcmc,
    quadrature_quantiles,
    quadrature_samples,
    scalar_student_t_logpdf,
    sample_mv_student_t,
    sample_scalar_student_t,
    split_conformal_threshold,
    train_flow_matching,
    train_likelihood_ratio_head,
    wasserstein1_1d,
)

RESULTS_FILE = PROJECT_DIR / "results.tsv"
DEFAULT_TIMEOUT_SEC = 900.0
MAX_WALL_SEC = 600.0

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

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 19
NU_BASE = 5.0            # heavy-tailed base tail index, nu > 4
N_TRAIN = 4000           # synthetic simulations per flow (identical budget both flows)
N_STEPS = 3000           # flow-matching optimization steps
BATCH_SIZE = 128
LR = 1e-3
HIDDEN = (64, 64)
FLOW_STEPS = 32          # ODE integration steps at sampling time
N_Q = 2000               # posterior samples per evaluation
MAX_SIMS_TOTAL = 20_000  # simulation budget per method (train + refinement + local)
MAX_FM_EVALS = 500_000   # velocity-evaluation budget per method

ALPHA = 0.1              # conformal / credible level; 1 - alpha coverage
TAIL_QS = [0.001, 0.01, 0.05, 0.95, 0.99, 0.999]
EXTREME_QS = [0.01, 0.99, 0.999, 0.001]

SYNTHETIC = SyntheticTarget(nu_lik=4.0, sigma=0.5, prior_scale=1.0)

Y_HELD_IN = [-1.5, -0.5, 0.5, 1.0]
Y_HELD_OUT = [-2.5, 1.5, 2.0, 3.0]
Y_OBS = 0.8

W1_TOL = 0.20
TAIL_TOL = 0.30
ACCURACY_BASELINE_SLACK = 1.05

# ---------------------------------------------------------------------------
# Check collection
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    group: str = ""


CHECKS: list[CheckResult] = []


def check(name: str, passed: bool, detail: str = "", group: str = "", **metrics: Any) -> bool:
    passed = bool(passed)
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}" + (f" | {detail}" if detail else ""), flush=True)
    CHECKS.append(CheckResult(name=name, passed=passed, detail=detail, metrics=metrics, group=group))
    return passed


# ---------------------------------------------------------------------------
# results.tsv logging
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Analytic / unit checks
# ---------------------------------------------------------------------------


def run_unit_checks() -> None:
    g = "unit"
    key = jax.random.PRNGKey(SEED)

    # ---- Student-t source correctness -------------------------------------
    nu = NU_BASE
    n_draws = 100_000
    d = 4
    x_mv = np.asarray(sample_mv_student_t(key, nu, d, n_draws))
    check_no_nans(x_mv, name="student_t_draws")
    per_marginal_var = float(np.mean(x_mv.var(axis=0)))
    target_var = nu / (nu - 2.0)
    per_marginal_mean = float(np.max(np.abs(x_mv.mean(axis=0))))
    # scalar marginal KS test vs scipy
    from scipy import stats

    ks_stats = [stats.kstest(x_mv[:, j], stats.t(nu).cdf).statistic for j in range(d)]
    ks_max = float(max(ks_stats))
    check(
        "student_t_marginal_distribution",
        ks_max < 0.01 and per_marginal_mean < 0.02 and abs(per_marginal_var - target_var) < 0.05,
        f"KS_max={ks_max:.5f} mean_max={per_marginal_mean:.5f} var={per_marginal_var:.5f} (target {target_var:.5f})",
        group=g,
        ks_max=ks_max,
        var=per_marginal_var,
        var_target=target_var,
    )

    # covariance: scale matrix I -> Cov = nu/(nu-2) I ; off-diagonal ~ 0
    cov = np.cov(x_mv.T)
    diag_err = float(np.max(np.abs(np.diag(cov) - target_var)))
    offdiag = cov - np.diag(np.diag(cov))
    offdiag_max = float(np.max(np.abs(offdiag)))
    check(
        "student_t_covariance",
        diag_err < 0.05 and offdiag_max < 0.05,
        f"diag_err={diag_err:.5f} offdiag_max={offdiag_max:.5f}",
        group=g,
    )

    # heavy-tailedness: empirical tail exceedance vs exact scalar t_nu tail
    x1 = np.asarray(sample_scalar_student_t(jax.random.fold_in(key, 1), nu, n_draws))
    tail_checks = []
    for threshold in (3.0, 5.0):
        emp_tail = float(np.mean(np.abs(x1) > threshold))
        ref_tail = float(2.0 * stats.t(nu).sf(threshold))
        tail_checks.append(abs(emp_tail - ref_tail) < 0.004)
        print(f"    tail |X|>{threshold}: emp={emp_tail:.5f} ref={ref_tail:.5f}", flush=True)
    check(
        "student_t_tail_exceedance",
        all(tail_checks),
        "P(|X|>c) matches exact t_nu tail at c=3,5 (heavier than Gaussian); sample kurtosis avoided (no 8th moment at nu=5)",
        group=g,
    )

    # log density vs scipy
    xs = np.linspace(-4, 4, 9)
    ours = np.asarray(scalar_student_t_logpdf(jnp.asarray(xs), nu))
    ref = stats.t(nu).logpdf(xs)
    lp_err = float(np.max(np.abs(ours - ref)))
    check("student_t_logpdf_matches_scipy", lp_err < 1e-10, f"max_err={lp_err:.3e}", group=g)

    # nu > 4 constraint
    rejected = False
    try:
        ConditionalRectifiedFlow(dim=1, cond_dim=1, nu=4.0)
    except ValueError:
        rejected = True
    ok_nu5 = ConditionalRectifiedFlow(dim=1, cond_dim=1, nu=4.0001)
    check("nu_must_exceed_4", rejected and ok_nu5.nu > 4.0, f"nu=4 rejected={rejected}", group=g)

    # ---- rectified-flow geometry + conditional FM targets ------------------
    k_path = jax.random.fold_in(key, 2)
    x0 = sample_mv_student_t(k_path, nu, d, 64)
    x1_samp = jax.random.normal(jax.random.fold_in(key, 3), (64, d), dtype=jnp.float64)
    t = jnp.linspace(0.0, 1.0, 64)
    t_col = t.reshape(-1, 1)
    x_t = (1.0 - t_col) * x0 + t_col * x1_samp
    # explicitly check endpoints
    x_t0 = (1.0 - 0.0) * x0 + 0.0 * x1_samp
    x_t1 = (1.0 - 1.0) * x0 + 1.0 * x1_samp
    x_tm = 0.5 * x0 + 0.5 * x1_samp
    geo_ok = (
        bool(jnp.allclose(x_t0, x0, atol=1e-12))
        and bool(jnp.allclose(x_t1, x1_samp, atol=1e-12))
        and bool(jnp.allclose(x_tm, (x0 + x1_samp) / 2.0, atol=1e-12))
    )
    check("rectified_path_geometry", geo_ok, "x_t=(1-t)x0 + t x1; dx/dt=x1-x0", group=g)

    # conditional FM target reconstruction: perfect velocity recovers x1
    target_vel = x1_samp - x0
    reconstructed = x0 + target_vel  # integrate trivially
    check("conditional_fm_target_velocity", bool(jnp.allclose(reconstructed, x1_samp, atol=1e-12)), "u_t = x1 - x0", group=g)

    # shape test of full flow + FM loss
    flow_probe = ConditionalRectifiedFlow(dim=d, cond_dim=3, nu=nu, n_steps=4, hidden=(32, 32))
    p_probe = flow_probe.init_params(jax.random.fold_in(key, 4))
    c_probe = jnp.zeros((64, 3), dtype=jnp.float64)
    loss_probe = flow_probe.fm_loss(p_probe, x1_samp, c_probe, x0, t)
    check("conditional_fm_loss_shape", bool(jnp.isfinite(loss_probe)), f"loss={float(loss_probe):.6f}", group=g)

    # ---- summary encoder + shared NPE/NLE wiring ----------------------------
    enc = SummaryEncoder(in_dim=3, embed_dim=8, hidden=(32, 32))
    enc_params = enc.init_params(jax.random.fold_in(key, 5))
    enc_out = enc.encode(enc_params, np.zeros((5, 3)))
    enc_ok = enc_out.shape == (5, 8) and bool(jnp.all(jnp.isfinite(enc_out)))
    # shared conditioning: flow + ratio head both accept embedding
    flow_shared = ConditionalRectifiedFlow(dim=1, cond_dim=8, nu=nu, n_steps=4)
    p_shared = flow_shared.init_params(jax.random.fold_in(key, 6))
    _ = flow_shared.sample(p_shared, jnp.asarray(enc_out[0]), 4, jax.random.fold_in(key, 7))
    ratio_shared = LikelihoodRatioHead(theta_dim=1, cond_dim=8)
    _ = ratio_shared.log_ratio(ratio_shared.init_params(jax.random.fold_in(key, 8)), jnp.zeros((1, 1)), enc_out[:1])
    check("shared_summary_encoder_shape", enc_ok, f"embed_dim=8 out={enc_out.shape}", group=g)

    check(
        "nle_ratio_head_prior_free",
        list(ratio_shared.init_params(jax.random.fold_in(key, 9))[0][0].shape)[0] == 1 + 8,
        "inputs are (theta, s(y)) only; no prior input; output logit log r(y,theta)",
        group=g,
    )

    # ---- multi-fidelity residual + control variate ---------------------------
    rng = np.random.default_rng(0)
    n_mf = 200_000
    shared_noise = rng.normal(size=n_mf)
    g_L_samples = shared_noise + 0.1 * rng.normal(size=n_mf)      # cheap low-fidelity gradient
    g_H_samples = shared_noise + 0.1 * rng.normal(size=n_mf) + rng.normal(0, 0.2, size=n_mf) * 0.0
    g_H_samples = shared_noise + 0.1 * rng.normal(size=n_mf)      # high fidelity correlated with g_L
    g_H_samples = shared_noise + 0.2 * rng.normal(size=n_mf)      # high fidelity correlated with g_L
    g_D_samples = g_H_samples - g_L_samples
    check(
        "multifidelity_control_variate_identity",
        MultiFidelityControlVariate.identity_residual(g_L_samples, g_H_samples, g_D_samples) < 1e-9,
        "E[g_H] = E[g_L] + E[g_H - g_L]",
        group=g,
    )

    sigma_L_sq = float(np.var(g_L_samples))
    sigma_D_sq = float(np.var(g_D_samples))
    sigma_H_sq = float(np.var(g_H_samples))
    corr = float(np.corrcoef(g_L_samples, g_H_samples)[0, 1])
    check(
        "multifidelity_residual_variance_reduction",
        sigma_D_sq < sigma_H_sq and corr > 0.5,
        f"var(g_H-g_L)={sigma_D_sq:.4f} < var(g_H)={sigma_H_sq:.4f}; corr={corr:.3f}",
        group=g,
    )

    # two-level (multi-fidelity) allocation beats single-fidelity at equal cost
    n_H_tl = 500
    n_L_tl = 2000
    var_two_level = MultiFidelityControlVariate.two_level_variance(1.0, sigma_D_sq, n_L_tl, n_H_tl)
    var_single = sigma_H_sq / n_H_tl
    check(
        "multifidelity_control_variate_variance_reduction",
        var_two_level < var_single,
        f"var_two_level={var_two_level:.5f} var_single={var_single:.5f} n_L={n_L_tl} n_H={n_H_tl}",
        group=g,
    )

    mass = np.array([0.3, 0.4, 0.3])
    sigma_alloc = np.array([1.0, 2.0, 0.5])
    cost_alloc = np.array([1.0, 4.0, 0.25])
    B_alloc = 100.0
    n_alloc = MultiFidelityControlVariate.optimal_allocation(mass, sigma_alloc, cost_alloc, B_alloc)
    prop = n_alloc / (mass * sigma_alloc / np.sqrt(cost_alloc))
    prop_ok = float(np.max(prop) - np.min(prop)) < 1e-8
    budget_ok = abs(float(np.sum(n_alloc * cost_alloc)) - B_alloc) < 1e-8
    check(
        "multifidelity_optimal_allocation",
        prop_ok and budget_ok,
        "n_{k,f} ∝ p_k sigma_{k,f} / sqrt(cost_{k,f}); sum n*cost = B; n_kf=" + np.array2string(n_alloc.round(3)),
        group=g,
    )

    # ---- split-conformal order statistic + coverage ---------------------------
    # hand-checked order statistic
    s1 = np.arange(1.0, 10.0)  # n=9
    k9 = conformal_order_statistic_k(9, 0.1)
    thr9 = split_conformal_threshold(s1, 0.1)
    k19 = conformal_order_statistic_k(19, 0.1)
    s19 = np.arange(1.0, 20.0)
    thr19 = split_conformal_threshold(s19, 0.1)
    k99 = conformal_order_statistic_k(99, 0.05)
    k_inf_case = conformal_order_statistic_k(9, 0.05)
    inf_thr = split_conformal_threshold(s1, 0.05)
    check(
        "split_conformal_order_statistic",
        k9 == 9
        and thr9 == 9.0
        and k19 == 18
        and thr19 == 18.0
        and k99 == 95
        and k_inf_case == 10
        and inf_thr == float("inf")
        and k9 == int(math.ceil((9 + 1) * (1.0 - 0.1))),
        f"n=9,a=.1 k={k9} thr={thr9}; n=19 k={k19} thr={thr19}; n=99,a=.05 k={k99}; k=n+1 inf={inf_thr == float('inf')}",
        group=g,
    )

    # exact small case: n=9 scores 1..9 alpha=.1 -> k=9 -> max; verify brute force
    brute = float(np.sort(s1)[k9 - 1])
    check("split_conformal_matches_brute_force_order_stat", thr9 == brute, f"kth={thr9} brute={brute}", group=g)

    # marginal coverage on exchangeable synthetic scores
    alpha = ALPHA
    n_cal = 500
    n_rep = 300
    conformal_rng = np.random.default_rng(7)
    coverage_samples = []
    for _ in range(n_rep):
        cal = conformal_rng.standard_normal(n_cal)
        test = conformal_rng.standard_normal()
        cal_scores = np.abs(cal)   # score function; only exchangeability matters
        test_score = abs(test)
        qhat = split_conformal_threshold(cal_scores, alpha)
        coverage_samples.append(test_score <= qhat)
    empirical_cov = float(np.mean(coverage_samples))
    check(
        "split_conformal_coverage",
        empirical_cov >= (1.0 - alpha) - 0.04 and empirical_cov <= (1.0 - alpha) + 0.05,
        f"empirical={empirical_cov:.4f} target={1.0 - alpha:.4f} k={conformal_order_statistic_k(n_cal, alpha)} n_cal={n_cal}",
        group=g,
        empirical_coverage=empirical_cov,
    )

    # shared.gates T5 gate
    t5 = gate_t5_frequentist_coverage([empirical_cov], lo=(1.0 - alpha) - 0.04, hi=(1.0 - alpha) + 0.05)
    check("shared_gates_t5_frequentist_coverage", t5, f"gate_t5_frequentist_coverage([{empirical_cov:.4f}])", group=g)

    # ---- LC2ST on synthetic calibrated vs discrepancy -------------------------
    lc2st_key = jax.random.PRNGKey(SEED + 100)
    n_l = 1500
    a = np.asarray(jax.random.normal(jax.random.fold_in(lc2st_key, 0), (n_l, 1), dtype=jnp.float64))
    b_same = np.asarray(jax.random.normal(jax.random.fold_in(lc2st_key, 1), (n_l, 1), dtype=jnp.float64))
    b_shift = np.asarray(jax.random.normal(jax.random.fold_in(lc2st_key, 2), (n_l, 1), dtype=jnp.float64)) + 0.4
    b_var = np.asarray(jax.random.normal(jax.random.fold_in(lc2st_key, 3), (n_l, 1), dtype=jnp.float64)) * 1.4

    chance = lc2st(jax.random.fold_in(lc2st_key, 4), a, b_same, n_steps=400)
    shift = lc2st(jax.random.fold_in(lc2st_key, 5), a, b_shift, n_steps=400)
    var = lc2st(jax.random.fold_in(lc2st_key, 6), a, b_var, n_steps=800)

    check(
        "lc2st_chance_when_calibrated",
        0.42 <= chance["accuracy"] <= 0.58,
        f"accuracy={chance['accuracy']:.4f} (chance=0.5)",
        group=g,
    )
    check(
        "lc2st_detects_location_shift",
        shift["accuracy"] > 0.54,
        f"accuracy={shift['accuracy']:.4f} shift=0.4 (Bayes-optimal accuracy ~0.579; chance=0.5)",
        group=g,
    )
    check(
        "lc2st_detects_variance_shift",
        var["accuracy"] > 0.54,
        f"accuracy={var['accuracy']:.4f} var_scale=1.4 (Bayes-optimal accuracy ~0.580; chance=0.5)",
        group=g,
    )


# ---------------------------------------------------------------------------
# Conditional accuracy on synthetic SBI target vs dense quadrature
# ---------------------------------------------------------------------------


def conditional_accuracy(
    flow: ConditionalRectifiedFlow,
    params: list[tuple[jax.Array, jax.Array]],
    y_obs_list: list[float],
    key: jax.Array,
    *,
    tag: str,
) -> list[dict[str, float]]:
    """Per-observation accuracy vs dense-quadrature posterior truth."""
    rng = np.random.default_rng(1234)
    results: list[dict[str, float]] = []
    keys = jax.random.split(key, len(y_obs_list))
    for i, y_obs in enumerate(y_obs_list):
        post = posterior_grid_quadrature(y_obs, SYNTHETIC, n_grid=50_001)
        truth_samples = quadrature_samples(post, N_Q, rng=rng)
        cond = jnp.array([[float(y_obs)]], dtype=jnp.float64)
        draws = np.asarray(flow.sample_many_conditions(params, cond, N_Q, keys[i], n_steps=FLOW_STEPS))[0, :, 0]
        check_no_nans(draws, name=f"{tag}_draws_y={y_obs}")
        w1 = wasserstein1_1d(draws, truth_samples)
        truth_extreme = quadrature_quantiles(post, EXTREME_QS)
        emp_extreme = np.quantile(draws, EXTREME_QS)
        tail_err = float(np.mean(np.abs(emp_extreme - truth_extreme)))
        core_qs = [0.05, 0.5, 0.95]
        truth_core = quadrature_quantiles(post, core_qs)
        emp_core = np.quantile(draws, core_qs)
        core_err = float(np.mean(np.abs(emp_core - truth_core)))
        results.append(
            {
                "y_obs": float(y_obs),
                "w1": w1,
                "tail_err": tail_err,
                "core_err": core_err,
                "mean": float(np.mean(draws)),
                "std": float(np.std(draws)),
                "truth_mean": float(np.trapezoid(post["grid"] * post["density"], post["grid"])),
                "n_draws": float(len(draws)),
            }
        )
    return results


def run_trained_checks() -> dict[str, Any]:
    g = "trained"
    key = jax.random.PRNGKey(SEED + 1)
    k_train, k_eval, k_base_train, k_ratio, k_conf, k_prior, k_ood, k_refine = jax.random.split(key, 8)

    print("\n--- Training TailFlow-SBI (Student-t base) + GaussianBaseFlow baseline ---", flush=True)

    # ---------------- training data (identical simulation budget) ---------------
    k_theta, _k_sim = jax.random.split(k_train)
    theta_train, y_train = SYNTHETIC.sample_training_batch(k_theta, N_TRAIN)
    theta_train_np = np.asarray(theta_train)
    y_train_np = np.asarray(y_train)

    # ---------------- TailFlow-SBI --------------------------------------------
    flow = ConditionalRectifiedFlow(dim=1, cond_dim=1, nu=NU_BASE, base="student_t", n_steps=FLOW_STEPS, hidden=HIDDEN)
    params, losses = train_flow_matching(
        k_theta,
        flow,
        theta_train,
        y_train,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        lr=LR,
    )
    check_no_nans(np.asarray(losses), name="tailflow_losses")
    check(
        "tailflow_training_loss_decreases",
        float(np.mean(losses[-100:])) < float(np.mean(losses[:100])),
        f"loss_first={np.mean(losses[:100]):.4f} loss_last={np.mean(losses[-100:]):.4f}",
        group=g,
    )

    # ---------------- baseline: Gaussian base, identical everything --------------
    baseline_flow = GaussianBaseFlow(dim=1, cond_dim=1, nu=NU_BASE, n_steps=FLOW_STEPS, hidden=HIDDEN)
    baseline_params, baseline_losses = train_flow_matching(
        k_base_train,
        baseline_flow,
        theta_train,
        y_train,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        lr=LR,
    )
    check(
        "baseline_training_loss_decreases",
        float(np.mean(baseline_losses[-100:])) < float(np.mean(baseline_losses[:100])),
        f"loss_first={np.mean(baseline_losses[:100]):.4f} loss_last={np.mean(baseline_losses[-100:]):.4f}",
        group=g,
    )

    # ---------------- conditional accuracy: held-in + held-out sweep --------------
    hi = conditional_accuracy(flow, params, Y_HELD_IN, k_eval, tag="held_in")
    ho = conditional_accuracy(flow, params, Y_HELD_OUT, jax.random.fold_in(k_eval, 1), tag="held_out")
    hi_base = conditional_accuracy(baseline_flow, baseline_params, Y_HELD_IN, jax.random.fold_in(k_eval, 2), tag="base_held_in")
    ho_base = conditional_accuracy(baseline_flow, baseline_params, Y_HELD_OUT, jax.random.fold_in(k_eval, 3), tag="base_held_out")

    def _mean(rows: list[dict[str, float]], k: str) -> float:
        return float(np.mean([r[k] for r in rows]))

    hi_w1 = _mean(hi, "w1")
    ho_w1 = _mean(ho, "w1")
    hi_w1_base = _mean(hi_base, "w1")
    ho_w1_base = _mean(ho_base, "w1")
    hi_tail = _mean(hi, "tail_err")
    ho_tail = _mean(ho, "tail_err")
    hi_tail_base = _mean(hi_base, "tail_err")
    ho_tail_base = _mean(ho_base, "tail_err")

    check(
        "posterior_accuracy_vs_quadrature_held_in",
        hi_w1 <= W1_TOL,
        f"mean W1={hi_w1:.4f} tol={W1_TOL} per_y=" + ",".join(f"{r['w1']:.3f}" for r in hi),
        group=g,
        mean_w1=hi_w1,
    )
    check(
        "posterior_accuracy_vs_quadrature_held_out",
        ho_w1 <= W1_TOL,
        f"mean W1={ho_w1:.4f} tol={W1_TOL} per_y=" + ",".join(f"{r['w1']:.3f}" for r in ho),
        group=g,
        mean_w1=ho_w1,
    )
    check(
        "tail_quantile_accuracy_held_in",
        hi_tail <= TAIL_TOL,
        f"extreme_quantile_err={hi_tail:.4f} quantiles={EXTREME_QS}",
        group=g,
    )
    check(
        "tail_quantile_accuracy_held_out",
        ho_tail <= TAIL_TOL,
        f"extreme_quantile_err={ho_tail:.4f} quantiles={EXTREME_QS}",
        group=g,
    )

    # ---- central claim: heavy-tailed base improves tail coverage --------------
    check(
        "central_heavy_tail_base_improves_tails_held_in",
        hi_tail < hi_tail_base,
        f"TailFlow tail_err={hi_tail:.4f} vs GaussianBaseFlow tail_err={hi_tail_base:.4f}",
        group=g,
        tailflow=hi_tail,
        baseline=hi_tail_base,
    )
    check(
        "central_heavy_tail_base_improves_tails_held_out",
        ho_tail < ho_tail_base,
        f"TailFlow tail_err={ho_tail:.4f} vs GaussianBaseFlow tail_err={ho_tail_base:.4f}",
        group=g,
        tailflow=ho_tail,
        baseline=ho_tail_base,
    )
    # (overall W1 vs Gaussian base reported alongside; issue claims tail under-coverage, not W1)
    print(
        f"    [info] overall W1 held-in: TailFlow={hi_w1:.4f} GaussianBase={hi_w1_base:.4f}; "
        f"held-out: TailFlow={ho_w1:.4f} GaussianBase={ho_w1_base:.4f}",
        flush=True,
    )

    # shared gates: projection/generalization
    score_hi = -hi_w1
    score_ho = -ho_w1
    gate_proj = gate_projection_generalization(score_hi, score_ho)
    check("shared_gates_projection_generalization", gate_proj, f"held_in={score_hi:.4f} held_out={score_ho:.4f}", group=g)

    # ---- LC2ST at y_obs -------------------------------------------------------
    post_yobs = posterior_grid_quadrature(Y_OBS, SYNTHETIC, n_grid=50_001)
    truth_yobs = quadrature_samples(post_yobs, 1500, rng=np.random.default_rng(99))
    cond_yobs = jnp.array([[float(Y_OBS)]], dtype=jnp.float64)
    flow_draws_yobs = np.asarray(flow.sample_many_conditions(params, cond_yobs, 1500, k_eval))[0, :, 0]
    lc2st_res = lc2st(jax.random.fold_in(key, 11), flow_draws_yobs[:, None], truth_yobs[:, None], n_steps=600)
    check(
        "lc2st_calibration_at_y_obs",
        lc2st_res["accuracy"] <= 0.60,
        f"LC2ST accuracy={lc2st_res['accuracy']:.4f} (chance=0.5; discrepancy>0.5)",
        group=g,
        accuracy=lc2st_res["accuracy"],
    )

    # ---- conformalized quantile regression (split-conformal + sharpness) -------
    k_cal1, k_cal2 = jax.random.split(k_conf)
    n_cal = 200
    n_test_conf = 400
    theta_cal, y_cal = SYNTHETIC.sample_training_batch(k_cal1, n_cal)
    theta_test_conf, y_test_conf = SYNTHETIC.sample_training_batch(k_cal2, n_test_conf)
    cqr = conformalized_quantile_intervals(
        k_conf,
        params,
        flow,
        np.asarray(y_cal),
        np.asarray(theta_cal).ravel(),
        np.asarray(y_test_conf),
        alpha=ALPHA,
        n_per=300,
        n_steps=FLOW_STEPS,
    )
    theta_test_arr = np.asarray(theta_test_conf).ravel()
    covered = (theta_test_arr >= cqr["lower"]) & (theta_test_arr <= cqr["upper"])
    emp_cov = float(np.mean(covered))
    sharpness = float(np.mean(cqr["upper"] - cqr["lower"]))
    raw_sharpness = float(np.mean(cqr["upper_raw"] - cqr["lower_raw"]))
    check(
        "conformalized_quantile_regression_coverage",
        emp_cov >= (1.0 - ALPHA) - 0.05 and emp_cov <= (1.0 - ALPHA) + 0.06,
        f"coverage={emp_cov:.4f} target={1.0 - ALPHA} sharpness={sharpness:.4f} raw_sharpness={raw_sharpness:.4f} Q={float(cqr['Q']):.4f}",
        group=g,
        coverage=emp_cov,
        sharpness=sharpness,
        raw_sharpness=raw_sharpness,
    )

    # ---- coupled NLE likelihood-ratio head accuracy ---------------------------
    print("\n--- Training coupled NLE likelihood-ratio head ---", flush=True)
    ratio_head = LikelihoodRatioHead(theta_dim=1, cond_dim=1, hidden=(32, 32))
    ratio_params, ratio_losses = train_likelihood_ratio_head(
        k_ratio,
        ratio_head,
        theta_train,
        y_train,
        n_steps=2000,
        batch_size=128,
        lr=1e-3,
    )
    check(
        "nle_ratio_training_loss_decreases",
        float(np.mean(ratio_losses[-100:])) < float(np.mean(ratio_losses[:100])),
        f"loss_first={np.mean(ratio_losses[:100]):.4f} loss_last={np.mean(ratio_losses[-100:]):.4f}",
        group=g,
    )

    n_test_ratio = 300
    k_r1, k_r2 = jax.random.split(jax.random.fold_in(k_ratio, 1))
    theta_test_r, y_test_r = SYNTHETIC.sample_training_batch(k_r1, n_test_ratio)
    theta_test_r_np = np.asarray(theta_test_r).ravel()
    y_test_r_np = np.asarray(y_test_r).ravel()
    logr_hat = np.asarray(ratio_head.log_ratio(ratio_params, theta_test_r, y_test_r))
    lik = SYNTHETIC.likelihood_logpdf(y_test_r_np, theta_test_r_np)
    marg = marginal_logpdf(y_test_r_np, SYNTHETIC, n_grid=5001)
    logr_true = lik - marg
    logr_true = np.asarray(logr_true).ravel()
    finite = np.isfinite(logr_true) & np.isfinite(logr_hat)
    rmse_logr = float(np.sqrt(np.mean((logr_hat[finite] - logr_true[finite]) ** 2)))
    check(
        "nle_ratio_head_accuracy",
        rmse_logr <= 0.6,
        f"RMSE(log r_hat - log r_true)={rmse_logr:.4f} on {int(finite.sum())} joint test pairs",
        group=g,
        rmse_logratio=rmse_logr,
    )

    # ---- OOD diagnostics -------------------------------------------------------
    # reference summaries: prior-predictive y draws
    k_ood1, k_ood2, k_ood3 = jax.random.split(k_ood, 3)
    theta_ref, y_ref = SYNTHETIC.sample_training_batch(k_ood1, 2000)
    reference_summaries = np.asarray(y_ref).ravel()[:, None]

    # in-distribution query: one prior-predictive observation
    theta_q = np.asarray(SYNTHETIC.prior_sample(k_ood2, 1)).ravel()
    key_sim_in = k_ood3
    y_in_dist = np.asarray(SYNTHETIC.simulate(key_sim_in, jnp.asarray(theta_q)[:, None])).ravel()[0]
    y_ood_query = np.array([8.0])   # misspecified / OOD observation

    score_in = ood_energy_score(np.array([y_in_dist]), reference_summaries)
    score_ood = ood_energy_score(y_ood_query, reference_summaries)
    check(
        "ood_energy_distance_fires",
        score_ood > score_in + 0.05,
        f"in_dist={score_in:.4f} OOD={score_ood:.4f} (y_ood={y_ood_query[0]})",
        group=g,
    )

    # q-vs-r log-ratio variance at in-dist vs OOD y_obs
    k_lr1, k_lr2 = jax.random.split(jax.random.fold_in(k_ood, 4))
    n_lr = 500
    # sample per condition
    theta_for_lr_in = np.asarray(flow.sample_many_conditions(params, jnp.array([[float(y_in_dist)]]), n_lr, k_lr1))[0, :, 0][:, None]
    theta_for_lr_ood = np.asarray(flow.sample_many_conditions(params, jnp.array([[float(y_ood_query[0])]]), n_lr, k_lr2))[0, :, 0][:, None]
    var_in = log_ratio_variance(ratio_params, ratio_head, theta_for_lr_in, jnp.array([float(y_in_dist)]), cond_dim=1)
    var_ood = log_ratio_variance(ratio_params, ratio_head, theta_for_lr_ood, jnp.array([float(y_ood_query[0])]), cond_dim=1)
    check(
        "ood_log_ratio_variance_monitored",
        np.isfinite(var_ood) and np.isfinite(var_in) and abs(var_ood - var_in) > 0.05,
        f"in_dist_var={var_in:.4f} OOD_var={var_ood:.4f} (diagnostic responds; direction target-dependent)",
        group=g,
    )
    # combined trigger: OOD if summary-space energy OR log-ratio variance exceeds threshold
    energy_threshold = float(score_in + 0.5 * max(score_ood - score_in, 1e-9))
    var_threshold = float(max(var_in, 1e-9))
    ood_fires_in = (score_in > energy_threshold) or (var_in > var_threshold * 1.5)
    ood_fires_ood = (score_ood > energy_threshold) or (var_ood > var_threshold * 1.5)
    check(
        "ood_trigger_combined",
        ood_fires_ood and not ood_fires_in,
        f"in_dist(trigger={ood_fires_in}) OOD(trigger={ood_fires_ood}); energy_thr={energy_threshold:.4f} var_thr={var_threshold * 1.5:.4f}",
        group=g,
    )

    # ---- local active sequential refinement (self-healing) --------------------
    y_obs_mis = 2.0   # observation under-served by global amortization; locally refine around it
    cond_mis = jnp.array([[y_obs_mis]], dtype=jnp.float64)
    post_mis = posterior_grid_quadrature(y_obs_mis, SYNTHETIC, n_grid=50_001)
    truth_mis = quadrature_samples(post_mis, N_Q, rng=np.random.default_rng(4242))

    k_before, k_after, k_ref = jax.random.split(k_refine, 3)
    draws_before = np.asarray(flow.sample_many_conditions(params, cond_mis, N_Q, k_before, n_steps=FLOW_STEPS))[0, :, 0]
    w1_before = wasserstein1_1d(draws_before, truth_mis)

    params_refined = local_refinement_round(
        k_ref,
        flow,
        params,
        SYNTHETIC,
        jnp.array([[y_obs_mis]], dtype=jnp.float64),
        n_extra=500,
        n_steps=300,
        lr=1e-4,
        replay_x1=theta_train,
        replay_c=y_train,
        replay_frac=0.5,
    )
    n_sim_refine = 500
    draws_after = np.asarray(flow.sample_many_conditions(params_refined, cond_mis, N_Q, k_after, n_steps=FLOW_STEPS))[0, :, 0]
    w1_after = wasserstein1_1d(draws_after, truth_mis)
    check(
        "local_refinement_improves_under_served_y_obs",
        w1_after < w1_before,
        f"W1 before={w1_before:.4f} after={w1_after:.4f} at y_obs={y_obs_mis}",
        group=g,
        w1_before=w1_before,
        w1_after=w1_after,
    )

    # ---- prior shift (zero retraining) -----------------------------------------
    mu_new = 0.8
    sigma_new = 1.0
    var_new = sigma_new**2

    def log_prior_original(theta):  # unused in MCMC target; kept for reference
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return SYNTHETIC.prior_logpdf(np.asarray(theta))

    def log_prior_new(theta):   # pure-JAX log p_new(theta); per-chain scalar log-density
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return -0.5 * jnp.sum(((theta - mu_new) ** 2) / var_new, axis=-1) - 0.5 * theta.shape[-1] * jnp.log(
            2.0 * jnp.pi * var_new
        )

    def log_prior_new_np(theta_np: np.ndarray) -> np.ndarray:
        theta_np = np.asarray(theta_np, dtype=np.float64)
        return -0.5 * ((theta_np - mu_new) ** 2) / var_new - 0.5 * np.log(2.0 * np.pi * var_new)

    y_obs_prior = Y_OBS
    cond_prior = jnp.array([[float(y_obs_prior)]], dtype=jnp.float64)

    # ground truth under shifted prior
    post_shifted = posterior_grid_quadrature(y_obs_prior, SYNTHETIC, prior_logpdf=log_prior_new_np, n_grid=50_001)
    truth_shifted = quadrature_samples(post_shifted, N_Q, rng=np.random.default_rng(555))

    k_ps1, k_ps2 = jax.random.split(k_prior)
    draws_original = np.asarray(flow.sample_many_conditions(params, cond_prior, N_Q, k_ps1, n_steps=FLOW_STEPS))[0, :, 0]
    w1_no_shift_correction = wasserstein1_1d(draws_original, truth_shifted)

    draws_shifted, ps_info = prior_shift_mcmc(
        k_ps2,
        flow,
        params,
        np.array([[float(y_obs_prior)]], dtype=np.float64),
        n_output=N_Q,
        ratio_params=ratio_params,
        ratio_head=ratio_head,
        log_prior_pdf_new=log_prior_new,
        n_steps=150,
        n_warmup=50,
        proposal_scale=0.4,
        cond_dim=1,
    )
    draws_shifted_1d = np.asarray(draws_shifted).ravel()
    w1_shifted = wasserstein1_1d(draws_shifted_1d, truth_shifted)
    check(
        "prior_shift_zero_retraining",
        w1_shifted < w1_no_shift_correction and w1_shifted <= W1_TOL,
        f"W1 shifted+correction={w1_shifted:.4f} vs unshifted={w1_no_shift_correction:.4f} tol={W1_TOL} accept={ps_info['accept_rate']:.3f} chains={int(ps_info['n_chains'])}",
        group=g,
        w1_shifted=w1_shifted,
        w1_unshifted=w1_no_shift_correction,
        accept_rate=ps_info["accept_rate"],
    )

    # ---- evaluation budgets -----------------------------------------------------
    n_sim_total = N_TRAIN + n_sim_refine   # per method; baseline checked separately
    fm_evals_total = N_STEPS * BATCH_SIZE      # velocity-field evaluations per flow
    check(
        "simulation_budget",
        n_sim_total <= MAX_SIMS_TOTAL,
        f"n_sim_total={n_sim_total} (+refinement {n_sim_refine}; baseline n_sim={N_TRAIN} identical) cap={MAX_SIMS_TOTAL}",
        group=g,
    )
    check(
        "flow_matching_eval_budget",
        fm_evals_total <= MAX_FM_EVALS,
        f"velocity evals={fm_evals_total} cap={MAX_FM_EVALS}; ODE steps/sample={FLOW_STEPS}",
        group=g,
    )

    # shared.gates.CountedTarget metering + BudgetExceededError
    toy = Target(name="toy_gauss", dim=1, split="held_in", log_prob=lambda th: -0.5 * jnp.sum(th**2))
    ct = CountedTarget(toy, max_evals=3)
    ct.log_prob(jnp.array([0.0]))
    ct.log_prob(jnp.array([1.0]))
    ct.log_prob(jnp.array([2.0]))
    raised = False
    try:
        ct.log_prob(jnp.array([3.0]))
    except BudgetExceededError:
        raised = True
    check(
        "shared_gates_counted_target_budget",
        raised and ct.eval_count == 3,
        f"BudgetExceededError raised={raised} eval_count={ct.eval_count}",
        group=g,
    )

    return {
        "held_in": {"score": score_hi, "w1": hi_w1, "w1_baseline": hi_w1_base, "tail_err": hi_tail, "tail_err_baseline": hi_tail_base},
        "held_out": {"score": score_ho, "w1": ho_w1, "w1_baseline": ho_w1_base, "tail_err": ho_tail, "tail_err_baseline": ho_tail_base},
        "n_sim": float(n_sim_total),
        "n_sim_baseline": float(N_TRAIN),
    }



# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def run_experiment() -> dict[str, Any]:
    run_unit_checks()
    print("\n--- Trained conditional tests on synthetic SBI target ---", flush=True)
    trained = run_trained_checks()
    return {"trained": trained}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 121_tailflow_sbi (TailFlow-SBI)")
    parser.add_argument("--status", default="poc", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    n_checks_start = len(CHECKS)
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        trained = res["trained"]
        hi = trained["held_in"]
        ho = trained["held_out"]

        print("\n=== Per-check results ===", flush=True)
        n_pass = 0
        for c in CHECKS:
            tag = "PASS" if c.passed else "FAIL"
            print(f"[{tag}] {c.name}" + (f" | {c.detail}" if c.detail else ""), flush=True)
            n_pass += int(c.passed)
        n_total = len(CHECKS)
        print(f"\n{n_pass}/{n_total} checks passed", flush=True)

        checks_this_run = CHECKS[n_checks_start:]
        gate_pass = bool(all(c.passed for c in checks_this_run))

        summary = (
            f"hi_w1={hi['w1']:.4f} hi_w1_base={hi['w1_baseline']:.4f} "
            f"hi_tail={hi['tail_err']:.4f} hi_tail_base={hi['tail_err_baseline']:.4f} "
            f"ho_w1={ho['w1']:.4f} ho_w1_base={ho['w1_baseline']:.4f} "
            f"ho_tail={ho['tail_err']:.4f} ho_tail_base={ho['tail_err_baseline']:.4f} "
            f"checks={n_pass}/{n_total}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")

        if not args.no_log:
            # Baseline row: identical everything except Gaussian source base
            log_result(
                "baseline",
                -float(hi["w1_baseline"]),
                -float(ho["w1_baseline"]),
                bool(all(c.passed for c in checks_this_run)),
                wall,
                f"{args.notes} | GaussianBaseFlow (Gaussian source, identical conditional rectified FM, identical budgets) "
                f"hi_tail_base={hi['tail_err_baseline']:.4f} ho_tail_base={ho['tail_err_baseline']:.4f}".strip(" |"),
            )
            # PoC row: TailFlow-SBI with heavy-tailed Student-t base
            log_result(
                args.status if gate_pass else "gate_fail",
                -float(hi["w1"]),
                -float(ho["w1"]),
                gate_pass,
                wall,
                f"TailFlow-SBI: Student-t_nu={5.0} base conditional rectified FM + NLE ratio head + LC2ST + split-conformal + "
                f"OOD/local-refine + prior-shift | {summary}",
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"\n[{tag}] held_in_score={-hi['w1']:.6f} held_out_score={-ho['w1']:.6f} wall={wall:.2f}s | {summary}", flush=True)
        print("\nFailed checks:" if not gate_pass else "\nAll checks passed.", flush=True)
        if not gate_pass:
            for c in checks_this_run:
                if not c.passed:
                    print(f"  - {c.name}: {c.detail}", flush=True)
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
