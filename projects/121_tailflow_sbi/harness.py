"""Verification harness for project 121: TailFlow-SBI.

Target: theta ~ t_5(0, 1), y = theta + 0.5 * t_4 noise.  Prior and likelihood
are both Student-t, so the posterior has polynomial tails; ground truth is a
dense-quadrature posterior (exact quantiles, no Monte Carlo).

Every check compares the method against independent ground truth or against
a named baseline at an identical budget:

- sampler and log-density code vs scipy; the flow's Euler-map log q vs a
  histogram of its own draws;
- Student-t base flow vs ``GaussianBaseFlow`` (same data, steps, ODE) on
  extreme-quantile error, over ``N_SEEDS`` seeds;
- multi-fidelity control-variate training (400 high-fidelity + 4000 coupled
  low-fidelity simulations) vs single-fidelity training on the same 400;
- likelihood-ratio head vs the analytic log p(y | theta) - log p(y);
- OOD triggers with thresholds calibrated on in-distribution observations only;
- TSNPE refinement at a poorly served observation, plus truncation safety;
- zero-retraining prior shift vs the shifted-prior quadrature posterior;
- split-conformal / CQR coverage and a classifier two-sample test.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, PROJECT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import shared  # noqa: F401,E402  # Ensures jax_enable_x64=True
from shared.gates import BudgetExceededError, check_no_nans, run_with_timeout  # noqa: E402

from tailflow_sbi import (  # noqa: E402
    ConditionalRectifiedFlow,
    GaussianBaseFlow,
    LikelihoodRatioHead,
    SyntheticTarget,
    c2st_accuracy,
    conformal_order_statistic_k,
    conformalized_quantile_intervals,
    energy_ood_score,
    marginal_logpdf,
    mv_student_t_logpdf,
    npe_nle_consistency,
    posterior_grid,
    posterior_quantiles,
    prior_shift_mcmc,
    sample_mv_student_t,
    split_conformal_threshold,
    train_flow_matching,
    train_flow_matching_multifidelity,
    train_likelihood_ratio_head,
    tsnpe_refinement_round,
    w1_to_truth,
)

RESULTS_FILE = PROJECT_DIR / "results.tsv"
DEFAULT_TIMEOUT_SEC = 900.0
MAX_WALL_SEC = 600.0
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score", "gate_pass", "wall_sec", "notes"]

SEED = 19
N_SEEDS = 3              # independent training seeds per flow for the base comparison
NU_BASE = 5.0            # Student-t source, matched to the prior's tail index
N_TRAIN = 4000           # high-fidelity simulations per flow
N_HI_SMALL = 400         # high-fidelity simulations in the multi-fidelity comparison
N_STEPS = 3000
BATCH_SIZE = 128
LR = 1e-3
HIDDEN = (64, 64)
FLOW_STEPS = 32
N_DRAWS = 20_000         # flow draws per observation (extreme quantiles need many)
ALPHA = 0.1
EXTREME_QS = [0.001, 0.01, 0.99, 0.999]

TARGET = SyntheticTarget(nu_prior=5.0, nu_lik=4.0, sigma=0.5)
Y_HELD_IN = [-1.5, -0.5, 0.5, 1.0]
Y_HELD_OUT = [-4.0, 2.0, 3.0, 5.0]   # further into the prior-predictive tails
Y_OBS = 0.8
Y_REFINE = 6.0
Y_OOD = 40.0

W1_TOL = 0.20
TAIL_TOL = 0.30

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, passed, detail: str = "") -> bool:
    passed = bool(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name} | {detail}", flush=True)
    CHECKS.append((name, passed, detail))
    return passed


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status, held_in_score, held_out_score, gate_pass, wall_sec, notes="") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        fmt = lambda v: f"{v:.6f}" if isinstance(v, float) else v  # noqa: E731
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(), "status": status,
            "held_in_score": fmt(held_in_score), "held_out_score": fmt(held_out_score),
            "gate_pass": str(gate_pass), "wall_sec": f"{wall_sec:.2f}", "notes": notes,
        })


# ---------------------------------------------------------------------------
# Unit checks against scipy / exact results
# ---------------------------------------------------------------------------


def run_unit_checks() -> None:
    key = jax.random.PRNGKey(SEED)
    x = np.asarray(sample_mv_student_t(key, NU_BASE, 4, 100_000))
    ks = max(stats.kstest(x[:, j], stats.t(NU_BASE).cdf).statistic for j in range(4))
    tails = [(np.mean(np.abs(x[:, 0]) > c), 2 * stats.t(NU_BASE).sf(c)) for c in (3.0, 5.0)]
    check("student_t_sampler_vs_scipy", ks < 0.01 and all(abs(e - r) < 0.004 for e, r in tails),
          f"KS_max={ks:.4f}; P(|X|>3,5) emp/exact=" + ", ".join(f"{e:.4f}/{r:.4f}" for e, r in tails))

    xs = np.linspace(-6, 6, 13)[:, None]
    err = float(np.max(np.abs(np.asarray(mv_student_t_logpdf(jnp.asarray(xs), NU_BASE)) - stats.t(NU_BASE).logpdf(xs[:, 0]))))
    xs3 = np.random.default_rng(0).standard_normal((5, 3)) * 2
    err3 = float(np.max(np.abs(np.asarray(mv_student_t_logpdf(jnp.asarray(xs3), NU_BASE))
                               - stats.multivariate_t(np.zeros(3), np.eye(3), df=NU_BASE).logpdf(xs3))))
    check("student_t_logpdf_vs_scipy", max(err, err3) < 1e-10, f"max_err 1d={err:.1e} 3d={err3:.1e}")

    rejected = False
    try:
        ConditionalRectifiedFlow(dim=1, cond_dim=1, nu=4.0)
    except ValueError:
        rejected = True
    check("nu_must_exceed_4", rejected, "nu=4 rejected")

    ks_hand = [(9, .1, 9), (19, .1, 18), (99, .05, 95), (9, .05, 10)]
    ok = all(conformal_order_statistic_k(n, a) == k for n, a, k in ks_hand)
    ok &= split_conformal_threshold(np.arange(9.0, 0.0, -1.0), 0.1) == 9.0
    ok &= split_conformal_threshold(np.arange(1.0, 10.0), 0.05) == math.inf
    check("split_conformal_order_statistic", ok, "hand-computed k for (n, alpha) = " + str([(n, a) for n, a, _ in ks_hand]))

    rng = np.random.default_rng(7)
    cov = np.mean([abs(rng.standard_normal()) <= split_conformal_threshold(np.abs(rng.standard_normal(500)), ALPHA)
                   for _ in range(2000)])
    # finite-sample guarantee: coverage in [1-alpha, 1-alpha + 1/(n+1)]; MC SE ~ 0.0067
    check("split_conformal_coverage", 0.88 <= cov <= 0.92, f"coverage={cov:.4f} (exact {conformal_order_statistic_k(500, ALPHA) / 501:.4f})")

    kc = jax.random.PRNGKey(SEED + 100)
    a = rng.standard_normal(1500)
    acc_same = c2st_accuracy(jax.random.fold_in(kc, 0), a, rng.standard_normal(1500))
    acc_loc = c2st_accuracy(jax.random.fold_in(kc, 1), a, rng.standard_normal(1500) + 0.4)
    acc_var = c2st_accuracy(jax.random.fold_in(kc, 2), a, 1.4 * rng.standard_normal(1500))
    check("c2st_chance_when_equal", 0.44 <= acc_same <= 0.56, f"accuracy={acc_same:.3f} (chance 0.5)")
    check("c2st_detects_shift", acc_loc > 0.54 and acc_var > 0.54,
          f"location 0.4: {acc_loc:.3f}, scale 1.4: {acc_var:.3f} (Bayes-optimal ~0.58 each)")


# ---------------------------------------------------------------------------
# Trained checks
# ---------------------------------------------------------------------------


def evaluate(flow, params, ys, key) -> dict:
    """Mean W1 and extreme-quantile error vs quadrature over observations ``ys``."""
    w1, tail = [], []
    for i, y in enumerate(ys):
        post = posterior_grid(y, TARGET)
        draws = np.asarray(flow.sample_at(params, y, N_DRAWS, jax.random.fold_in(key, i)))[:, 0]
        check_no_nans(draws, name=f"draws_y={y}")
        w1.append(w1_to_truth(draws, post))
        tail.append(float(np.mean(np.abs(np.quantile(draws, EXTREME_QS) - posterior_quantiles(post, EXTREME_QS)))))
    return {"w1": float(np.mean(w1)), "tail": float(np.mean(tail)), "w1_per_y": w1}


def simulate_data(seed: int, n: int):
    rng = np.random.default_rng(seed)
    theta = TARGET.prior_sample(rng, n)
    y_hi, y_lo = TARGET.simulate_coupled(rng, theta)
    return theta, y_hi, y_lo


def run_trained_checks() -> dict:
    key = jax.random.PRNGKey(SEED + 1)
    k_flow, k_eval, k_mf, k_ratio, k_conf, k_prior, k_ood, k_ref = jax.random.split(key, 8)
    theta, y, _ = simulate_data(SEED, N_TRAIN)

    # ---- Student-t base vs Gaussian base, N_SEEDS seeds, identical data/budget ----
    print("\n--- TailFlow (t_5 base) vs GaussianBaseFlow ---", flush=True)
    res = {"tailflow": [], "gaussian": []}
    params_t0 = None
    flow_t = ConditionalRectifiedFlow(dim=1, cond_dim=1, nu=NU_BASE, n_steps=FLOW_STEPS, hidden=HIDDEN)
    flow_g = GaussianBaseFlow(dim=1, cond_dim=1, n_steps=FLOW_STEPS, hidden=HIDDEN)
    for s in range(N_SEEDS):
        ks = jax.random.fold_in(k_flow, s)
        for name, flow in (("tailflow", flow_t), ("gaussian", flow_g)):
            params, _ = train_flow_matching(ks, flow, theta, y, n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR)
            ev_in = evaluate(flow, params, Y_HELD_IN, jax.random.fold_in(k_eval, s))
            ev_out = evaluate(flow, params, Y_HELD_OUT, jax.random.fold_in(k_eval, 100 + s))
            res[name].append((ev_in, ev_out))
            print(f"    seed {s} {name:8s}: W1 in={ev_in['w1']:.4f} out={ev_out['w1']:.4f} "
                  f"tail in={ev_in['tail']:.4f} out={ev_out['tail']:.4f}", flush=True)
            if name == "tailflow" and s == 0:
                params_t0 = params

    def agg(name, split, metric):
        return float(np.mean([r[split][metric] for r in res[name]]))

    m = {f"{n}_{sp}_{mt}": agg(n, i, mt) for n in res for i, sp in enumerate(("in", "out")) for mt in ("w1", "tail")}
    for sp in ("in", "out"):
        check(f"posterior_w1_held_{sp}", m[f"tailflow_{sp}_w1"] <= W1_TOL,
              f"TailFlow mean W1={m[f'tailflow_{sp}_w1']:.4f} (<= {W1_TOL}); Gaussian base {m[f'gaussian_{sp}_w1']:.4f}")
        check(f"posterior_tail_held_{sp}", m[f"tailflow_{sp}_tail"] <= TAIL_TOL,
              f"TailFlow extreme-quantile err={m[f'tailflow_{sp}_tail']:.4f} (<= {TAIL_TOL}) at q={EXTREME_QS}")
        i = 0 if sp == "in" else 1
        wins = sum(r_t[i]["tail"] < r_g[i]["tail"] for r_t, r_g in zip(res["tailflow"], res["gaussian"]))
        check(f"central_t_base_improves_tails_held_{sp}", m[f"tailflow_{sp}_tail"] < m[f"gaussian_{sp}_tail"],
              f"extreme-quantile err t-base={m[f'tailflow_{sp}_tail']:.4f} vs Gaussian={m[f'gaussian_{sp}_tail']:.4f} "
              f"(t-base better in {wins}/{N_SEEDS} seeds)")

    # ---- change-of-variables log q of the Euler map vs a histogram of the flow's own draws ----
    x, logq = flow_t.sample_at(params_t0, Y_OBS, 200_000, jax.random.fold_in(k_eval, 999), with_logq=True)
    x, q = np.asarray(x)[:, 0], np.exp(np.asarray(logq))
    edges = np.quantile(x, np.linspace(0.05, 0.95, 31))
    hist, _ = np.histogram(x, bins=edges)
    hist_dens = hist / (len(x) * np.diff(edges))
    q_bin = np.array([q[(x >= lo) & (x < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    rel = float(np.max(np.abs(q_bin / hist_dens - 1.0)))
    check("flow_logq_vs_histogram", rel < 0.05, f"max relative error over 30 central bins={rel:.4f}")

    # ---- multi-fidelity control variate vs single fidelity at equal high-fi sims ----
    print("\n--- Multi-fidelity control-variate training ---", flush=True)
    th_hi, y_hi, y_hi_lo = simulate_data(SEED + 7, N_HI_SMALL)
    th_lo, _, y_lo = simulate_data(SEED + 8, N_TRAIN)
    mf = {"single_hi400": [], "multifid": [], "low_only": []}
    for s in range(2):
        ks = jax.random.fold_in(k_mf, s)
        runs = {
            "single_hi400": train_flow_matching(ks, flow_t, th_hi, y_hi, n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR)[0],
            "multifid": train_flow_matching_multifidelity(ks, flow_t, th_hi, y_hi, y_hi_lo, th_lo, y_lo,
                                                          n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR)[0],
            "low_only": train_flow_matching(ks, flow_t, th_lo, y_lo, n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR)[0],
        }
        for name, params in runs.items():
            e = [evaluate(flow_t, params, ys, jax.random.fold_in(k_eval, 500 + s)) for ys in (Y_HELD_IN, Y_HELD_OUT)]
            mf[name].append((np.mean([v["w1"] for v in e]), np.mean([v["tail"] for v in e])))
    mfm = {n: np.mean(v, axis=0) for n, v in mf.items()}
    full = (np.mean([m["tailflow_in_w1"], m["tailflow_out_w1"]]), np.mean([m["tailflow_in_tail"], m["tailflow_out_tail"]]))
    detail = ", ".join(f"{n} W1={v[0]:.4f} tail={v[1]:.4f}" for n, v in mfm.items()) + f", hi4000 W1={full[0]:.4f} tail={full[1]:.4f}"
    check("multifidelity_beats_single_fidelity", mfm["multifid"][0] < mfm["single_hi400"][0], detail)
    m.update({f"mf_{n}_w1": float(v[0]) for n, v in mfm.items()})

    # ---- C2ST at y_obs against exact posterior quantile draws ----
    post_obs = posterior_grid(Y_OBS, TARGET)
    truth = posterior_quantiles(post_obs, np.random.default_rng(99).random(1500))
    draws = np.asarray(flow_t.sample_at(params_t0, Y_OBS, 1500, jax.random.fold_in(k_eval, 7)))[:, 0]
    acc = c2st_accuracy(jax.random.fold_in(key, 11), draws, truth)
    check("c2st_flow_vs_truth_at_y_obs", acc <= 0.56, f"accuracy={acc:.3f} (chance 0.5; shift detection above ~0.54)")

    # ---- CQR on held-out simulations ----
    th_cal, y_cal, _ = simulate_data(SEED + 21, 1000)
    th_te, y_te, _ = simulate_data(SEED + 22, 2000)
    cqr = conformalized_quantile_intervals(k_conf, flow_t, params_t0, y_cal, th_cal, y_te, alpha=ALPHA)
    covered = (th_te[:, 0] >= cqr["lower"]) & (th_te[:, 0] <= cqr["upper"])
    raw_cov = np.mean((th_te[:, 0] >= cqr["lower_raw"]) & (th_te[:, 0] <= cqr["upper_raw"]))
    check("cqr_marginal_coverage", 0.87 <= covered.mean() <= 0.93,
          f"coverage={covered.mean():.4f} (target 0.90, n_cal=1000, n_test=2000), raw={raw_cov:.4f}, Q={cqr['Q']:.4f}, "
          f"width={np.mean(cqr['upper'] - cqr['lower']):.4f}")

    # ---- likelihood-ratio head vs analytic log ratio ----
    head = LikelihoodRatioHead(theta_dim=1, cond_dim=1)
    head_params, _ = train_likelihood_ratio_head(k_ratio, head, theta, y)
    th_r, y_r, _ = simulate_data(SEED + 31, 300)
    logr_hat = np.asarray(head.log_ratio(head_params, jnp.asarray(th_r), jnp.asarray(y_r)))
    logr_true = TARGET.likelihood_logpdf(y_r[:, 0], th_r[:, 0]) - marginal_logpdf(y_r[:, 0], TARGET)
    rmse = float(np.sqrt(np.mean((logr_hat - logr_true) ** 2)))
    check("ratio_head_vs_analytic_log_ratio", rmse <= 0.6, f"RMSE={rmse:.4f} on 300 joint pairs (sd of true log r={np.std(logr_true):.3f})")

    # ---- OOD triggers: thresholds from in-distribution observations only ----
    ref_y = simulate_data(SEED + 41, 2000)[1][:, 0]
    y_cal_ood = simulate_data(SEED + 42, 40)[1][:, 0]
    y_fresh = simulate_data(SEED + 43, 40)[1][:, 0]
    e_thr = np.quantile([energy_ood_score(v, ref_y) for v in y_cal_ood], 0.95)
    kd = jax.random.fold_in(k_ood, 0)
    cons = lambda v: npe_nle_consistency(kd, flow_t, params_t0, head, head_params, TARGET, float(v))  # noqa: E731
    d_thr = np.quantile([cons(v) for v in y_cal_ood], 0.95)
    e_ood, d_ood = energy_ood_score(Y_OOD, ref_y), cons(Y_OOD)
    fpr_e = np.mean([energy_ood_score(v, ref_y) > e_thr for v in y_fresh])
    fpr_d = np.mean([cons(v) > d_thr for v in y_fresh])
    check("ood_energy_trigger", e_ood > e_thr and fpr_e <= 0.15,
          f"y={Y_OOD}: score={e_ood:.3f} vs thr={e_thr:.3f}; false-alarm rate on 40 fresh in-dist y={fpr_e:.3f}")
    check("ood_npe_nle_consistency_trigger", d_ood > d_thr and fpr_d <= 0.15,
          f"Var_q[log p + log r - log q] at y={Y_OOD}: {d_ood:.4f} vs thr={d_thr:.4f}; false-alarm rate={fpr_d:.3f}")

    # ---- TSNPE local refinement at a poorly served observation ----
    post_ref = posterior_grid(Y_REFINE, TARGET)
    kb, ka, kr = jax.random.split(k_ref, 3)
    w1_before = w1_to_truth(np.asarray(flow_t.sample_at(params_t0, Y_REFINE, N_DRAWS, kb))[:, 0], post_ref)
    params_ref, (lo, hi) = tsnpe_refinement_round(kr, flow_t, params_t0, TARGET, Y_REFINE, (jnp.asarray(theta), jnp.asarray(y)))
    w1_after = w1_to_truth(np.asarray(flow_t.sample_at(params_ref, Y_REFINE, N_DRAWS, ka))[:, 0], post_ref)
    mass = float(np.interp(hi, post_ref["grid"], post_ref["cdf"]) - np.interp(lo, post_ref["grid"], post_ref["cdf"]))
    check("tsnpe_region_covers_posterior", mass >= 0.999, f"region=[{lo:.2f}, {hi:.2f}], true posterior mass={mass:.5f}")
    check("tsnpe_refinement_improves", w1_after < w1_before, f"W1 at y={Y_REFINE}: {w1_before:.4f} -> {w1_after:.4f} (500 new sims)")
    in_after = evaluate(flow_t, params_ref, Y_HELD_IN, jax.random.fold_in(k_eval, 0))["w1"]
    print(f"    [info] held-in W1 after refinement: {in_after:.4f} (before {res['tailflow'][0][0]['w1']:.4f})", flush=True)

    # ---- prior shift with zero retraining ----
    shifted = SyntheticTarget(nu_prior=5.0, prior_loc=1.5, nu_lik=4.0, sigma=0.5)
    post_s = posterior_grid(Y_OBS, TARGET, prior_logpdf=shifted.prior_logpdf)
    draws0 = np.asarray(flow_t.sample_at(params_t0, Y_OBS, N_DRAWS, jax.random.fold_in(k_prior, 0)))[:, 0]
    draws_s, acc_rate = prior_shift_mcmc(jax.random.fold_in(k_prior, 1), flow_t, params_t0, head, head_params, Y_OBS,
                                         shifted.prior_logpdf_jax)
    w1_0, w1_s = w1_to_truth(draws0, post_s), w1_to_truth(draws_s, post_s)
    check("prior_shift_zero_retraining", w1_s <= W1_TOL and w1_s < w1_0,
          f"p_new=t_5(1.5, 1): W1 corrected={w1_s:.4f} vs uncorrected={w1_0:.4f} (tol {W1_TOL}); MH accept={acc_rate:.3f}")

    m.update(ratio_rmse=rmse, w1_refine_before=w1_before, w1_refine_after=w1_after, w1_shift=w1_s)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 121_tailflow_sbi (TailFlow-SBI)")
    parser.add_argument("--status", default="poc")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def run():
            run_unit_checks()
            return run_trained_checks()

        m = run_with_timeout(run, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        check("wall_clock", wall <= MAX_WALL_SEC, f"{wall:.1f}s (<= {MAX_WALL_SEC})")
        n_pass = sum(p for _, p, _ in CHECKS)
        gate_pass = n_pass == len(CHECKS)
        summary = (
            f"hi_w1={m['tailflow_in_w1']:.4f} hi_w1_base={m['gaussian_in_w1']:.4f} "
            f"hi_tail={m['tailflow_in_tail']:.4f} hi_tail_base={m['gaussian_in_tail']:.4f} "
            f"ho_w1={m['tailflow_out_w1']:.4f} ho_w1_base={m['gaussian_out_w1']:.4f} "
            f"ho_tail={m['tailflow_out_tail']:.4f} ho_tail_base={m['gaussian_out_tail']:.4f} "
            f"mf_w1={m['mf_multifid_w1']:.4f} sf400_w1={m['mf_single_hi400_w1']:.4f} lo_only_w1={m['mf_low_only_w1']:.4f} "
            f"checks={n_pass}/{len(CHECKS)}"
        )
        print("\nFailed checks:\n" + "\n".join(f"  - {n}: {d}" for n, p, d in CHECKS if not p) if not gate_pass else "\nAll checks passed.")
        if not args.no_log:
            log_result("baseline", -m["gaussian_in_w1"], -m["gaussian_out_w1"], True, wall,
                       f"{args.notes} | GaussianBaseFlow (same data, steps, ODE), mean of {N_SEEDS} seeds".strip(" |"))
            log_result(args.status if gate_pass else "gate_fail", -m["tailflow_in_w1"], -m["tailflow_out_w1"], gate_pass, wall,
                       f"{args.notes} | TailFlow t_5 base, mean of {N_SEEDS} seeds | {summary}".strip(" |"))
        print(f"\n[{'PASS' if gate_pass else 'GATE FAIL'}] wall={wall:.1f}s | {summary}", flush=True)
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
