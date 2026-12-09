"""[IMMUTABLE] Verification harness for 119_cap_block_proposals (CAP).

Checks the issue's core mathematical claims against independent ground truth:
exact 1-D quadrature + inverse-CDF posterior draws, analytic likelihood bounds,
and replicate Monte Carlo estimates.  Prints one PASS/FAIL line per check and
appends a row to results.tsv unless --no-log is given.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import shared  # noqa: F401,E402  # Ensures jax_enable_x64=True
from cap_block_proposals import (  # noqa: E402
    DF,
    MISSPEC_CFG,
    SHIFT_CFG,
    TRAIN_CFG,
    Amortizer,
    BlockConfig,
    DefensiveMixture,
    LaplaceTHead,
    block_csir,
    compose_blocks,
    context,
    isir_minorisation,
    k_star,
    likelihood_bound,
    make_log_joint,
    reference_ground_truth,
    simulate_dataset,
    sir_block,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    gate_finite_unbiased,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = PROJECT_DIR / "results.tsv"
DEFAULT_TIMEOUT_SEC = 540.0
MAX_WALL_SEC = 480.0
MAX_EVALS = 400_000
LAM = 0.1
N_TRAIN = 80
N_T0_REPS = 96
N_PARTICLES = 1024
N_BIG = 4096
N_REF = 1200
N_NS = [1, 8, 32]
N_CSIR_ITER = 1500
N_CSIR_BURN = 500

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


@dataclass
class Outcome:
    checks: list[tuple[str, bool | None, str]]
    metrics: dict[str, Any]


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
                    f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _metered(cfg: BlockConfig, y: np.ndarray, name: str) -> MeteredTarget:
    lj = make_log_joint(cfg, y)
    tgt = Target(name=name, dim=2, split="poc", log_prob=lj)  # type: ignore[arg-type]
    return MeteredTarget(tgt, max_evals=None)


def _head_span(head: Any, idx: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return analytic component means and diagonal scales of a proposal head."""
    if isinstance(head, LaplaceTHead):
        loc = np.asarray(head.loc, dtype=np.float64)
        chol = np.asarray(head.chol, dtype=np.float64)
        cov = chol @ chol.T
        sd = np.sqrt(np.diag(cov))
        return loc[None, :], sd[None, :] * np.sqrt(DF / (DF - 2.0))
    p = head.params
    loc = np.asarray(p["loc"][idx], dtype=np.float64)  # type: ignore[index]
    sd = np.exp(np.asarray(p["log_scale"][idx], dtype=np.float64))  # type: ignore[index]
    return loc, sd * np.sqrt(DF / (DF - 2.0))


def _density_normalization(head: Any, idx: int | None) -> float:
    """Independent quadrature of the exact proposal density over a wide box."""
    loc, sd = _head_span(head, idx)
    center = np.average(loc, axis=0, weights=np.ones(len(loc)))
    span = 12.0 * sd.max(axis=0)
    mg = np.linspace(center[0] - span[0], center[0] + span[0], 801)
    vg = np.linspace(center[1] - span[1], center[1] + span[1], 801)
    mm, vv = np.meshgrid(mg, vg, indexing="ij")
    pts = jnp.column_stack([mm.ravel(), vv.ravel()])
    log_q = (
        head.log_prob(pts)
        if idx is None
        else head.log_prob(pts, idx)  # type: ignore[call-arg]
    )
    dens = np.exp(np.asarray(log_q, dtype=np.float64)).reshape(mm.shape)
    integ = float(np.trapezoid(np.trapezoid(dens, mg, axis=0), vg, axis=0))
    return float(np.log(max(integ, 1e-300)))


def _sampling_fit(head: Any, idx: int | None, key: jax.Array) -> tuple[float, float]:
    """Compare sampler moments to analytic mixture moments (density/sampler agreement)."""
    loc, sd = _head_span(head, idx)
    if isinstance(head, LaplaceTHead):
        w = np.ones(1)
    else:
        w = np.asarray(
            jax.nn.softmax(np.asarray(head.params["logit"][idx], dtype=np.float64)),  # type: ignore[attr-defined]
            dtype=np.float64,
        )
    w = w / w.sum()
    mean = np.average(loc, axis=0, weights=w)
    var = np.average(sd**2 + (loc - mean) ** 2, axis=0, weights=w)
    theta = np.asarray(
        head.sample(key, 20000) if idx is None else head.sample(key, idx, 20000),
        dtype=np.float64,
    )  # type: ignore[call-arg]
    mean_err = float(np.max(np.abs(theta.mean(axis=0) - mean)))
    sd_rel = float(np.max(np.abs(theta.std(axis=0) - np.sqrt(var)) / np.sqrt(var)))
    return mean_err, sd_rel


def _t0_evidence(prop: DefensiveMixture, ct_eval: Any, cfg: BlockConfig, log_z_true: float) -> tuple[float, bool]:
    keys = jax.random.split(jax.random.PRNGKey(907), N_T0_REPS)

    def rep(k: jax.Array) -> jax.Array:
        theta = prop.sample(k, N_PARTICLES)
        log_w = ct_eval(theta) - prop.log_prob(theta)
        return jax.scipy.special.logsumexp(log_w) - np.log(N_PARTICLES)

    log_zs = np.asarray(jax.vmap(rep)(keys), dtype=np.float64)
    check_no_nans(log_zs, name="replicate_log_z")
    z_scaled = np.exp(log_zs - log_z_true)
    passed = bool(gate_finite_unbiased(z_scaled, 1.0, tol_sigma=3.0))
    z_score = float(abs(z_scaled.mean() - 1.0) / (z_scaled.std(ddof=1) / np.sqrt(len(z_scaled))))
    return z_score, passed


def _t2_check(
    lj_eval: Any,
    prop: DefensiveMixture,
    key: jax.Array,
    log_z_true: float,
    ref: np.ndarray,
    max_swd: float = 0.35,
    max_moment: float = 0.20,
) -> dict[str, float | bool]:
    res = sir_block(lj_eval, prop, key, N_BIG, log_z_true)
    draws = np.asarray(res["theta"], dtype=np.float64)
    check_no_nans(draws, name="posterior_draws")
    swd = sliced_wasserstein_distance(draws, ref[: len(draws)], seed=11)
    moment = float(np.linalg.norm(draws.mean(axis=0) - ref.mean(axis=0)) / np.sqrt(2.0))
    return {
        "chi2": float(res["chi2"]),
        "swd": float(swd),
        "moment": moment,
        "log_z_err": float(res["log_z_err"]),
        "log_w": np.asarray(res["log_w"]),
        "passed": bool(gate_asymptotic_exact(swd, moment, max_swd, max_moment)),
    }


def _csir_draws(cfg: BlockConfig, y: np.ndarray, prop: DefensiveMixture, key: jax.Array) -> tuple[np.ndarray, int, float]:
    """Inference run on one dataset: pilot SIR sets K* from chi2, then Block Conditional SIR."""
    lj = make_log_joint(cfg, y)
    k_pilot, k_chain = jax.random.split(key)
    chi2 = float(sir_block(lj, prop, k_pilot, N_PARTICLES, 0.0)["chi2"])
    k = k_star(chi2)
    chain, rate = block_csir([lj], [prop], k_chain, [k], N_CSIR_ITER)
    return chain[N_CSIR_BURN:], k, rate


def _distillation_curve(
    am: Amortizer,
    held_ys: list[np.ndarray],
    n_real: int = 8,
    n_steps: int = 50,
) -> list[float]:
    """Self-distillation: fit q_psi to the CSIR posterior draws of n real datasets.

    The draws come from this method's own inference runs (pilot SIR + Block
    Conditional SIR with the current q_psi), not from the quadrature oracle.
    """
    am2 = am.copy()

    def measure() -> float:
        chi2s = []
        for j, y in enumerate(held_ys):
            lj = make_log_joint(MISSPEC_CFG, y)
            prop = DefensiveMixture(am2.head(context(MISSPEC_CFG, y)), 1, MISSPEC_CFG, LAM)
            chi2s.append(float(sir_block(lj, prop, jax.random.PRNGKey(31 + j), N_PARTICLES * 2, 0.0)["chi2"]))
        return float(np.mean(chi2s))

    curve = [measure()]
    ctxs: list[np.ndarray] = []
    drawss: list[np.ndarray] = []
    for step in range(n_real):
        y = np.asarray(simulate_dataset(MISSPEC_CFG, jax.random.PRNGKey(9000 + step)))
        prop = DefensiveMixture(am2.head(context(MISSPEC_CFG, y)), 1, MISSPEC_CFG, LAM)
        draws, _, _ = _csir_draws(MISSPEC_CFG, y, prop, jax.random.PRNGKey(9100 + step))
        ctxs.append(context(MISSPEC_CFG, y))
        drawss.append(draws)
        am2.distill_step(ctxs, drawss, n_steps=n_steps)
        curve.append(measure())
    return curve


def run_experiment(method: str) -> Outcome:
    """Run all checks for the selected proposal method."""
    checks: list[tuple[str, bool | None, str]] = []
    metrics: dict[str, Any] = {"method": method}

    # ---- Train the factor-level amortizer (shared by CAP inference & distillation).
    am = Amortizer.new(jax.random.PRNGKey(4))
    for i in range(N_TRAIN):
        y_sim = np.asarray(simulate_dataset(TRAIN_CFG, jax.random.PRNGKey(1000 + i)))
        am.train_step(TRAIN_CFG, y_sim, jax.random.PRNGKey(2000 + i))

    # ---- Observed datasets, metered target evaluations, independent references.
    clean_y = np.asarray(simulate_dataset(TRAIN_CFG, jax.random.PRNGKey(100)))
    shift_y = np.asarray(simulate_dataset(SHIFT_CFG, jax.random.PRNGKey(101)))
    mis_y = np.asarray(simulate_dataset(MISSPEC_CFG, jax.random.PRNGKey(102)))
    ct_clean = _metered(TRAIN_CFG, clean_y, "cap_clean")
    ct_shift = _metered(SHIFT_CFG, shift_y, "cap_shift")
    ct_mis = _metered(MISSPEC_CFG, mis_y, "cap_rho05")
    all_metered = [ct_clean, ct_shift, ct_mis]

    ref_clean, lz_clean = reference_ground_truth(TRAIN_CFG, clean_y, N_REF, 101)
    ref_shift, lz_shift = reference_ground_truth(SHIFT_CFG, shift_y, N_REF, 103)
    ref_mis, lz_mis = reference_ground_truth(MISSPEC_CFG, mis_y, N_REF, 104)

    def proposal(cfg: BlockConfig, y: np.ndarray, ct: MeteredTarget, idx: int | None) -> DefensiveMixture:
        if method == "cap":
            head: Any = am.head(context(cfg, y))
            return DefensiveMixture(head, idx, cfg, LAM)
        head = LaplaceTHead.fit(make_log_joint(cfg, y), np.asarray([float(np.mean(y)), 0.0]))
        return DefensiveMixture(head, None, cfg, LAM)

    clean_idx = 0 if method == "cap" else None
    prop_clean = proposal(TRAIN_CFG, clean_y, ct_clean, clean_idx)
    prop_shift = proposal(SHIFT_CFG, shift_y, ct_shift, 0 if method == "cap" else None)
    prop_mis = proposal(MISSPEC_CFG, mis_y, ct_mis, 1 if method == "cap" else None)

    # ---- Check 1: analytic normalisation of the exact-density head.
    log_norm = _density_normalization(prop_clean.head, clean_idx)
    metrics["density_log_norm"] = log_norm
    checks.append(
        ("density_head_normalization", abs(log_norm) <= 0.03, f"log integral q = {log_norm:+.5f} (|.|<=0.03)")
    )

    # ---- Check 2: sampler matches the analytic density (mean / sd).
    m_err, s_err = _sampling_fit(prop_clean.head, clean_idx, jax.random.PRNGKey(17))
    metrics["head_mean_err"], metrics["head_sd_rel"] = m_err, s_err
    checks.append(
        ("exact_density_head_sampler", bool(m_err <= 0.05 and s_err <= 0.08),
         f"mean_err={m_err:.4f}<=0.05, sd_rel={s_err:.4f}<=0.08")
    )

    # ---- Check 3: T0 unbiased evidence from the same IS weights.
    z_score, t0_ok = _t0_evidence(prop_clean, ct_clean.log_prob, TRAIN_CFG, lz_clean)
    metrics["t0_z"], metrics["t0_pass"] = z_score, t0_ok
    checks.append(
        ("t0_unbiased_evidence", t0_ok,
         f"{N_T0_REPS} reps x {N_PARTICLES}; |mean(Zhat/Zref)-1|/SE = {z_score:.2f} (<=3.0)")
    )

    # ---- Check 4: T2 exact posterior on the training-regime observed dataset.
    t2 = _t2_check(ct_clean.log_prob, prop_clean, jax.random.PRNGKey(21), lz_clean, ref_clean)
    metrics["chi2_clean"], metrics["swd_clean"] = float(t2["chi2"]), float(t2["swd"])
    checks.append(
        ("t2_exact_posterior", bool(t2["passed"]),
         f"swd={t2['swd']:.4f}<=0.35, moment_err={t2['moment']:.4f}<=0.20, chi2={t2['chi2']:.3f}")
    )

    # ---- Check 4b: the T2 tolerance is discriminative (prior draws must fail it).
    prior_draws = np.column_stack([
        TRAIN_CFG.mu0 + TRAIN_CFG.tau_mu * np.random.default_rng(5).standard_normal(1000),
        TRAIN_CFG.v0 + TRAIN_CFG.tau_v * np.random.default_rng(6).standard_normal(1000),
    ])
    swd_prior = sliced_wasserstein_distance(prior_draws, ref_clean[:1000], seed=11)
    checks.append(
        ("t2_tolerance_discriminates", bool(swd_prior > 0.35),
         f"prior draws vs reference swd={swd_prior:.4f} > 0.35 (the T2 gate would reject them)")
    )

    # ---- Check 5: one amortizer composes exactly across dataset sizes N.
    comp_chi2: dict[int, float] = {}
    comp_swd: dict[int, float] = {}
    comp_lz: dict[int, float] = {}
    csir_inputs: dict[str, Any] = {}
    for N in N_NS:
        ljs, props, keys, lzs, refs = [], [], [], [], []
        for i in range(N):
            y = np.asarray(simulate_dataset(TRAIN_CFG, jax.random.PRNGKey(300 + i)))
            ct = _metered(TRAIN_CFG, y, f"cap_N{N}_{i}")
            all_metered.append(ct)
            ljs.append(ct.log_prob)
            props.append(proposal(TRAIN_CFG, y, ct, 0 if method == "cap" else None))
            keys.append(jax.random.PRNGKey(500 + i))
            r, lz = reference_ground_truth(TRAIN_CFG, y, N_REF, 400 + i)
            refs.append(r[:1000])
            lzs.append(lz)
        res = compose_blocks(ljs, props, keys, N_PARTICLES, lzs)
        joint_ref = np.stack(refs, axis=1).reshape(1000, -1)
        swd = sliced_wasserstein_distance(np.asarray(res["draws"]), joint_ref, seed=13)
        comp_chi2[N] = float(res["chi2"])
        comp_swd[N] = float(swd)
        comp_lz[N] = float(res["log_z_err"]) / N
        metrics[f"N{N}_chi2"] = comp_chi2[N]
        if N == 8:
            csir_inputs = {"ljs": ljs, "props": props, "ref": joint_ref, "chi2": res["chi2_blocks"]}
    comp_ok = bool(all(comp_swd[N] <= 0.35 for N in N_NS) and all(abs(comp_lz[N]) <= 0.05 for N in N_NS))
    metrics["comp_swd"], metrics["comp_lz"] = comp_swd, comp_lz
    checks.append(
        ("compositional_across_N", comp_ok,
         " | ".join(
             f"N={N}: swd={comp_swd[N]:.4f}, |dlogZ|/N={abs(comp_lz[N]):.4f}, chi2={comp_chi2[N]:.3f}"
             for N in N_NS
         ))
    )

    # ---- Check 6: Block Conditional SIR (mcmc_stream) composed over N=8 persons,
    # each block with its own K* = ceil(2(1+chi2)) from the SIR pilot.
    ks = [k_star(c) for c in csir_inputs["chi2"]]
    chain, rates = block_csir(csir_inputs["ljs"], csir_inputs["props"], jax.random.PRNGKey(27), ks, N_CSIR_ITER)
    chain = chain[N_CSIR_BURN:]
    check_no_nans(chain, name="csir_chain")
    ref8 = csir_inputs["ref"]
    csir_swd = sliced_wasserstein_distance(chain, ref8, seed=13)
    csir_moment = float(np.linalg.norm(chain.mean(axis=0) - ref8.mean(axis=0)) / np.sqrt(chain.shape[1]))
    metrics["csir_swd"], metrics["csir_move_rate"] = csir_swd, float(np.mean(rates))
    checks.append(
        ("block_csir_mcmc_stream_N8", bool(gate_asymptotic_exact(csir_swd, csir_moment, 0.35, 0.20)),
         f"{N_CSIR_ITER - N_CSIR_BURN} kept iters, K*={min(ks)}..{max(ks)}, move rate={np.mean(rates):.3f}, "
         f"swd={csir_swd:.4f}<=0.35, moment_err={csir_moment:.4f}<=0.20")
    )

    # ---- Check 7: defensive weight bound + explicit i-SIR uniform-ergodicity rate.
    log_w = np.asarray(t2["log_w"], dtype=np.float64)
    log_w_max = float(np.max(log_w))  # unnormalised w = p / q_def
    lmax = likelihood_bound(TRAIN_CFG, clean_y)
    bound = float(np.log(lmax) - np.log(LAM))
    w_bar = float(lmax / (LAM * np.exp(lz_clean)))  # sup pi/q_def for the normalised posterior
    k_clean = k_star(float(t2["chi2"]))
    eps = isir_minorisation(k_clean, w_bar)
    metrics["weight_bound_slack"] = log_w_max - bound
    metrics["uniform_eps"], metrics["uniform_rho"] = eps, 1.0 - eps
    checks.append(
        ("defensive_weight_bound", bool(log_w_max <= bound),
         f"max log w={log_w_max:.2f} <= log(Lmax/lambda)={bound:.2f}; sup pi/q_def <= {w_bar:.1f}; "
         f"i-SIR K*={k_clean}: eps={eps:.2e}, TV <= (1-eps)^n")
    )

    # ---- Checks 8 & 9: exactness preserved under prior shift / rho=0.5 surrogate.
    shift = _t2_check(ct_shift.log_prob, prop_shift, jax.random.PRNGKey(23), lz_shift, ref_shift)
    mis = _t2_check(ct_mis.log_prob, prop_mis, jax.random.PRNGKey(25), lz_mis, ref_mis)
    metrics["chi2_shift"], metrics["chi2_mis"] = float(shift["chi2"]), float(mis["chi2"])
    # The automatic cost increase is a claim about the amortizer; the baseline is
    # refitted per dataset, so for it only exactness is gated.
    rises = lambda c: method != "cap" or c > t2["chi2"]  # noqa: E731
    checks.append(
        ("prior_shift_exactness", bool(shift["passed"] and rises(shift["chi2"])),
         f"swd={shift['swd']:.4f}, chi2={shift['chi2']:.3f} > clean {t2['chi2']:.3f}, "
         f"K*={k_star(shift['chi2'])} vs {k_star(t2['chi2'])}")
    )
    checks.append(
        ("misspec_rho05_exactness", bool(mis["passed"] and rises(mis["chi2"])),
         f"swd={mis['swd']:.4f}, chi2={mis['chi2']:.3f} > clean {t2['chi2']:.3f}, "
         f"K*={k_star(mis['chi2'])} vs {k_star(t2['chi2'])}")
    )

    # ---- Check 10: self-distillation learning curve (CAP only).
    if method == "cap":
        held_ys = [
            np.asarray(simulate_dataset(MISSPEC_CFG, jax.random.PRNGKey(700 + j))) for j in range(3)
        ]
        curve = _distillation_curve(am, held_ys)
        metrics["distill_curve"] = curve
        checks.append(
            ("self_distillation_curve", bool(curve[-1] < 0.8 * curve[0]),
             "chi2 after n real datasets: " + ",".join(f"{n}:{c:.3f}" for n, c in enumerate(curve)))
        )
    else:
        checks.append(("self_distillation_curve", None, "N/A for the non-amortized baseline"))

    # ---- Check 11: negative control -- a flow-matching density error biases IS.
    theta = prop_clean.sample(jax.random.PRNGKey(29), N_BIG)
    log_q = prop_clean.log_prob(theta)
    log_p = ct_clean.log_prob(theta)
    g = theta[:, 0] - float(clean_y.mean())
    delta = 1.0  # surrogate for ODE integration error in the log-density head
    lw_flow = log_p - log_q - delta * g
    mm = np.max(np.asarray(lw_flow))
    flow_err = float(mm + np.log(np.mean(np.exp(np.asarray(lw_flow) - mm))) - lz_clean)
    exact_err = float(t2["log_z_err"])
    metrics["flow_bias"], metrics["exact_bias"] = flow_err, exact_err
    checks.append(
        ("negative_control_flow_error", bool(abs(flow_err - exact_err) > 0.02),
         f"|logZ error| exact={abs(exact_err):.4f}, flow-head={abs(flow_err):.4f} (delta={delta})")
    )

    # ---- Named baseline: diagonal-free Laplace-t fitted at the posterior mode.
    lap = LaplaceTHead.fit(make_log_joint(TRAIN_CFG, clean_y), np.asarray([0.0, 0.0]))
    lap_prop = DefensiveMixture(lap, None, TRAIN_CFG, LAM)
    lap_res = sir_block(make_log_joint(TRAIN_CFG, clean_y), lap_prop, jax.random.PRNGKey(21), N_BIG, lz_clean)
    metrics["baseline_chi2"] = float(lap_res["chi2"])
    checks.append(
        ("baseline_comparison", None,
         f"{method} chi2={t2['chi2']:.3f} vs Laplace-t baseline chi2={metrics['baseline_chi2']:.3f}")
    )

    # ---- Budget and wall-time gates.
    total_evals = sum(int(ct.total_calls) for ct in all_metered)
    metrics["evals"] = total_evals
    checks.append(
        ("evaluation_budget", bool(total_evals <= MAX_EVALS),
         f"metered observed-data evals={total_evals} <= {MAX_EVALS}")
    )

    hi = -float(np.mean([np.log1p(t2["chi2"]), *[np.log1p(comp_chi2[N]) for N in N_NS]]))
    ho = -float(np.mean([np.log1p(shift["chi2"]), np.log1p(mis["chi2"])]))
    metrics["held_in_score"], metrics["held_out_score"] = hi, ho
    return Outcome(checks=checks, metrics=metrics)


def report(outcome: Outcome, wall: float) -> bool:
    for name, passed, detail in outcome.checks:
        tag = "PASS" if passed is True else ("FAIL" if passed is False else "INFO")
        print(f"[{tag}] {name:<30s} | {detail}")
    gate = all(p is not False for _, p, _ in outcome.checks) and wall <= MAX_WALL_SEC
    return bool(gate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 119_cap_block_proposals (CAP)")
    parser.add_argument("--method", choices=["cap", "laplace_t"], default="cap",
                        help="proposal used for inference (laplace_t = named baseline)")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        outcome = run_with_timeout(lambda: run_experiment(args.method), DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        gate_pass = report(outcome, wall)
        m = outcome.metrics
        hi, ho = float(m["held_in_score"]), float(m["held_out_score"])
        summary = (
            f"chi2={m['chi2_clean']:.3f} base={m['baseline_chi2']:.3f} "
            f"shift={m['chi2_shift']:.3f} rho05={m['chi2_mis']:.3f} "
            f"t0_z={m['t0_z']:.2f} swd={m['swd_clean']:.4f} csir_swd={m['csir_swd']:.4f} "
            f"csir_move={m['csir_move_rate']:.3f} evals={int(m['evals'])}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail", hi, ho, gate_pass, wall, notes
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] method={args.method} held_in_score={hi:.6f} held_out_score={ho:.6f} "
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
    except Exception as exc:  # noqa: BLE001
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("error", "nan", "nan", False, wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
