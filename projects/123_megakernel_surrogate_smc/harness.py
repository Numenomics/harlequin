"""[IMMUTABLE] Evaluation harness for 123_megakernel_surrogate_smc (T2, weighted particles).

Checks the issue's core mathematical claims on synthetic targets with exact
ground truth:

  1. ``surrogate``  -- the stage-frozen surrogate is a useful approximation of
     the exact log target (mean gradient R^2 over rungs).
  2. ``logz``       -- the SMC normalizing-constant estimate is consistent with
     the analytic / quadrature ground truth over replicates (|err| and pull).
  3. ``posterior``  -- final weighted particles match exact reference draws
     (sliced Wasserstein distance; mode TVD where modes exist).
  4. ``efficiency`` -- at a smaller exact-oracle budget the surrogate method is
     at least as accurate as exact tempered SMC.
  5. ``tpoe_posterior`` -- the t-PoE surrogate family meets the same SWD bar
     (the quadratic-vs-t-PoE cloud SWD is reported alongside).
  6. ``k_fallback`` / ``k_retained`` -- the oracle-free K rule drops K on the
     funnel, where the quadratic surrogate is poor, and keeps K > 2 on the
     Gaussian, where it is exact.
  7. ``single_chain`` -- on the bimodal target the SMC cloud beats single-chain
     DA-MCMC on the same posterior at the same exact-evaluation budget.

SWD tolerances are 20% of the SWD between prior draws and the exact posterior,
so a method that barely moves the prior cloud fails.

Baseline: standard tempered SMC with exact preconditioned-MALA mutation on the
same fixed temperature ladder.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy import integrate, stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from megakernel_smc import da_mcmc_reference, exact_tempered_smc, tempered_smc  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    check_unbiased_z,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 1800.0
MAX_WALL_SEC = 900.0
N_PARTICLES = 512
N_REPS_QUAD = 5
N_REPS_TPOE = 3
N_REPS_BASE = 3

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
# Target suite: exact ground truth by analysis or 1-D quadrature
# ---------------------------------------------------------------------------


@dataclass
class Spec:
    name: str
    dim: int
    split: str
    log_prob: Callable[[jax.Array], jax.Array]
    base_mean: np.ndarray
    base_sd: np.ndarray
    log_z_true: float
    ref_samples: np.ndarray
    n_rungs: int = 16
    logz_tol: float = 0.6
    min_r2: float = 0.30
    check_k_fallback: bool = False
    check_k_retained: bool = False
    check_single_chain: bool = False
    transform: Callable[[np.ndarray], np.ndarray] | None = None
    mode_centers: np.ndarray | None = None
    true_weights: np.ndarray | None = None
    notes: str = ""


def _gauss_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    d = mean.shape[0]
    diff = x - mean
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    return float(-0.5 * (d * np.log(2.0 * np.pi) + logdet + diff @ np.linalg.solve(cov, diff)))


def _gauss_samples(mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return mean + rng.standard_normal((n, mean.shape[0])) @ np.linalg.cholesky(cov).T


def _spec_bimodal() -> Spec:
    d, tau = 2, 0.8
    base_sd = np.full(d, 3.0)
    centers = np.array([[-2.5, -1.0], [2.5, 1.0]])
    mix = np.array([0.4, 0.6])
    cinv = 1.0 / tau**2
    centers_j = jnp.asarray(centers)
    logmix = jnp.log(jnp.asarray(mix))

    def log_prob(x):
        diff = x[None, :] - centers_j
        comp = logmix - 0.5 * cinv * jnp.sum(diff**2, axis=1) - 0.5 * d * jnp.log(2.0 * jnp.pi * tau**2)
        return jax.scipy.special.logsumexp(comp)

    # Z = sum_k mix_k N(0; c_k, (9 + tau^2) I)
    post_cov_elem = 9.0 * tau**2 / (9.0 + tau**2)
    cov_k = (9.0 + tau**2) * np.eye(d)
    lk = np.array([np.log(mix[k]) + _gauss_logpdf(np.zeros(d), centers[k], cov_k) for k in range(2)])
    log_z = float(np.logaddexp(lk[0], lk[1]))
    pk = np.exp(lk - np.logaddexp(lk[0], lk[1]))
    post_means = centers * (9.0 / (9.0 + tau**2))
    rng = np.random.default_rng(2101)
    comp = rng.choice(2, size=4096, p=pk)
    ref = post_means[comp] + np.sqrt(post_cov_elem) * rng.standard_normal((4096, d))

    return Spec(
        name="bimodal_gauss_2d",
        dim=d,
        split="held_in",
        log_prob=log_prob,
        base_mean=np.zeros(d),
        base_sd=base_sd,
        log_z_true=log_z,
        ref_samples=ref,
        n_rungs=16,
        mode_centers=centers,
        true_weights=pk,
        check_single_chain=True,
        notes="two well-separated modes",
    )


def _spec_corr_gauss() -> Spec:
    rng = np.random.default_rng(206)
    d, n_obs, sigma = 6, 12, 0.5
    x_mat = rng.normal(0.0, 0.5 / np.sqrt(d), size=(n_obs, d))
    beta = rng.normal(0.0, 0.7, size=d)
    y = x_mat @ beta + sigma * rng.normal(size=n_obs)
    x_j, y_j = jnp.asarray(x_mat), jnp.asarray(y)
    lik_const = -0.5 * n_obs * np.log(2.0 * np.pi * sigma**2)

    def log_prob(theta):
        resid = y_j - x_j @ theta
        return lik_const - 0.5 * jnp.sum(resid**2) / sigma**2

    cov_y = sigma**2 * np.eye(n_obs) + x_mat @ x_mat.T
    log_z = _gauss_logpdf(y, np.zeros(n_obs), cov_y)
    cov_post = np.linalg.inv(np.eye(d) + x_mat.T @ x_mat / sigma**2)
    mean_post = cov_post @ (x_mat.T @ y) / sigma**2
    ref = _gauss_samples(mean_post, cov_post, 4096, np.random.default_rng(2102))

    return Spec(
        name="corr_gauss_6d",
        dim=d,
        split="held_in",
        log_prob=log_prob,
        base_mean=np.zeros(d),
        base_sd=np.ones(d),
        log_z_true=log_z,
        ref_samples=ref,
        n_rungs=16,
        check_k_retained=True,
        notes="correlated Gaussian linear model",
    )


def _spec_student_t() -> Spec:
    d, nu, scale, base_sd = 5, 8.0, 1.2, 2.0

    def log_prob(x):
        q = jnp.sum(x * x) / scale**2
        return (
            jax.scipy.special.gammaln(0.5 * (nu + d))
            - jax.scipy.special.gammaln(0.5 * nu)
            - 0.5 * d * jnp.log(nu * jnp.pi)
            - d * jnp.log(scale)
            - 0.5 * (nu + d) * jnp.log1p(q / nu)
        )

    def integrand(u):
        chi2_pdf = stats.chi2.pdf(u, nu)
        return chi2_pdf * (2.0 * np.pi) ** (-0.5 * d) * (base_sd**2 + scale**2 * nu / u) ** (-0.5 * d)

    log_z = float(np.log(integrate.quad(integrand, 1e-9, np.inf, limit=200)[0]))
    # Write the t likelihood as N(x; 0, s_u^2 I) with s_u^2 = scale^2 nu / u, u ~ chi^2_nu.
    # Given u the posterior is N(0, (1/sigma0^2 + 1/s_u^2)^-1 I), and u's posterior is
    # chi^2_nu reweighted by N(0; 0, (sigma0^2 + s_u^2) I) -- drawn here by rejection.
    rng = np.random.default_rng(2103)
    u = rng.chisquare(nu, size=200_000)
    s2 = scale**2 * nu / u
    keep = rng.random(u.size) < (base_sd**2 / (base_sd**2 + s2)) ** (0.5 * d)
    post_var = 1.0 / (1.0 / base_sd**2 + 1.0 / s2[keep][:4096])
    ref = np.sqrt(post_var)[:, None] * rng.standard_normal((4096, d))

    return Spec(
        name="student_t_5d",
        dim=d,
        split="held_out",
        log_prob=log_prob,
        base_mean=np.zeros(d),
        base_sd=np.full(d, base_sd),
        log_z_true=log_z,
        ref_samples=ref,
        n_rungs=16,
        notes="Student-t likelihood (nu=8) under a Gaussian prior",
    )


def _spec_funnel() -> Spec:
    d = 6
    n_x = d - 1
    log3 = float(np.log(3.0))
    log2pi = float(np.log(2.0 * np.pi))

    def funnel_log(theta):
        v = theta[0]
        x = theta[1:]
        lp_v = -0.5 * (v / 3.0) ** 2 - log3 - 0.5 * log2pi
        lp_x = jnp.sum(-0.5 * x**2 * jnp.exp(-v) - 0.5 * v - 0.5 * log2pi)
        return lp_v + lp_x

    base_sd = np.ones(d)
    base_sd[0] = 3.0  # the funnel's own v-marginal: keeps the SMC path well-conditioned
    base_sd_j = jnp.asarray(base_sd)

    def log_prob(theta):
        # Likelihood ratio funnel / prior, so prior N(0, diag(9, 1, ..)) x exp(ell) is
        # exactly the (normalized) funnel and Z = 1.
        u = theta / base_sd_j
        log_prior = -0.5 * jnp.sum(u * u) - jnp.sum(jnp.log(base_sd_j)) - 0.5 * d * log2pi
        return funnel_log(theta) - log_prior

    rng = np.random.default_rng(2104)
    v = 3.0 * rng.standard_normal(4096)
    x = np.exp(0.5 * v)[:, None] * rng.standard_normal((4096, n_x))
    ref = np.column_stack([v, x])

    return Spec(
        name="funnel_6d",
        dim=d,
        split="held_out",
        log_prob=log_prob,
        base_mean=np.zeros(d),
        base_sd=base_sd,
        log_z_true=0.0,  # posterior is the funnel itself, so Z = 1
        ref_samples=ref,
        n_rungs=16,
        logz_tol=1.0,
        min_r2=0.05,
        check_k_fallback=True,
        transform=lambda th: np.column_stack([th[:, 0] / 3.0, th[:, 1:] * np.exp(-0.5 * th[:, 0:1])]),
        notes="Neal funnel: heterogeneous curvature / phase-transition stress test",
    )


def _specs() -> list[Spec]:
    return [_spec_bimodal(), _spec_corr_gauss(), _spec_student_t(), _spec_funnel()]


# ---------------------------------------------------------------------------
# Running and scoring
# ---------------------------------------------------------------------------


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


def _ladder(n_rungs: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_rungs + 1)


def _resample_particles(particles: np.ndarray, log_weights: np.ndarray, n: int, seed: int) -> np.ndarray:
    lw = log_weights - np.max(log_weights)
    w = np.exp(lw)
    w /= w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(particles), size=n, replace=True, p=w)
    return particles[idx]


def _tf(spec: Spec, x: np.ndarray) -> np.ndarray:
    return spec.transform(x) if spec.transform is not None else x


def _run_poc(spec: Spec, seed: int, kind: str, n_rungs: int) -> dict:
    target = Target(name=spec.name, dim=spec.dim, split=spec.split, log_prob=spec.log_prob)  # type: ignore[arg-type]
    metered = MeteredTarget(target)
    betas = _ladder(n_rungs)
    t0 = time.perf_counter()
    res = tempered_smc(
        metered,
        spec.base_mean,
        spec.base_sd,
        betas,
        n_particles=N_PARTICLES,
        seed=seed,
        surrogate_kind=kind,
        inner_steps=6,
        k_min=1,
        k_max=12,
    )
    wall = time.perf_counter() - t0
    check_no_nans(res.particles, name=f"{spec.name}_{kind}_particles")
    draws = _resample_particles(res.particles, res.log_weights, 2048, seed=seed + 7)
    swd = sliced_wasserstein_distance(_tf(spec, draws), _tf(spec, spec.ref_samples), seed=seed)
    tvd = (
        mode_weight_tvd(draws, spec.mode_centers, spec.true_weights)
        if spec.mode_centers is not None
        else float("nan")
    )
    return {
        "log_z": res.log_z,
        "swd": swd,
        "tvd": tvd,
        "n_exact": res.n_exact,
        "wall": wall,
        "r2": float(np.mean(res.surrogate_r2)),
        "k_min": int(np.min(res.k_steps)),
        "k_final": int(res.k_steps[-1]),
        "da": float(np.mean(res.da_accept)),
        "draws": draws,
    }


def _run_baseline(spec: Spec, seed: int, n_rungs: int, n_mutation: int = 4) -> dict:
    target = Target(name=spec.name, dim=spec.dim, split=spec.split, log_prob=spec.log_prob)  # type: ignore[arg-type]
    metered = MeteredTarget(target)
    betas = _ladder(n_rungs)
    t0 = time.perf_counter()
    res = exact_tempered_smc(
        metered,
        spec.base_mean,
        spec.base_sd,
        betas,
        n_particles=N_PARTICLES,
        seed=seed,
        n_mutation=n_mutation,
    )
    wall = time.perf_counter() - t0
    check_no_nans(res.particles, name=f"{spec.name}_baseline_particles")
    draws = _resample_particles(res.particles, res.log_weights, 2048, seed=seed + 7)
    swd = sliced_wasserstein_distance(_tf(spec, draws), _tf(spec, spec.ref_samples), seed=seed)
    return {"swd": swd, "n_exact": res.n_exact, "wall": wall}


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class SpecReport:
    spec: Spec
    checks: list[Check] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def score(self) -> float:
        return float(-self.metrics.get("logz_mean_abs_err", 5.0) - 0.5 * self.metrics.get("swd_quad", 5.0))


def _swd_tol(spec: Spec) -> float:
    """20% of the prior-to-posterior SWD: barely moving the prior cloud cannot pass."""
    prior = spec.base_mean + spec.base_sd * np.random.default_rng(5).standard_normal((2048, spec.dim))
    return 0.2 * sliced_wasserstein_distance(_tf(spec, prior), _tf(spec, spec.ref_samples), seed=5)


def evaluate_spec(spec: Spec) -> SpecReport:
    rep = SpecReport(spec=spec)
    n_rungs = spec.n_rungs
    swd_tol = _swd_tol(spec)
    print(f"[run] {spec.name}: quadratic x{N_REPS_QUAD}", flush=True)
    quad = [_run_poc(spec, seed=1000 + r, kind="quadratic", n_rungs=n_rungs) for r in range(N_REPS_QUAD)]
    print(f"[run] {spec.name}: tpoe x{N_REPS_TPOE}", flush=True)
    tpoe = [_run_poc(spec, seed=2000 + r, kind="tpoe", n_rungs=n_rungs) for r in range(N_REPS_TPOE)]
    print(f"[run] {spec.name}: exact SMC baseline x{N_REPS_BASE}", flush=True)
    base = [_run_baseline(spec, seed=3000 + r, n_rungs=n_rungs) for r in range(N_REPS_BASE)]

    lz = np.array([q["log_z"] for q in quad])
    mean_abs_err = float(abs(np.mean(lz) - spec.log_z_true))
    se = float(np.std(lz, ddof=1) / np.sqrt(len(lz))) if len(lz) > 1 else float("inf")
    pull = mean_abs_err / max(se, 1e-9)

    swd_quad = float(np.mean([q["swd"] for q in quad]))
    swd_tpoe = float(np.mean([t["swd"] for t in tpoe]))
    swd_base = float(np.mean([b["swd"] for b in base]))
    exact_poc = float(np.mean([q["n_exact"] for q in quad]))
    exact_base = float(np.mean([b["n_exact"] for b in base]))
    r2 = float(np.mean([q["r2"] for q in quad]))
    k_min = int(min(q["k_min"] for q in quad))
    k_final = int(min(q["k_final"] for q in quad))
    da = float(np.mean([q["da"] for q in quad]))
    tvd_quad = float(np.nanmean([q["tvd"] for q in quad])) if spec.mode_centers is not None else float("nan")
    consist = sliced_wasserstein_distance(
        np.concatenate([q["draws"] for q in quad], axis=0),
        np.concatenate([t["draws"] for t in tpoe], axis=0),
        seed=7,
    )

    # Budget-matched exact-SMC baseline: same number of exact oracle evaluations.
    n_mut_match = max(1, int(round((exact_poc / N_PARTICLES - 1.0) / n_rungs)))
    base_m = [_run_baseline(spec, seed=4000 + r, n_rungs=n_rungs, n_mutation=n_mut_match) for r in range(N_REPS_BASE)]
    swd_base_m = float(np.mean([b["swd"] for b in base_m]))
    exact_base_m = float(np.mean([b["n_exact"] for b in base_m]))
    print(f"[run] {spec.name}: checks", flush=True)

    rep.metrics.update(
        logz_mean=float(np.mean(lz)),
        logz_true=spec.log_z_true,
        logz_mean_abs_err=mean_abs_err,
        logz_se=se,
        logz_pull=pull,
        swd_tol=swd_tol,
        swd_quad=swd_quad,
        swd_tpoe=swd_tpoe,
        swd_base=swd_base,
        swd_base_matched=swd_base_m,
        tvd_quad=tvd_quad,
        exact_poc=exact_poc,
        exact_base=exact_base,
        exact_base_matched=exact_base_m,
        n_mut_matched=float(n_mut_match),
        r2=r2,
        k_min=k_min,
        k_final=k_final,
        da_accept=da,
        tpoe_consistency_swd=consist,
    )

    rep.checks.append(
        Check(
            "surrogate",
            bool(r2 >= spec.min_r2),
            f"mean gradient R^2={r2:.3f} (>= {spec.min_r2:.2f})",
        )
    )
    z_ok, z_score = check_unbiased_z(lz, spec.log_z_true, tol_sigma=3.0)
    rep.checks.append(
        Check(
            "logz",
            bool(mean_abs_err <= spec.logz_tol and z_ok),
            f"|mean logZ - true|={mean_abs_err:.3f} (<= {spec.logz_tol:.2f}), Z-space z={z_score:.2f} (<= 3.0), "
            f"mean={np.mean(lz):.3f} true={spec.log_z_true:.3f}, log-space pull={pull:.1f} (finite-N log bias)",
        )
    )
    rep.checks.append(
        Check(
            "posterior",
            bool(swd_quad <= swd_tol),
            f"SWD={swd_quad:.4f} (<= {swd_tol:.3f})"
            + (f", mode TVD={tvd_quad:.4f}" if spec.mode_centers is not None else ""),
        )
    )
    rep.checks.append(
        Check(
            "efficiency",
            bool(swd_quad <= swd_base_m),
            f"budget-matched ({int(exact_base_m)} vs {int(exact_poc)} exact evals, MALA x{n_mut_match}/rung): "
            f"surrogate SWD={swd_quad:.4f} vs exact-SMC {swd_base_m:.4f}; "
            f"at 4x budget exact-SMC SWD={swd_base:.4f} ({int(exact_base)} evals)",
        )
    )
    rep.checks.append(
        Check(
            "tpoe_posterior",
            bool(swd_tpoe <= swd_tol),
            f"t-PoE SWD={swd_tpoe:.4f} (<= {swd_tol:.3f}); quadratic vs t-PoE cloud SWD={consist:.4f}",
        )
    )
    if spec.check_k_fallback:
        rep.checks.append(
            Check(
                "k_fallback",
                bool(k_min <= 2),
                f"minimum inner K over rungs={k_min} (<= 2), mean DA acceptance={da:.3f}",
            )
        )
    if spec.check_k_retained:
        rep.checks.append(
            Check(
                "k_retained",
                bool(k_final > 2),
                f"final inner K={k_final} (> 2; the rule must not collapse K when the surrogate is good), "
                f"mean DA acceptance={da:.3f}",
            )
        )
    if spec.check_single_chain:
        target = Target(name=spec.name, dim=spec.dim, split=spec.split, log_prob=spec.log_prob)  # type: ignore[arg-type]
        metered = MeteredTarget(target)
        # Same posterior (prior N(base_mean, base_sd^2) x exp(ell)) and same exact budget.
        sc = da_mcmc_reference(metered, spec.base_mean, spec.base_sd, n_exact=int(exact_poc), seed=99)
        sc_swd = sliced_wasserstein_distance(_tf(spec, sc["draws"]), _tf(spec, spec.ref_samples), seed=11)
        sc_tvd = mode_weight_tvd(sc["draws"], spec.mode_centers, spec.true_weights)
        rep.metrics.update(single_chain_swd=float(sc_swd), single_chain_exact=float(sc["n_exact"]))
        rep.checks.append(
            Check(
                "single_chain",
                bool(swd_quad <= sc_swd),
                f"SMC SWD={swd_quad:.4f} vs single-chain DA-MCMC {sc_swd:.4f} "
                f"({int(sc['n_exact'])} exact evals, accept={sc['accept_rate']:.2f}, mode TVD={sc_tvd:.3f})",
            )
        )
    return rep


def run_experiment() -> dict:
    reports = [evaluate_spec(s) for s in _specs()]
    return {
        "reports": reports,
        "held_in": [r for r in reports if r.spec.split == "held_in"],
        "held_out": [r for r in reports if r.spec.split == "held_out"],
    }


def _split_score(reports: list[SpecReport]) -> float:
    return float(np.mean([r.score for r in reports]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 123_megakernel_surrogate_smc")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        out = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        held_in, held_out = out["held_in"], out["held_out"]
        hi_score, ho_score = _split_score(held_in), _split_score(held_out)
        gate_pass = bool(
            all(r.passed for r in held_in)
            and all(r.passed for r in held_out)
            and wall <= MAX_WALL_SEC
        )

        for rep in out["reports"]:
            print(f"--- {rep.spec.name} ({rep.spec.split}) --- {rep.spec.notes}")
            for c in rep.checks:
                print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name:<22} {c.detail}")

        summary = (
            f"hi_score={hi_score:.4f} ho_score={ho_score:.4f} "
            f"hi_swd={np.mean([r.metrics['swd_quad'] for r in held_in]):.4f} "
            f"ho_swd={np.mean([r.metrics['swd_quad'] for r in held_out]):.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            # Baseline row (exact tempered SMC) then the PoC row.
            base_swd_hi = float(np.mean([r.metrics["swd_base"] for r in held_in]))
            base_swd_ho = float(np.mean([r.metrics["swd_base"] for r in held_out]))
            base_evals = float(np.mean([r.metrics["exact_base"] for r in out["reports"]]))
            log_result(
                "baseline",
                -base_swd_hi,
                -base_swd_ho,
                True,
                0.0,
                f"exact tempered SMC (MALA x4/rung), mean SWD hi={base_swd_hi:.4f} ho={base_swd_ho:.4f}, "
                f"mean exact evals={int(base_evals)}",
            )
            log_result(
                args.status if gate_pass else "gate_fail",
                hi_score,
                ho_score,
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi_score:.6f} held_out_score={ho_score:.6f} wall={wall:.2f}s | {summary}")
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
