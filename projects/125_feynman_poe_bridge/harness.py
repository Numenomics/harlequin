"""[IMMUTABLE] Evaluation harness for 125_feynman_poe_bridge (Feynman-PoE-Bridge, issue #23).

Checks the issue's core mathematical claims against independent ground truth:

  1. Feynman parametrisation identity vs dense quasi-Monte-Carlo simplex quadrature.
  2. Lifted-joint theta marginal == closed-form t-PoE density (quadrature).
  3. Exact base sampler: E_r[theta] == E_Dir(p)[m_alpha] (quadrature).
  4. T0: the two-rung bridge gives unbiased Z on targets with analytic Z.
  5. T2: weighted posterior draws match exact reference draws (SWD / TVD / k-hat),
     at the default tolerances of ``gate_t2_density_and_logz``.
  6. Score-matching mode-weight blindness is corrected by the outer bridge.
  7. Bridge vs frozen finite-simplex mixture comparator (INFO: same particle
     count, replicates, resample size and SWD projections for both).
  8. Evaluation budget and wall-time caps.

Each check prints a clear PASS/FAIL (or INFO for the comparator).  A baseline row and a PoC row are appended
to results.tsv unless --no-log is given.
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

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import beta, qmc

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from feynman_poe_bridge import (  # noqa: E402
    TPoe,
    bridge_run,
    fit_t_poe,
    frozen_simplex_bank,
    frozen_simplex_run,
    unpolished_poe_draws,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    check_unbiased_z,
    gate_t2_density_and_logz,
)
from shared.metrics import (  # noqa: E402
    is_ess,
    mode_weight_tvd,
    pareto_khat,
    sliced_wasserstein_distance,
)
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 600.0
MAX_WALL_SEC = 540.0
MAX_EVALS_PER_TARGET = 60_000
N_REPLICATES = 8
N_PARTICLES = 768
N_PILOT = 1200
N_REF = 4000
K_EXPERTS = 5
NU = 5.0


@dataclass(frozen=True)
class Suite:
    name: str
    targets: list[Target]


# ---------------------------------------------------------------------------
# Synthetic targets with analytic log Z (all densities normalised: log Z = 0)
# ---------------------------------------------------------------------------


def _make_gmm(name: str, dim: int, centers: np.ndarray, weights: np.ndarray, sigma: float, split: str) -> Target:
    c = jnp.asarray(centers, dtype=jnp.float64)
    lw = jnp.log(jnp.asarray(weights, dtype=jnp.float64))
    log_norm = -0.5 * dim * np.log(2.0 * np.pi * sigma**2)

    def log_prob(theta: jax.Array) -> jax.Array:
        diff = theta[None, :] - c
        comp = -0.5 * jnp.sum(diff**2, axis=-1) / sigma**2 + log_norm
        return jax.scipy.special.logsumexp(lw + comp)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        idx = jax.random.categorical(k1, lw, shape=(n,))
        return c[idx] + sigma * jax.random.normal(k2, (n, dim))

    return Target(
        name=name,
        dim=dim,
        split=split,  # type: ignore[arg-type]
        log_prob=log_prob,
        exact_sample=exact_sample,
        mode_centers=centers,
        true_weights=weights,
    )


def _make_trimodal_moderate() -> Target:
    """3 modes, 8d, sigma=1.0, centres +-2.5 apart (~2.5 sigma): overlap enough for IS."""
    dim = 8
    centers = np.zeros((3, dim), dtype=np.float64)
    centers[0, :3] = [-2.5, 0.0, 0.0]
    centers[1, :3] = [2.5, -2.5, 0.0]
    centers[2, :3] = [0.0, 2.5, 2.5]
    weights = np.array([0.55, 0.30, 0.15], dtype=np.float64)
    return _make_gmm("trimodal_moderate_8d", dim, centers, weights, sigma=1.0, split="held_in")


def _make_bimodal_10d() -> Target:
    dim = 10
    centers = np.zeros((2, dim), dtype=np.float64)
    centers[0, 0] = -2.0
    centers[1, 0] = 2.0
    weights = np.array([0.65, 0.35], dtype=np.float64)
    return _make_gmm("bimodal_moderate_10d", dim, centers, weights, sigma=1.0, split="held_in")


def _make_correlated_t_8d() -> Target:
    """Heavy-tailed correlated Student-t (nu=3.5), normalised so log Z = 0."""
    dim = 8
    nu = 3.5
    rho = 0.6
    idx = np.arange(dim)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)
    shift = np.zeros(dim, dtype=np.float64)
    shift[0] = 0.8
    c = jnp.asarray(chol, dtype=jnp.float64)
    ic = jnp.asarray(inv_cov, dtype=jnp.float64)
    b = jnp.asarray(shift, dtype=jnp.float64)
    from scipy.special import gammaln

    log_norm = float(
        gammaln(0.5 * (nu + dim)) - gammaln(0.5 * nu) - 0.5 * dim * np.log(nu * np.pi)
        - 0.5 * np.linalg.slogdet(cov)[1]
    )

    def log_prob(theta: jax.Array) -> jax.Array:
        d = theta - b
        quad = d @ ic @ d
        return log_norm - 0.5 * (nu + dim) * jnp.log1p(quad / nu)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (n, dim), dtype=jnp.float64) @ c.T
        u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n, 1))
        return b + z / jnp.sqrt(u / nu)

    return Target(name="correlated_t_8d", dim=dim, split="held_out", log_prob=log_prob, exact_sample=exact_sample)


def _build_suites() -> tuple[Suite, Suite]:
    held_in = Suite("held_in", [get_target("student_t_10d"), _make_bimodal_10d()])
    held_out = Suite("held_out", [_make_trimodal_moderate(), _make_correlated_t_8d()])
    return held_in, held_out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sobol_dirichlet(p: np.ndarray, m: int = 16) -> np.ndarray:
    """Low-discrepancy points on the simplex with Dirichlet(p) marginal (inverse-CDF)."""
    u = qmc.Sobol(d=len(p) - 1, scramble=True, seed=12345).random_base2(m)
    a0 = beta.ppf(np.clip(u[:, 0], 1e-12, 1 - 1e-12), p[0], float(np.sum(p[1:])))
    a1 = beta.ppf(np.clip(u[:, 1], 1e-12, 1 - 1e-12), p[1], float(np.sum(p[2:])))
    return np.stack([a0, (1.0 - a0) * a1, (1.0 - a0) * (1.0 - a1)], axis=-1)


def _demo_poe() -> TPoe:
    """Small PoE used for the independent quadrature identity checks."""
    mus = np.array([[0.0, 0.5, -0.5], [1.5, -1.0, 0.5], [-1.5, 0.2, 1.2]], dtype=np.float64)
    tau = np.array([[1.0, 1.2, 0.9], [0.8, 1.1, 1.3], [1.4, 0.7, 1.0]], dtype=np.float64)
    w = np.array([0.20, 0.30, 0.50], dtype=np.float64)
    u = np.array([0.6, -0.4, 0.3], dtype=np.float64)  # exercises the Woodbury lift path
    return TPoe(jnp.asarray(mus), jnp.asarray(tau), jnp.asarray(u), jnp.asarray(w), 5.0)


def _check_quadrature_identity() -> list[tuple[str, bool, str]]:
    """Checks 1-3: Feynman parametrisation and lifted-joint marginal vs quadrature."""
    poe = _demo_poe()
    p = np.asarray(poe.w) * poe.dof
    alpha = jnp.asarray(_sobol_dirichlet(p, m=16))
    P = float(poe.dof)
    probes = np.array([[0.2, 0.1, -0.4], [1.0, -0.5, 0.8], [-0.7, 0.9, 0.3]], dtype=np.float64)

    # Check 1: prod A_k^{-p_k} == E_Dir(p)[(sum alpha_k A_k)^{-P}].
    diffs = probes[:, None, :] - np.asarray(poe.mu)[None, :, :]
    quad = np.sum(np.asarray(poe.tau)[None, :, :] * diffs**2, axis=-1) + (diffs @ np.asarray(poe.u)) ** 2
    A = 1.0 + quad / poe.nu
    lhs = np.prod(A ** (-np.asarray(p)[None, :]), axis=-1)
    sum_a_A = np.einsum("nk,pkd->pnd", np.asarray(alpha), A[:, :, None])  # (probe, n_alpha, 1)
    rhs = np.mean(sum_a_A ** (-P), axis=1).squeeze(-1)
    rel1 = float(np.max(np.abs(np.log(lhs) - np.log(rhs))))
    c1 = rel1 < 0.02

    # Check 2: closed-form PoE density == E_Dir(p)[g(alpha) t(theta|alpha)].
    lift = poe.lift(alpha)
    log_err = []
    for theta in probes:
        quad = jnp.mean(jnp.exp(lift.log_g + poe.log_t_component(lift, jnp.asarray(theta))))
        closed = jnp.exp(poe.log_q(jnp.asarray(theta)))
        log_err.append(abs(float(jnp.log(quad)) - float(jnp.log(closed))))
    c2_err = float(max(log_err))
    c2 = c2_err < 0.02

    # Check 3: E_r[theta] == E_Dir(p)[m_alpha].
    _, theta_mc, _ = poe.sample_lift(jax.random.PRNGKey(7), 12000)
    mc_mean = np.asarray(theta_mc).mean(axis=0)
    quad_mean = np.asarray(lift.m).mean(axis=0)
    c3_err = float(np.linalg.norm(mc_mean - quad_mean))
    c3 = c3_err < 0.08

    return [
        ("1. Feynman parametrisation identity (quadrature)", bool(c1), f"max |log ratio| = {rel1:.2e}"),
        ("2. Lifted joint marginal == closed-form t-PoE", bool(c2), f"max |log density err| = {c2_err:.2e}"),
        ("3. Exact base sampler mean == Dirichlet quadrature", bool(c3), f"L2 mean err = {c3_err:.4f}"),
    ]


def _fit_target(target: Target, ct: MeteredTarget, seed: int) -> TPoe:
    pilot = np.asarray(target.exact_sample(jax.random.PRNGKey(seed + 777), N_PILOT), dtype=np.float64)
    return fit_t_poe(
        pilot,
        target_grad=ct.grad_log_prob,
        K=K_EXPERTS,
        nu=NU,
        low_rank=True,
        ref_steps=5,
        step_size=0.06,
        seed=seed,
    )


def _resample(draws: np.ndarray, lw: np.ndarray, n: int, seed: int) -> np.ndarray:
    w = np.exp(lw - np.max(lw))
    w /= w.sum()
    return draws[np.random.default_rng(seed).choice(len(draws), size=n, replace=True, p=w)]


def _replicates(run, n_rep: int, seed: int) -> dict[str, object]:
    """Run an IS method n_rep times; pool log Z, ESS/N, k-hat; keep replicate 0's particles."""
    log_zs, ess, khats = [], [], []
    for r in range(n_rep):
        res = run(jax.random.PRNGKey(seed * 1000 + r))
        lw = np.asarray(res["log_w"], dtype=np.float64)
        check_no_nans(lw, name="log_w")
        log_zs.append(float(res["log_z"]))
        ess.append(is_ess(lw) / len(lw))
        khats.append(pareto_khat(lw))
        if r == 0:
            draws, lw0 = np.asarray(res["theta"], dtype=np.float64), lw
    return {"log_zs": log_zs, "ess": float(np.mean(ess)), "khat": float(np.mean(khats)), "draws": draws, "lw": lw0}


def _posterior_fit(rep: dict[str, object], target: Target, ref: np.ndarray, seed: int) -> tuple[float, float]:
    """SWD / mode TVD of replicate-0 particles, resampled to N_PARTICLES with fixed projections."""
    res = _resample(rep["draws"], rep["lw"], N_PARTICLES, seed)  # type: ignore[arg-type]
    swd = sliced_wasserstein_distance(res, ref, seed=seed)
    tvd = mode_weight_tvd(res, target.mode_centers, target.true_weights) if target.mode_centers is not None else 0.0
    return float(swd), float(tvd)


def _evaluate_target(target: Target, seed: int, mode_probe: bool = False) -> dict[str, object]:
    """Run the bridge, the finite-simplex comparator and (optionally) the mode probe."""
    ct = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
    ref = np.asarray(target.exact_sample(jax.random.PRNGKey(seed + 101), N_REF), dtype=np.float64)
    poe = _fit_target(target, ct, seed)
    check_no_nans(np.asarray(poe.mu), name=f"{target.name}_mu")

    # Bridge and frozen finite-simplex control at equal particle count and replicates.
    bridge = _replicates(lambda k: bridge_run(k, poe, ct.log_prob, N_PARTICLES), N_REPLICATES, seed)
    bank, log_rho = frozen_simplex_bank(poe, jax.random.PRNGKey(seed + 55), n_bank=96)
    base = _replicates(
        lambda k: frozen_simplex_run(k, poe, bank, log_rho, ct.log_prob, N_PARTICLES), N_REPLICATES, seed + 500
    )
    swd, tvd = _posterior_fit(bridge, target, ref, seed)
    base_swd, base_tvd = _posterior_fit(base, target, ref, seed)

    # Mode-blindness probe: invert fitted expert masses (small modes get large
    # weights), then compare unpolished PoE mode mass with bridge-corrected mass.
    mode_info: dict[str, float] = {}
    if mode_probe and target.mode_centers is not None and target.true_weights is not None:
        poe_corrupt = poe.with_weights(1.0 / (np.asarray(poe.w, dtype=np.float64) + 1e-3))
        direct = np.asarray(unpolished_poe_draws(jax.random.PRNGKey(seed + 88), poe_corrupt, 2048), dtype=np.float64)
        tvd_direct = mode_weight_tvd(direct, target.mode_centers, target.true_weights)
        corrupt = _replicates(lambda k: bridge_run(k, poe_corrupt, ct.log_prob, 512), 4, seed + 300)
        tvd_bridge = mode_weight_tvd(
            _resample(corrupt["draws"], corrupt["lw"], 2048, seed + 1), target.mode_centers, target.true_weights
        )
        cz = check_unbiased_z(np.asarray(corrupt["log_zs"]), 0.0, tol_sigma=3.0)
        mode_info = {
            "tvd_direct": float(tvd_direct),
            "tvd_bridge": float(tvd_bridge),
            "log_z_corrupt": float(np.mean(corrupt["log_zs"])),
            "corrupt_z_pass": bool(cz[0]),
            "corrupt_z_score": float(cz[1]),
        }

    # T0 gate in Z-space (unbiasedness holds for Z, not log Z); T2 gate on the
    # weighted particles at the gate's default (hardened) tolerances.
    log_z_bridge = bridge["log_zs"]
    t0_z = check_unbiased_z(np.asarray(log_z_bridge), 0.0, tol_sigma=3.0)
    t2 = gate_t2_density_and_logz(
        bridge["draws"],
        bridge["lw"],
        ref,
        log_z_bridge[0],
        0.0,
        mode_centers=target.mode_centers,
        true_weights=target.true_weights,
    )

    return {
        "name": target.name,
        "log_z_bridge": float(np.mean(log_z_bridge)),
        "log_z_base": float(np.mean(base["log_zs"])),
        "t0_z_pass": bool(t0_z[0]),
        "t0_z_score": float(t0_z[1]),
        "t2_pass": bool(t2.passed),
        "t2_metrics": t2.metrics,
        "ess_ratio": bridge["ess"],
        "khat": bridge["khat"],
        "swd": swd,
        "tvd": tvd,
        "base_ess": base["ess"],
        "base_khat": base["khat"],
        "base_swd": base_swd,
        "base_tvd": base_tvd,
        "tvd_direct": float(mode_info.get("tvd_direct", float("nan"))),
        "tvd_bridge": float(mode_info.get("tvd_bridge", float("nan"))),
        "log_z_corrupt": float(mode_info.get("log_z_corrupt", float("nan"))),
        "corrupt_z_pass": bool(mode_info.get("corrupt_z_pass", False)),
        "corrupt_z_score": float(mode_info.get("corrupt_z_score", float("nan"))),
        "total_evals": int(ct.total_calls),
    }


def _score(res: list[dict[str, object]], method: str) -> float:
    keys = ("ess_ratio", "khat", "swd", "tvd") if method == "bridge" else ("base_ess", "base_khat", "base_swd", "base_tvd")
    vals = []
    for r in res:
        ess, kh, swd, tvd = (float(r[k]) for k in keys)  # type: ignore[arg-type]
        vals.append(ess - 0.1 * min(kh, 2.0) - 0.2 * swd - 0.05 * tvd)
    return float(np.mean(vals))


def run_experiment() -> dict[str, object]:
    hi, ho = _build_suites()
    t0 = time.perf_counter()
    hi_res = [_evaluate_target(t, 1 + i, mode_probe=(t.name == "bimodal_moderate_10d")) for i, t in enumerate(hi.targets)]
    ho_res = [_evaluate_target(t, 20 + i) for i, t in enumerate(ho.targets)]
    for r in hi_res + ho_res:
        print(
            "[target] %-24s logZ=%8.3f ESS/N=%.3f khat=%.2f SWD=%.3f TVD=%.3f t0_z=%.2f"
            % (
                r["name"],
                r["log_z_bridge"],
                r["ess_ratio"],
                r["khat"],
                r["swd"],
                r["tvd"],
                r["t0_z_score"],
            ),
            flush=True,
        )
    return {"held_in": hi_res, "held_out": ho_res, "wall_sec": time.perf_counter() - t0}


def _fmt(name: str, passed: bool | None, detail: str) -> str:
    tag = "INFO" if passed is None else ("PASS" if passed else "FAIL")
    return f"[{tag}] {name}: {detail}"


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 125_feynman_poe_bridge", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
