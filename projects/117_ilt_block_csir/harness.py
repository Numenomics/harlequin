"""Evaluation harness for 117_ilt_block_csir (ILT + block conditional SIR).

Checks the issue's core mathematical claims against independent ground truth:

* wall chart: bijection, exact log-Jacobian, wall enforcement, log-concavity lift
  (exact half-Cauchy draws);
* ILT: Newton anchor against the analytic Gaussian conditional and a scipy
  optimizer; Laplace exactness on a Gaussian block; bijection and
  log-determinant identity for K = 0, 1, 5 on a mixed-sign target; pushforward
  normalisation by dense grid quadrature; the SoftAbs eigenvalue map;
* frozen linearised ILT: anchor Jacobian, per-phi bijection, constant log-det;
* block conditional SIR on an analytic hierarchical Gaussian with an off-centre
  proposal: unbiasedness, error scaling in N, measured block ESS against
  measured one-shot global IS at equal evaluations, and the Square-Root
  Allocation Law against uniform and brute-force optimal allocations;
* Sampler A: the phi marginal of the interweaved pullback Gibbs sampler.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy import integrate, optimize
from scipy.special import gammaln as np_gammaln

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from ilt_block_csir import (  # noqa: E402
    BoxChart,
    block_conditional_sir_batched,
    build_frozen_ilt,
    build_ilt,
    log_concavity_fraction,
    newton_anchor,
    sampler_a,
    softabs_factor,
    sqrt_allocation,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 540.0
MAX_WALL_SEC = 540.0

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
# Logging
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
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t", lineterminator="\n")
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


@dataclass
class Check:
    name: str
    suite: str
    passed: bool
    detail: str


CHECKS: list[Check] = []


def add(name: str, suite: str, passed: bool, detail: str) -> None:
    CHECKS.append(Check(name, suite, bool(passed), detail))


# ---------------------------------------------------------------------------
# Analytic targets
# ---------------------------------------------------------------------------


def half_cauchy_log_prob(x: jax.Array) -> jax.Array:
    return -jnp.log1p(x**2)


def double_well_log_prob(x: jax.Array) -> jax.Array:
    """2D non-Gaussian target with mixed-sign Hessian somewhere near x0."""
    return -0.5 * (x[0] ** 2 - 1.0) ** 2 - 0.5 * ((x[1] - x[0] ** 2) / 0.6) ** 2


def frozen_make_log_prob(phi: jax.Array) -> Callable[[jax.Array], jax.Array]:
    def lp(x: jax.Array) -> jax.Array:
        return (
            -0.5 * ((x[0] - phi[0]) ** 2) / 0.5
            - 0.5 * ((x[1] - phi[1] * x[0] ** 2) / 0.6) ** 2
            - 0.5 * (x[0] ** 2 - 1.0) ** 2
            - 0.5 * (x[1] / 1.5) ** 2
        )

    return lp


def gaussian_log_pdf(x: jax.Array, mean: float, var: float) -> jax.Array:
    return -0.5 * ((x - mean) ** 2) / var - 0.5 * jnp.log(2.0 * jnp.pi * var)


@dataclass
class HierGaussian:
    """phi ~ N(0, tau^2), x_i | phi ~ N(phi, s_i^2), y_i | x_i ~ N(x_i, sigma_i^2)."""

    n: int
    s: np.ndarray
    sigma: np.ndarray
    y: np.ndarray
    tau: float
    precision: np.ndarray
    linear: np.ndarray
    mean: np.ndarray
    cov: np.ndarray
    log_z: float

    @classmethod
    def build(cls, n: int, seed: int = 15, tau: float = 1.0) -> "HierGaussian":
        rng = np.random.default_rng(seed)
        s = rng.uniform(0.7, 2.0, size=n)
        sigma = rng.uniform(0.4, 1.2, size=n)
        y = rng.normal(0.0, 1.0, size=n)
        d = n + 1
        a = np.zeros((d, d), dtype=np.float64)
        b = np.zeros(d, dtype=np.float64)
        a[0, 0] = 1.0 / tau**2 + np.sum(1.0 / s**2)
        a[0, 1:] = -1.0 / s**2
        a[1:, 0] = -1.0 / s**2
        a[1:, 1:] = np.diag(1.0 / s**2 + 1.0 / sigma**2)
        b[1:] = y / sigma**2
        mean = np.linalg.solve(a, b)
        cov = np.linalg.inv(a)
        log_z = (
            0.5 * b @ np.linalg.solve(a, b)
            + 0.5 * np.linalg.slogdet(2.0 * np.pi * cov)[1]
            - 0.5 * (d * np.log(2.0 * np.pi) + np.log(tau**2) + np.sum(np.log(s**2)) + np.sum(np.log(sigma**2)))
        )
        return cls(n, s, sigma, y, tau, a, b, mean, cov, float(log_z))

    def block_mean(self, phi: float) -> np.ndarray:
        return (phi / self.s**2 + self.y / self.sigma**2) / (1.0 / self.s**2 + 1.0 / self.sigma**2)

    def block_var(self) -> np.ndarray:
        return 1.0 / (1.0 / self.s**2 + 1.0 / self.sigma**2)

    def x_log_prob_given_phi(self, phi: jax.Array) -> Callable[[jax.Array], jax.Array]:
        s = jnp.asarray(self.s)
        sigma = jnp.asarray(self.sigma)
        y = jnp.asarray(self.y)

        def lp(x: jax.Array) -> jax.Array:
            lp_x = jnp.sum(-0.5 * ((x - phi) / s) ** 2 - jnp.log(s))
            lp_y = jnp.sum(-0.5 * ((y - x) / sigma) ** 2 - jnp.log(sigma))
            return lp_x + lp_y

        return lp

    def joint_log_prob(self, phi: jax.Array, x: jax.Array) -> jax.Array:
        return self.x_log_prob_given_phi(phi)(x) - 0.5 * jnp.sum((phi / self.tau) ** 2)

    def block_targets(self, phi: jax.Array) -> list[Callable[[jax.Array], jax.Array]]:
        phi0 = jnp.reshape(phi, ())
        s = jnp.asarray(self.s)
        sigma = jnp.asarray(self.sigma)
        y = jnp.asarray(self.y)
        prec = 1.0 / s**2 + 1.0 / sigma**2
        m = (phi0 / s**2 + y / sigma**2) / prec
        v = 1.0 / prec
        return [lambda z, i=i: gaussian_log_pdf(z, m[i], v[i]) for i in range(self.n)]

    def exact_phi_draws(self, key: jax.Array, n_draws: int) -> np.ndarray:
        return np.asarray(
            jax.random.normal(key, (n_draws,), dtype=jnp.float64) * math.sqrt(self.cov[0, 0]) + self.mean[0]
        )


def student_t_logpdf_np(x: np.ndarray, loc: float, scale: float, df: float = 5.0) -> np.ndarray:
    z = (x - loc) / scale
    return (
        np_gammaln(0.5 * (df + 1.0))
        - np_gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
        - 0.5 * (df + 1.0) * np.log1p(z**2 / df)
    )


def gaussian_logpdf_np(x: np.ndarray, mean: float, var: float) -> np.ndarray:
    return -0.5 * (x - mean) ** 2 / var - 0.5 * np.log(2.0 * np.pi * var)


def exact_chi2_gaussian_t(mean: float, var: float, scale: float, df: float = 5.0) -> float:
    """chi^2 = int p(x)^2 / q(x) dx - 1 for p = N(mean, var), q = t_df(mean, scale)."""

    def integrand(x: float) -> float:
        lp = float(gaussian_logpdf_np(np.asarray(x), mean, var))
        lq = float(student_t_logpdf_np(np.asarray(x), mean, scale, df))
        return math.exp(2.0 * lp - lq)

    val, _ = integrate.quad(integrand, -np.inf, np.inf, limit=400)
    return float(val - 1.0)


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------


def suite_wall_chart() -> None:
    chart = BoxChart(lo=jnp.asarray(0.0), hi=jnp.asarray(jnp.inf))
    h = jnp.linspace(-12.0, 12.0, 1001)
    x = chart.forward(h)
    h_rt = chart.inverse(x)
    err = float(jnp.max(jnp.abs(h_rt - h)))
    add("W1 chart round-trip", "held_in", err < 1e-9, f"max_err={err:.2e}")

    dh = jax.vmap(jax.grad(lambda z: chart.forward(z)))(h)
    ld_ad = jnp.log(jnp.abs(dh))
    ld_err = float(jnp.max(jnp.abs(ld_ad - chart.log_det(h))))
    add("W2 chart log-Jacobian vs autodiff", "held_in", ld_err < 1e-9, f"max_err={ld_err:.2e}")

    x_wide = chart.forward(jnp.linspace(-40.0, 40.0, 20001))
    violations = int(jnp.sum((x_wide <= 0.0) | (~jnp.isfinite(x_wide))))
    add("W3 wall enforcement", "held_in", violations == 0, f"violations={violations}")

    key = jax.random.PRNGKey(0)
    u = jax.random.uniform(key, (20000,), dtype=jnp.float64, minval=0.5, maxval=1.0 - 1e-12)
    draws = jnp.tan(jnp.pi * (u - 0.5))  # exact half-Cauchy draws
    frac_raw = log_concavity_fraction(half_cauchy_log_prob, draws, chart=None)
    frac_chart = log_concavity_fraction(half_cauchy_log_prob, draws, chart=chart)
    add(
        "W4 log-concavity lift on HalfCauchy",
        "held_in",
        (frac_chart >= 0.99) and (frac_chart > frac_raw + 0.4),
        f"raw={frac_raw:.3f} chart={frac_chart:.3f}",
    )


def suite_newton() -> None:
    """Newton anchor and Laplace exactness against ground truth computed without the method."""
    model = HierGaussian.build(8, seed=15)
    phi = jnp.asarray(0.3)
    lp = model.x_log_prob_given_phi(phi)
    x_start = jnp.asarray(model.y)  # away from the conditional mode
    exact_mean = model.block_mean(0.3)
    exact_prec = 1.0 / model.block_var()

    ilt = build_ilt(lp, x_start, n_newton=1, floor=1e-4)
    anchor_err = float(np.max(np.abs(np.asarray(ilt.x_hat) - exact_mean)))
    prec_err = float(np.max(np.abs(np.asarray(ilt.L @ ilt.L.T) - np.diag(exact_prec))))
    add(
        "N1 Laplace exact on Gaussian block (K=1)",
        "held_in",
        anchor_err < 1e-8 and prec_err < 1e-8,
        f"anchor_err={anchor_err:.1e} precision_err={prec_err:.1e}",
    )

    phi2 = jnp.asarray([0.4, 0.9])
    lp2 = frozen_make_log_prob(phi2)
    x0 = jnp.asarray([1.5, 1.0])
    ref = optimize.minimize(
        lambda z: -float(lp2(jnp.asarray(z))),
        np.asarray(x0),
        jac=lambda z: -np.asarray(jax.grad(lp2)(jnp.asarray(z))),
        method="BFGS",
        options={"gtol": 1e-12},
    ).x
    path = [newton_anchor(lp2, x0, k) for k in range(9)]
    lps = np.asarray([float(lp2(x)) for x in path])
    err = float(np.max(np.abs(np.asarray(path[-1]) - ref)))
    add(
        "N2 Newton ascends to the BFGS mode (K=8)",
        "held_in",
        err < 1e-6 and bool(np.all(np.diff(lps) >= -1e-12)),
        f"|x_hat_8 - x_bfgs|={err:.1e} log p: {lps[0]:.3f} -> {lps[1]:.3f} -> {lps[-1]:.3f}",
    )


def suite_ilt() -> None:
    x0 = jnp.asarray([0.0, 0.0])
    hess0 = jax.hessian(double_well_log_prob)(x0)
    eig0 = np.linalg.eigvalsh(np.asarray(hess0))
    mixed = bool(np.min(eig0) < -1e-3 and np.max(eig0) > 1e-3)

    key = jax.random.PRNGKey(1)
    eps = jax.random.normal(key, (512, 2), dtype=jnp.float64)

    rt_errs = {}
    ld_errs = {}
    for k in (0, 1, 5):
        ilt = build_ilt(double_well_log_prob, x0, n_newton=k, floor=1e-4)
        xs = jax.vmap(ilt.forward)(eps)
        eps_rt = jax.vmap(ilt.inverse)(xs)
        rt_errs[k] = float(jnp.max(jnp.abs(eps_rt - eps)))
        jac = jax.vmap(jax.jacfwd(ilt.forward))(eps)
        _, ld = jnp.linalg.slogdet(jac)
        ld_errs[k] = float(jnp.max(jnp.abs(ld - ilt.log_det)))

    add(
        "I1 exact bijection for any K",
        "held_in",
        max(rt_errs.values()) < 1e-9,
        " ".join(f"K={k}:{e:.1e}" for k, e in rt_errs.items()),
    )
    add(
        "I2 log-det identity for any K",
        "held_in",
        max(ld_errs.values()) < 1e-9,
        " ".join(f"K={k}:{e:.1e}" for k, e in ld_errs.items()),
    )

    # Dense grid normalisation of the pushforward density q(x) = N(eps(x)) |det D eps/Dx|.
    ilt = build_ilt(double_well_log_prob, x0, n_newton=2, floor=1e-4)
    n_grid = 1200
    g = jnp.linspace(-10.0, 10.0, n_grid)
    dx = float(g[1] - g[0])
    xx, yy = jnp.meshgrid(g, g, indexing="ij")
    pts = jnp.stack([xx.ravel(), yy.ravel()], axis=-1)
    eps_grid = jax.vmap(ilt.inverse)(pts)
    log_q = (
        -0.5 * jnp.sum(eps_grid**2, axis=-1)
        - jnp.log(2.0 * jnp.pi)
        + jnp.sum(jnp.log(jnp.diag(ilt.L)))
    )
    mass = float(jnp.sum(jnp.exp(log_q)) * dx * dx)
    add("I3 pushforward normalisation (grid)", "held_in", abs(mass - 1.0) < 1e-3, f"mass={mass:.6f}")

    soft = ilt.L @ ilt.L.T
    min_eig_soft = float(jnp.min(jnp.linalg.eigvalsh(soft)))

    # SoftAbs map on a rotated matrix with known eigenvalues, including 0 and +-floor scale.
    floor = 0.5
    lam = np.array([-6.0, -0.5, 0.0, 1e-9, 0.5, 8.0])
    q, _ = np.linalg.qr(np.random.default_rng(4).standard_normal((6, 6)))
    soft_l = softabs_factor(jnp.asarray((q * lam) @ q.T), floor)
    f = np.sort(np.linalg.eigvalsh(np.asarray(soft_l @ soft_l.T)))
    abs_lam = np.sort(np.abs(lam))  # f is increasing in |lam|, so sorted orders match
    lower = np.maximum(abs_lam, floor)
    far = abs_lam >= 10 * floor
    ok = abs(f[0] - floor) < 1e-9 and bool(np.all(f >= lower - 1e-9)) and bool(np.all(np.abs(f - lower)[far] < 1e-6))
    add(
        "I4 SoftAbs map: f(0)=floor, f>=max(|lam|,floor), f~|lam| far from 0",
        "held_in",
        ok,
        "eigs=" + ",".join(f"{v:.3f}" for v in f) + f" floor={floor}",
    )

    add(
        "I5 PD under mixed Hessian signs",
        "held_in",
        mixed and min_eig_soft > 0.0,
        f"raw_eigs=[{np.min(eig0):.3f},{np.max(eig0):.3f}] soft_min={min_eig_soft:.3e}",
    )


def suite_frozen() -> None:
    phi_bar = jnp.asarray([0.1, 0.2])
    x0 = jnp.asarray([0.3, -0.2])
    frozen = build_frozen_ilt(frozen_make_log_prob, phi_bar, x0, n_newton=2, floor=1e-4)

    # Finite differences of the true (non-linearised) Newton anchor, not of frozen.anchor.
    delta = 1e-5

    def true_anchor(phi: jax.Array) -> jax.Array:
        return newton_anchor(frozen_make_log_prob(phi), x0, 2)

    j_fd = []
    for j in range(2):
        e = jnp.zeros(2).at[j].set(delta)
        j_fd.append((true_anchor(phi_bar + e) - true_anchor(phi_bar - e)) / (2.0 * delta))
    j_fd = jnp.stack(j_fd, axis=1)
    j_err = float(jnp.max(jnp.abs(j_fd - frozen.J)))
    add("F1 anchor Jacobian vs finite diff of Newton anchor", "held_in", j_err < 1e-4, f"max_err={j_err:.2e}")

    key = jax.random.PRNGKey(2)
    phis = jax.random.uniform(key, (64, 2), dtype=jnp.float64, minval=-1.0, maxval=1.0)
    eps = jax.random.normal(jax.random.PRNGKey(3), (64, 2), dtype=jnp.float64)
    rt = jax.vmap(lambda e, p: frozen.inverse(frozen.forward(e, p), p))(eps, phis)
    rt_err = float(jnp.max(jnp.abs(rt - eps)))
    add("F2 per-phi bijection", "held_in", rt_err < 1e-9, f"max_err={rt_err:.2e}")

    ld = jax.vmap(lambda e, p: jnp.linalg.slogdet(jax.jacfwd(lambda z: frozen.forward(z, p))(e))[1])(eps, phis)
    ld_err = float(jnp.max(jnp.abs(ld - frozen.log_det)))
    ld_spread = float(jnp.max(ld) - jnp.min(ld))
    add(
        "F3 constant exact log-det",
        "held_in",
        ld_err < 1e-9 and ld_spread < 1e-9,
        f"max_err={ld_err:.2e} spread={ld_spread:.2e}",
    )


def suite_sir() -> None:
    n_max = 250
    r = 200
    k = 16
    model = HierGaussian.build(n_max, seed=15)
    phi0 = float(model.mean[0])
    m_all = model.block_mean(phi0)
    v_all = model.block_var()
    scale_factor = 1.3
    offset = 0.5  # proposal centred half a conditional sd off the truth, so bias is detectable
    n_list = (10, 40, 160, 250)

    rmse: dict[int, float] = {}
    norm_ess_block: dict[int, float] = {}
    norm_ess_global: dict[int, float] = {}
    bias_ok = True
    bias_detail = []

    for n in n_list:
        m = jnp.asarray(m_all[:n])
        v = jnp.asarray(v_all[:n])
        loc = m + offset * jnp.sqrt(v)
        scale = scale_factor * jnp.sqrt(v)

        def batched_target(pool: jax.Array) -> jax.Array:
            return gaussian_log_pdf(pool, m[:, None], v[:, None])

        @jax.jit
        def step(key: jax.Array, x_cur: jax.Array):
            return block_conditional_sir_batched(key, batched_target, x_cur, loc, scale, n_candidates=k)

        @jax.jit
        def global_is_ess(key: jax.Array) -> jax.Array:
            # One-shot IS on the whole N-vector with the same product proposal and the
            # same N*K block evaluations: K joint candidates, weights multiply across blocks.
            cand = loc[None, :] + scale[None, :] * jax.random.t(key, 5.0, shape=(k, n))
            z = (cand - loc[None, :]) / scale[None, :]
            log_t5 = (
                jax.scipy.special.gammaln(3.0) - jax.scipy.special.gammaln(2.5)
                - 0.5 * jnp.log(5.0 * jnp.pi) - jnp.log(scale[None, :]) - 3.0 * jnp.log1p(z**2 / 5.0)
            )
            lw = jnp.sum(gaussian_log_pdf(cand, m[None, :], v[None, :]) - log_t5, axis=1)
            lw = lw - jax.scipy.special.logsumexp(lw)
            return 1.0 / jnp.sum(jnp.exp(2.0 * lw))

        keys = jax.random.split(jax.random.PRNGKey(100 + n), r)
        init_keys = jax.random.split(jax.random.PRNGKey(500 + n), r)
        g_keys = jax.random.split(jax.random.PRNGKey(900 + n), r)
        rb = np.empty((r, n))
        ess = np.empty((r, n))
        g_ess = np.empty(r)
        for t in range(r):
            # Incumbent drawn from the conditional target, so the R replicates are i.i.d.
            x_init = m + jnp.sqrt(v) * jax.random.normal(init_keys[t], (n,), dtype=jnp.float64)
            _, diag = step(keys[t], x_init)
            rb[t] = np.asarray(diag["rb_mean"])
            ess[t] = np.asarray(diag["ess"])
            g_ess[t] = float(global_is_ess(g_keys[t]))

        est = rb.mean(axis=1)
        truth = float(np.mean(m_all[:n]))
        se = float(np.std(est, ddof=1) / np.sqrt(r))
        bias = abs(float(np.mean(est)) - truth)
        bias_ok = bias_ok and bias <= 3.0 * se
        bias_detail.append(f"N={n}:{bias:.1e}/{3 * se:.1e}")

        rmse[n] = float(np.sqrt(np.mean((est - truth) ** 2)))
        norm_ess_block[n] = float(np.mean(ess) / k)
        norm_ess_global[n] = float(np.mean(g_ess) / k)

    add("S1 SIR unbiasedness across N (off-centre proposal)", "held_out", bias_ok, " ".join(bias_detail))

    ratio = rmse[250] / rmse[10]
    add(
        "S2 per-coordinate error scales 1/sqrt(N)",
        "held_out",
        0.10 <= ratio <= 0.40,
        f"rmse(250)/rmse(10)={ratio:.3f} (ideal {math.sqrt(10 / 250):.3f})",
    )

    stability = max(norm_ess_block.values()) / min(norm_ess_block.values())
    add(
        "S3 no O(N) product penalty (measured, equal evaluations)",
        "held_out",
        stability <= 1.5 and norm_ess_global[250] <= 2.0 / k and norm_ess_block[250] >= 0.25,
        f"block ESS/K N=10:{norm_ess_block[10]:.3f} N=250:{norm_ess_block[250]:.3f} (stability {stability:.3f}); "
        f"global IS ESS/K N=10:{norm_ess_global[10]:.3f} N=250:{norm_ess_global[250]:.3f} (floor 1/K={1 / k:.3f})",
    )

    # ---- Square-Root Allocation Law on heterogeneous blocks ----
    n_blocks = 12
    factors = np.geomspace(0.2, 4.0, n_blocks)
    chi2 = np.array([exact_chi2_gaussian_t(0.0, 1.0, float(f)) for f in factors])
    c_work = 5.0
    k_law = np.asarray(sqrt_allocation(jnp.asarray(chi2), c_work), dtype=int)
    budget = int(np.sum(k_law))

    k_uniform = np.full(n_blocks, budget // n_blocks, dtype=int)
    k_uniform[: budget - k_uniform.sum()] += 1

    k_opt = np.ones(n_blocks, dtype=int)
    remaining = budget - n_blocks
    for _ in range(remaining):
        marginal = (1.0 + chi2) / (k_opt * (k_opt + 1.0))
        k_opt[int(np.argmax(marginal))] += 1

    def predicted_var(kk: np.ndarray) -> float:
        return float(np.sum((1.0 + chi2) / kk))

    v_law, v_uni, v_opt = predicted_var(k_law), predicted_var(k_uniform), predicted_var(k_opt)
    add(
        "S4 Square-Root Allocation Law",
        "held_out",
        (v_law <= 1.02 * v_opt) and (v_law < 0.85 * v_uni),
        f"budget={budget} V_law={v_law:.3f} V_opt={v_opt:.3f} V_uniform={v_uni:.3f}",
    )


def suite_sampler_a() -> None:
    """End-to-end interweaved pullback Gibbs (HMC on phi + block SIR on x)."""
    model = HierGaussian.build(8, seed=15)
    phi0 = jnp.asarray([float(model.mean[0])])
    x0 = jnp.asarray(model.block_mean(float(model.mean[0])))
    eps0 = build_ilt(model.x_log_prob_given_phi(phi0), x0, n_newton=1).inverse(x0)

    out = sampler_a(
        jax.random.PRNGKey(1),
        phi0,
        eps0,
        model.joint_log_prob,
        model.x_log_prob_given_phi,
        model.block_targets,
        x0,
        n_candidates=16,
        n_newton=1,
        n_sweeps=1000,
        n_leapfrog=6,
        hmc_step=0.08,
    )
    phi_trace = np.asarray(out["phi"]).ravel()[100:]
    exact_mean = float(model.mean[0])
    exact_sd = math.sqrt(float(model.cov[0, 0]))
    mean_err = abs(float(np.mean(phi_trace)) - exact_mean)
    ess = min_ess(phi_trace[:, None])
    z = mean_err / (exact_sd / math.sqrt(ess))
    sd_ratio = float(np.std(phi_trace, ddof=1)) / exact_sd
    ref = model.exact_phi_draws(jax.random.PRNGKey(2), 2000)
    swd = sliced_wasserstein_distance(phi_trace[:, None], ref[:, None])
    finite = bool(np.all(np.isfinite(phi_trace)) and np.all(np.isfinite(np.asarray(out["ess"]))))
    add(
        "S6 Sampler A phi marginal",
        "held_out",
        finite and mean_err <= 0.2 and z <= 4.0 and 0.75 <= sd_ratio <= 1.3 and swd <= 0.4,
        f"mean_err={mean_err:.3f} (z={z:.2f}, ESS={ess:.0f}/{len(phi_trace)}) sd_ratio={sd_ratio:.3f} swd={swd:.3f}",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_experiment() -> dict[str, float | bool]:
    CHECKS.clear()
    suite_wall_chart()
    suite_newton()
    suite_ilt()
    suite_frozen()
    suite_sir()
    suite_sampler_a()

    for c in CHECKS:
        print(f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}")

    hi = [c for c in CHECKS if c.suite == "held_in"]
    ho = [c for c in CHECKS if c.suite == "held_out"]
    hi_score = sum(c.passed for c in hi) / max(len(hi), 1)
    ho_score = sum(c.passed for c in ho) / max(len(ho), 1)
    gate = all(c.passed for c in CHECKS)
    summary = f"{sum(c.passed for c in CHECKS)}/{len(CHECKS)} checks pass"
    print(f"SUMMARY: {summary} | held_in_score={hi_score:.3f} held_out_score={ho_score:.3f} gate={'PASS' if gate else 'FAIL'}")
    return {"held_in": float(hi_score), "held_out": float(ho_score), "gate_pass": bool(gate), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 117_ilt_block_csir")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        gate_pass = bool(res["gate_pass"] and wall <= MAX_WALL_SEC)
        if not args.no_log:
            status = args.status if gate_pass else "gate_fail"
            notes = f"{args.notes} | {res['summary']}".strip(" |")
            log_result(status, float(res["held_in"]), float(res["held_out"]), gate_pass, wall, notes)
        print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] wall={wall:.2f}s")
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
