"""[MUTABLE] Matrix-controlled stochastic localization with exact path weights.

Paradigm
--------
Tempered stochastic localization implemented as annealed SMC on the bridge path

    gamma_beta(x) ∝ q0(x)^(1-beta) * pi(x)^beta ,

where the observation-covariance schedule ``C_beta`` is matrix valued and
adapted from the pilot particle ensemble / target curvature:

    C_beta = inv((1-beta) P0 + beta P1),   P0 = Cov(q0)^-1,  P1 = E_q0[Sigma_loc^-1].

Early temperatures therefore take cheap, large steps along the multimodal /
high-variance eigen-directions (inter-mode barriers are cheap to cross), while
late temperatures take small, well-conditioned steps in the orthogonal
directions.  ``q0`` is a Laplace mixture fitted to a low-discrepancy pilot
ensemble, so the chain starts already localised near every dominant mode.

Exactness
---------
Every kernel is a Metropolis-corrected preconditioned Langevin move, invariant
for ``gamma_beta``, combined with the exact discrete-time Girsanov /
Radon-Nikodym (Jarzynski) incremental weight

    delta_k = (beta_k - beta_{k-1}) * (log pi(x) - log q0(x)) .

Resampling is driven only by an ESS criterion, so the accumulated evidence
estimator ``log Z = sum_k log mean_i exp(delta_k,i)`` stays unbiased.  The
returned particle set is equally weighted; all path mass lives in ``log Z``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm as _std_norm
from scipy.stats import qmc

from shared.gates import CountedTarget

# ---------------------------------------------------------------------------
# Configuration (generic; no target-specific values)
# ---------------------------------------------------------------------------
PRIOR_STD = 3.0
N_STARTS = 16  # low-discrepancy pilot starts
PILOT_ITERS = 90
PILOT_ETA0 = 0.6  # normalised-gradient trust radius, start
PILOT_ETA1 = 0.02  # ... and end
PILOT_POLISH = 8
DEDUP_TOL = 0.35
MAX_MODES = 16
MIN_MODE_MASS = 1e-3
PRIOR_MIX = 0.2  # mass of the heavy-tailed defensive part of the proposal
T_DF = 3.0  # degrees of freedom of the defensive Student-t components
N_TEMPS = 10
FINAL_STEPS = 4  # extra beta=1 sweeps for final mixing
SMC_ESS_THRESHOLD = 0.5
BETA_POWER = 2.0  # denser temperature spacing near beta=1
STEP_SIZE = 1.0
MAX_DRIFT = 1.5  # trust-region cap on the whitened Langevin drift
HESS_STEP = 1e-3
JITTER = 1e-10
LOG2PI = float(np.log(2.0 * np.pi))

# Compiled-kernel cache: JIT compilation dominates wall time in x64, and the
# same target function / shape is used repeatedly (e.g. the analytical Gaussian
# check runs several times).  Kernels are keyed by the identity of the target's
# log-density, so a cached kernel always computes exactly the same function.
_JIT_CACHE: dict[tuple, object] = {}


def _target_id(counted_target) -> int:
    target = getattr(counted_target, "target", counted_target)
    return id(getattr(target, "log_prob", target))


def _jit_for(key: tuple, build):
    fn = _JIT_CACHE.get(key)
    if fn is None:
        fn = jax.jit(build())
        _JIT_CACHE[key] = fn
    return fn


def _charge(counted_target, n_evals: int) -> None:
    """Account reused-kernel evaluations against the caller's metered target."""
    record = getattr(counted_target, "_record_eval", None)
    if record is not None:
        record(int(n_evals))


# ---------------------------------------------------------------------------
# Gaussian-mixture helpers (device side)
# ---------------------------------------------------------------------------
def _mixture_terms(diff, quad, log_det, log_mass, dfs, dim):
    """Per-component log densities; ``dfs <= 0`` marks a Gaussian component."""
    gauss = log_mass[None, :] - 0.5 * (quad + log_det[None, :] + dim * LOG2PI)
    nu = jnp.where(dfs > 0.0, dfs, 1.0)[None, :]
    t_const = (
        jax.scipy.special.gammaln(0.5 * (nu + dim))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * dim * jnp.log(nu * jnp.pi)
        - 0.5 * log_det[None, :]
    )
    tdist = log_mass[None, :] + t_const - 0.5 * (nu + dim) * jnp.log1p(quad / nu)
    return jnp.where(dfs[None, :] > 0.0, tdist, gauss), nu


def _mixture_logpdf_grad(x, means, precs, log_det, log_mass, dfs, dim):
    """Return ``(log q(x), grad log q(x))`` for an (n, dim) batch."""
    diff = x[:, None, :] - means[None, :, :]
    quad = jnp.einsum("nki,kij,nkj->nk", diff, precs, diff)
    terms, nu = _mixture_terms(diff, quad, log_det, log_mass, dfs, dim)
    lse = jax.scipy.special.logsumexp(terms, axis=1)
    resp = jnp.exp(terms - lse[:, None])
    # Gaussian: coefficient 1.  Student-t: (nu+d)/nu / (1 + q/nu).
    coef = jnp.where(dfs[None, :] > 0.0, ((nu + dim) / nu) / (1.0 + quad / nu), 1.0)
    grad = -jnp.einsum("nk,nki,kij->nj", resp * coef, diff, precs)
    return lse, grad


def _mixture_logpdf(x, means, precs, log_det, log_mass, dfs, dim):
    """Return ``log q(x)`` for an (n, dim) batch."""
    diff = x[:, None, :] - means[None, :, :]
    quad = jnp.einsum("nki,kij,nkj->nk", diff, precs, diff)
    terms, _ = _mixture_terms(diff, quad, log_det, log_mass, dfs, dim)
    return jax.scipy.special.logsumexp(terms, axis=1)


def _systematic_resample(log_w, key):
    n = log_w.shape[0]
    w = jnp.exp(log_w - jax.scipy.special.logsumexp(log_w))
    cdf = jnp.cumsum(w)
    cdf = cdf / cdf[-1]
    u = (jnp.arange(n, dtype=jnp.float64) + jax.random.uniform(key, (), dtype=jnp.float64)) / n
    idx = jnp.searchsorted(cdf, u)
    return jnp.clip(idx, 0, n - 1)


# ---------------------------------------------------------------------------
# Pilot: low-discrepancy mode search + Laplace (curvature) fits
# ---------------------------------------------------------------------------
def _pilot_starts(dim: int, n: int, seed: int) -> np.ndarray:
    """Low-discrepancy starts pushed through the prior marginal."""
    m = 1 << int(np.ceil(np.log2(max(n, 2))))
    sob = qmc.Sobol(d=dim, scramble=True, seed=int(seed) % (2**31 - 1)).random(m)[:n]
    return PRIOR_STD * _std_norm.ppf(np.clip(sob, 1e-4, 1 - 1e-4))


def _dedup(points: np.ndarray, tol: float) -> list[int]:
    keep: list[int] = []
    for i, p in enumerate(points):
        if not np.all(np.isfinite(p)):
            continue
        if all(np.linalg.norm(p - points[j]) >= tol for j in keep):
            keep.append(i)
    return keep


def _fit_laplace(counted_target: CountedTarget, dim: int, seed: int):
    """Single-kernel pilot: normalised-gradient ascent, values and curvature."""
    starts = jnp.asarray(_pilot_starts(dim, N_STARTS, seed), dtype=jnp.float64)
    etas = jnp.asarray(
        np.concatenate([
            np.linspace(PILOT_ETA0, PILOT_ETA1, PILOT_ITERS),
            np.full(PILOT_POLISH, PILOT_ETA1),
        ]),
        dtype=jnp.float64,
    )
    eye = jnp.asarray(np.eye(dim), dtype=jnp.float64)

    def run(x0):
        def body(carry, eta):
            x, _ = carry
            val, grad = jax.vmap(counted_target.value_and_grad)(x)
            gnorm = jnp.linalg.norm(grad, axis=1, keepdims=True) + 1e-12
            x = x + eta * grad / gnorm
            return (x, val), None

        (end, _), _ = jax.lax.scan(body, (x0, jnp.zeros(x0.shape[0])), etas)
        mode_lp, _ = jax.vmap(counted_target.value_and_grad)(end)

        plus = end[:, None, :] + HESS_STEP * eye[None, :, :]
        minus = end[:, None, :] - HESS_STEP * eye[None, :, :]
        probes = jnp.concatenate([plus, minus], axis=1).reshape(-1, dim)
        _, probe_grad = jax.vmap(counted_target.value_and_grad)(probes)
        probe_grad = probe_grad.reshape(end.shape[0], 2, dim, dim)
        hess = (probe_grad[:, 0] - probe_grad[:, 1]) / (2.0 * HESS_STEP)
        return end, mode_lp, 0.5 * (hess + jnp.swapaxes(hess, 1, 2))

    key = ("pilot", dim, _target_id(counted_target))
    reused = key in _JIT_CACHE
    run_jit = _jit_for(key, lambda: run)
    if reused:
        _charge(counted_target, N_STARTS * (PILOT_ITERS + PILOT_POLISH + 3) + 2 * dim * N_STARTS)
    ends, mode_lp, hess = run_jit(starts)
    ends = np.asarray(ends, dtype=np.float64)
    mode_lp = np.asarray(mode_lp, dtype=np.float64)
    hess = np.asarray(hess, dtype=np.float64)

    keep = _dedup(ends, DEDUP_TOL) or [0]
    modes = ends[keep]
    mode_lp = mode_lp[keep]
    hess = hess[keep]

    n_modes = modes.shape[0]
    covs = np.zeros((n_modes, dim, dim), dtype=np.float64)
    log_det = np.zeros(n_modes, dtype=np.float64)
    for k in range(n_modes):
        neg_h = -hess[k]
        vals, vecs = np.linalg.eigh(0.5 * (neg_h + neg_h.T))
        vmax = float(vals.max())
        if not np.isfinite(vmax) or vmax <= 1e-6:
            vals, vecs, vmax = np.ones(dim), np.eye(dim), 1.0
        vals = np.clip(vals, max(1e-3 * vmax, JITTER), None)
        cov = (vecs * (1.0 / vals)[None, :]) @ vecs.T
        cov = 0.5 * (cov + cov.T)
        sign, ld = np.linalg.slogdet(cov)
        if not np.isfinite(ld) or sign <= 0:
            cov, ld = np.eye(dim), 0.0
        covs[k] = cov
        log_det[k] = ld

    # Laplace component mass: pi(m) * sqrt(det(2 pi Sigma)).
    log_mass = mode_lp + 0.5 * dim * LOG2PI + 0.5 * log_det
    log_mass = log_mass - logsumexp(log_mass)
    mass = np.exp(log_mass)

    order = np.argsort(-mass)[:MAX_MODES]
    order = np.array([k for k in order if mass[k] >= MIN_MODE_MASS] or [int(order[0])])
    log_mass = log_mass[order] - logsumexp(log_mass[order])
    return modes[order], covs[order], log_mass


def _scale_precisions(covs, scales):
    """Per-scale precision matrices and log-determinants."""
    scaled = covs * scales[:, None, None]
    precs = np.linalg.inv(scaled)
    sign, log_det = np.linalg.slogdet(scaled)
    return precs, log_det


def _build_proposal(means, covs, log_mass, dim):
    """Defensive mixture: Laplace components + heavy-tailed scale ladder.

    The flat prior share guarantees full support, so the proposal cannot miss a
    tail or a mode the pilot failed to localise.  The defensive part uses
    Student-t components (a scale ladder around the ensemble spread), which
    keeps the weights bounded for heavy-tailed targets far better than a
    Gaussian component can.
    """
    w = np.exp(log_mass)
    centre = w @ means
    dev = means - centre
    spread = np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, dev, dev)
    spread = 0.5 * (spread + spread.T)
    eye = np.eye(dim)

    ladder = (PRIOR_STD**2) * np.array([0.167, 0.467, 2.0, 8.0])
    share = PRIOR_MIX * np.array([0.30, 0.30, 0.25, 0.15])
    k = len(ladder)
    m = np.concatenate([means] + [np.zeros((1, dim))] * k, axis=0)
    c = np.concatenate([covs] + [s2 * eye[None, :, :] for s2 in ladder], axis=0)
    lm = np.concatenate([np.log1p(-PRIOR_MIX) + log_mass, np.log(share)])
    dfs = np.concatenate([np.zeros(len(means)), np.full(k, T_DF)])
    return m, c, lm - logsumexp(lm), dfs


# ---------------------------------------------------------------------------
# Matrix-valued observation-covariance schedule C_beta
# ---------------------------------------------------------------------------
def _covariance_schedule(betas, means, covs, log_mass):
    """C_beta = inv((1-beta) P0 + beta P1): a matrix bridge preconditioner."""
    dim = covs.shape[1]
    w = np.exp(log_mass)
    precs = np.linalg.inv(covs)
    p1 = np.einsum("k,kij->ij", w, precs)
    centre = w @ means
    dev = means - centre
    c0 = np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, dev, dev)
    c0 = c0 + 1e-6 * np.eye(dim) * np.trace(c0) / dim
    p0 = np.linalg.inv(c0)
    chols, invchols = [], []
    for beta in betas:
        cov = np.linalg.inv((1.0 - beta) * p0 + beta * p1)
        cov = 0.5 * (cov + cov.T) * (STEP_SIZE**2)
        vals, vecs = np.linalg.eigh(cov)
        cov = (vecs * np.clip(vals, 1e-8, None)[None, :]) @ vecs.T
        chol = np.linalg.cholesky(cov)
        chols.append(chol)
        invchols.append(np.linalg.inv(chol))
    return np.asarray(chols), np.asarray(invchols)


# ---------------------------------------------------------------------------
# Tempered SMC core
# ---------------------------------------------------------------------------
def sample_and_weight(
    counted_target: CountedTarget,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run matrix-controlled tempered SMC; return ``(particles, log_w, log_z)``."""
    key = jax.random.PRNGKey(seed)
    _, k_smc = jax.random.split(key)

    # 1. Localised proposal: Laplace mixture fitted to the pilot ensemble.
    means_np, covs_np, log_mass_np = _fit_laplace(counted_target, dim, seed)
    means_np, covs_np, log_mass_np, dfs_np = _build_proposal(
        means_np, covs_np, log_mass_np, dim
    )

    precs_np = np.linalg.inv(covs_np)
    _, log_det_np = np.linalg.slogdet(covs_np)
    chols_np = np.linalg.cholesky(covs_np)

    # 2. Temperature grid (+ extra beta=1 sweeps) and matrix preconditioners.
    ramp = np.linspace(0.0, 1.0, N_TEMPS + 1)[1:]
    betas = np.concatenate([1.0 - (1.0 - ramp) ** BETA_POWER, np.ones(FINAL_STEPS)])
    betas_prev = np.concatenate([[0.0], betas[:-1]])
    chols_t, invchols_t = _covariance_schedule(betas, means_np, covs_np, log_mass_np)
    alphas = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(len(betas))])

    def run(means_a, precs_a, log_det_a, log_mass_a, chol_cov_a, dfs_a, bp, b, chols_a,
            invchols_a, alphas_a, key):
        args = (means_a, precs_a, log_det_a, log_mass_a, dfs_a, dim)

        def prop_mean(x, g, cov, invchol, alpha):
            # alpha=1 -> MALA drift (trust-region capped), alpha=0 -> random walk
            d = 0.5 * alpha * jnp.einsum("ij,nj->ni", cov, g)
            zn = jnp.sqrt(
                jnp.sum(jnp.einsum("ij,nj->ni", invchol, d) ** 2, axis=1, keepdims=True)
                + 1e-24
            )
            return x + d * jnp.minimum(1.0, MAX_DRIFT / zn)

        def kernel(x, lp_t, g_t, lp_q, g_q, beta, chol, invchol, alpha, key):
            cov = chol @ chol.T
            grad_b = (1.0 - beta) * g_q + beta * g_t
            mean_f = prop_mean(x, grad_b, cov, invchol, alpha)
            xi = jax.random.normal(key, x.shape, dtype=jnp.float64)
            x_prop = mean_f + jnp.einsum("ij,nj->ni", chol, xi)

            lp_q_p, g_q_p = _mixture_logpdf_grad(x_prop, *args)
            lp_t_p, g_t_p = jax.vmap(counted_target.value_and_grad)(x_prop)
            grad_b_p = (1.0 - beta) * g_q_p + beta * g_t_p
            mean_r = prop_mean(x_prop, grad_b_p, cov, invchol, alpha)

            df = jnp.einsum("ij,nj->ni", invchol, x_prop - mean_f)
            dr = jnp.einsum("ij,nj->ni", invchol, x - mean_r)
            log_acc = (
                ((1.0 - beta) * lp_q_p + beta * lp_t_p)
                - ((1.0 - beta) * lp_q + beta * lp_t)
                - 0.5 * (jnp.sum(df**2, axis=1) - jnp.sum(dr**2, axis=1))
            )
            k_acc, _ = jax.random.split(key)
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(x_prop), axis=1)
            accept = valid & (
                jnp.log(jax.random.uniform(k_acc, (x.shape[0],), dtype=jnp.float64))
                < log_acc
            )
            return (
                jnp.where(accept[:, None], x_prop, x),
                jnp.where(accept, lp_t_p, lp_t),
                jnp.where(accept[:, None], g_t_p, g_t),
                jnp.where(accept, lp_q_p, lp_q),
                jnp.where(accept[:, None], g_q_p, g_q),
            )

        k_init, k_smc = jax.random.split(key)
        k_comp, k_noise = jax.random.split(k_init)
        k_chi, k_z = jax.random.split(k_noise)
        comp = jax.random.categorical(k_comp, log_mass_a, shape=(n_particles,))
        nu = dfs_a[comp]
        chi2 = jnp.sum(
            jax.random.normal(k_chi, (n_particles, int(T_DF)), dtype=jnp.float64) ** 2,
            axis=1,
        )
        scale = jnp.where(
            nu > 0.0, jnp.sqrt(jnp.maximum(nu, 1e-6) / jnp.maximum(chi2, 1e-12)), 1.0
        )
        noise = jax.random.normal(k_z, (n_particles, dim), dtype=jnp.float64)
        x = means_a[comp] + jnp.einsum("ni,nij->nj", noise, chol_cov_a[comp]) * scale[:, None]
        lp_t, g_t = jax.vmap(counted_target.value_and_grad)(x)
        lp_q, g_q = _mixture_logpdf_grad(x, *args)

        def body(carry, inputs):
            x, lp_t, g_t, lp_q, g_q, log_w, log_z, key = carry
            beta_prev, beta, chol, invchol, alpha = inputs
            lp_q = _mixture_logpdf(x, *args)
            log_w = log_w + (beta - beta_prev) * (lp_t - lp_q)

            # Adaptive resampling (ESS criterion); preserves unbiased log Z.
            lse = jax.scipy.special.logsumexp(log_w)
            w = jnp.exp(log_w - lse)
            ess = 1.0 / jnp.sum(w**2)
            do = ess < SMC_ESS_THRESHOLD * n_particles
            k_re, k_mh = jax.random.split(key)
            idx = _systematic_resample(log_w, k_re)
            log_z = log_z + jnp.where(do, lse - jnp.log(float(n_particles)), 0.0)
            x = jnp.where(do, x[idx], x)
            lp_t = jnp.where(do, lp_t[idx], lp_t)
            g_t = jnp.where(do, g_t[idx], g_t)
            lp_q = jnp.where(do, lp_q[idx], lp_q)
            g_q = jnp.where(do, g_q[idx], g_q)
            log_w = jnp.where(do, 0.0, log_w)

            x, lp_t, g_t, lp_q, g_q = kernel(
                x, lp_t, g_t, lp_q, g_q, beta, chol, invchol, alpha, k_mh
            )
            return (x, lp_t, g_t, lp_q, g_q, log_w, log_z, k_re), None

        (x, _, _, _, _, log_w, log_z, _), _ = jax.lax.scan(
            body,
            (x, lp_t, g_t, lp_q, g_q, jnp.zeros(n_particles), jnp.float64(0.0), k_smc),
            (bp, b, chols_a, invchols_a, alphas_a),
            length=betas.shape[0],
        )
        return x, log_w, log_z

    means = jnp.asarray(means_np)
    precs = jnp.asarray(precs_np)
    log_det = jnp.asarray(log_det_np)
    log_mass = jnp.asarray(log_mass_np)

    smc_key = ("smc", dim, n_particles, _target_id(counted_target))
    reused = smc_key in _JIT_CACHE
    run_jit = _jit_for(smc_key, lambda: run)
    if reused:
        _charge(counted_target, n_particles * (1 + len(betas)))
    particles, log_w, log_z = run_jit(
        means, precs, log_det, log_mass, jnp.asarray(chols_np), jnp.asarray(dfs_np),
        jnp.asarray(betas_prev), jnp.asarray(betas),
        jnp.asarray(chols_t), jnp.asarray(invchols_t), jnp.asarray(alphas), k_smc,
    )
    particles = np.asarray(particles, dtype=np.float64)
    log_w = np.asarray(log_w, dtype=np.float64)

    # 3. Re-weight over the whole path and return equally weighted particles.
    log_z = float(log_z) + float(logsumexp(log_w) - np.log(n_particles))
    w = np.exp(log_w - logsumexp(log_w))
    rng = np.random.default_rng((int(seed) * 2654435761 + 12345) % (2**31 - 1))
    cdf = np.cumsum(w)
    u = (np.arange(n_particles) + rng.random()) / n_particles
    idx = np.clip(np.searchsorted(cdf / cdf[-1], u), 0, n_particles - 1)
    return particles[idx], np.zeros(n_particles, dtype=np.float64), log_z
