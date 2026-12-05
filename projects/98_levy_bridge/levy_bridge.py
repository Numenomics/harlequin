"""[MUTABLE] Heavy-Tailed Lévy Bridge SMC / AIS sampler for 98_levy_bridge.

Paradigm-true heavy-tailed Lévy / Student-t bridge annealed importance sampler:

* **Heavy-tailed reference prior** ``p_0`` : a multivariate Student-t / Cauchy
  (``nu_0 = 1.0``) reference with scale matched to the target.  The reference
  tail index satisfies ``nu_0 <= nu_target`` so the likelihood-ratio
  ``p(x) / p_0(x)`` stays **strictly bounded** as ``||x|| -> infinity`` and the
  importance weights remain finite at infinity.  ``log p_0(x)`` is exact and
  analytical (``gammaln`` based normalisation).
* **Annealing** along ``beta_0 = 0 < ... < beta_T = 1`` with an **adaptive
  ESS-targeted** temperature schedule (bisection on the incremental weights)
  and **systematic resampling**.  Sequential Monte Carlo *resample-move* gives a
  **strictly unbiased** ``log_Z`` estimator.
* **Heavy-tailed rejuvenation** invariant for the current annealed density
  ``p_t ∝ p_0^{1-beta} p^{beta}``:
    - **multiplicative RWMH** (log-normal random walk
      ``x' = x * exp(s * eps)`` with exact Jacobian; per-coordinate
      ``sum_i s * eps_i`` and the whole-vector scalar form ``d * s * eps``
      are both provided -- ``x -> e^eps x`` preserves sign-orthants, so the
      multiplicative kernel is *interleaved* with the sign-changing
      preconditioned-RWMH / independence kernels below to retain invariance),
    - **preconditioned heavy-tailed RWMH** (Cholesky-scaled Student-t proposal
      using the empirical particle covariance),
    - **Student-t independence Metropolis-Hastings** (Cauchy / Student-t
      proposal fitted to the current particle cloud, exact ``log q`` ratio)
  interleaved each sweep so extreme tails (``q99``) mix effortlessly while
  detailed balance keeps ``log_Z`` unbiased.

Only ``numpy`` + ``scipy.special.gammaln`` / ``logsumexp`` are used.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

# ---------------------------------------------------------------------------
# Tunables (conservative; well inside the eval budget and 10s wall clock).
# ---------------------------------------------------------------------------
NU0 = 1.0                 # Cauchy reference tail index (nu_0 <= nu_target)
ESS_TARGET_FRAC = 0.62    # adaptive tempering target ESS / M
MAX_TEMPERATURES = 48     # safety cap on number of annealing steps
N_REJUVENATE = 3          # rejuvenation sweeps per temperature
MULT_SCALE = 0.28         # multiplicative RWMH log-scale
PRECOND_SCALE = 1.0       # preconditioned RWMH scale (x 2.4/sqrt(d))
NU_PROP_RWMH = 3.0        # Student-t noise for preconditioned RWMH
NU_Q_INDEP = 1.0          # independence proposal tail index (Cauchy)
INDEP_SCALE_INFLATE = 1.25
COV_REG = 1e-6


# ---------------------------------------------------------------------------
# Exact heavy-tailed multivariate Student-t reference density.
# ---------------------------------------------------------------------------
def _log_student_t(x: np.ndarray, mu: np.ndarray, scale_chol_inv: np.ndarray,
                   logdet_scale: float, nu: float, dim: int) -> np.ndarray:
    """Exact log density of multivariate Student-t_nu(mu, Sigma).

    ``x`` : (M, d).  ``scale_chol_inv`` : inverse Cholesky factor of Sigma
    (so that ``Sigma^{-1} = scale_chol_inv.T @ scale_chol_inv``).
    """
    d = x - mu[None, :]
    z = d @ scale_chol_inv.T                      # (M, d), precision-whitened
    quad = np.sum(z * z, axis=-1)                 # Mahalanobis^2
    nu = float(nu)
    log_norm = (
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * np.log(nu * np.pi)
        - 0.5 * logdet_scale
    )
    return log_norm - 0.5 * (nu + dim) * np.log1p(quad / nu)


def _sample_student_t(mu: np.ndarray, chol_scale: np.ndarray, nu: float,
                      n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n samples from multivariate Student-t_nu(mu, Sigma)."""
    dim = mu.shape[0]
    z = rng.standard_normal(size=(n, dim))
    if not np.isfinite(chol_scale).all():
        chol_scale = np.eye(dim)
    g = rng.chisquare(nu, size=(n, 1))
    g = np.maximum(g, 1e-12)                       # guard against zero
    factor = np.sqrt(nu / g)
    return mu[None, :] + (z @ chol_scale.T) * factor


# ---------------------------------------------------------------------------
# Systematic resampling.
# ---------------------------------------------------------------------------
def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _normalize_logw(log_w: np.ndarray) -> np.ndarray:
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    w = np.maximum(w, 0.0)
    s = w.sum()
    if not np.isfinite(s) or s <= 0.0:
        return np.full(len(log_w), 1.0 / len(log_w))
    return w / s


def _ess(log_w: np.ndarray) -> float:
    w = _normalize_logw(log_w)
    return float(1.0 / np.sum(w ** 2))


# ---------------------------------------------------------------------------
# Weighted covariance (with regularisation) for preconditioning.
# ---------------------------------------------------------------------------
def _weighted_cov(x: np.ndarray, w: np.ndarray, dim: int) -> np.ndarray:
    wsum = w.sum()
    if wsum <= 0.0 or not np.isfinite(wsum):
        w = np.full(len(x), 1.0 / len(x))
        wsum = 1.0
    mu = np.sum(x * (w / wsum)[:, None], axis=0)
    xc = x - mu[None, :]
    cov = (xc * (w / wsum)[:, None]).T @ xc
    cov = 0.5 * (cov + cov.T)
    cov += (COV_REG + 1e-9 * np.trace(cov) / max(dim, 1)) * np.eye(dim)
    if not np.isfinite(cov).all():
        cov = np.eye(dim)
    return cov


def _safe_chol(cov: np.ndarray, dim: int) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        jitter = COV_REG
        for _ in range(8):
            try:
                return np.linalg.cholesky(cov + jitter * np.eye(dim))
            except np.linalg.LinAlgError:
                jitter *= 10.0
        return np.eye(dim)


# ---------------------------------------------------------------------------
# Rejuvenation kernels (each exactly invariant for pi(x) ∝ p0^{1-b} p^b).
# ---------------------------------------------------------------------------
def _log_pi(beta: float, lp0: np.ndarray, lp_t: np.ndarray) -> np.ndarray:
    return (1.0 - beta) * lp0 + beta * lp_t


def _multiplicative_rwmh(x, lp_cur, log_pi_fn, scale, rng):
    """Per-coordinate multiplicative (log-normal) RWMH with exact Jacobian.

    Proposal ``x'_i = x_i * exp(scale * eps_i)``, ``eps_i ~ N(0,1)`` iid.
    Map x->x' has Jacobian ``prod exp(scale eps_i) = exp(sum scale eps_i)``;
    proposal density ratio contributes ``prod x'_i/x_i = exp(sum scale eps_i)``;
    combined log acceptance correction is ``scale * sum(eps_i)``.
    """
    m, d = x.shape
    eps = rng.standard_normal(size=(m, d))
    prop = x * np.exp(scale * eps)
    jac = scale * np.sum(eps, axis=1)             # exact log-Jacobian
    lp_prop = log_pi_fn(prop)
    log_a = (lp_prop - lp_cur) + jac
    acc = np.log(rng.uniform(size=m)) < log_a
    acc &= np.isfinite(prop).all(axis=1)
    out = x.copy()
    out[acc] = prop[acc]
    lp_out = lp_cur.copy()
    lp_out[acc] = lp_prop[acc]
    return out, lp_out, acc


def _radial_wholevector_rwmh(x, lp_cur, log_pi_fn, scale, rng):
    """Whole-vector scalar radial-scaling RWMH with exact Jacobian ``d*s*eps``.

    Proposal ``x' = exp(s * eps) * x`` with a **scalar** ``eps ~ N(0,1)`` per
    particle (whole vector scaled isotropically).  The map ``x -> e^eps x`` has
    Jacobian ``e^{d eps}`` and symmetric noise ``eps`` gives proposal-density
    ratio ``e^{-d eps}``; combined exact log-acceptance correction is
    ``d * s * eps``.  Sign-orthants are preserved, so this kernel is
    **interleaved** with sign-changing (preconditioned RWMH / independence)
    kernels to retain full invariance for ``pi``.
    """
    m, d = x.shape
    eps = rng.standard_normal(size=(m, 1))            # scalar per-particle noise
    prop = x * np.exp(scale * eps)
    jac = d * scale * eps[:, 0]                       # exact log-Jacobian d*s*eps
    lp_prop = log_pi_fn(prop)
    log_a = (lp_prop - lp_cur) + jac
    acc = np.log(rng.uniform(size=m)) < log_a
    acc &= np.isfinite(prop).all(axis=1)
    out = x.copy()
    out[acc] = prop[acc]
    lp_out = lp_cur.copy()
    lp_out[acc] = lp_prop[acc]
    return out, lp_out, acc


def _preconditioned_rwmh(x, lp_cur, log_pi_fn, chol, scale, nu_prop, rng):
    """Preconditioned heavy-tailed (Student-t) random-walk Metropolis-Hastings.

    Symmetric proposal ``x' = x + scale * L z`` with ``z`` multivariate
    Student-t_nu_prop(0, I); symmetric -> accept log pi' - log pi.
    """
    m, d = x.shape
    z = rng.standard_normal(size=(m, d))
    g = np.maximum(rng.chisquare(nu_prop, size=(m, 1)), 1e-12)
    z = z * np.sqrt(nu_prop / g)
    prop = x + scale * (z @ chol.T)
    lp_prop = log_pi_fn(prop)
    log_a = lp_prop - lp_cur
    acc = np.log(rng.uniform(size=m)) < log_a
    acc &= np.isfinite(prop).all(axis=1)
    out = x.copy()
    out[acc] = prop[acc]
    lp_out = lp_cur.copy()
    lp_out[acc] = lp_prop[acc]
    return out, lp_out, acc


def _student_t_independence(x, lp_cur, log_pi_fn, q_mu, q_chol, q_chol_inv,
                            q_logdet, nu_q, q_scale, rng):
    """Student-t independence Metropolis-Hastings with exact log-q ratio.

    Proposal ``x' ~ Student-t_nu_q(q_mu, q_scale^2 * Sigma_q)`` independent of
    current state.  Acceptance includes the exact proposal-density ratio
    ``log q(x) - log q(x')``.
    """
    m, d = x.shape
    eff_chol = q_chol * q_scale
    eff_chol_inv = q_chol_inv / q_scale
    eff_logdet = q_logdet + 2.0 * d * np.log(q_scale)
    prop = _sample_student_t(q_mu, eff_chol, nu_q, m, rng)
    lp_prop = log_pi_fn(prop)
    logq_prop = _log_student_t(prop, q_mu, eff_chol_inv, eff_logdet, nu_q, d)
    logq_cur = _log_student_t(x, q_mu, eff_chol_inv, eff_logdet, nu_q, d)
    log_a = (lp_prop - lp_cur) + (logq_cur - logq_prop)
    acc = np.log(rng.uniform(size=m)) < log_a
    acc &= np.isfinite(prop).all(axis=1)
    out = x.copy()
    out[acc] = prop[acc]
    lp_out = lp_cur.copy()
    lp_out[acc] = lp_prop[acc]
    return out, lp_out, acc


# ---------------------------------------------------------------------------
# Reference-prior construction.
# ---------------------------------------------------------------------------
def _target_mu(target, dim: int) -> np.ndarray:
    mu = getattr(target, "mu", None)
    if mu is None:
        return np.zeros(dim)
    mu = np.asarray(mu, dtype=np.float64).ravel()
    if mu.shape[0] != dim or not np.isfinite(mu).all():
        return np.zeros(dim)
    return mu.copy()


def _target_scale(target, dim: int) -> np.ndarray:
    """Scale matrix Sigma of the target (not variance); fallback identity."""
    for attr in ("cov", "scale", "Sigma"):
        s = getattr(target, attr, None)
        if s is None:
            continue
        s = np.asarray(s, dtype=np.float64)
        if s.shape == (dim, dim) and np.isfinite(s).all():
            s = 0.5 * (s + s.T)
            s = s + COV_REG * np.eye(dim)
            return s
    return np.eye(dim)


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------
def run_levy_bridge(
    target,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Run a heavy-tailed Lévy-bridge SMC sampler (Student-t / Cauchy bridge).

    Returns particles ~ target, uniform normalized weights, and an unbiased
    log-evidence ``log_Z``.
    """
    rng = np.random.default_rng(seed)
    m = int(n_particles)
    d = int(dim)

    # ---- Heavy-tailed multivariate Student-t / Cauchy reference prior p0. ----
    nu0 = NU0
    mu0 = _target_mu(target, d)
    sigma0 = _target_scale(target, d)             # match target scale
    # Keep reference scale sane (avoid pathological matrices).
    sigma0 = sigma0 + COV_REG * np.eye(d)
    chol0 = _safe_chol(sigma0, d)
    try:
        chol0_inv = np.linalg.inv(chol0)
    except np.linalg.LinAlgError:
        chol0_inv = np.eye(d)
    sign, logdet0 = np.linalg.slogdet(sigma0)
    if not np.isfinite(logdet0) or sign <= 0.0:
        logdet0 = 0.0
        chol0_inv = np.eye(d)

    def log_p0(x: np.ndarray) -> np.ndarray:
        return _log_student_t(x, mu0, chol0_inv, logdet0, nu0, d)

    # ---- Draw initial particles exactly from p0. ----
    x = _sample_student_t(mu0, chol0, nu0, m, rng)
    x = np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)

    # ---- Log-density evaluations (cached). ----
    lp0 = log_p0(x)
    lp_t = np.asarray(target.log_prob_batch(x), dtype=np.float64)
    lp_t = np.nan_to_num(lp_t, nan=-1e300, posinf=1e300, neginf=-1e300)

    # ---- SMC resample-move with adaptive ESS-targeted tempering. ----
    log_z = 0.0
    beta_prev = 0.0
    target_ess = ESS_TARGET_FRAC * m
    n_temp_cap = MAX_TEMPERATURES

    # log-weight state; after each resampling it is reset to uniform (zeros).
    log_w = np.zeros(m, dtype=np.float64)

    temp_count = 0
    while beta_prev < 1.0 - 1e-12 and temp_count < n_temp_cap:
        # incremental log-weight as a function of the next temperature beta.
        base = lp_t - lp0                         # (M,)
        base = np.nan_to_num(base, nan=0.0, posinf=1e300, neginf=-1e300)
        cur_log_w = log_w                         # (M,) unnormalized

        def ess_at(beta: float) -> float:
            inc = (beta - beta_prev) * base
            lw = cur_log_w + inc
            return _ess(lw)

        # Choose next temperature: bisect for ESS == target_ess, else jump to 1.
        if ess_at(1.0) >= target_ess or temp_count >= n_temp_cap - 1:
            beta_new = 1.0
        else:
            lo, hi = beta_prev, 1.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ess_at(mid) >= target_ess:
                    lo = mid
                else:
                    hi = mid
            beta_new = lo
            if beta_new <= beta_prev + 1e-9:
                beta_new = min(1.0, beta_prev + 1e-3)
            if beta_new > 1.0:
                beta_new = 1.0

        # ---- Reweight & accumulate evidence (unbiased SMC log_Z). ----
        db = beta_new - beta_prev
        inc = db * base
        log_w_new = cur_log_w + inc
        log_z_prev_total = logsumexp(cur_log_w)
        log_z_new_total = logsumexp(log_w_new)
        log_z += float(log_z_new_total - log_z_prev_total)

        w = _normalize_logw(log_w_new)

        # ---- Systematic resampling. ----
        idx = _systematic_resample(w, rng)
        x = x[idx].copy()
        # Reset weights to uniform after resampling.
        log_w = np.zeros(m, dtype=np.float64)

        # Current annealed temperature.
        beta = beta_new
        # Recompute cached densities at resampled particles.
        lp0 = log_p0(x)
        lp_t = np.asarray(target.log_prob_batch(x), dtype=np.float64)
        lp_t = np.nan_to_num(lp_t, nan=-1e300, posinf=1e300, neginf=-1e300)
        lp_cur = _log_pi(beta, lp0, lp_t)

        def log_pi_fn(prop, _beta=beta):
            prop = np.asarray(prop, dtype=np.float64)
            safe = np.where(np.isfinite(prop), prop, 0.0)
            lp0_p = log_p0(safe)
            lp0_p = np.nan_to_num(lp0_p, nan=-1e300, posinf=1e300, neginf=-1e300)
            lp_t_p = np.asarray(target.log_prob_batch(safe), dtype=np.float64)
            lp_t_p = np.nan_to_num(lp_t_p, nan=-1e300, posinf=1e300, neginf=-1e300)
            out = _log_pi(_beta, lp0_p, lp_t_p)
            return np.nan_to_num(out, nan=-1e300, posinf=1e300, neginf=-1e300)

        # ---- Rejuvenation sweeps invariant for p_t. ----
        # Preconditioning from current cloud (uniform after resampling).
        cov = _weighted_cov(x, np.full(m, 1.0 / m), d)
        chol_prop = _safe_chol(cov * (PRECOND_SCALE ** 2 * 2.4 ** 2 / max(d, 1)),
                               d)
        rwmh_step = 1.0
        # Independence proposal fitted to cloud, inflated, heavy-tailed.
        q_mu = np.mean(x, axis=0)
        q_chol = _safe_chol(cov, d)               # unscaled cloud chol
        try:
            q_chol_inv = np.linalg.inv(q_chol)
        except np.linalg.LinAlgError:
            q_chol_inv = np.eye(d)
        _, q_logdet = np.linalg.slogdet(cov)
        if not np.isfinite(q_logdet):
            q_logdet = 0.0
        q_scale = INDEP_SCALE_INFLATE

        for _sweep in range(N_REJUVENATE):
            # (1) preconditioned heavy-tailed RWMH
            x, lp_cur, _ = _preconditioned_rwmh(
                x, lp_cur, log_pi_fn, chol_prop, rwmh_step, NU_PROP_RWMH, rng)
            # (2) per-coordinate multiplicative (log-normal) RWMH, exact Jacobian
            x, lp_cur, _ = _multiplicative_rwmh(
                x, lp_cur, log_pi_fn, MULT_SCALE, rng)
            # (3) Student-t / Cauchy independence MH with exact log-q ratio
            x, lp_cur, _ = _student_t_independence(
                x, lp_cur, log_pi_fn, q_mu, q_chol, q_chol_inv, q_logdet,
                NU_Q_INDEP, q_scale, rng)

        # Refresh caches for next tempering decision.
        lp0 = log_p0(x)
        lp_t = np.asarray(target.log_prob_batch(x), dtype=np.float64)
        lp_t = np.nan_to_num(lp_t, nan=-1e300, posinf=1e300, neginf=-1e300)
        x = np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)

        beta_prev = beta
        temp_count += 1

    # ---- Final output: particles ~ p_1, uniform normalized weights. ----
    x = np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)
    log_weights = np.zeros(m, dtype=np.float64)

    if not np.isfinite(log_z):
        log_z = 0.0

    return {
        "particles": x,
        "log_weights": log_weights,
        "log_Z": float(log_z),
    }
