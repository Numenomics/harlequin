"""Adversarial MCMC auditor: self-standardised Stein identities + active probes.

The auditor treats a candidate multi-chain sample as a *goodness-of-fit* problem.
Every statistic below is constructed so that, if the draws are distributed as the
target ``p``, it is approximately standard normal (or O(1) after a log transform)
*regardless of the target's dimension, scale or conditioning*.  That property is
what lets a single fixed calibration transfer across unseen targets.

Passive layer (each draw costs one ``value_and_grad`` call):

* ``z_stlog``   -- Stein identity with the bounded radial test function
                  ``phi(x) = x log(1 + (r/r_med)^2)`` (mass/tail balance).
* ``ksd_max``   -- multi-scale RBF kernel Stein discrepancy U-statistic z-score,
                  after robust per-coordinate IQR scaling.
* ``shell_max`` -- maximum over a grid of soft radial shells of the shell Stein
                  identity; a scan over shells localises support truncation.
* ``z_bnd``     -- two-sided bounded coordinate Stein identity (shifts/scale).
* ``z_scale``   -- divergence identity ``E[(x-mu).grad log p] = -dim``.
* ``z_mat``     -- the *matrix* Stein identity ``E[(x-mu) grad log p^T] = -I``
                  studentised entrywise and aggregated; catches anisotropic
                  shifts and covariance errors that scalar identities miss.
* ``z_meanchi`` -- Hotelling-style aggregate of coordinate mean-score tests.
* ``logp_skew``, ``diag_err`` -- log-density skew and scale-identity magnitude.
* ``bias_q``    -- interior-quantile radial mass consistency: the score field
                  predicts the local radial decay, so the observed density at an
                  interior quantile should match; truncation inflates the ratio.

Active layer: an adversarial mode hunt.  ``k``-means centres of the draws are
reflected about their own mean and extrapolated outward; short normalised
gradient-ascent probes are launched from those starts.  A probe that terminates
at high target log-density *far from every observed draw* is evidence of a
missing mode / unvisited high-density region.  The final statistic is
self-calibrated by the within-sample nearest-neighbour distance scale.

A fixed logistic map (fitted on the held-in split only) turns the dimensionless
statistics into ``p_broken``.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from shared.gates import CountedTarget

# Calibration fitted on the held-in split only (see results.tsv).
# Order: intercept, then _FEATURE_NAMES in order.
_WEIGHTS = np.array(
    [
        -3.27039,
        0.54331,
        0.68962,
        1.40009,
        0.26747,
        0.18254,
        0.49080,
        0.75088,
        -0.02042,
        0.23161,
        0.18400,
        0.58089,
        -0.06659,
        0.39198,
        -0.35278,
    ],
    dtype=np.float64,
)

_FEATURE_NAMES = [
    "stlog",
    "ksd",
    "shell",
    "bnd",
    "scale",
    "mat",
    "meanchi",
    "logp_skew",
    "diag_err",
    "bias60",
    "bias80",
    "scout_l",
    "scout_novel",
    "gap",
]

_MAX_POINTS_PER_CHAIN = 64
_N_SCOUT_K = (2, 3, 4, 5)
_SCOUT_STEPS = 9


def _zscore(terms: np.ndarray) -> float:
    terms = np.asarray(terms, dtype=np.float64)
    return float(terms.mean() / max(terms.std(ddof=1) / np.sqrt(len(terms)), 1e-12))


def _ksd_max(x: np.ndarray, scores: np.ndarray) -> float:
    """Multi-scale RBF KSD U-statistic z-score (inputs already IQR-scaled)."""
    m, dim = x.shape
    if m < 4:
        return 0.0
    diff = x[:, None, :] - x[None, :, :]
    sq = np.sum(diff * diff, axis=-1)
    triu = np.triu_indices(m, k=1)
    h2 = max(float(np.median(sq[triu])), 1e-8)
    s_dot_s = scores @ scores.T
    best = -np.inf
    for mult in (0.35, 0.5, 1.0, 2.0):
        hb = h2 * mult * mult
        k = np.exp(-sq / (2.0 * hb))
        s_x = np.einsum("id,ijd->ij", scores, diff) / hb
        s_y = np.einsum("jd,ijd->ij", scores, diff) / hb
        trace = dim / hb - sq / (hb * hb)
        u = k * (s_dot_s + s_x - s_y + trace)
        stat = float(u[triu].mean())
        h1 = (u.sum(axis=1) - np.diag(u)) / (m - 1)
        se = np.sqrt(max(4.0 * np.var(h1, ddof=1) / m, 1e-24))
        best = max(best, stat / se)
    return float(best)


def _kmeans(z: np.ndarray, k: int, seed: int = 0, iters: int = 10) -> np.ndarray:
    """Tiny deterministic k-means (k << m); returns centres."""
    m = len(z)
    k = min(k, m)
    rng = np.random.default_rng(seed)
    centres = z[rng.choice(m, size=k, replace=False)].copy()
    for _ in range(iters):
        d2 = np.sum((z[:, None, :] - centres[None, :, :]) ** 2, axis=-1)
        lab = d2.argmin(axis=1)
        for j in range(k):
            sel = lab == j
            if sel.any():
                centres[j] = z[sel].mean(axis=0)
    return centres


def _scout_features(
    x: np.ndarray,
    logp: np.ndarray,
    target: CountedTarget,
    med: np.ndarray,
    scale: np.ndarray,
    z: np.ndarray,
    dnn_ref: float,
    budget_left: int,
) -> tuple[float, float]:
    """Active adversarial mode hunt; returns (max standardised logp, novelty)."""
    m, dim = x.shape
    lpm = float(np.median(logp))
    lpsd = max(float(np.std(logp)), 1e-9)
    starts: list[np.ndarray] = []
    for k in _N_SCOUT_K:
        centres = _kmeans(z, k)
        cbar = centres.mean(axis=0)
        for c in centres:
            starts.append(2.0 * cbar - c)  # reflect through centre-of-centres
        starts.append(cbar)
    # deterministic dispersed directions
    rng = np.random.default_rng(1)
    tq = float(np.quantile(np.linalg.norm(z, axis=1), 0.9))
    for _ in range(2):
        u = rng.standard_normal(dim)
        u /= np.linalg.norm(u) + 1e-12
        starts.append(tq * u)
    max_scouts = max(1, budget_left // max(_SCOUT_STEPS, 1))
    starts = starts[:max_scouts]

    results: list[tuple[float, float]] = []
    for z0 in starts:
        zc = np.asarray(z0, dtype=np.float64).copy()
        lp = -np.inf
        ok = True
        for k in range(_SCOUT_STEPS):
            xc = med + scale * zc
            val, grad = target.value_and_grad(jnp.asarray(xc))
            lp = float(val)
            grad = np.asarray(grad, dtype=np.float64)
            if not np.isfinite(lp) or not np.all(np.isfinite(grad)):
                ok = False
                break
            gz = grad * scale
            gn = np.linalg.norm(gz)
            if gn > 1e-12:
                zc = zc + 0.5 * (0.85**k) * gz / gn
        if not ok:
            continue
        xc = med + scale * zc
        d_nn = float(np.min(np.linalg.norm((xc - x) / scale, axis=1)))
        g = d_nn / max(dnn_ref, 1e-9)
        likelihood = (lp - lpm) / lpsd
        results.append((likelihood, g))
    if not results:
        return 0.0, 0.0
    lk = np.array([r[0] for r in results])
    gg = np.array([r[1] for r in results])
    nov = float(np.max(lk[gg > 2.5])) if np.any(gg > 2.5) else 0.0
    return float(np.max(lk)), nov


def _radial_bias(r: np.ndarray, g_rad: np.ndarray, q: float) -> float:
    """log10 of observed / score-predicted radial mass at quantile ``q``."""
    m = len(r)
    order = np.argsort(r)
    rs = r[order]
    gs = g_rad[order]
    i0 = int(q * (m - 1))
    half = max(3, int(0.05 * m))
    lo = max(0, i0 - half)
    hi = min(m - 1, i0 + half)
    dr = float(rs[hi] - rs[lo])
    if dr <= 1e-12 or hi <= lo:
        return 0.0
    f_emp = (hi - lo) / (m * dr)
    hq = float(np.median(gs[lo : hi + 1]))
    ratio = f_emp / max((1.0 - q) * abs(hq), 1e-12)
    return float(np.log10(max(ratio, 1e-9)))


def _matrix_identity(x: np.ndarray, scores: np.ndarray, med: np.ndarray, scale: np.ndarray) -> tuple[float, float]:
    """Studentised aggregate of the matrix Stein identity E[(x-mu) s^T] = -I."""
    m, dim = x.shape
    xs = (x - med) / scale
    ss = scores * scale
    prod = xs[:, :, None] * ss[:, None, :]  # (m, D, D), entry x_i s_j
    mean = prod.mean(axis=0)
    var = prod.var(axis=0, ddof=1)
    tstat = m * mean * mean / np.maximum(var, 1e-24)
    # Aggregate with empirical standardisation across the D^2 entries.
    flat = tstat.ravel()
    z = (flat.mean() - 1.0) / max(flat.std(ddof=1) / np.sqrt(max(flat.size, 1)), 1e-12)
    diag_err = float(np.sqrt(np.mean((np.diag(mean) + 1.0) ** 2)))
    return float(z), diag_err


def _compute_features(
    x: np.ndarray,
    scores: np.ndarray,
    logp: np.ndarray,
    target: CountedTarget,
    budget_left: int,
) -> np.ndarray:
    m, dim = x.shape
    med = np.median(x, axis=0)
    rv = x - med
    r = np.maximum(np.linalg.norm(rv, axis=1), 1e-12)
    r_med = max(float(np.median(r)), 1e-12)
    g_rad = np.sum(rv * scores, axis=1) / r + (dim - 1) / r

    q75 = np.percentile(x, 75, axis=0)
    q25 = np.percentile(x, 25, axis=0)
    scale = np.maximum((q75 - q25) / 1.349, 1e-9)
    z = (x - med) / scale

    # 1. bounded radial Stein
    rn = r / r_med
    g = np.log1p(rn * rn)
    gp = 2.0 * rn / (1.0 + rn * rn) / r_med
    z_stlog = _zscore(dim * g + r * gp + g * np.sum(x * scores, axis=1))

    # 2. multi-scale KSD on robustly scaled inputs
    ksd = _ksd_max(z, scores * scale)

    # 3. soft radial shell Stein scan
    shell_vals = []
    for qq in (0.55, 0.65, 0.75, 0.85, 0.9, 0.95):
        r0 = float(np.quantile(r, qq))
        width = 0.04 * max(r0, 1e-9)
        zz = np.clip((r - r0) / width, -60.0, 60.0)
        w = 1.0 / (1.0 + np.exp(-zz))
        wp = w * (1.0 - w) / width
        shell_vals.append(_zscore(dim * w + r * wp + w * np.sum(rv * scores, axis=1)))
    shell_max = float(np.max(np.abs(shell_vals)))

    # 4. bounded coordinate Stein
    th = np.tanh((x - med) / scale)
    z_bnd = abs(_zscore(np.sum(1.0 - th * th, axis=1) + np.sum(th * (scores * scale), axis=1)))

    # 5. divergence / scale identity
    mu = x.mean(axis=0)
    z_scale = _zscore(np.sum((x - mu) * scores, axis=1) + dim)

    # 6. matrix Stein identity
    z_mat, diag_err = _matrix_identity(x, scores, med, scale)

    # 7. mean-score chi-square aggregate
    se_s = scores.std(axis=0, ddof=1) / np.sqrt(m)
    t2 = (scores.mean(axis=0) / np.maximum(se_s, 1e-12)) ** 2
    z_meanchi = float((t2.mean() - 1.0) / max(t2.std(ddof=1) / np.sqrt(dim), 1e-12))

    # 8. log-density skewness
    sd = max(float(logp.std()), 1e-12)
    logp_skew = float(np.mean(((logp - logp.mean()) / sd) ** 3))

    # 9. interior radial mass consistency
    bias60 = _radial_bias(r, g_rad, 0.6)
    bias80 = _radial_bias(r, g_rad, 0.8)

    # 10. active adversarial probes
    d2 = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    dnn_ref = max(float(np.median(np.sqrt(np.maximum(d2.min(axis=1), 0.0)))), 1e-9)
    scout_l, scout_novel = _scout_features(
        x, logp, target, med, scale, z, dnn_ref, budget_left
    )

    # 11. log-density gap (a truncated/compressed chain has a smaller spread)
    lpmax = float(np.max(logp))
    lpsd = max(float(logp.std()), 1e-12)
    gap = float((lpmax - np.quantile(logp, 0.10)) / lpsd)

    feats = np.array(
        [
            np.log1p(abs(z_stlog)),
            np.log1p(max(ksd, 0.0)),
            np.log1p(shell_max),
            np.log1p(z_bnd),
            np.log1p(abs(z_scale)),
            np.log1p(abs(z_mat)),
            np.log1p(abs(z_meanchi)),
            logp_skew,
            np.log1p(diag_err),
            bias60,
            bias80,
            scout_l,
            scout_novel,
            gap,
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=1e6, neginf=-1e6)


def audit_chain(samples: np.ndarray, target: CountedTarget) -> float:
    """Score a candidate MCMC output for subtle convergence failures.

    Args:
        samples: Candidate draws of shape ``(C, N, D)`` or ``(N, D)``.
        target: ``CountedTarget`` with a strict per-chain evaluation budget.

    Returns:
        ``p_broken`` in ``[0, 1]``; higher means more likely unconverged.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n_chains, n_draws, dim = arr.shape

    budget = target.max_evals if target.max_evals is not None else 500
    per_chain = max(1, min(_MAX_POINTS_PER_CHAIN, budget // max(n_chains, 1)))
    idx = np.linspace(0, n_draws - 1, per_chain, dtype=int)
    x = arr[:, idx, :].reshape(-1, dim)
    m = len(x)

    logp = np.empty(m, dtype=np.float64)
    scores = np.empty_like(x)
    for i in range(m):
        val, grad = target.value_and_grad(jnp.asarray(x[i]))
        logp[i] = float(val)
        scores[i] = np.asarray(grad, dtype=np.float64)

    if not (np.all(np.isfinite(scores)) and np.all(np.isfinite(logp))):
        return 0.99

    budget_left = max(int(budget) - target.total_calls, 0)
    feats = _compute_features(x, scores, logp, target, budget_left)

    logit = float(_WEIGHTS[0] + np.dot(_WEIGHTS[1:], feats))
    logit = float(np.clip(logit, -30.0, 30.0))
    p_broken = 1.0 / (1.0 + np.exp(-logit))
    return float(np.clip(p_broken, 0.0, 1.0))
