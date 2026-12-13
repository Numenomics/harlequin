"""The learned transport: a triangular map fitted to warm-up draws, and the mapped density the NUTS kernel runs on.

A port of the NumPy half of the notebook program `project_11_riemannian_metric` (the fitter there is NumPy; only the
kernel is C++).  The map is

    x_i = a_i + sum_{j<i} C_ij z_j (+ u_i x_{i-1} + v_i x_{i-1}^2) + exp(e_i + sum_{j<i} B_ij z_j) z_i ,

fitted sequentially on draws: exact whitening on coordinates whose conditional scale is constant (affine part), a
log-linear scale model from the local geometry at designed probe points where the scale varies (funnels,
hierarchical scales), and on a chain target the predecessor's value and square instead of the dense innovation
regressors.  Any coefficients give a smooth bijection, so the kernel stays exact whatever the fit returns; a poor fit
only costs efficiency.  The target is any callable `X -> (log p (n,), grad (n, d))`: the fitter asks for whole batches,
the kernel for single points.

`TF` and `MH` are the hyper-parameters (the notebook's values; `metric.py` leaner ones for small budgets).
"""
from __future__ import annotations

from contextlib import nullcontext
import math

import numpy as np
from scipy.linalg import solve_triangular

TF = {"enabled": True, "phase_a_frac": 0.35, "phase_a_draws": 40, "phase_b_frac": 0.15, "phase_b_draws": 60, "refits": 1, "min_warmup": 20, "bic": 2.0, "tmin": 4.0, "r2min": 0.8, "scale_tol": 0.02, "stale_z": 5.0,
         "geom_probe_points": 16, "geom_chunk_points": 8192, "max_probe_points": 300, "probe_clip": 6.0, "probe_tilt": 2.5,
         "max_fit_points": 3000,
         "quad": True, "qloose": 3.0, "qshare": 0.5, "qchain": 10.0, "probe_range": 3.0, "zband": (0.33, 3.0)}
# tmin: a slope survives the sparsity refit only if |t| > tmin.  r2min: the log-scale model must explain this share of the
# local-scale variation at the probe points, else the coordinate stays affine.  scale_tol: a coordinate counts as

MH = {"enabled": True, "amin": 0.15, "amin_mm": 0.03, "ntarget": 0.8, "ncap": 6, "a2": 0.4, "inflate": 1.1,
      "depth": 3, "kmax": 3.0,
      "wfloor": 0.05, "maxk": 64, "merge": 3.0, "stages": True, "scales": (0.6, 1.0, 1.7), "scale_w": (0.5, 0.3, 0.2),
      "select": 768, "acc_points": 256, "acc_tol": 0.03, "acc_rel": 0.03, "force": None}
def _log_mix(Z, logw, M, V):
    """log sum_k exp(logw_k) N(z; m_k, diag(v_k)) for every row of Z (the z-independent d/2 log 2 pi is left out).
    The squared Mahalanobis distances expand into one matmul per term, so the cost is rows x K x d multiply-adds."""
    Z = np.asarray(Z, float); M = np.asarray(M, float); V = np.asarray(V, float)
    iv = 1.0 / V
    q = (Z * Z) @ iv.T - 2.0 * (Z @ (M * iv).T) + (M * M * iv).sum(axis=1)[None, :] + np.log(V).sum(axis=1)[None, :]
    a = np.asarray(logw, float)[None, :] - 0.5 * q
    m = a.max(axis=1)
    return m + np.log(np.exp(a - m[:, None]).sum(axis=1))


def _chain_components(Z):
    """The mixture components from the chains' draws (chains, draws, dim): chains whose centres lie within `merge` (the
    LARGEST coordinate difference between a chain's mean and the component centre, in pooled within-chain standard
    deviations: a few coordinates may carry a mode structure that an RMS over d would drown) share one component; centre
    and variance are the pooled mean and variance of their draws.  Leader clustering: the first chain opens a component,
    every following chain joins the nearest component within reach or opens a new one; then at most ten reassignment
    passes.  `merge` <= 0 keeps one component per chain."""
    C, n, d = Z.shape
    mu, var = Z.mean(axis=1), Z.var(axis=1, ddof=1)
    thr = float(MH["merge"])
    if thr <= 0.0 or C == 1:
        return mu, var, [np.array([c]) for c in range(C)]
    sd = np.sqrt(np.maximum(var.mean(axis=0), 1e-300))
    sums = np.zeros((C, d))
    cnt = np.zeros(C)
    assign = np.zeros(C, dtype=int)
    for c in range(C):                                    # leader pass (running sums keep it O(C K d))
        live = int(np.count_nonzero(cnt > 0))               # components are opened in order: 0 .. live-1 exist
        k = -1
        if live > 0:
            dist = np.abs((mu[c][None, :] - sums[:live] / cnt[:live, None]) / sd).max(axis=1)
            k = int(np.argmin(dist))
            if not dist[k] < thr:
                k = -1
        if k < 0:
            k = live
        assign[c] = k
        sums[k] += Z[c].sum(axis=0)
        cnt[k] += n

    def pooled(a):
        idx = [np.flatnonzero(a == k) for k in range(int(a.max()) + 1)]
        return idx, np.stack([Z[ix].reshape(-1, d).mean(axis=0) for ix in idx])
    for _ in range(10):                                   # reassignment passes
        idx, Mc = pooled(assign)
        if C * len(idx) * d > 4_000_000:
            break
        dist = np.abs((mu[:, None, :] - Mc[None, :, :]) / sd).max(axis=2)                  # (C, K)
        near = dist.argmin(axis=1)
        new = np.where(dist[np.arange(C), near] < thr, near, np.arange(C) + len(Mc))     # out of reach: its own
        _, new = np.unique(new, return_inverse=True)
        if np.array_equal(new, assign):
            break
        assign = new
    idx, M = pooled(assign)
    if len(idx) > int(MH["maxk"]):                        # too many regions: the largest maxk components take the rest
        keep = np.argsort([-len(ix) for ix in idx])[:int(MH["maxk"])]
        dist = ((mu[:, None, :] - M[None, keep, :]) ** 2).sum(axis=2)
        _, assign = np.unique(keep[dist.argmin(axis=1)], return_inverse=True)
        idx, M = pooled(assign)
    V = np.stack([Z[ix].reshape(-1, d).var(axis=0, ddof=1) for ix in idx])
    return M, V, idx


def _cluster_count(tf, X):
    """How many regions (see _chain_components) the chains' draws X (chains, draws, dim; target space) occupy under the
    map tf: more than one means the chains do not mix with each other."""
    C, n, d = X.shape
    return len(_chain_components(_tf_inverse_np(tf, X.reshape(C * n, d)).reshape(C, n, d))[2])



def _tf_chain_terms(tf, d):
    """(u, v): the chain terms of a coefficient vector [a, ls, e, C, B, u, v] when it carries them, else (None, None).
    The mean of coordinate i then also holds u_i x_{i-1} + v_i x_{i-1}^2."""
    base = 3 * d + 2 * d * d
    if len(tf) < base + 2 * d:
        return None, None
    return tf[base:base + d], tf[base + d:base + 2 * d]


def _tf_inverse_np(tf, Q):
    """NumPy inverse of the native map (target space -> sampling space); rows follow the native layout."""
    n, d = Q.shape
    a, e, Cm, Bm = tf[:d], tf[2 * d:3 * d], tf[3 * d:3 * d + d * d].reshape(d, d), tf[3 * d + d * d:3 * d + 2 * d * d].reshape(d, d)
    u, v = _tf_chain_terms(tf, d)
    Z = np.empty_like(Q)
    for i in range(d):
        if i:
            lin = a[i] + Z[:, :i] @ Cm[i, :i]
            lv = np.clip(e[i] + Z[:, :i] @ Bm[i, :i], -600.0, 350.0)
            if u is not None and (u[i] != 0.0 or v[i] != 0.0):
                lin = lin + u[i] * Q[:, i - 1] + v[i] * Q[:, i - 1] ** 2
        else:
            lin, lv = a[i], e[i]
        Z[:, i] = (Q[:, i] - lin) / np.exp(lv)
    return Z


def _tf_forward_np(tf, Z):
    """C and B are strictly lower triangular, so every coordinate's affine part is one matmul: no sequential loop.
    With chain terms coordinate i needs the finished coordinate i-1: a short loop over the coordinates."""
    d = Z.shape[1]
    a, e = tf[:d], tf[2 * d:3 * d]
    Cm = tf[3 * d:3 * d + d * d].reshape(d, d)
    Bm = tf[3 * d + d * d:3 * d + 2 * d * d].reshape(d, d)
    lv = e[None, :] + Z @ Bm.T
    X = a[None, :] + Z @ Cm.T + np.exp(np.clip(lv, -600.0, 350.0)) * Z
    u, v = _tf_chain_terms(tf, d)
    if u is not None:
        for i in range(1, d):
            if u[i] != 0.0 or v[i] != 0.0:
                X[:, i] += u[i] * X[:, i - 1] + v[i] * X[:, i - 1] ** 2
    return X


def local_geometry(cand, spec: dict, X: np.ndarray, cols=None, rel: float = 1e-4):
    """Local conditional scale and mean of the given coordinates at every point of X, from central differences of the
    gradient diagonal:  sigma_i^2 = -1 / (d g_i / d x_i),   m_i = x_i + sigma_i^2 g_i(x).
    Exact for targets whose conditionals are quadratic (Gaussians, funnels, hierarchical models) and independent of how
    well the chain that produced X mixes: a chain stuck in a funnel neck yields stale coordinates but correct local
    geometry.  NaN where the conditional curvature is not negative.  Costs 2 gradient evaluations per coordinate."""
    n, d = X.shape
    cols = list(range(d)) if cols is None else list(cols)
    h = rel * (X.std(0) + 1e-300)
    g = cand.logp_grad(spec, X)[1]
    sig = np.full((n, len(cols)), np.nan)
    mu = np.full((n, len(cols)), np.nan)
    per_call = max(1, int(TF["geom_chunk_points"] // max(2 * n, 1)))     # the serial GPU path allocates NSLOT*d per point: keep calls small
    for c0 in range(0, len(cols), per_call):
        part = cols[c0:c0 + per_call]
        blocks = []
        for i in part:
            Xp = X.copy(); Xp[:, i] += h[i]
            Xm = X.copy(); Xm[:, i] -= h[i]
            blocks += [Xp, Xm]
        gp = cand.logp_grad(spec, np.concatenate(blocks))[1]
        for k, i in enumerate(part):
            gii = (gp[2 * k * n:2 * k * n + n, i] - gp[2 * k * n + n:2 * k * n + 2 * n, i]) / (2.0 * h[i])
            ok = np.isfinite(gii) & (gii < 0)
            v = np.zeros(n)
            v[ok] = -1.0 / gii[ok]
            sig[ok, c0 + k] = np.sqrt(v[ok])
            mu[ok, c0 + k] = X[ok, i] + v[ok] * g[ok, i]
    return sig, mu


MIN_PROBE = 50             # a scale model is fitted only on at least this many valid points of each probe design


def _wls(P, w, y, ridge):
    """Weighted least squares of y on [1, P] (weights normalised inside).  Returns theta, the weighted and the unweighted
    residual variances, and the diagonal of the sandwich covariance factor (multiply by a residual variance)."""
    w = w / w.sum()
    Pa = np.concatenate([np.ones((len(w), 1)), P], axis=1)
    A = Pa.T @ (w[:, None] * Pa) + ridge * np.diag(np.r_[1e-6, np.ones(P.shape[1])])
    th = np.linalg.solve(A, Pa.T @ (w * y))
    res = y - Pa @ th
    Ainv = np.linalg.inv(A)
    M = np.diag(Ainv @ (Pa.T @ ((w * w)[:, None] * Pa)) @ Ainv)[1:]
    return th, float(w @ (res * res)), float(np.mean(res * res)), M


class _GradCounter:
    """Counts the density evaluations a fitter makes through it (a diagnostic; the metered target keeps the count
    that matters)."""

    def __init__(self, cand):
        self.cand, self.n = cand, 0

    def logp_grad(self, spec, X, tf=None):
        self.n += int(len(X))
        return self.cand.logp_grad(spec, X, tf)


def _curvature_all(X):
    """The chain-term gate of every coordinate on the draws X (rows): for i >= 1 the in-sample log-likelihood gain, in
    nats, of the predecessor's SQUARE next to its value in the regression of x_i on x_{i-1} -- in closed form from the
    moments of the centred predecessor, about chi^2_1 / 2 under the null -- on the central draws only (beyond three
    mean absolute deviations of the predecessor or the response a draw is left out: the warm-up of a heavy-tailed target
    has outliers, and a square "explains" outliers).  On the suite: medians of 35-70 nats on the chain Rosenbrocks, at
    most 4 on every other target (single coordinates of eight_schools and the funnels reach 6-22).  Returns d values,
    the first is 0."""
    m = len(X)
    P = X[:, :-1] - X[:, :-1].mean(0)                   # the predecessors and the responses x_i - a_i, centred
    Y = X[:, 1:] - X[:, 1:].mean(0)
    keep = (np.abs(P) <= 3.0 * np.abs(P).mean(0)) & (np.abs(Y) <= 3.0 * np.abs(Y).mean(0))
    mk = keep.sum(0)
    P = P / np.maximum(np.sqrt((P * P * keep).sum(0) / np.maximum(mk, 1)), 1e-300)     # unit variance on the kept draws
    W = keep.astype(float)
    P2 = P * P
    s2, s3, s4 = (P2 * W).sum(0), (P2 * P * W).sum(0), (P2 * P2 * W).sum(0)
    b1, b2, syy = (P * Y * W).sum(0), (P2 * Y * W).sum(0), (Y * Y * W).sum(0)
    det = s2 * s4 - s3 * s3
    with np.errstate(divide="ignore", invalid="ignore"):
        rss_lin = syy - b1 * b1 / s2                    # the value alone ...
        rss_sq = syy - (s4 * b1 - s3 * b2) * b1 / det - (s2 * b2 - s3 * b1) * b2 / det     # ... next to its square
        g = 0.5 * mk * np.log(rss_lin / rss_sq)
    ok = (syy > 0.0) & (det > 0.0) & (rss_lin > rss_sq) & (rss_sq > 0.0) & (mk >= 60)
    return np.concatenate([[0.0], np.where(ok & np.isfinite(g), g, 0.0)])


def _predecessor_model(X, use, i, y):
    """The conditional mean of coordinate i on a CHAIN target: the predecessor instead of the dense innovations,
        x_i = intercept + th_0 x~_{i-1}^2 + th_1 x~_{i-1},
    with x~ the predecessor standardised on the central draws.  BOTH regressors are always fitted: a square alone in
    the standardised predecessor is a parabola whose vertex sits at the predecessor's mean, which is right only where
    the two coincide (the notebook's first coordinate, N(0, 1) around its vertex at 0) and badly wrong elsewhere -- a
    root at N(1, 1) with its vertex at 0 leaves a linear residual of 2 mu sd.  When the predecessor is affine in z the
    caller folds th_1's part into the innovation regressors, so the map is the same class either way.  The incumbent -- dense in the innovations, the exact
    whitening of a Gaussian target -- represents no Markov conditional such as x_i | x_{i-1} ~ N(x_{i-1}^2, s^2), and
    its estimation noise ruins a conditional whose scatter is small next to the coordinate's spread: fitted on 1,440
    reference draws of rosenbrock_25, the map's held-out importance ESS is 0.00 with the incumbent and 0.60 with this
    model (rosenbrock_50: 0.00 / 0.43); in the sampler rosenbrock_25 reaches ESS 14k with the incumbent and 55k with it.
    No per-coordinate test: the comparison that matters is in the tails, which warm-up draws sample too thinly (the
    held-out margin of this model over the incumbent has a sampling error of tens of nats: on rosenbrock_50 a median of
    120 nats and one link at 19), and a coordinate without its term wrecks the chain.  So the target decides
    (_curvature_all), and here every coordinate takes the model.  A Gaussian, funnel, hierarchical or heavy-tailed
    target never is a chain, never leaves the incumbent, and its fit stays bitwise what it was.
    X: the draws; use: the draws the affine regression uses; y: (n,) x_i - a_i.
    Returns (a_shift, ell, v, ok) in the native layout -- v: the coefficient of x_{i-1}^2, ell: that of x_{i-1} (the
    caller folds it into the innovation part when the predecessor is affine in z), a_shift: the change of the intercept;
    ok = False leaves the coordinate as it was."""
    xu = X[:, i - 1]
    dx = np.abs(xu - xu.mean()); dy = np.abs(y - y.mean())
    central = use & (dx <= 3.0 * float(dx.mean())) & (dy <= 3.0 * float(dy.mean()))
    if int(central.sum()) < 60:
        return 0.0, 0.0, 0.0, False
    mu, sd = float(xu[central].mean()), float(xu[central].std())
    if not sd > 0.0:
        return 0.0, 0.0, 0.0, False
    xua = (xu[use] - mu) / sd                            # the coefficients are fitted on all the draws `use`
    Fa = np.stack([xua * xua, xua], 1)
    Fm = Fa.mean(0); ym = float(y[use].mean())
    Fc = Fa - Fm; yc = y[use] - ym
    g00 = float(Fc[:, 0] @ Fc[:, 0]); b0 = float(Fc[:, 0] @ yc)
    g01 = float(Fc[:, 0] @ Fc[:, 1]); g11 = float(Fc[:, 1] @ Fc[:, 1]); b1 = float(Fc[:, 1] @ yc)
    det = g00 * g11 - g01 * g01
    if not det > 1e-12 * g00 * g11:
        return 0.0, 0.0, 0.0, False
    th = np.array([(g11 * b0 - g01 * b1) / det, (g00 * b1 - g01 * b0) / det])
    # th_0 (x - mu)^2 / sd^2 + th_1 (x - mu) / sd  =  v x^2 + ell x + const
    v = th[0] / sd ** 2
    lin = th[1] / sd
    ell = -2.0 * th[0] * mu / sd ** 2 + lin
    const = th[0] * mu ** 2 / sd ** 2 - lin * mu
    return (ym - float(Fm @ th)) + const, ell, v, bool(np.all(np.isfinite(th)))


def _sequential_fit(X, Q, sigQ, muQ, hetero_cols, tf_init, cand, spec, rng, ridge, pen, tmin, mask_stale, chain=True,
                    tilt_cache=None, chain_cols=None):
    """The sequential fit proper.  X: warm-up draws (affine coordinates are whitened on them).  Q, sigQ, muQ: designed
    probe points with their local geometry (coordinates in `hetero_cols` are fitted on them).  Stale draws -- |z| beyond
    TF["stale_z"] in an already fitted scale-dependent coordinate -- are left out of the affine regressions.
    A scale-dependent coordinate gets a second, TILTED probe for its mean model: the scale model is known by then, so the
    probe points are drawn with z shifted along -B_i (independent coordinates, mean moved toward small conditional
    scale).  The true conditional mean can vary with the scale parent where the scale is large (eight-schools: y + (mu -
    y) rho(tau) with rho falling from 1 to 1/2); a linear fit over the whole typical set turns that into a slope that
    harmless there and 20 standard deviations off in the neck.  tf_init: coefficient vector holding the affine pass
    (used for coordinates not yet fitted when tilted points are mapped back).
    chain: on a chain target (TF["quad"], _curvature_all) every coordinate takes the predecessor model instead of the
    innovation regressors (_predecessor_model).  The last output is the number of coordinates that took them.
    tilt_cache: {i: (Qm, sg_m, mm_m)} -- the tilted probe points of a coordinate from an earlier fit with their local
    geometry.  The geometry is a property of the target at a target-space point, so a refit on other draws reuses it
    (the points' z-coordinates are those of the map being fitted); new probes are stored there.
    chain_cols: the coordinates that may take the predecessor model on a chain target (None: every coordinate, the
    notebook's rule); the others keep the incumbent."""
    n, d = X.shape
    if tf_init is None:                           # no earlier pass: every coordinate starts from the trivial map
        a = X.mean(0); e = np.zeros(d); C = np.zeros((d, d)); Bm = np.zeros((d, d))
    else:
        a = tf_init[:d].copy()
        e = tf_init[2 * d:3 * d].copy()
        C = tf_init[3 * d:3 * d + d * d].reshape(d, d).copy()
        Bm = tf_init[3 * d + d * d:3 * d + 2 * d * d].reshape(d, d).copy()
    u = np.zeros(d); v = np.zeros(d)                  # chain terms (refitted: nothing is carried over from the earlier pass)
    ZX = np.empty_like(X); ZQ = np.zeros_like(Q)
    G = np.zeros((d, d))
    lam = ridge * n
    n_hetero = 0; n_chain = 0
    diag = []
    hetero_before = []
    chain_target = False
    if chain and d >= 2:                              # is the target a chain?  (the draws alone decide)
        gates = _curvature_all(X)
        chain_target = bool(np.mean(gates[1:] >= float(TF["qloose"])) >= float(TF["qshare"])
                            and np.median(gates[1:]) >= float(TF["qchain"]))
    for i in range(d):
        x = X[:, i]
        y = x - a[i]
        if i == 0:
            s2 = max(float(np.mean(y * y)), 1e-24)                      # floor: keep the map numerically non-degenerate
            ZX[:, 0] = y / np.sqrt(s2); e[0] = 0.5 * math.log(s2)
            ZQ[:, 0] = (Q[:, 0] - a[0]) / np.sqrt(s2) if len(Q) else ZQ[:, 0]
            G[0, 0] = float(ZX[:, 0] @ ZX[:, 0])
            continue
        keep = False
        if i in hetero_cols:
            okm = np.isfinite(sigQ[:, i]) & np.isfinite(muQ[:, i])
            if okm.sum() >= MIN_PROBE:
                s = np.log(sigQ[okm, i]); Po = ZQ[okm, :i]
                keep = False
                th = cm = None
                # (1) scale model on the base design, uniform weights over the typical set of z
                th, vw, vu, M = _wls(Po, np.ones(len(s)), s, ridge)     # log sigma_i = e_i + z' B_i
                b0 = th[1:]
                # the tilted probe only needs the map so far: the light vector when it has no chain terms (the incumbent's)
                tf_cur = (_pack_tf(a, e, C, Bm, u, v) if (u.any() or v.any())
                          else np.concatenate([a, np.zeros(d), e, C.ravel(), Bm.ravel()]))
                if tilt_cache is not None and i in tilt_cache:      # a refit: the earlier points keep their geometry ...
                    Qm, sg_m, mm_m = tilt_cache[i]
                    Zm = _tf_inverse_np(tf_cur, Qm)                 # ... in the z-coordinates of the map being fitted
                else:
                    # (2) tilted probe: more points where the conditional scale is small
                    n_m = max(MIN_PROBE, min(len(s), int(TF["max_probe_points"]) // 2))     # at least MIN_PROBE points
                    mu_design = -float(TF["probe_tilt"]) * b0
                    Zm = np.clip(rng.standard_normal((n_m, d)) + np.concatenate([mu_design, np.zeros(d - i)]), -float(TF["probe_clip"]), float(TF["probe_clip"]))
                    Qm = _tf_forward_np(tf_cur, Zm)
                    sg_m, mm_m = local_geometry(cand, spec, Qm, cols=[i])
                    if tilt_cache is not None:
                        tilt_cache[i] = (Qm, sg_m, mm_m)
                okt = np.isfinite(sg_m[:, 0]) & np.isfinite(mm_m[:, 0])
                if okt.sum() >= MIN_PROBE:
                    # scale model on the union, weights 1/sigma (mild emphasis on the neck, which the tilted probe fills):
                    # the log-scale relation flattens where the scale is large, and a uniform fit underestimates its slope
                    Pu = np.concatenate([Po, Zm[okt, :i]]); su = np.concatenate([s, np.log(sg_m[okt, 0])])
                    sig_u = np.maximum(np.exp(su), np.percentile(np.exp(su), 2.0))
                    wu = 1.0 / sig_u; wu /= wu.sum()
                    th, vw, vu, M = _wls(Pu, wu, su, ridge)
                    rss0 = float(wu @ (su - wu @ su) ** 2)
                    gain = 0.5 * float(len(su)) * math.log(max(rss0, 1e-300) / max(vw, 1e-300))
                    r2 = 1.0 - vw / max(rss0, 1e-300)
                    keep = gain > pen * i + 20.0 and r2 >= float(TF["r2min"])
                    diag.append((i, round(gain, 1), round(r2, 4)))
                    if keep:
                        Sb = np.flatnonzero(np.abs(th[1:]) > tmin * np.sqrt(vu * M))
                        if Sb.size < i:
                            th, _, _, _ = _wls(Pu[:, Sb], wu, su, ridge)
                        b = np.zeros(i); b[Sb] = th[1:]
                        # (3) mean model on the tilted probe, scale-aware weights: it has to be right where the scale is small
                        Pt = Zm[okt, :i]; mt = mm_m[okt, 0]; sig_t = np.maximum(sg_m[okt, 0], np.percentile(sg_m[okt, 0], 2.0))
                        cm, _, vu_c, Mc = _wls(Pt, 1.0 / (sig_t * sig_t), mt, ridge)   # m_i = a_i + z' C_i
                        Sc = np.flatnonzero(np.abs(cm[1:]) > tmin * np.sqrt(vu_c * Mc))
                        if Sc.size < i:
                            cm, _, _, _ = _wls(Pt[:, Sc], 1.0 / (sig_t * sig_t), mt, ridge)
                        c = np.zeros(i); c[Sc] = cm[1:]
                        ei = float(th[0]); a_i = float(cm[0])
                else:
                    keep = False
                if keep:                                 # ... and be right where the chains actually are: the draws'
                    with np.errstate(over="ignore", invalid="ignore"):   # standardised residuals must have unit scale
                        zd = float(np.nanstd((x - a_i - (ZX[:, :i] @ c if i else 0.0)) / np.exp(np.clip(ei + (ZX[:, :i] @ b if i else 0.0), -600.0, 350.0))))
                    if not float(TF["zband"][0]) <= zd <= float(TF["zband"][1]):
                        diag.append((i, "scale model rejected: residual sd", round(zd, 3)))
                        keep = False
        if not keep:
            use = np.ones(n, dtype=bool)
            if mask_stale and hetero_before:                           # stale draws: implausible z in a scale-dependent coordinate
                use = np.all(np.abs(ZX[:, hetero_before]) < float(TF["stale_z"]), axis=1)
                if use.sum() < max(50, 2 * i):
                    use[:] = True
            if use.all():                                             # incremental Gram (maintained below)
                c = np.linalg.solve(G[:i, :i] + lam * np.eye(i), ZX[:, :i].T @ y)
            else:                                                      # stale draws removed: form the Gram on the kept draws
                Pu = ZX[use, :i]; yu = y[use]
                c = np.linalg.solve(Pu.T @ Pu + lam * (use.sum() / n) * np.eye(i), Pu.T @ yu)
            r = y - ZX[:, :i] @ c
            s2 = max(float(np.mean(r * r)), 1e-24)
            ei = 0.5 * math.log(s2); a_i = a[i]; b = np.zeros(i)
            if chain_target and i >= 1 and (chain_cols is None or i in chain_cols):   # a Markov conditional
                affine_pred = u[i - 1] == 0.0 and v[i - 1] == 0.0 and not Bm[i - 1, :i - 1].any()
                a_shift, ell, v[i], ok = _predecessor_model(X, use, i, y)
                if ok:
                    c = np.zeros(i)                    # no innovation regressors ...
                    if affine_pred:            # ... unless the predecessor is affine in z: x_{i-1} = a_{i-1} + z' C_{i-1} + exp(e_{i-1}) z_{i-1}
                        c[i - 1] = ell * math.exp(e[i - 1]); c[:i - 1] = ell * C[i - 1, :i - 1]; a_shift += ell * a[i - 1]
                    else:
                        u[i] = ell
                    a_i = a[i] + a_shift
                    r = x - (a_i + (ZX[:, :i] @ c if i else 0.0) + u[i] * X[:, i - 1] + v[i] * X[:, i - 1] ** 2)
                    s2 = max(float(np.mean(r * r)), 1e-24)
                    ei = 0.5 * math.log(s2)
                    n_chain += 1
        # standardised residual of both point sets under the final model of coordinate i
        lin_X = a_i + (ZX[:, :i] @ c if i else 0.0); lin_Q = a_i + (ZQ[:, :i] @ c if len(Q) else 0.0)
        if u[i] != 0.0 or v[i] != 0.0:                                # the chain terms take the predecessor's target-space value
            lin_X = lin_X + u[i] * X[:, i - 1] + v[i] * X[:, i - 1] ** 2
            if len(Q):
                lin_Q = lin_Q + u[i] * Q[:, i - 1] + v[i] * Q[:, i - 1] ** 2
        lv_X = ei + (ZX[:, :i] @ b if i else 0.0); lv_Q = ei + (ZQ[:, :i] @ b if len(Q) else 0.0)
        ZX[:, i] = (x - lin_X) / np.exp(np.clip(lv_X, -600.0, 350.0))
        if len(Q):
            ZQ[:, i] = (Q[:, i] - lin_Q) / np.exp(np.clip(lv_Q, -600.0, 350.0))
        a[i] = a_i; C[i, :i] = c; Bm[i, :i] = b; e[i] = ei
        if keep:
            n_hetero += 1
            hetero_before.append(i)
        G[i, :i + 1] = ZX[:, i] @ ZX[:, :i + 1]; G[:i, i] = G[i, :i]
    return _pack_tf(a, e, C, Bm, u, v), n_hetero, diag, n_chain


def _pack_tf(a, e, C, Bm, u=None, v=None):
    """Coefficient vector [a, ls = 0, e, C, B, u, v] (the fitter's layout; `Map` holds the arrays the kernel uses)."""
    u = np.zeros(len(a)) if u is None else np.asarray(u, float)
    v = np.zeros(len(a)) if v is None else np.asarray(v, float)
    return np.concatenate([a, np.zeros(len(a)), e, C.ravel(), Bm.ravel(), u, v])


def fit_transform(X, spec=None, cand=None, ridge=1e-3, hetero=True, max_n=None, seed=0, shape=None, cache=None,
                  chain_cols=None):
    """Fit the triangular map  q_i = a_i + sum_{j<i} C_ij z_j + exp(e_i + sum_{j<i} B_ij z_j) z_i
    (+ u_i q_{i-1} + v_i q_{i-1}^2, the chain terms, on the coordinates of a chain target: _predecessor_model).

    Affine coordinates take the exact whitening (sequential least squares = Cholesky of the warm-up draws).  Coordinates
    whose LOCAL conditional scale varies over the visited points (funnels, hierarchical scales) take their mean and scale
    models from the local geometry (local_geometry) at DESIGNED probe points: independent N(0, I) draws in the z-space
    of a first-pass affine map, mapped back.  The geometry is exact at any point, so the probe is not limited to where
    stale chains sit, and the predictors are uncorrelated by construction.  The scale model is fitted with uniform
    weights (the typical set of z; 1/sigma^2 weights would let the two or three deepest neck points decide), the mean
    model with 1/sigma_i^2 weights (a mean slope only matters relative to the conditional scale, and it has to be right
    where that scale is small).  Only slopes that are clearly non-zero survive: a noise slope is invisible on the warm-up
    range, but the conditional scale of a funnel shrinks exponentially, so a spurious 0.02 shift is dozens of standard
    deviations in its neck.  Regressing the
    empirical residual squares instead is hopeless there: a warm-up chain cannot follow a funnel neck, so its residuals
    in the neck are stale (a scale slope of 0.58 for eight-schools, where the truth is exactly 1).
    cache: the "cache" entry of an earlier fit's diagnostics.  The scale screen and the probe geometry are properties
    of the target at target-space points, not of the draws or of the map, so a refit on other draws reuses them and
    costs no density evaluation: only the coefficients are fitted again (in the z-coordinates of the new map).
    chain_cols: see _sequential_fit.
    Returns the coefficient vector (_pack_tf) and a diagnostics dict (with the cache, for the next fit)."""
    X = np.asarray(X, float)
    n_all, d = X.shape
    shape = shape  # (chains, draws): reserved; the designed probe points are independent by construction
    max_n = max_n or TF["max_fit_points"]
    rng = np.random.default_rng(seed)
    if n_all > max_n:
        X = X[rng.choice(n_all, max_n, replace=False)]
    n = len(X)
    cnt = _GradCounter(cand)                                  # the probe gradients are warm-up cost: count them
    pen = max(TF["bic"], 0.5 * math.log(n))
    chain = bool(TF["quad"])
    with nullcontext():
        varying = set()
        if hetero and cand is not None and spec is not None and cache is None:
            probe = X[rng.choice(n, min(n, int(TF["geom_probe_points"])), replace=False)]
            sl = np.log(local_geometry(cnt, spec, probe)[0])
            varying = {i for i in range(1, d) if np.isfinite(sl[:, i]).mean() >= 0.5 and float(np.nanstd(sl[:, i])) > float(TF["scale_tol"])}
        if not varying and cache is None:                              # nothing scale-dependent: exact affine whitening
            tf, n_hetero, _, n_chain = _sequential_fit(X, X[:0], X[:0, :d], X[:0, :d], set(), None, None, None, None, ridge, pen,
                                                       float(TF["tmin"]), False, chain, chain_cols=chain_cols)
            return tf, {"hetero_coords": 0, "fit_points": int(n), "varying": [], "probe_points": 0, "diag": [],
                        "fit_grad": cnt.n, "chain_coords": n_chain, "cache": None}
        # pass 1 (draws only): defines the z-space of the design and starts pass 2
        tf0, _, _, n0 = _sequential_fit(X, X[:0], X[:0, :d], X[:0, :d], set(), None, None, None, None, ridge, pen,
                                       float(TF["tmin"]), False, chain, chain_cols=chain_cols)   # affine pass
        if cache is None:
            # designed probe points: independent perturbations of every z-coordinate, mapped back to the target space
            n_q = min(n, int(TF["max_probe_points"]))
            Zd = np.clip(rng.standard_normal((n_q, d)), -float(TF["probe_clip"]), float(TF["probe_clip"]))   # the typical set of z-space
            Q = _tf_forward_np(tf0, Zd)
            if n0 > 0:                                       # chain terms: the forward map explodes in the corners of the z-cube,
                with np.errstate(over="ignore", invalid="ignore"):   # which are not the typical set -- drop what lies far outside
                    far = ~np.all(np.isfinite(Q), axis=1) | np.any(np.abs(Q) > float(TF["probe_range"]) * np.abs(X).max(axis=0)[None, :], axis=1)
                Q, Zd = Q[~far], Zd[~far]
                n_q = len(Q)
            cols = sorted(varying)
            sg, mm = local_geometry(cnt, spec, Q, cols=cols)
            sigQ = np.full((n_q, d), np.nan); muQ = np.full((n_q, d), np.nan)
            sigQ[:, cols] = sg; muQ[:, cols] = mm
            cache = {"cols": cols, "Q": Q, "sigQ": sigQ, "muQ": muQ, "tilt": {}}
        cols, Q, sigQ, muQ = cache["cols"], cache["Q"], cache["sigQ"], cache["muQ"]
        # pass 2: scale-dependent coordinates on the designed points, affine coordinates on the draws
        tf, n_hetero, diag, n_chain = _sequential_fit(X, Q, sigQ, muQ, set(cols), tf0, cnt, spec, rng, ridge, pen,
                                                      float(TF["tmin"]), True, chain, tilt_cache=cache["tilt"],
                                                      chain_cols=chain_cols)
    return tf, {"hetero_coords": n_hetero, "fit_points": int(n), "varying": cols, "probe_points": int(len(Q)), "diag": diag,
                "fit_grad": cnt.n, "chain_coords": n_chain, "cache": cache}




def chain_earned(tf, X, mean, sd):
    """The chain coordinates of the map `tf` whose predecessor model has EARNED its place: it predicts the draws X
    (rows, target space, not used for the fit) better than no model at all -- the coordinate's mean `mean` and
    standard deviation `sd` on the fit draws.  Returns the set of coordinates that keep their model.

    The notebook's target-level rule (a chain target gives every coordinate the predecessor model) is right for a
    chain, where every coordinate's predecessor is its parent.  A PRODUCT of chains (five independent Rosenbrock
    pairs) passes the same rule -- half of its coordinates are links -- and the other coordinates then get a model
    fitted to noise: harmless in the bulk, wrong in the tails, and it hands the target a narrow conditional that the
    map was meant to remove.  No threshold on the gate can tell the two apart (true links of 7.5 nats exist, non-links
    of 22), so this is not a threshold but a prediction on unseen draws: the gain, in nats, of the fitted model over
    the plain mean and spread of the coordinate.  A true link gains thousands (conditional scatter 0.2 against a
    marginal spread of 2.4); a model fitted to noise loses on average, whatever the strength it showed in-sample."""
    m = Map(tf)
    if m.tf is None or len(m.chain) == 0:
        return set()
    X = np.asarray(X, float)
    Z = m.inverse(X)
    keep = set()
    for i in m.chain:
        pred = m.a[i] + Z[:, :i] @ m.C[i, :i] + m.u[i] * X[:, i - 1] + m.v[i] * X[:, i - 1] ** 2
        r = (X[:, i] - pred) / np.exp(m.e[i])
        r0 = (X[:, i] - mean[i]) / sd[i]
        gain = 0.5 * float(np.sum(r0 * r0 - r * r)) + len(X) * math.log(sd[i] / np.exp(m.e[i]))
        if gain >= 0.0:
            keep.add(int(i))
    return keep


class Map:
    """A fitted map as the arrays the kernel needs: sampling space z' -> target space x.
    `tf`: the fitter's coefficient vector (None: the identity).  `inner`: an optional dense affine layer (A, mu) in
    front of it, x = T(A z' + mu), fitted from the gradients of the draws (`dense_layer`).  Logarithms of determinants
    add up, so the mapped density is log p(T(A z' + mu)) + log |det DT| + log |det A|: a bijection for any A with a
    non-zero determinant, and the kernel stays exact whatever the fit returns."""

    def __init__(self, tf=None, inner=None):
        self.A, self.A_inv, self.mu, self.logdet_inner = None, None, None, 0.0
        if inner is not None:
            self.A, self.mu = np.asarray(inner[0], float), np.asarray(inner[1], float)
            self.A_inv = np.asarray(inner[2], float) if len(inner) > 2 else solve_triangular(self.A, np.eye(self.A.shape[0]), lower=False)
            self.logdet_inner = float(np.sum(np.log(np.abs(np.diag(self.A)))))
        self.tf = None if tf is None else np.asarray(tf, float)
        if self.tf is None:
            self.d = None if self.A is None else int(self.A.shape[0])
            return
        tf = self.tf
        d = self.d = int(round((-5.0 + math.sqrt(25.0 + 8.0 * len(tf))) / 4.0))     # len = 2 d^2 + 5 d
        assert 2 * d * d + 5 * d == len(tf)
        self.a, self.e = tf[:d], tf[2 * d:3 * d]
        self.C = tf[3 * d:3 * d + d * d].reshape(d, d)
        self.B = tf[3 * d + d * d:3 * d + 2 * d * d].reshape(d, d)
        self.u, self.v = _tf_chain_terms(tf, d)
        self.beta = self.B.sum(axis=0)                        # d log |det DT| / d z_j = beta_j
        self.chain = np.flatnonzero((self.u != 0.0) | (self.v != 0.0))

    def forward(self, Zp):
        """Sampling space -> target space, a batch."""
        Z = np.asarray(Zp, float)
        if self.A is not None:
            Z = Z @ self.A.T + self.mu
        return Z if self.tf is None else _tf_forward_np(self.tf, Z)

    def inverse(self, X):
        """Target space -> sampling space, a batch."""
        Z = np.asarray(X, float)
        if self.tf is not None:
            Z = _tf_inverse_np(self.tf, Z)
        if self.A is not None:
            Z = (Z - self.mu) @ self.A_inv.T
        return Z

    def _lam(self, lam, X):
        """In place: lam_i = g_i + gamma_{i+1} lam_{i+1}, gamma_i = u_i + 2 v_i x_{i-1} (rows are points)."""
        for i in self.chain[::-1]:
            lam[..., i - 1] += (self.u[i] + 2.0 * self.v[i] * X[..., i - 1]) * lam[..., i]
        return lam

    def _gz(self, lam, lv, Z):
        """g_z = beta + (C + diag(sigma) + diag(sigma z) B)^T lam, the adjoint of the triangular map (lam, lv, Z: one
        point, or rows of points)."""
        s = np.exp(lv)
        if lam.ndim == 1:
            return self.beta + lam * s + self.C.T @ lam + (lam * (s * Z)) @ self.B
        return self.beta[None, :] + lam * s + lam @ self.C + (lam * (s * Z)) @ self.B

    def mapped(self, row):
        """The density the kernel runs on: log p(x(z')) + log |det Dx/Dz'| and its gradient, one point per call,
        `row(x) -> (log p(x), grad log p(x))`."""
        if self.tf is None and self.A is None:
            return row

        def f(zp):
            with np.errstate(over="ignore", invalid="ignore"):
                z = zp if self.A is None else self.A @ zp + self.mu
                if self.tf is None:
                    lp, gz = row(z)
                    return lp + self.logdet_inner, gz if self.A is None else self.A.T @ gz
                lv = np.clip(self.e + self.B @ z, -600.0, 350.0)
                s = np.exp(lv)
                x = self.a + self.C @ z + s * z
                for i in self.chain:                                # x_i needs the finished x_{i-1}
                    xm = x[i - 1]
                    x[i] += self.u[i] * xm + self.v[i] * xm * xm
                lp, g = row(x)
                gz = self._gz(self._lam(np.array(g, float), x), lv, z)
                return lp + float(lv.sum()) + self.logdet_inner, gz if self.A is None else self.A.T @ gz
        return f

    def mapped_batch(self, row, Zp):
        """The same on a batch (the fitter's proposal rating): uses `row.batch` when available."""
        with np.errstate(over="ignore", invalid="ignore"):
            Z = np.asarray(Zp, float)
            if self.A is not None:
                Z = Z @ self.A.T + self.mu
            if self.tf is None:
                if hasattr(row, "batch"):
                    lp, gz = row.batch(Z)
                else:
                    out = [row(z) for z in Z]
                    lp, gz = np.array([o[0] for o in out]), np.array([o[1] for o in out], float)
                return lp + self.logdet_inner, gz if self.A is None else gz @ self.A
            X = _tf_forward_np(self.tf, Z)
            if hasattr(row, "batch"):
                lp, gx = row.batch(X)
            else:
                out = [row(x) for x in X]
                lp, gx = np.array([o[0] for o in out]), np.array([o[1] for o in out], float)
            lv = np.clip(self.e[None, :] + Z @ self.B.T, -600.0, 350.0)
            gz = self._gz(self._lam(np.array(gx, float), X), lv, Z)
            return lp + lv.sum(axis=1) + self.logdet_inner, gz if self.A is None else gz @ self.A

    def grad_z(self, Z, X, G):
        """Target-space gradients G (n, d) at the points X = T(z) -> gradients in the transport's own space z (the
        inner layer, if any, is left out: z, not z')."""
        if self.tf is None:
            return np.asarray(G, float)
        Z = np.asarray(Z, float)
        lv = np.clip(self.e[None, :] + Z @ self.B.T, -600.0, 350.0)
        return self._gz(self._lam(np.array(G, float), np.asarray(X, float)), lv, Z)

    def grad_x(self, zp, gzp):
        """The other way round, one point: the target-space gradient from the gradient of the mapped density at zp."""
        gz = np.asarray(gzp, float) if self.A is None else self.A_inv.T @ np.asarray(gzp, float)
        if self.tf is None:
            return gz
        z = np.array(zp, float) if self.A is None else self.A @ zp + self.mu
        x = _tf_forward_np(self.tf, z[None, :])[0]
        lv = np.clip(self.e + self.B @ z, -600.0, 350.0)
        s = np.exp(lv)
        J0 = self.C + np.diag(s) + self.B * (s * z)[:, None]   # d x_i / d z_j without the chain links: C_ij + B_ij sigma_i z_i, sigma_i on the diagonal
        lam = solve_triangular(J0.T, gz - self.beta, lower=False)
        g = lam.copy()
        for i in self.chain:
            g[i - 1] = lam[i - 1] - (self.u[i] + 2.0 * self.v[i] * x[i - 1]) * lam[i]
        return g


def dense_layer(Z, G):
    """The dense affine layer of a map from the gradients of the draws: the least-squares JACOBIAN of the score.
    Z: draws (n, d) in the transport's space; G: their gradients (n, d) there -- every draw of the kernel carries
    one, so this costs no density evaluation.  M = argmin || G_c + Z_c M^T ||^2, i.e. g ~ -M (z - mu).

    When the score is a linear field the log density is quadratic and M is the inverse covariance -- EXACTLY: every
    draw satisfies g_j = -M (z_j - mu), so little more than d draws determine it whatever the mixing, against the
    sqrt(d / n) noise of a covariance estimated from positions alone (for a 100-dimensional Gaussian with a 1e4 range
    of eigenvalues, no affordable number of draws resolves the stiff directions).  The linearity is measured as the
    degrees-of-freedom-corrected R^2 of the regression; below 0.995 the layer is a metric like any other, shrunk
    toward a scaled identity by max(0.1, 1 - R^2), and more if M is not positive definite.
    With a linear field the mean follows exactly as well: mu = mean(z) + M^{-1} mean(g) (a Newton step from the mean).
    Returns ((A, mu), info) with A A^T = M^{-1} -- z' = A^{-1} (z - mu) is then unit Gaussian -- or (None, info)."""
    n, d = Z.shape
    if n < d + 2:
        return None, {"n": int(n), "ell": float("nan"), "lam": float("nan")}
    zc, gc = Z - Z.mean(axis=0), G - G.mean(axis=0)
    M = -np.linalg.solve(zc.T @ zc + 1e-9 * float(np.trace(zc.T @ zc)) / d * np.eye(d), zc.T @ gc)
    M0 = 0.5 * (M + M.T)
    rss = float(((gc + zc @ M0.T) ** 2).sum())
    tss = float((gc * gc).sum())
    ell = 1.0 - (rss / max(n - d - 1, 1)) / max(tss / (n - 1), 1e-300)
    lam = 0.0 if ell >= 0.995 else max(0.1, 1.0 - ell)
    scale = float(np.exp(np.mean(np.log(np.maximum(np.diag(M0), 1e-300)))))
    for _ in range(120):                                   # positive definite and usable? otherwise shrink more
        w = np.linalg.eigvalsh(M0)
        if w[0] > 0.0 and w[-1] <= 1e8 * max(w[0], 1e-300):
            break
        lam = min(1.0, lam + 0.05)
        M0 = (1.0 - lam) * M0 + lam * scale * np.eye(d) if lam < 1.0 else scale * np.eye(d)
        if lam >= 1.0:
            break
    U = np.linalg.cholesky(M0).T                          # M0 = U^T U
    A = solve_triangular(U, np.eye(d), lower=False)       # A A^T = U^{-1} U^{-T} = M0^{-1}
    A[np.abs(A) < 1e-13 * np.abs(np.diag(A)).max()] = 0.0
    mu = Z.mean(axis=0) + (np.linalg.solve(M0, G.mean(axis=0)) if lam == 0.0 else 0.0)
    return (A, mu, U), {"n": int(n), "ell": float(ell), "lam": float(lam), "cond": float(w[-1] / max(w[0], 1e-300))}


class RowDensity:
    """The fitter's view of a target given as a row callable: `logp_grad(spec, X, tf)` on a batch of rows, every row
    through the callable (so a MeteredTarget counts them all).  `spec` is unused; `tf` maps the rows first (a
    coefficient vector or a Map)."""

    def __init__(self, row):
        self.row = row

    def logp_grad(self, spec, X, tf=None):
        return (tf if isinstance(tf, Map) else Map(tf)).mapped_batch(self.row, X)


XT_MAXK = 512


def fit_proposal(density, tf, X, X_extra=None, var_known=False):
    """The frozen independence proposal for the exact mixture step.

    X: warm-up draws of all chains (chains, draws, dim) in the target space; tf: the final map (coefficient vector or
    Map); var_known: its sampling space is unit Gaussian by construction (a dense layer from a linear score field), so
    the components take mean 0 and variance 1 instead of estimates; X_extra: draws of an
    earlier warm-up stage (same number of chains), used as additional chains when given.  Three candidate mixtures of
    diagonal Gaussians in the sampling space (one per chain, one per cluster of chains, the clusters at several
    scales) are rated by the ACCEPTANCE an independence sampler would have with them, E[min(1, r(z'))] with r = pi / q,
    estimated from the draws and from real proposal samples; the smallest mixture within the rating's noise of the best
    is used.  The component masses come from importance weights pi / q averaged (winsorised) over a component's draws.
    Returns (proposal, info); the proposal is None when no candidate is finite."""
    C, n, d = X.shape
    if var_known:
        # Linear score field (R^2 >= 0.995, lam == 0): the sampling space is unit Gaussian by construction.
        # _weight_quality still audits the proposal directly against the exact mapped density.
        prop = {"logw": np.zeros(1), "cumw": np.ones(1), "mean": np.zeros((1, d)),
                "sd": np.ones((1, d)), "log_var": np.zeros((1, d))}
        return prop, {"K": 1, "cand": "unit", "acc_pred": 1.0, "nclusters": 1, "kurt": 0.0}
    if X_extra is not None:                                   # earlier draws too: they cover regions a chain has left since
        n = min(n, X_extra.shape[1])
        X = np.concatenate([X_extra[:, -n:], X[:, -n:]], axis=0)
        C = X.shape[0]
    m = tf if isinstance(tf, Map) else Map(tf)
    Z = m.inverse(X.reshape(C * n, d)).reshape(C, n, d)                          # the draws in the sampling space
    lpZ = np.asarray(density.logp_grad(None, Z.reshape(-1, d), m)[0], float).reshape(C, n)   # log pi there
    flat = Z.reshape(C * n, d)
    lpf = lpZ.reshape(C * n)
    step = max(1, (C * n) // int(MH["select"]))
    sub = np.arange(0, C * n, step)                           # a systematic subsample rates the candidates
    inflate = float(MH["inflate"])
    mu, var = Z.mean(axis=1), Z.var(axis=1, ddof=1)

    def mass(logw0, M, V, members):                           # component masses by importance (winsorised), then floors
        r0 = lpf - _log_mix(flat, logw0, M, V)                # log pi / q at the draws
        lo, hi = np.percentile(r0, [5.0, 95.0])
        rc = np.clip(r0, lo - 3.0, hi + 3.0)                  # one tail draw must not own a component
        comp = np.zeros(C, dtype=int)                         # draws are chain-major: chain -> component
        for k, m in enumerate(members):
            comp[m] = k
        idx = np.repeat(comp, n)
        cnt = np.bincount(idx, minlength=len(members))
        lw = np.bincount(idx, weights=np.exp(np.maximum(rc, -700.0)), minlength=len(members)) / np.maximum(cnt, 1)
        if not np.all(np.isfinite(lw)) or not lw.sum() > 0.0:
            lw = np.ones(len(members))
        w = lw / lw.sum()
        w = np.maximum(w, float(MH["wfloor"]) / len(w))
        return w / w.sum()

    def sample_q(logw, M, V, nq, seed):                       # draws from a candidate proposal
        rng = np.random.default_rng([seed, 12345])
        w = np.exp(logw - logaddexp_np(logw))
        j = np.minimum(np.searchsorted(np.cumsum(w), rng.random(nq)), len(w) - 1)
        return M[j] + np.sqrt(V[j]) * rng.standard_normal((nq, d))

    # candidate 1: one Gaussian per chain (traces tails and curved regions);  candidate 2: one per cluster of chains
    # (a unimodal target gets a single, well-estimated component);  candidate 3: the clusters at several scales.
    Mc, Vc, memc = _chain_components(Z)
    nclu = len(memc)
    if var_known:                                           # the layer knows: no estimation noise to inflate for
        Mc = np.zeros_like(Mc); Vc = np.ones_like(Vc); mu = np.zeros_like(mu); var = np.ones_like(var)
    cands = [("chains", mu, var, [np.array([c]) for c in range(C)], None)]
    scales = tuple(float(v) for v in MH["scales"])
    if nclu < C:
        cands.append(("clusters", Mc, Vc, memc, None))
    if len(scales) > 1 and nclu * len(scales) <= XT_MAXK:
        sw = np.asarray(MH["scale_w"], float)
        cands.append(("scales", np.concatenate([Mc] * len(scales)), np.concatenate([Vc * sc * sc for sc in scales]),
                      memc * len(scales), np.tile(np.log(sw / sw.sum()), nclu)))
    rated, n_q = [], 0
    for name, Mcand, Vcand, memb, lw0 in cands:
        Kc = len(memb)
        Mcand = np.asarray(Mcand, float)
        Vcand = np.asarray(Vcand, float) * (1.0 if var_known else inflate)
        Vcand = np.maximum(Vcand, 1e-12)
        if Kc > XT_MAXK or not np.all(np.isfinite(Mcand)) or not np.all(np.isfinite(Vcand)):
            continue
        logw0 = np.full(Kc, -math.log(Kc)) if lw0 is None else lw0
        rd = lpf[sub] - _log_mix(flat[sub], logw0, Mcand, Vcand)     # log pi / q at the draws
        rw = np.exp(rd - rd.max())
        ess = float(rw.sum() ** 2 / max(1e-300, (rw * rw).sum() * len(rw)))     # importance ESS fraction (diagnostic)
        Zq = sample_q(logw0, Mcand, Vcand, int(MH["acc_points"]), 0)
        n_q += len(Zq)
        rq = np.asarray(density.logp_grad(None, Zq, tf)[0], float) - _log_mix(Zq, logw0, Mcand, Vcand)   # ... at real proposals
        rq = np.where(np.isnan(rq), -np.inf, rq)                     # a proposal where the density vanishes is rejected
        acc = float(np.exp(np.minimum(rq[None, :] - rd[:, None], 0.0)).mean())   # E[min(1, r(z') / r(z))]
        rated.append((acc, ess, Kc, name, Mcand, Vcand, memb, logw0))
    info = {"n_grad": int(C * n) + n_q, "nclusters": nclu}
    if not rated:
        return None, dict(info, K=0)
    if MH.get("force") is not None:                           # test hook: a named candidate, whatever its rating
        rated = [r for r in rated if r[3] == MH["force"]] or rated
    best = max(r[0] for r in rated)
    tol = max(float(MH["acc_tol"]), float(MH["acc_rel"]) * best)   # differences below the estimate's noise are no evidence
    e, isess, K, name, M, V, members, logw0 = min((r for r in rated if r[0] >= best - tol), key=lambda r: r[2])
    if name == "scales":                                      # cluster masses by importance, split by the scale shares
        wc = mass(np.full(nclu, -math.log(nclu)), Mc, np.maximum(np.asarray(Vc, float) * (1.0 if var_known else inflate), 1e-12), memc)
        sw = np.asarray(MH["scale_w"], float) / np.sum(MH["scale_w"])
        w = (wc[None, :] * sw[:, None]).ravel()
    else:
        w = mass(logw0, M, V, members)
    zs = (flat - flat.mean(axis=0)) / np.maximum(flat.std(axis=0), 1e-300)
    info.update(K=K, cand=name, acc_pred=e, is_ess=isess,
                acc_pred_all={r[3]: r[0] for r in rated}, is_ess_all={r[3]: r[1] for r in rated},
                kurt=float(np.clip(np.mean(zs ** 4) - 3.0, -3.0, None)))       # tail weight of the draws
    w = np.asarray(w, float) / np.sum(w)
    prop = {"cumw": np.cumsum(w), "logw": np.log(np.maximum(w, 1e-300)), "mean": M, "sd": 1.0 / np.sqrt(V),
            "log_var": np.log(V)}
    prop["cumw"][-1] = 1.0
    return prop, info


def logaddexp_np(a):
    m = np.max(a)
    return m + math.log(np.sum(np.exp(a - m)))
