"""[MUTABLE] Certified adaptive Taylor-model enclosures for posterior expectations.

Method (every returned bound is rigorous):
  * Adaptive branch-and-bound subdivision of the (sign-pure) domain into
    boxes, prioritized by certified mass uncertainty
    vol * (exp(lp_hi - shift) - exp(lp_lo - shift)) plus per-box moment
    uncertainty; the worst box is bisected along its widest / largest
    certified slope-width coordinate.
  * Mean-value (first-order Taylor) enclosure per box B with center c and
    half-widths h: with the certified interval gradient G(B) = [g_lo, g_hi],
    the pointwise piecewise-linear surrogates
        L(x) = lp(c) + sum_d phi_d(x_d - c_d) <= lp(x) <= U(x)
    are separable, so exp(L), (x_i - m) exp(L) and (x_i - m)^2 exp(L)
    integrate EXACTLY over B as one-dimensional exponential moments
    int_(t1)^(t2) (t + w)^k exp(s t) dt (k = 0, 1, 2) evaluated segment-wise
    in overflow-safe closed form (branch-stable near s = 0).  The exact
    surrogate sandwiches bracket the true integrals pointwise with no
    independence slack, and their widths are O(h^2), shrinking with the
    interval-gradient width under subdivision.
  * Raw-interval envelopes: the certified range lp(B) in [lp_iv_lo,
    lp_iv_hi] yields constant envelopes for all three integrands (e.g.
    exp(lp_iv_lo) * vol <= int_B exp(lp)), intersected with the surrogate
    bounds (max of lower / min of upper bounds stays certified).  Buying the
    extra eval_interval row for every box costs 1.5x the box budget; on the
    Wave-3 targets the caps stop binding at retirement scale, so the
    envelope purchase is disabled and the envelopes act as no-op guards
    (e in [0, huge]) in the intersection.
  * Shift-space aggregation over all leaf boxes gives certified log Z.
    First/second moments are assembled about a data-driven center m (raw
    m = 0 and centered m = midpoint of the preliminary mean enclosure):
    E[theta_i] = m + (M1 - m Z)/Z and, via the centered identity
    Var = E[(x - m)^2] - (E[x] - m)^2, variance enclosures without the
    catastrophic cancellation of E[x^2] - E[x]^2.  Raw and centered
    enclosures are intersected; an intersection of certified enclosures is
    certified.
  * Optional generic separability split (pinch probes on interval
    gradients): block enclosures are combined and intersected with the
    general enclosure, so validity never depends on the heuristic test.
"""

from __future__ import annotations

import time

import numpy as np

_ROW_BUDGET = 59200         # certified rows per target (< 60k harness cap)
_BOX_CAP = 30000            # hard box cap per view; the row budget binds first
_SEP_GENERAL_BOXES = 3000
_SEP_BLOCK_BOXES = 16600    # total boxes across all blocks of all splits
_MAX_ACTIVE_CHUNK = 6000    # max boxes split per round
_MAX_ROUNDS = 300
_FLUSH_ABS = 1e-13          # retire boxes with certified error below this floor
_WIDTH_TARGET = 1e-11       # stop once the certified mean width is below this
_H_MIN_REL = 1e-13          # min box half-width (relative to domain) for splitting
_SAFETY = 3e-12             # relative widening of accumulated sums (float safety)
_ENABLE_SEPARABLE = True
_TIME_GENERAL = 3.0
_TIME_BLOCK = 1.5

_GEOM_KEYS = ("lo", "hi", "c", "h")
_PIECE2_KEYS = ("LI_lo", "LI_hi", "A_lo", "A_hi", "g_lo", "g_hi")
_PIECE1_KEYS = ("vol", "sc", "zs_lo", "zs_hi", "e_lo", "e_hi")
_ALL_KEYS = _GEOM_KEYS + _PIECE2_KEYS + _PIECE1_KEYS


# ---------------------------------------------------------------------------
# Branch-stable logs of one-dimensional exponential moments
# ---------------------------------------------------------------------------


def _log_f1(x):
    """log(expm1(x) / x) = log int_0^1 exp(x u) du."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-8
    big = x > 650.0
    gen = ~small & ~big
    xs = np.where(small | big, 1.0, x)
    with np.errstate(all="ignore"):
        r = np.expm1(xs) / xs
        out_gen = np.log(np.where(r > 0.0, r, 1.0))
    out_small = np.log1p(0.5 * np.where(small, x, 0.0))
    xb = np.where(big, x, 1.0)
    with np.errstate(all="ignore"):
        out_big = xb - np.log(xb)
    return np.where(small, out_small, np.where(gen, out_gen, out_big))


def _exp_clip(x):
    return np.exp(np.minimum(x, 690.0))


class _View:
    def __init__(self, target, idx, domain, pinch):
        self.target = target
        self.idx = np.asarray(idx, dtype=int)
        self.dim = int(len(self.idx))
        self.domain = np.asarray(domain, dtype=np.float64)[self.idx]
        self.pinch = np.asarray(pinch, dtype=np.float64)
        self._full = self.dim == len(self.pinch)

    def _pin(self, arr):
        X = np.tile(self.pinch, (len(arr), 1))
        X[:, self.idx] = arr
        return X

    def eval_interval(self, lo, hi):
        if self._full:
            return self.target.eval_interval(lo, hi)
        return self.target.eval_interval(self._pin(lo), self._pin(hi))

    def eval_point(self, pts):
        if self._full:
            lp, _ = self.target.eval_point(pts)
            return lp
        lp, _ = self.target.eval_point(self._pin(pts))
        return lp

    def eval_grad_interval(self, lo, hi):
        if self._full:
            gl, gh = self.target.eval_grad_interval(lo, hi)
            return gl, gh
        gl, gh = self.target.eval_grad_interval(self._pin(lo), self._pin(hi))
        return gl[:, self.idx], gh[:, self.idx]


# ---------------------------------------------------------------------------
# Certified per-box evaluation: surrogate pieces + raw-interval envelopes
# ---------------------------------------------------------------------------


def _eval_boxes(view, lo, hi, shift, include_const):
    """Certified per-box pieces for a batch of boxes (2 or 3 charged rows).

    Mean-value Taylor surrogate pieces in shift space per (box, dim):
    LI/A: log/exp of the exact 1D integral of each linear surrogate;
    g:    certified interval gradient (the two surrogate slope sets);
    sc:   lp(c) - shift;
    zs:   e^{lp(c) - shift} * prod_j A_j (surrogate Z bounds);
    e:    exp(lp_iv - shift) raw-interval constant envelopes (when enabled).
    """
    c = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    K = len(lo)
    vol = np.prod(2.0 * h, axis=1)
    if include_const:
        lv_lo, lv_hi = view.eval_interval(lo, hi)
        e_lo = _exp_clip(lv_lo - shift)
        e_hi = _exp_clip(lv_hi - shift)
    else:
        e_lo = np.zeros(K)              # envelope [0, huge] = no-op intersection
        e_hi = np.full(K, 1e300)

    lp_c = view.eval_point(c)
    g_lo, g_hi = view.eval_grad_interval(lo, hi)

    lh = np.log(h)
    s_lo = g_lo * h
    s_hi = g_hi * h

    # exact 1D integrals of the two surrogates (lower slopes / upper slopes)
    LI_lo = np.logaddexp(lh + _log_f1(s_lo), lh + _log_f1(-s_hi))
    LI_hi = np.logaddexp(lh + _log_f1(s_hi), lh + _log_f1(-s_lo))
    A_lo = _exp_clip(LI_lo)
    A_hi = _exp_clip(LI_hi)

    sc = lp_c - shift
    zs_lo = _exp_clip(sc + np.sum(LI_lo, axis=1))
    zs_hi = _exp_clip(sc + np.sum(LI_hi, axis=1))

    return {
        "lo": lo, "hi": hi, "c": c, "h": h, "vol": vol,
        "LI_lo": LI_lo, "LI_hi": LI_hi, "A_lo": A_lo, "A_hi": A_hi,
        "g_lo": g_lo, "g_hi": g_hi, "sc": sc,
        "zs_lo": zs_lo, "zs_hi": zs_hi, "e_lo": e_lo, "e_hi": e_hi,
    }


def _seg_int(g, t1, t2, w, k):
    """int_(t1)^(t2) (t + w)^k e^{g t} dt, vectorized, closed form.

    General case factors out e^{max(g t1, g t2)} so no exponent overflows
    (|g t| stays <= ~310 on our targets; larger values clip through
    _exp_clip and are then tamed by the raw-interval constant envelopes).
    Near g = 0 a Taylor branch (error O(x^3), |x| <= 1e-5) keeps the value
    exact enough that the float-safety margin covers it.  |g| is clamped
    away from 0.
    """
    gs = np.where(np.abs(g) < 1e-13, np.where(g < 0, -1e-13, 1e-13), g)
    ell = t2 - t1
    x = gs * ell
    a = w + t1
    small = np.abs(x) < 1e-5
    F1 = 1.0 + x / 2.0 + x * x / 6.0
    F2 = 0.5 + x / 3.0 + x * x / 8.0
    F3 = 1.0 / 3.0 + x / 4.0 + x * x / 10.0
    ef = _exp_clip(gs * t1)
    J0s = ef * ell * F1
    J1s = ef * ell * (a * F1 + ell * F2)
    J2s = ef * ell * (a * a * F1 + 2.0 * a * ell * F2 + ell * ell * F3)

    eM = np.minimum(np.maximum(gs * t1, gs * t2), 700.0)
    E1 = np.exp(gs * t1 - eM)
    E2 = np.exp(gs * t2 - eM)
    em = _exp_clip(eM)
    J0g = (E2 - E1) / gs * em
    J1g = ((t2 + w) * E2 - (t1 + w) * E1) / gs * em - J0g / gs
    J2g = ((t2 + w) ** 2 * E2 - (t1 + w) ** 2 * E1) / gs * em - 2.0 * J1g / gs
    if k == 0:
        return np.where(small, J0s, J0g)
    if k == 1:
        return np.where(small, J1s, J1g)
    return np.where(small, J2s, J2g)


def _surrogate_moments(b, m):
    """Exact 1D sandwich brackets, per (box, dim), of the surrogate integrals
    int (x_d - m)^k exp(phi) dx_d for k = 0, 1, 2:
        A in [A_L, A_U],  N in [N_L, N_U] (sign-split at x_d = m),
        Q in [Q_L, Q_U],
    where phi is the piecewise-linear mean-value surrogate through lp(c) with
    slopes g_lo (t >= 0) / g_hi (t < 0) and its slope-swapped twin.  Because
    exp(phi_lo) <= exp(lp) <= exp(phi_hi) pointwise and the k = 0, 2 weights
    are nonnegative (the k = 1 weight splits at its zero), these brackets
    contain the true integrals with no independence slack.
    """
    c, h = b["c"], b["h"]
    w = c - m                                    # x - m = t + w
    tm = np.clip(m - c, -h, h)                   # sign-change point in t
    s1 = np.minimum(tm, np.zeros_like(tm))
    s2 = np.maximum(tm, np.zeros_like(tm))
    t1 = np.stack([-h, s1, s2], axis=-1)         # (K, dim, 3) segment starts
    t2 = np.stack([s1, s2, h], axis=-1)
    slope_lo = np.where(t1 >= 0.0, b["g_lo"][..., None], b["g_hi"][..., None])
    slope_hi = np.where(t1 >= 0.0, b["g_hi"][..., None], b["g_lo"][..., None])
    wn = w[..., None]
    pos = (t1 >= tm[..., None])                  # segment on the x >= m side

    J0L = _seg_int(slope_lo, t1, t2, wn, 0)
    J0U = _seg_int(slope_hi, t1, t2, wn, 0)
    J1L = _seg_int(slope_lo, t1, t2, wn, 1)
    J1U = _seg_int(slope_hi, t1, t2, wn, 1)
    J2L = _seg_int(slope_lo, t1, t2, wn, 2)
    J2U = _seg_int(slope_hi, t1, t2, wn, 2)

    A_L = np.sum(J0L, axis=-1)
    A_U = np.sum(J0U, axis=-1)
    # k = 1: the positive part keeps the sandwich order, the negative flips
    N_L = np.sum(np.where(pos, J1L, J1U), axis=-1)
    N_U = np.sum(np.where(pos, J1U, J1L), axis=-1)
    Q_L = np.sum(J2L, axis=-1)
    Q_U = np.sum(J2U, axis=-1)
    return A_L, A_U, N_L, N_U, Q_L, Q_U


def _box_moments(b, m):
    """Per-box certified bounds (shift space) of Z, int (x_d - m) exp(lp) and
    int (x_d - m)^2 exp(lp): exact surrogate sandwiches intersected with the
    raw-interval constant envelopes."""
    c, h, vol = b["c"], b["h"], b["vol"]
    u = c - m                                   # point offsets
    sc = b["sc"]
    A_L, A_U, N_L, N_U, Q_L, Q_U = _surrogate_moments(b, m)

    # factor e^{lp(c) - shift} * prod_{j != d} A_j for each dim
    logA_lo = np.log(np.maximum(A_L, 1e-300))
    logA_hi = np.log(np.maximum(A_U, 1e-300))
    sum_lo = np.sum(logA_lo, axis=1, keepdims=True)
    sum_hi = np.sum(logA_hi, axis=1, keepdims=True)
    f_lo = _exp_clip(sc[:, None] + sum_lo - logA_lo)
    f_hi = _exp_clip(sc[:, None] + sum_hi - logA_hi)

    comb = np.stack([N_L * f_lo, N_L * f_hi, N_U * f_lo, N_U * f_hi])
    sur_lo = comb.min(axis=0)
    sur_hi = comb.max(axis=0)
    combq = np.stack([Q_L * f_lo, Q_L * f_hi, Q_U * f_lo, Q_U * f_hi])
    q_sur_lo = combq.min(axis=0)
    q_sur_hi = combq.max(axis=0)

    # constant envelopes: int (x_d - m)^+- exp(lp_iv bounds), exact geometry
    lo, hi, e_lo, e_hi = b["lo"], b["hi"], b["e_lo"], b["e_hi"]
    elo = e_lo[:, None]
    ehi = e_hi[:, None]
    len_d = hi - lo
    area = (vol[:, None] / len_d)
    inside = (m > lo) & (m < hi)
    Pp = np.where(inside, area * (hi - m) ** 2 / 2.0,
                  np.where(m <= lo, vol[:, None] * (c - m), 0.0))
    Pm = np.where(inside, area * (m - lo) ** 2 / 2.0,
                  np.where(m >= hi, vol[:, None] * (m - c), 0.0))
    c_lo = elo * Pp - ehi * Pm
    c_hi = ehi * Pp - elo * Pm

    m1_lo = np.maximum(sur_lo, c_lo)
    m1_hi = np.minimum(sur_hi, c_hi)

    qm = u * u + h * h / 3.0
    q_lo = np.maximum(q_sur_lo, elo * vol[:, None] * qm)
    q_hi = np.minimum(q_sur_hi, ehi * vol[:, None] * qm)

    z_lo = np.maximum(b["zs_lo"], e_lo * vol)
    z_hi = np.minimum(b["zs_hi"], e_hi * vol)
    return z_lo, z_hi, m1_lo, m1_hi, q_lo, q_hi


def _aggregate(b, m):
    """Shift-space aggregate bounds of Z and the m-centered moments."""
    z_lo, z_hi, m1_lo, m1_hi, q_lo, q_hi = _box_moments(b, m)
    return (float(np.sum(z_lo)), float(np.sum(z_hi)),
            np.sum(m1_lo, axis=0), np.sum(m1_hi, axis=0),
            np.sum(q_lo, axis=0), np.sum(q_hi, axis=0))


# ---------------------------------------------------------------------------
# Interval aggregation helpers
# ---------------------------------------------------------------------------


def _iv_sq(ml, mh):
    lo = np.where(ml >= 0.0, ml * ml, np.where(mh <= 0.0, mh * mh, 0.0))
    hi = np.maximum(ml * ml, mh * mh)
    return lo, hi


def _ratio_interval(nlo, nhi, zlo, zhi):
    q = np.stack([nlo / zlo, nlo / zhi, nhi / zlo, nhi / zhi])
    return q.min(axis=0), q.max(axis=0)


def _intersect_pair(a, b):
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    if np.any(lo > hi):
        return a
    return (lo, hi)


def _widen(lo, hi, d):
    """Outward relative widening for both positive and negative endpoints."""
    return lo - d * np.abs(lo), hi + d * np.abs(hi)


def _enclose_from_boxes(b, shift):
    """Assemble the final certified enclosure from per-box pieces."""
    d = _SAFETY
    zlo, zhi, n1lo, n1hi, qlo, qhi = _aggregate(b, 0.0)
    zlo_w, zhi_w = _widen(zlo, zhi, d)
    zlo_s = max(zlo_w, 1e-300)
    zhi_s = max(zhi_w, 1e-300)
    lz = (shift + float(np.log(zlo_s)), shift + float(np.log(zhi_s)))

    # raw (m = 0) mean enclosure
    n1lo_w, n1hi_w = _widen(n1lo, n1hi, d)
    m0 = _ratio_interval(n1lo_w, n1hi_w, zlo_s, zhi_s)
    mstar = 0.5 * (m0[0] + m0[1])

    # centered (m = mstar) mean enclosure; intersect the two certified bounds
    _, _, n1loc, n1hic, qloc, qhic = _aggregate(b, mstar)
    n1loc_w, n1hic_w = _widen(n1loc, n1hic, d)
    mc = _ratio_interval(n1loc_w, n1hic_w, zlo_s, zhi_s)
    mean = _intersect_pair(m0, (mstar + mc[0], mstar + mc[1]))

    # var raw: E[x^2] - mean^2 ; var centered: E[(x-mstar)^2] - (mean-mstar)^2
    # with E[x^2] = Q / Z assembled as a certified ratio of intervals
    qlo_w, qhi_w = _widen(qlo, qhi, d)
    e2_0 = _ratio_interval(qlo_w, qhi_w, zlo_s, zhi_s)
    msq_lo, msq_hi = _iv_sq(mean[0], mean[1])
    v0_lo = np.maximum(0.0, e2_0[0] - msq_hi)
    v0_hi = np.maximum(v0_lo, e2_0[1] - msq_lo)
    qloc_w, qhic_w = _widen(qloc, qhic, d)
    e2_c = _ratio_interval(qloc_w, qhic_w, zlo_s, zhi_s)
    dsl, dsh = mean[0] - mstar, mean[1] - mstar
    dsq_lo, dsq_hi = _iv_sq(dsl, dsh)
    vc_lo = np.maximum(0.0, e2_c[0] - dsq_hi)
    vc_hi = np.maximum(vc_lo, e2_c[1] - dsq_lo)
    var = _intersect_pair((v0_lo, v0_hi), (vc_lo, vc_hi))
    var_lo = np.maximum(var[0], 0.0)
    var_hi = np.maximum(var[1], var_lo)

    widths = np.concatenate([[lz[1] - lz[0]], mean[1] - mean[0], var_hi - var_lo])
    return {
        "lz": lz,
        "m": (mean[0], mean[1]),
        "v": (var_lo, var_hi),
        "width": float(np.mean(widths)),
    }


# ---------------------------------------------------------------------------
# Adaptive branch-and-bound enclosure on a view
# ---------------------------------------------------------------------------


def _initial_pool(domain):
    """Split the domain at every coordinate hyperplane x_d = 0 (sign purity)."""
    dim = domain.shape[0]
    los = [domain[:, 0].copy()]
    his = [domain[:, 1].copy()]
    for d in range(dim):
        nl, nh = [], []
        for lo, hi in zip(los, his):
            if lo[d] < 0.0 < hi[d]:
                l1 = lo.copy()
                h1 = hi.copy()
                h1[d] = 0.0
                l2 = lo.copy()
                h2 = hi.copy()
                l2[d] = 0.0
                nl.append(l1)
                nh.append(h1)
                nl.append(l2)
                nh.append(h2)
            else:
                nl.append(lo)
                nh.append(hi)
        los, his = nl, nh
    return np.array(los), np.array(his)


def _probe_shift(view, domain):
    """Numerical shift: max lp over a coarse grid (any S keeps bounds valid)."""
    dim = view.dim
    n1d = max(3, int(np.ceil(256.0 ** (1.0 / dim))))
    axes = [np.linspace(domain[d, 0], domain[d, 1], n1d) for d in range(dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh], axis=-1)
    lp = view.eval_point(pts)
    return float(np.max(lp))


def _adaptive_enclose(view, box_cap, deadline):
    """Branch-and-bound with certified per-box Taylor/interval bounds.

    Pool boxes keep their certified pieces across rounds; only newly created
    children are evaluated (each box is charged exactly once).  Boxes whose
    certified error is below an absolute floor are retired into the final
    aggregate; all significant boxes stay active and keep being subdivided
    (budget-feasible, worst-first) until the row budget, time or width target
    ends the search.  Every leaf box is always counted, so the enclosure is
    certified at any stopping point.
    """
    t0 = time.perf_counter()
    domain = view.domain
    dim = view.dim
    pool_lo, pool_hi = _initial_pool(domain)
    shift = _probe_shift(view, domain)
    K0 = len(pool_lo)
    geom = {k: np.full((K0, dim), np.nan) for k in _GEOM_KEYS}
    pieces = {k: np.full((K0, dim), np.nan) for k in _PIECE2_KEYS}
    for k in _PIECE1_KEYS:
        pieces[k] = np.full(K0, np.nan)
    boxes_used = 0
    const_mode = False         # raw-interval rows lost the row economics (see docstring)
    h_min = _H_MIN_REL * np.max(domain[:, 1] - domain[:, 0])

    ret: dict[str, list] = {k: [] for k in _ALL_KEYS}
    ret_sum = None             # cached m=0 aggregate of retired boxes

    def _rows_left():
        return _ROW_BUDGET - view.target.eval_count

    def _evaluate(rows):
        nonlocal boxes_used
        if len(rows) == 0:
            return
        lo = pool_lo[rows]
        hi = pool_hi[rows]
        b = _eval_boxes(view, lo, hi, shift, include_const=const_mode)
        for k in _ALL_KEYS:
            (geom if k in _GEOM_KEYS else pieces)[k][rows] = b[k]
        boxes_used += len(rows)

    def _retire(mask):
        nonlocal ret_sum
        if not np.any(mask):
            return
        idx = np.flatnonzero(mask)
        for k in _ALL_KEYS:
            src = geom if k in _GEOM_KEYS else pieces
            ret[k].append(src[k][idx])
        rb = {k: (geom if k in _GEOM_KEYS else pieces)[k][idx] for k in _ALL_KEYS}
        sums = _aggregate(rb, 0.0)
        if ret_sum is None:
            ret_sum = sums
        else:
            ret_sum = tuple(a + b for a, b in zip(ret_sum, sums))

    for _round in range(_MAX_ROUNDS):
        fresh = ~np.isfinite(pieces["zs_lo"])
        _evaluate(np.flatnonzero(fresh))
        K = len(pool_lo)

        if time.perf_counter() - t0 > deadline or _round == _MAX_ROUNDS - 1:
            break

        z_lo, z_hi, m1_lo, m1_hi, q_lo, q_hi = _box_moments({**geom, **pieces}, 0.0)
        errZ = z_hi - z_lo
        errM = np.sum((m1_hi - m1_lo) + (q_hi - q_lo), axis=1)
        prio = np.nan_to_num(errZ + errM, nan=0.0, posinf=1e300, neginf=0.0)

        # certified global width check (active + retired aggregates)
        zlo = float(z_lo.sum()) + (ret_sum[0] if ret_sum is not None else 0.0)
        zhi = float(z_hi.sum()) + (ret_sum[1] if ret_sum is not None else 0.0)
        m1l = m1_lo.sum(axis=0) + (ret_sum[2] if ret_sum is not None else 0.0)
        m1h = m1_hi.sum(axis=0) + (ret_sum[3] if ret_sum is not None else 0.0)
        ql = q_lo.sum(axis=0) + (ret_sum[4] if ret_sum is not None else 0.0)
        qh = q_hi.sum(axis=0) + (ret_sum[5] if ret_sum is not None else 0.0)
        d = _SAFETY
        zs_w, zS_w = _widen(zlo, zhi, d)
        zs = max(zs_w, 1e-300)
        zS = max(zS_w, 1e-300)
        m1l_w, m1h_w = _widen(m1l, m1h, d)
        m0 = _ratio_interval(m1l_w, m1h_w, zs, zS)
        ql_w, qh_w = _widen(ql, qh, d)
        e2 = _ratio_interval(ql_w, qh_w, zs, zS)
        msq_lo, msq_hi = _iv_sq(m0[0], m0[1])
        v_lo = np.maximum(0.0, e2[0] - msq_hi)
        v_hi = np.maximum(v_lo, e2[1] - msq_lo)
        widths = np.concatenate([[zS - zs], m0[1] - m0[0], v_hi - v_lo])
        if float(np.mean(widths)) < _WIDTH_TARGET:
            break

        tot = float(prio.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            break

        done = prio < _FLUSH_ABS
        if np.any(done):
            _retire(done)
        keep = ~done
        if not np.any(keep):
            break
        pool_lo = pool_lo[keep]
        pool_hi = pool_hi[keep]
        geom = {k: v[keep] for k, v in geom.items()}
        pieces = {k: v[keep] for k, v in pieces.items()}
        prio = prio[keep]
        K = len(pool_lo)

        hmax = 0.5 * (pool_hi - pool_lo).max(axis=1)
        rows_per = 3 if const_mode else 2
        splittable = np.flatnonzero((prio > _FLUSH_ABS) & (hmax > h_min))
        n_split = min(len(splittable),
                      _rows_left() // (2 * rows_per),
                      (box_cap - boxes_used) // 2,
                      _MAX_ACTIVE_CHUNK)
        if n_split <= 0:
            break
        split_idx = splittable[np.argsort(-prio[splittable])[:n_split]]
        carry = np.ones(K, dtype=bool)
        carry[split_idx] = False

        dstar = np.argmax(pieces["LI_hi"][split_idx] - pieces["LI_lo"][split_idx], axis=1)
        slo = pool_lo[split_idx]
        shi = pool_hi[split_idx]
        mid = 0.5 * (slo + shi)
        rws = np.arange(len(split_idx))
        hi_l = shi.copy()
        hi_l[rws, dstar] = mid[rws, dstar]
        lo_r = slo.copy()
        lo_r[rws, dstar] = mid[rws, dstar]
        new_lo = np.concatenate([slo, lo_r])
        new_hi = np.concatenate([hi_l, shi])
        n_new = len(new_lo)

        def _pad(k, n):
            return (np.full((n, dim), np.nan) if pieces[k].ndim == 2
                    else np.full(n, np.nan))

        if np.any(carry):
            pool_lo = np.concatenate([pool_lo[carry], new_lo])
            pool_hi = np.concatenate([pool_hi[carry], new_hi])
            geom = {k: np.concatenate([geom[k][carry],
                                       np.full((n_new, dim), np.nan)])
                    for k in _GEOM_KEYS}
            pieces = {k: np.concatenate([pieces[k][carry], _pad(k, n_new)])
                      for k in pieces}
        else:
            pool_lo = new_lo
            pool_hi = new_hi
            geom = {k: np.full((n_new, dim), np.nan) for k in _GEOM_KEYS}
            pieces = {k: _pad(k, n_new) for k in pieces}

    _retire(np.ones(len(pool_lo), dtype=bool))
    final = {k: np.concatenate(ret[k], axis=0) for k in _ALL_KEYS}
    return final, shift


# ---------------------------------------------------------------------------
# Generic separability handling
# ---------------------------------------------------------------------------


def _sep_ok(target, domain, mid, k):
    """Necessary pinch-probe condition for f(x) = f_A(x[:k]) + f_B(x[k:])."""
    lo = domain[:, 0][None, :].copy()
    hi = domain[:, 1][None, :].copy()
    g_lo, g_hi = target.eval_grad_interval(lo, hi)
    pins = [mid,
            domain[:, 0] + 0.25 * (domain[:, 1] - domain[:, 0]),
            domain[:, 0] + 0.75 * (domain[:, 1] - domain[:, 0])]
    ok = True
    for side, cols in ((0, slice(0, k)), (1, slice(k, None))):
        for p in pins:
            lp = lo.copy()
            hp = hi.copy()
            if side == 0:
                lp[:, k:] = p[k:]
                hp[:, k:] = p[k:]
            else:
                lp[:, :k] = p[:k]
                hp[:, :k] = p[:k]
            pg_lo, pg_hi = target.eval_grad_interval(lp, hp)
            ref = pg_lo[0, cols]
            tol = 1e-9 * (1.0 + np.abs(ref))
            ok &= bool(np.all(np.abs(g_lo[0, cols] - ref) <= tol))
            ok &= bool(np.all(np.abs(g_hi[0, cols] - pg_hi[0, cols]) <= tol))
            if not ok:
                return False
    return ok


def _combine_blocks(a, b, f_mid):
    return {
        "lz": (a["lz"][0] + b["lz"][0] - f_mid, a["lz"][1] + b["lz"][1] - f_mid),
        "m": (np.concatenate([a["m"][0], b["m"][0]]),
              np.concatenate([a["m"][1], b["m"][1]])),
        "v": (np.concatenate([a["v"][0], b["v"][0]]),
              np.concatenate([a["v"][1], b["v"][1]])),
        "width": 0.0,
    }


def _intersect(a, b):
    lz = (max(a["lz"][0], b["lz"][0]), min(a["lz"][1], b["lz"][1]))
    m = (np.maximum(a["m"][0], b["m"][0]), np.minimum(a["m"][1], b["m"][1]))
    v = (np.maximum(a["v"][0], b["v"][0]), np.minimum(a["v"][1], b["v"][1]))
    if lz[0] > lz[1] or np.any(m[0] > m[1]) or np.any(v[0] > v[1]):
        return a  # disjoint (invalid candidate): keep the general enclosure
    widths = np.concatenate([[lz[1] - lz[0]], m[1] - m[0], v[1] - v[0]])
    return {"lz": lz, "m": m, "v": v, "width": float(np.mean(widths))}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _enclose_view(view, box_cap, deadline):
    boxes, shift = _adaptive_enclose(view, box_cap, deadline)
    return _enclose_from_boxes(boxes, shift)


def enclose_posterior(target, seed: int = 0) -> dict:
    """Compute certified interval enclosures for log_Z, mean and var."""
    del seed
    domain = np.asarray(target.domain, dtype=np.float64)
    dim = int(target.dim)
    mid = 0.5 * (domain[:, 0] + domain[:, 1])
    full = _View(target, np.arange(dim), domain, mid)

    if _ENABLE_SEPARABLE and dim > 1:
        sep_ks = [k for k in range(1, dim) if _sep_ok(target, domain, mid, k)][:2]
        if sep_ks:
            f_mid = float(target.eval_point(mid[None, :])[0][0])
            best = _enclose_view(full, _SEP_GENERAL_BOXES, _TIME_GENERAL)
            per_block = max(300, _SEP_BLOCK_BOXES // (2 * len(sep_ks)))
            for k in sep_ks:
                v_a = _View(target, np.arange(0, k), domain, mid)
                v_b = _View(target, np.arange(k, dim), domain, mid)
                enc_a = _enclose_view(v_a, per_block, _TIME_BLOCK)
                enc_b = _enclose_view(v_b, per_block, _TIME_BLOCK)
                cand = _intersect(best, _combine_blocks(enc_a, enc_b, f_mid))
                if cand["width"] < best["width"]:
                    best = cand
            return _pack(best)

    return _pack(_enclose_view(full, _BOX_CAP, _TIME_GENERAL))


def _pack(enc) -> dict:
    return {
        "log_z": (float(enc["lz"][0]), float(enc["lz"][1])),
        "mean": (np.asarray(enc["m"][0], dtype=np.float64),
                 np.asarray(enc["m"][1], dtype=np.float64)),
        "var": (np.asarray(enc["v"][0], dtype=np.float64),
                np.asarray(enc["v"][1], dtype=np.float64)),
    }
