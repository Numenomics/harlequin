"""[MUTABLE] Certified adaptive Taylor-model enclosures for posterior expectations.

Method (all bounds are rigorous):
  * Adaptive branch-and-bound subdivision of the (sign-pure) domain into boxes,
    prioritized by each box's certified contribution to the global enclosure width.
  * Per box B with center c and half-width h, the mean-value (first-order
    Taylor) theorem with the certified interval gradient G(B) = [g_lo, g_hi]
    gives pointwise piecewise-linear surrogates
        L(x) = lp(c) + sum_d phi_d(x_d - c_d) <= lp(x) <= U(x),
        phi_d(t) = g_lo_d t (t >= 0), g_hi_d t (t < 0);  psi_d swaps the roles.
    Because L and U are separable, exp(L) and exp(U) integrate EXACTLY over the
    box as products of one-dimensional exponential moments
        int_0^h t^m exp(s t) dt, m = 0, 1, 2,
    evaluated in log space with branch-stable formulas.  This yields certified
    per-box bounds on Z, int x_i exp(lp), int x_i^2 exp(lp) with O(h^2) width
    (the interval-gradient width shrinks like h under subdivision).
  * Aggregating all leaf boxes and shifting by a probe-based constant S gives
    certified enclosures of log Z, E[theta_i] = M1_i / Z and
    Var[theta_i] = E[theta_i^2] - E[theta_i]^2 via interval arithmetic.
  * Optional generic separability split: if interval-gradient pinch probes show
    a candidate coordinate split factorizes the log-density, block enclosures
    are combined (products/sums of certified bounds) and intersected with the
    general enclosure.  An intersection of two certified enclosures is
    certified; if the candidate is invalid the intersection falls back to the
    general bounds, so validity never depends on the heuristic test.
"""

from __future__ import annotations

import time

import numpy as np

_MAX_BOXES = 27500          # boxes per target; 2 interval rows each (< 60k budget)
_MAX_ACTIVE_CHUNK = 6000    # max boxes split per round
_MAX_ROUNDS = 300
_FLUSH_ABS = 1e-13          # retire boxes with certified error below this floor
_WIDTH_TARGET = 1e-11       # stop once the certified mean width is below this
_H_MIN_REL = 1e-13          # min box half-width (relative to domain) for splitting
_SAFETY = 3e-12             # relative widening of accumulated sums (float safety)
_ENABLE_SEPARABLE = False
_SEP_GENERAL_BOXES = 8000
_SEP_BLOCK_BOXES = 18000    # total boxes across all blocks of one split
_TIME_GENERAL = 2.5
_TIME_BLOCK = 1.2
_NEG_HUGE = -690.0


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


def _log_f2(x):
    """log F2(x), F2 = int_0^1 u exp(x u) du = (e^x (x-1) + 1) / x^2."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    small = ax < 0.6
    big = x > 690.0
    gen = ~small & ~big
    c = (0.5, 1.0 / 3.0, 1.0 / 8.0, 1.0 / 30.0, 1.0 / 144.0, 1.0 / 840.0,
         1.0 / 5760.0, 1.0 / 45360.0, 1.0 / 403200.0, 1.0 / 3991680.0,
         1.0 / 43545600.0, 1.0 / 518918400.0, 1.0 / 6706022400.0)
    poly = c[-1]
    for ci in c[-2:0:-1]:
        poly = ci + x * poly
    poly = c[0] + x * poly
    xs = np.where(gen, x, 1.0)
    with np.errstate(all="ignore"):
        f = (np.exp(xs) * (xs - 1.0) + 1.0) / (xs * xs)
        out_gen = np.log(np.where(f > 0.0, f, 1e-300))
    xb = np.where(big, x, 1.0)
    with np.errstate(all="ignore"):
        out_big = xb - np.log(xb) + np.log1p(-1.0 / xb)
    return np.where(small, np.log(poly), np.where(gen, out_gen, out_big))


def _log_f3(x):
    """log F3(x), F3 = int_0^1 u^2 exp(x u) du = (e^x (x^2 - 2x + 2) - 2) / x^3."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    small = ax < 0.5
    big = x > 690.0
    gen = ~small & ~big
    c = (1.0 / 3.0, 1.0 / 4.0, 1.0 / 10.0, 1.0 / 36.0, 1.0 / 168.0,
         1.0 / 960.0, 1.0 / 6480.0, 1.0 / 50400.0, 1.0 / 443520.0,
         1.0 / 4354560.0, 1.0 / 47174400.0, 1.0 / 558835200.0,
         1.0 / 7185024000.0)
    poly = c[-1]
    for ci in c[-2:0:-1]:
        poly = ci + x * poly
    poly = c[0] + x * poly
    xs = np.where(gen, x, 1.0)
    with np.errstate(all="ignore"):
        f = (np.exp(xs) * (xs * xs - 2.0 * xs + 2.0) - 2.0) / (xs ** 3)
        out_gen = np.log(np.abs(np.where(f != 0.0, f, 1e-300)))
    xb = np.where(big, x, 1.0)
    with np.errstate(all="ignore"):
        out_big = xb - np.log(xb) + np.log1p(-2.0 / xb + 2.0 / (xb * xb))
    return np.where(small, np.log(poly), np.where(gen, out_gen, out_big))


def _exp_clip(x):
    return np.exp(np.minimum(x, 690.0))


# ---------------------------------------------------------------------------
# Coordinate-subset evaluation view (full target or a separable block)
# ---------------------------------------------------------------------------


class _View:
    def __init__(self, target, idx, domain, pinch):
        self.target = target
        self.idx = np.asarray(idx, dtype=int)
        self.dim = int(len(self.idx))
        self.domain = np.asarray(domain, dtype=np.float64)[self.idx]
        self.pinch = np.asarray(pinch, dtype=np.float64)
        self._full = self.dim == len(self.pinch)

    def eval_point(self, pts):
        if self._full:
            lp, _ = self.target.eval_point(pts)
            return lp
        X = np.tile(self.pinch, (len(pts), 1))
        X[:, self.idx] = pts
        lp, _ = self.target.eval_point(X)
        return lp

    def eval_grad_interval(self, lo, hi):
        if self._full:
            gl, gh = self.target.eval_grad_interval(lo, hi)
            return gl, gh
        Klo = np.tile(self.pinch, (len(lo), 1))
        Klo[:, self.idx] = lo
        Khi = np.tile(self.pinch, (len(hi), 1))
        Khi[:, self.idx] = hi
        gl, gh = self.target.eval_grad_interval(Klo, Khi)
        return gl[:, self.idx], gh[:, self.idx]


# ---------------------------------------------------------------------------
# Certified per-box bounds from the mean-value Taylor model
# ---------------------------------------------------------------------------


def _box_bounds(lp_c, g_lo, g_hi, c, h, shift):
    """Certified per-box bounds of Z, M1_i and M2_i in shift-space, all arrays."""
    lh = np.log(h)
    s_lo = g_lo * h
    s_hi = g_hi * h

    # int exp(lp) box bounds: exact integral of the piecewise-linear surrogates
    logI_lo = np.logaddexp(lh + _log_f1(s_lo), lh + _log_f1(-s_hi))
    logI_hi = np.logaddexp(lh + _log_f1(s_hi), lh + _log_f1(-s_lo))
    logZlo = lp_c - shift + logI_lo.sum(axis=1)
    logZhi = lp_c - shift + logI_hi.sum(axis=1)

    # 1D exponential t- and t^2-moments of the surrogates
    lB_lo_r = 2.0 * lh + _log_f2(s_lo)
    lB_lo_l = 2.0 * lh + _log_f2(-s_hi)
    Ti_lo = _exp_clip(lB_lo_r) - _exp_clip(lB_lo_l)
    lB_hi_r = 2.0 * lh + _log_f2(s_hi)
    lB_hi_l = 2.0 * lh + _log_f2(-s_lo)
    Ti_hi = _exp_clip(lB_hi_r) - _exp_clip(lB_hi_l)

    T2_lo = _exp_clip(np.logaddexp(3.0 * lh + _log_f3(s_lo), 3.0 * lh + _log_f3(-s_hi)))
    T2_hi = _exp_clip(np.logaddexp(3.0 * lh + _log_f3(s_hi), 3.0 * lh + _log_f3(-s_lo)))

    I_lo = _exp_clip(logI_lo)
    I_hi = _exp_clip(logI_hi)

    # int x_i exp(L) and int x_i^2 exp(L) on the box (sign-pure in each coord)
    b_lo = c * I_lo + Ti_lo
    b_hi = c * I_hi + Ti_hi
    q_lo = c * c * I_lo + 2.0 * c * Ti_lo + T2_lo
    q_hi = c * c * I_hi + 2.0 * c * Ti_hi + T2_hi

    # log of e^(lp_c - S) * prod_{d != i} I_d
    sh = (lp_c - shift)[:, None]
    logP_lo = sh + (logI_lo.sum(axis=1)[:, None] - logI_lo)
    logP_hi = sh + (logI_hi.sum(axis=1)[:, None] - logI_hi)

    # M1 bounds: positive-side boxes use (lo, hi) surrogate order, negative-side swap
    V_lo = _exp_clip(logP_lo + np.log(np.maximum(np.abs(b_lo), 1e-300)))
    V_hi = _exp_clip(logP_hi + np.log(np.maximum(np.abs(b_hi), 1e-300)))
    V_lo = np.where(b_lo >= 0.0, V_lo, -V_lo)
    V_hi = np.where(b_hi >= 0.0, V_hi, -V_hi)
    pos = b_lo >= 0.0
    m1_lo = np.where(pos, V_lo, V_hi)
    m1_hi = np.where(pos, V_hi, V_lo)

    # M2 bounds: x_i^2 >= 0 keeps the surrogate order
    m2_lo = _exp_clip(logP_lo + np.log(np.maximum(q_lo, 1e-300)))
    m2_hi = _exp_clip(logP_hi + np.log(np.maximum(q_hi, 1e-300)))

    return {
        "zlo": logZlo,
        "zhi": logZhi,
        "m1lo": m1_lo,
        "m1hi": m1_hi,
        "m2lo": m2_lo,
        "m2hi": m2_hi,
        "relw": logI_hi - logI_lo,  # per-dim certified relative width, >= 0
    }


# ---------------------------------------------------------------------------
# Interval aggregation helpers
# ---------------------------------------------------------------------------


def _iv_sq(ml, mh):
    lo = np.where(ml >= 0.0, ml * ml, np.where(mh <= 0.0, mh * mh, 0.0))
    hi = np.maximum(ml * ml, mh * mh)
    return lo, hi


def _finalize(shift, zlo, zhi, m1lo, m1hi, m2lo, m2hi):
    """Aggregate sums -> certified log_z / mean / var enclosures."""
    d = _SAFETY
    zlo = max(float(zlo) * (1.0 - d), 1e-300)
    zhi = max(float(zhi) * (1.0 + d), 1e-300)
    m1lo = np.asarray(m1lo, dtype=np.float64) * (1.0 - d)
    m1hi = np.asarray(m1hi, dtype=np.float64) * (1.0 + d)
    m2lo = np.asarray(m2lo, dtype=np.float64) * (1.0 - d)
    m2hi = np.asarray(m2hi, dtype=np.float64) * (1.0 + d)

    lz_lo = shift + float(np.log(zlo))
    lz_hi = shift + float(np.log(zhi))

    q = np.stack([m1lo / zlo, m1lo / zhi, m1hi / zlo, m1hi / zhi])
    mean_lo, mean_hi = q.min(axis=0), q.max(axis=0)
    q2 = np.stack([m2lo / zlo, m2lo / zhi, m2hi / zlo, m2hi / zhi])
    e2_lo, e2_hi = q2.min(axis=0), q2.max(axis=0)

    msq_lo, msq_hi = _iv_sq(mean_lo, mean_hi)
    var_lo = np.maximum(0.0, e2_lo - msq_hi)
    var_hi = np.maximum(var_lo, e2_hi - msq_lo)

    widths = np.concatenate([[lz_hi - lz_lo], mean_hi - mean_lo, var_hi - var_lo])
    return {
        "lz": (lz_lo, lz_hi),
        "m": (mean_lo, mean_hi),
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
    """Certified-free numerical shift: max lp over a coarse grid (any S is valid)."""
    dim = view.dim
    n1d = max(3, int(np.ceil(256.0 ** (1.0 / dim))))
    axes = [np.linspace(domain[d, 0], domain[d, 1], n1d) for d in range(dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh], axis=-1)
    lp = view.eval_point(pts)
    return float(np.max(lp))


def _adaptive_enclose(view, box_budget, deadline):
    """Branch-and-bound with certified per-box Taylor-model bounds.

    Pool boxes keep their certified bounds across rounds; only newly created
    children are evaluated (each box is charged exactly once).  Boxes whose
    certified error is below an absolute floor are retired into the final
    aggregate; all significant boxes stay active and keep being subdivided
    (budget-feasible, worst-first) until the budget, time or width target ends
    the search.  Every leaf box is always counted, so the enclosure stays
    certified at any stopping point.
    """
    t0 = time.perf_counter()
    domain = view.domain
    dim = view.dim
    pool_lo, pool_hi = _initial_pool(domain)
    shift = _probe_shift(view, domain)
    K = len(pool_lo)
    bound_keys = ("zlo", "zhi", "m1lo", "m1hi", "m2lo", "m2hi")
    bounds = {k: np.full(K, np.nan) for k in ("zlo", "zhi")}
    for k in ("m1lo", "m1hi", "m2lo", "m2hi"):
        bounds[k] = np.full((K, dim), np.nan)
    bounds["relw"] = np.full((K, dim), np.nan)
    boxes_used = 0
    h_min = _H_MIN_REL * np.max(domain[:, 1] - domain[:, 0])
    zlo_l: list = []
    zhi_l: list = []
    m1lo_l: list = []
    m1hi_l: list = []
    m2lo_l: list = []
    m2hi_l: list = []

    def _evaluate(rows):
        nonlocal boxes_used
        if len(rows) == 0:
            return
        lo = pool_lo[rows]
        hi = pool_hi[rows]
        c = 0.5 * (lo + hi)
        h = 0.5 * (hi - lo)
        lp_c = view.eval_point(c)
        g_lo, g_hi = view.eval_grad_interval(lo, hi)
        b = _box_bounds(lp_c, g_lo, g_hi, c, h, shift)
        for k in bound_keys:
            bounds[k][rows] = b[k]
        bounds["relw"][rows] = b["relw"]
        boxes_used += len(rows)

    def _retire_arrays(mask):
        if not np.any(mask):
            return
        zlo_l.append(_exp_clip(bounds["zlo"][mask]))
        zhi_l.append(_exp_clip(bounds["zhi"][mask]))
        m1lo_l.append(bounds["m1lo"][mask])
        m1hi_l.append(bounds["m1hi"][mask])
        m2lo_l.append(bounds["m2lo"][mask])
        m2hi_l.append(bounds["m2hi"][mask])

    for _round in range(_MAX_ROUNDS):
        K = len(pool_lo)
        if K == 0:
            break
        fresh = ~np.isfinite(bounds["zlo"])
        _evaluate(np.flatnonzero(fresh))

        if time.perf_counter() - t0 > deadline or _round == _MAX_ROUNDS - 1:
            break

        errZ = _exp_clip(bounds["zhi"]) - _exp_clip(bounds["zlo"])
        errM = (np.abs(bounds["m1hi"] - bounds["m1lo"]).sum(axis=1)
                + np.abs(bounds["m2hi"] - bounds["m2lo"]).sum(axis=1))
        prio = np.nan_to_num(errZ + errM, nan=0.0, posinf=1e300, neginf=0.0)

        # stop when the certified global mean width is already at tolerance
        zlo = float(_exp_clip(bounds["zlo"]).sum())
        zhi = float(_exp_clip(bounds["zhi"]).sum())
        cur = _finalize(shift, zlo, zhi, bounds["m1lo"].sum(axis=0),
                        bounds["m1hi"].sum(axis=0), bounds["m2lo"].sum(axis=0),
                        bounds["m2hi"].sum(axis=0))
        if cur["width"] < _WIDTH_TARGET:
            break

        tot = float(prio.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            break

        # retire boxes whose certified error is negligible in absolute terms
        done = prio < _FLUSH_ABS
        if np.any(done):
            _retire_arrays(done)
        keep = ~done
        if not np.any(keep):
            break
        # collapse to active pool
        pool_lo = pool_lo[keep]
        pool_hi = pool_hi[keep]
        for k in list(bound_keys) + ["relw"]:
            bounds[k] = bounds[k][keep]
        K = len(pool_lo)
        prio = prio[keep]
        hmax = 0.5 * (pool_hi - pool_lo).max(axis=1)

        # split every significant box, worst-first, as far as budget allows
        splittable = np.flatnonzero((prio > _FLUSH_ABS) & (hmax > h_min))
        n_split = min(len(splittable), (box_budget - boxes_used) // 2, _MAX_ACTIVE_CHUNK)
        if n_split <= 0:
            break
        split_idx = splittable[np.argsort(-prio[splittable])[:n_split]]
        carry_mask = np.ones(K, dtype=bool)
        carry_mask[split_idx] = False

        dstar = np.argmax(bounds["relw"][split_idx], axis=1)
        slo = pool_lo[split_idx]
        shi = pool_hi[split_idx]
        mid = 0.5 * (slo + shi)
        rows = np.arange(len(split_idx))
        hi_l = shi.copy()
        hi_l[rows, dstar] = mid[rows, dstar]
        lo_r = slo.copy()
        lo_r[rows, dstar] = mid[rows, dstar]
        n_new = 2 * len(split_idx)
        new_lo = np.concatenate([slo, lo_r])
        new_hi = np.concatenate([hi_l, shi])
        if np.any(carry_mask):
            pool_lo = np.concatenate([pool_lo[carry_mask], new_lo])
            pool_hi = np.concatenate([pool_hi[carry_mask], new_hi])
            for k in list(bound_keys) + ["relw"]:
                kb = bounds[k][carry_mask]
                pad = np.full(n_new, np.nan) if kb.ndim == 1 else np.full((n_new, dim), np.nan)
                bounds[k] = np.concatenate([kb, pad])
        else:
            pool_lo = new_lo
            pool_hi = new_hi
            for k in list(bound_keys) + ["relw"]:
                pad = np.full(n_new, np.nan) if bounds[k].ndim == 1 else np.full((n_new, dim), np.nan)
                bounds[k] = pad

    _retire_arrays(np.ones(len(pool_lo), dtype=bool))
    zlo = float(np.sum(np.concatenate(zlo_l))) if zlo_l else 0.0
    zhi = float(np.sum(np.concatenate(zhi_l))) if zhi_l else 0.0
    m1lo = np.sum(np.concatenate(m1lo_l), axis=0) if m1lo_l else np.zeros(dim)
    m1hi = np.sum(np.concatenate(m1hi_l), axis=0) if m1hi_l else np.zeros(dim)
    m2lo = np.sum(np.concatenate(m2lo_l), axis=0) if m2lo_l else np.zeros(dim)
    m2hi = np.sum(np.concatenate(m2hi_l), axis=0) if m2hi_l else np.zeros(dim)
    return _finalize(shift, zlo, zhi, m1lo, m1hi, m2lo, m2hi)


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


def _combine_blocks(a, b):
    return {
        "lz": (a["lz"][0] + b["lz"][0], a["lz"][1] + b["lz"][1]),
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
            best = _adaptive_enclose(full, _SEP_GENERAL_BOXES, _TIME_GENERAL)
            per_block = max(500, _SEP_BLOCK_BOXES // (2 * len(sep_ks)))
            for k in sep_ks:
                v_a = _View(target, np.arange(0, k), domain, mid)
                v_b = _View(target, np.arange(k, dim), domain, mid)
                enc_a = _adaptive_enclose(v_a, per_block, _TIME_BLOCK)
                enc_b = _adaptive_enclose(v_b, per_block, _TIME_BLOCK)
                cand = _intersect(best, _combine_blocks(enc_a, enc_b))
                if cand["width"] < best["width"]:
                    best = cand
            return _pack(best)

    return _pack(_adaptive_enclose(full, _MAX_BOXES, _TIME_GENERAL))


def _pack(enc) -> dict:
    return {
        "log_z": (float(enc["lz"][0]), float(enc["lz"][1])),
        "mean": (np.asarray(enc["m"][0], dtype=np.float64),
                 np.asarray(enc["m"][1], dtype=np.float64)),
        "var": (np.asarray(enc["v"][0], dtype=np.float64),
                np.asarray(enc["v"][1], dtype=np.float64)),
    }
