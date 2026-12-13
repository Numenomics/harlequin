"""Exact prefix-integral marginalization of an ordered cutpoint block (issue #11).

In an Albert-Chib cumulative ordinal model, given latent utilities v and labels
y in {1..m+1}, cutpoint c_j must lie in the window [L_j, U_j] with
L_j = max{v_i : y_i <= j} and U_j = min{v_i : y_i > j}.  Empty categories give
several cutpoints the same window, so only the ordering separates them.

The prior is an ordered product prior on the anchored support [0, 1],

    p(c) ∝ 1{c_1 < ... < c_m} prod_j b_j(c_j),

with each b_j a fixed Bernstein polynomial on [0, 1] (it does not depend on the
data).  With w_j = b_j 1_[L_j, U_j] the conditional block law given v is
∝ 1{ordered} prod_j w_j(c_j), and its mass is H_m(1) of

    H_0 = 1,    H_j(t) = int_0^t w_j(s) H_{j-1}(s) ds.

Every H_j is a piecewise polynomial on the breakpoints {0, 1} ∪ {L_j, U_j}, so
the recursion is exact up to floating point.  The conditional CDF of c_j given
c_{j+1} is H_j(s) / H_j(c_{j+1}), which gives an exact backward sampler
c_m, ..., c_1 by inverting H_j on one polynomial piece.
"""

from __future__ import annotations

import math

import numpy as np


def bernstein_to_monomial(beta: np.ndarray) -> np.ndarray:
    """Coefficients (ascending powers of s) of sum_k beta_k C(d,k) s^k (1-s)^(d-k)."""
    d = len(beta) - 1
    out = np.zeros(d + 1)
    for k, bk in enumerate(beta):
        for r in range(d - k + 1):
            out[k + r] += bk * math.comb(d, k) * math.comb(d - k, r) * (-1.0) ** r
    return out


def shift(coeffs: np.ndarray, a: float) -> np.ndarray:
    """Coefficients of p(a + x) in x, given those of p(s)."""
    n = len(coeffs)
    return np.array([sum(coeffs[p] * math.comb(p, k) * a ** (p - k) for p in range(k, n)) for k in range(n)])


def _horner(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate rows of coeffs (..., D) at x (...)."""
    out = coeffs[..., -1].copy()
    for k in range(coeffs.shape[-1] - 2, -1, -1):
        out = out * x + coeffs[..., k]
    return out


def windows_from_utilities(v: np.ndarray, y: np.ndarray, m: int) -> np.ndarray:
    """Feasible cutpoint windows [L_j, U_j] ∩ [0, 1] for labels y in {1..m+1}."""
    v, y = np.asarray(v, float), np.asarray(y)
    out = np.empty((m, 2))
    for j in range(1, m + 1):
        below, above = v[y <= j], v[y > j]
        out[j - 1] = (max(0.0, below.max()) if below.size else 0.0,
                      min(1.0, above.min()) if above.size else 1.0)
    return out


class PrefixOperator:
    """Prefix integrals H_0..H_m for windows ``bounds`` (m, 2) and prior ``beta``.

    ``beta[j]`` holds the Bernstein coefficients of b_j on [0, 1]; ``None``
    means the uniform prior b_j = 1.
    """

    def __init__(self, bounds: np.ndarray, beta: np.ndarray | None = None) -> None:
        bounds = np.asarray(bounds, dtype=np.float64)
        m = len(bounds)
        if np.any(bounds < 0.0) or np.any(bounds > 1.0):
            raise ValueError("windows must lie in the anchored support [0, 1]")
        beta = np.ones((m, 1)) if beta is None else np.asarray(beta, dtype=np.float64)
        self.m, self.bounds = m, bounds
        self.edges = np.unique(np.concatenate([[0.0, 1.0], bounds.ravel()]))
        n_seg = len(self.edges) - 1
        prior = [bernstein_to_monomial(b) for b in beta]

        self.H = [np.ones((n_seg, 1))]          # H_j per segment, local x = t - edge_s
        self.H_edges = [np.ones(n_seg + 1)]      # H_j at the breakpoints
        for j in range(m):
            lo, hi = bounds[j]
            prev = self.H[-1]
            cur = np.zeros((n_seg, prev.shape[1] + len(prior[j])))
            at_edges = [0.0]
            for s in range(n_seg):
                a, b = self.edges[s], self.edges[s + 1]
                if lo <= a and b <= hi:
                    prod = np.convolve(shift(prior[j], a), prev[s])
                    cur[s, 1:len(prod) + 1] = prod / np.arange(1, len(prod) + 1)
                cur[s, 0] = at_edges[-1]
                at_edges.append(float(_horner(cur[s], np.float64(b - a))))
            self.H.append(cur)
            self.H_edges.append(np.array(at_edges))

    @property
    def mass(self) -> float:
        """Integrated block mass H_m(1)."""
        return float(self.H_edges[-1][-1])

    def _segment(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges, t, side="right") - 1, 0, len(self.edges) - 2)

    def H_at(self, j: int, t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        s = self._segment(t)
        return _horner(self.H[j][s], t - self.edges[s])

    def cdf(self, j: int, s, cap: float = 1.0) -> np.ndarray:
        """P(c_j <= s | c_{j+1} = cap); with cap = 1 for j = m this is the marginal CDF of c_m."""
        return self.H_at(j, np.minimum(s, cap)) / self.H_at(j, cap)

    def sample(self, rng: np.random.Generator, n: int, bisection_steps: int = 60) -> np.ndarray:
        """n i.i.d. draws of (c_1..c_m) by backward inverse-CDF restoration."""
        out = np.empty((n, self.m))
        caps = np.ones(n)
        for j in range(self.m, 0, -1):
            target = rng.random(n) * self.H_at(j, caps)
            seg = np.clip(np.searchsorted(self.H_edges[j], target, side="right") - 1, 0, len(self.edges) - 2)
            lo = np.zeros(n)
            hi = np.minimum(self.edges[seg + 1], caps) - self.edges[seg]
            coeffs = self.H[j][seg]
            for _ in range(bisection_steps):
                mid = 0.5 * (lo + hi)
                above = _horner(coeffs, mid) > target
                hi = np.where(above, mid, hi)
                lo = np.where(above, lo, mid)
            caps = self.edges[seg] + 0.5 * (lo + hi)
            out[:, j - 1] = caps
        return out


def scalar_gibbs(rng: np.random.Generator, bounds: np.ndarray, start: np.ndarray, n_sweeps: int) -> np.ndarray:
    """Baseline for the uniform prior: one chain of systematic-scan truncated Gibbs.

    Each c_j is redrawn from Uniform[max(L_j, c_{j-1}), min(U_j, c_{j+1})]."""
    lo_b, hi_b = bounds[:, 0], bounds[:, 1]
    m = len(bounds)
    c = np.array(start, dtype=np.float64)
    out = np.empty((n_sweeps, m))
    u = rng.random((n_sweeps, m))
    for t in range(n_sweeps):
        for j in range(m):
            lo = max(lo_b[j], c[j - 1]) if j > 0 else lo_b[j]
            hi = min(hi_b[j], c[j + 1]) if j < m - 1 else hi_b[j]
            c[j] = lo + u[t, j] * (hi - lo)
        out[t] = c
    return out
