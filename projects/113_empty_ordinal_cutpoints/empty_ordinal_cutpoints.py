"""
projects/113_empty_ordinal_cutpoints/empty_ordinal_cutpoints.py

Issue #11 (Proposal A3): exact prefix-integral marginalization and backward
restoration of an ordered cutpoint block in an Albert-Chib cumulative ordinal
model, with an emphasis on consecutive empty categories that share a common
feasible gap.

The conditional law of the cutpoint block given the latent utilities is

    p(c | v)  propto  1{c_1 < ... < c_m} * prod_j w_j(c_j),
    w_j(s) = b_j(s) * 1{[L_j, U_j]}(s),

where L_j is the largest utility at or below category j and U_j is the
smallest utility above category j.  Empty categories make consecutive windows
identical, so the ordering constraint (not the windows) is what couples the
cutpoints.  The exact block mass is H_m(+inf) of the prefix recursion

    H_0(t) = 1,     H_j(t) = int_{-inf}^t w_j(s) H_{j-1}(s) ds.

Because H_j is itself the antiderivative of the backward-sampling weight, the
conditional CDF of c_j given c_{j+1} is simply H_j(s) / H_j(c_{j+1}).  That
gives an exact i.i.d. backward sampler by polynomial inversion, with no MH
acceptance step and no random-walk mixing.

Weights b_j are piecewise-polynomial on an anchored support [0, 1].  Each w_j
is represented in a Bernstein local basis on its own window [L_j, U_j] and
converted to monomial coefficients on the shared breakpoint grid, so H_j is a
piecewise polynomial of bounded degree.  All coefficient arithmetic uses
jax.numpy in float64 (enabled via ``import shared``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True

assert jax.config.jax_enable_x64, (
    "empty_ordinal_cutpoints.py requires jax_enable_x64=True for stable prefix integrals."
)


# ---------------------------------------------------------------------------
# Bernstein / monomial local polynomial helpers (NumPy, small degree)
# ---------------------------------------------------------------------------


def bernstein_to_monomial(beta: np.ndarray, length: float) -> np.ndarray:
    """Bernstein coefficients on [0, length] -> monomial coeffs in z = s - lo.

    b(z) = sum_k beta_k * C(d,k) * xi^k (1-xi)^(d-k),  xi = z/length.
    """
    beta = np.asarray(beta, dtype=np.float64)
    d = len(beta) - 1
    a = np.zeros(d + 1, dtype=np.float64)
    for k, bk in enumerate(beta):
        for r in range(d - k + 1):
            a[k + r] += bk * math.comb(d, k) * math.comb(d - k, r) * ((-1.0) ** r)
    return np.array([a[n] / (length**n) for n in range(d + 1)], dtype=np.float64)


def shift_polynomial(coeffs: np.ndarray, shift: float) -> np.ndarray:
    """Re-express p(z) = sum_n coeffs[n] z^n as p(shift + x) in x."""
    coeffs = np.asarray(coeffs, dtype=np.float64)
    n = len(coeffs)
    out = np.zeros(n, dtype=np.float64)
    for k in range(n):
        for p in range(k, n):
            out[k] += coeffs[p] * math.comb(p, k) * (shift ** (p - k))
    return out


def default_bernstein_shape(m: int, degree: int, tilt: float = 0.0) -> np.ndarray:
    """Nonnegative Bernstein coefficients; tilt=0 recovers a uniform prior."""
    if degree == 0:
        return np.ones((m, 1), dtype=np.float64)
    k = np.arange(degree + 1, dtype=np.float64)
    beta = 1.0 + tilt * (k - 0.5 * degree) / max(degree, 1)
    beta = np.clip(beta, 0.05, None)
    return np.tile(beta, (m, 1))


# ---------------------------------------------------------------------------
# Prefix-integral operator
# ---------------------------------------------------------------------------


def _polyval(coeffs: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Horner evaluation of a padded coefficient vector at scalar x."""
    out = coeffs[-1]
    for k in range(len(coeffs) - 2, -1, -1):
        out = out * x + coeffs[k]
    return out


@partial(jax.jit, static_argnames=("degree",))
def _prefix_recursion(
    w_coeff: jnp.ndarray, seg_len: jnp.ndarray, degree: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact piecewise-polynomial prefix integrals on a breakpoint grid.

    ``w_coeff[j, s, :]`` are monomial coefficients of w_{j+1} on segment s in
    the local coordinate x = t - t_s.  Returns H[0..m] per segment (padded)
    and the total block mass (H_m evaluated past the last breakpoint).
    """
    m, n_seg, _ = w_coeff.shape
    dcap = 1 + m * (degree + 1) + 2
    H = jnp.zeros((m + 1, n_seg, dcap), dtype=jnp.float64)
    H = H.at[0, :, 0].set(1.0)
    div = jnp.arange(1, dcap, dtype=jnp.float64)

    for j in range(m):
        cum = jnp.asarray(0.0, dtype=jnp.float64)  # H_{j+1} at left grid edge
        for s in range(n_seg):
            prod = jnp.zeros((dcap,), dtype=jnp.float64)
            for a in range(degree + 1):
                prod = prod.at[a:dcap].add(w_coeff[j, s, a] * H[j, s, : dcap - a])
            integ = jnp.zeros((dcap,), dtype=jnp.float64)
            integ = integ.at[1:].set(prod[:-1] / div)
            integ = integ.at[0].add(cum)
            H = H.at[j + 1, s].set(integ)
            cum = _polyval(integ, seg_len[s])
    return H, cum


@dataclass(frozen=True)
class CutpointProblem:
    """Data-derived feasible windows for the ordered cutpoint block.

    ``bounds[j] = [L_j, U_j]`` after intersection with the anchored support
    [0, 1].  ``shape[j, k]`` are Bernstein coefficients of b_j on its window;
    degree 0 is the uniform (piecewise-constant) prior.
    """

    bounds: jnp.ndarray  # (m, 2)
    degree: int = 0
    shape: jnp.ndarray | None = None

    @property
    def m(self) -> int:
        return int(self.bounds.shape[0])

    def weight_at(self, j0: int, s: np.ndarray) -> np.ndarray:
        """Evaluate w_{j0+1}(s) directly (independent of the recursion)."""
        lo, hi = np.asarray(self.bounds[j0], dtype=np.float64)
        s = np.asarray(s, dtype=np.float64)
        if not (hi > lo):
            return np.zeros_like(s)
        inside = (s >= lo) & (s <= hi)
        if self.degree == 0:
            return inside.astype(np.float64)
        xi = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
        beta = np.asarray(self.shape[j0], dtype=np.float64)
        d = self.degree
        val = np.zeros_like(s, dtype=np.float64)
        for k, bk in enumerate(beta):
            val += bk * math.comb(d, k) * (xi**k) * ((1.0 - xi) ** (d - k))
        return np.where(inside, val, 0.0)


@dataclass(frozen=True)
class PrefixState:
    """Frozen prefix-integral operator for one cutpoint problem."""

    problem: CutpointProblem
    H: jnp.ndarray  # (m+1, n_seg, dcap)
    edges: np.ndarray  # (n_seg+1,) breakpoints in [0, 1]
    block_mass: jnp.ndarray  # scalar

    @property
    def m(self) -> int:
        return self.problem.m

    def H_at(self, j: int, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate H_j(t) (1-based j) on the correct polynomial piece."""
        t = np.asarray(t, dtype=np.float64)
        scalar = t.ndim == 0
        tt = np.atleast_1d(t)
        idx = np.clip(np.searchsorted(self.edges, tt, side="right") - 1, 0, len(self.edges) - 2)
        x = tt - self.edges[idx]
        coeffs = np.asarray(self.H[j, idx], dtype=np.float64)  # (n, dcap)
        out = coeffs[:, -1].copy()
        for k in range(coeffs.shape[1] - 2, -1, -1):
            out = out * x + coeffs[:, k]
        return float(out[0]) if scalar else out

    def cdf(self, j: int, s: float | np.ndarray, cap: float) -> float | np.ndarray:
        """Exact conditional CDF P(c_j <= s | c_j < cap), 1-based j.

        cap = +inf (use ``float('inf')``) for the top cutpoint.
        """
        denom = float(self.block_mass) if (j == self.m and not np.isfinite(cap)) else float(
            self.H_at(j, min(cap, self.edges[-1]))
        )
        num = np.asarray(self.H_at(j, s), dtype=np.float64)
        return np.asarray(num / denom)


def build_prefix_state(problem: CutpointProblem) -> PrefixState:
    """Build the exact piecewise-polynomial prefix-integral operator."""
    bounds = np.asarray(problem.bounds, dtype=np.float64)
    m, degree = problem.m, int(problem.degree)
    pts = np.concatenate([np.array([0.0, 1.0]), bounds.ravel()])
    edges = np.unique(pts[np.isfinite(pts)])
    edges = edges[(edges >= 0.0) & (edges <= 1.0)]
    if len(edges) < 2 or edges[0] > 0.0 or edges[-1] < 1.0:
        raise ValueError("Feasible windows must lie inside the anchored support [0, 1].")
    n_seg = len(edges) - 1

    shape = problem.shape
    if shape is None:
        shape = default_bernstein_shape(m, degree)
    shape = np.asarray(shape, dtype=np.float64)
    if shape.shape != (m, degree + 1):
        raise ValueError(f"shape must have shape {(m, degree + 1)}, got {shape.shape}")

    w = np.zeros((m, n_seg, degree + 1), dtype=np.float64)
    for j in range(m):
        lo, hi = bounds[j]
        if not (hi > lo):
            continue
        mono = bernstein_to_monomial(shape[j], hi - lo)
        for s in range(n_seg):
            a, b = edges[s], edges[s + 1]
            if a >= lo - 1e-14 and b <= hi + 1e-14:
                w[j, s] = shift_polynomial(mono, a - lo)

    H, mass = _prefix_recursion(jnp.asarray(w), jnp.asarray(np.diff(edges)), degree)
    return PrefixState(problem=problem, H=H, edges=edges, block_mass=mass)


def block_mass(bounds: Any, degree: int = 0, shape: np.ndarray | None = None) -> float:
    """Exact integrated cutpoint-block mass H_m(+inf) (convenience wrapper)."""
    problem = CutpointProblem(
        bounds=jnp.asarray(bounds, dtype=jnp.float64),
        degree=degree,
        shape=None if shape is None else jnp.asarray(shape, dtype=jnp.float64),
    )
    return float(build_prefix_state(problem).block_mass)


# ---------------------------------------------------------------------------
# Exact backward conditional sampler (i.i.d. draws, no MH)
# ---------------------------------------------------------------------------


def _invert_prefix(
    state: PrefixState,
    j: int,
    targets: np.ndarray,
    caps: np.ndarray,
    denoms: np.ndarray,
    n_steps: int = 48,
) -> np.ndarray:
    """Invert H_j at a batch of quantile targets, each with its own upper cap.

    For draw d the effective breakpoint list is [edges_0, ..., edges_{ins-1},
    caps_d], where ins is the first grid edge >= caps_d.  Beyond that column
    the cumulative values are +inf so ``searchsorted`` cannot escape the
    feasible interval.  The polynomial piece on the truncated segment is the
    same H_j polynomial as on the enclosing grid segment.
    """
    edges = np.asarray(state.edges, dtype=np.float64)
    n_seg = len(edges) - 1
    n = len(targets)
    cum_edges = np.asarray(state.H_at(j, edges), dtype=np.float64)
    ins = np.clip(np.searchsorted(edges, caps, side="left"), 1, n_seg)

    cols = np.arange(n_seg + 1)[None, :]
    full = cols <= (ins - 1)[:, None]
    E = np.where(full, np.broadcast_to(edges, (n, n_seg + 1)), np.inf)
    C = np.where(full, np.broadcast_to(cum_edges, (n, n_seg + 1)), np.inf)
    rows = np.arange(n)
    E[rows, ins] = caps
    C[rows, ins] = denoms

    # First column whose cumulative strictly exceeds the target.  Strict '>'
    # skips the flat cum_edges stretches produced by zero-weight segments.
    seg = np.clip(np.argmax(C > np.asarray(targets)[:, None], axis=1) - 1, 0, n_seg - 1)
    lo = np.take_along_axis(E, seg[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(E, (seg + 1)[:, None], axis=1)[:, 0]
    lo_j = jnp.asarray(lo, dtype=jnp.float64)
    hi_j = jnp.asarray(hi, dtype=jnp.float64)
    origin = lo_j  # polynomial coefficients live in x = t - segment_start
    tgt_j = jnp.asarray(targets, dtype=jnp.float64)
    coeffs = jnp.asarray(state.H[j, seg], dtype=jnp.float64)  # (n, dcap)

    for _ in range(n_steps):
        mid = 0.5 * (lo_j + hi_j)
        x = mid - origin
        val = coeffs[:, -1]
        for k in range(coeffs.shape[1] - 2, -1, -1):
            val = val * x + coeffs[:, k]
        above = val > tgt_j
        hi_j = jnp.where(above, mid, hi_j)
        lo_j = jnp.where(above, lo_j, mid)
    return np.asarray(0.5 * (lo_j + hi_j))


def sample_block(
    key: jax.Array,
    bounds: Any,
    n: int,
    degree: int = 0,
    shape: np.ndarray | None = None,
    state: PrefixState | None = None,
) -> tuple[np.ndarray, PrefixState]:
    """Draw n i.i.d. cutpoint vectors from p(c | v) by backward restoration.

    For j = m, ..., 1 sample c_j by inverse-CDF of w_j H_{j-1} restricted to
    c_j < c_{j+1}; the top cutpoint uses the full block mass as denominator.
    """
    if state is None:
        state = build_prefix_state(
            CutpointProblem(
                bounds=jnp.asarray(bounds, dtype=jnp.float64),
                degree=degree,
                shape=None if shape is None else jnp.asarray(shape, dtype=jnp.float64),
            )
        )
    m = state.m
    edges = state.edges
    cuts = np.empty((n, m), dtype=np.float64)
    caps = np.full(n, edges[-1], dtype=np.float64)
    for j in range(m, 0, -1):
        u = np.asarray(jax.random.uniform(key, shape=(n,), dtype=jnp.float64))
        key, _ = jax.random.split(key)
        denoms = (
            np.full(n, float(state.block_mass))
            if j == m
            else np.asarray(state.H_at(j, np.minimum(caps, edges[-1])), dtype=np.float64)
        )
        eff_caps = np.where(j == m, edges[-1], caps)
        cj = _invert_prefix(state, j, u * denoms, eff_caps, denoms)
        cuts[:, j - 1] = cj
        caps = cj
    return cuts, state


def scalar_gibbs_chain(
    key: jax.Array,
    start: np.ndarray,
    state: PrefixState,
    n_sweeps: int,
    burn_in: int = 0,
    thin: int = 1,
) -> np.ndarray:
    """Baseline: scalar truncated-Gibbs sweeps for the uniform-weight case.

    Each c_j is refreshed from its full conditional, Uniform on
    [max(L_j, c_{j-1}), min(U_j, c_{j+1})].  Starts from a stationary draw
    (the caller passes exact backward samples) to give the baseline the
    benefit of the doubt when measuring mixing.
    """
    if int(state.problem.degree) != 0:
        raise ValueError("scalar_gibbs_chain baseline is defined for degree-0 weights only.")
    c = np.array(start, dtype=np.float64, copy=True)
    n, m = c.shape
    bounds = np.asarray(state.problem.bounds, dtype=np.float64)
    us = np.asarray(
        jax.random.uniform(key, shape=(n_sweeps + burn_in, n, m), dtype=jnp.float64)
    )
    kept: list[np.ndarray] = []
    for sweep in range(n_sweeps + burn_in):
        for j in range(m):
            lower = np.maximum(bounds[j, 0], c[:, j - 1] if j > 0 else bounds[j, 0])
            upper = np.minimum(bounds[j, 1], c[:, j + 1] if j < m - 1 else bounds[j, 1])
            width = np.maximum(upper - lower, 0.0)
            c[:, j] = lower + us[sweep, :, j] * width
        if sweep >= burn_in and (sweep - burn_in) % thin == 0:
            kept.append(c.copy())
    return np.stack(kept, axis=1)  # (n, n_kept, m)


__all__ = [
    "CutpointProblem",
    "PrefixState",
    "bernstein_to_monomial",
    "shift_polynomial",
    "default_bernstein_shape",
    "build_prefix_state",
    "block_mass",
    "sample_block",
    "scalar_gibbs_chain",
]
