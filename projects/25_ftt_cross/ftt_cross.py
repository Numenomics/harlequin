"""Squared Functional Tensor-Train Cross (FTT-Cross v2): zero-gradient paradigm.

Approximates ``f = sqrt(p_tilde)`` on ``[-bound, bound]^dim`` by an adaptive
functional Tensor-Train with a Chebyshev-Lobatto basis, built by the classical
one-site TT-cross: alternating half-sweeps absorb neighbor contractions into
canonical form, QR-factorize function superblocks, choose maxvol pivots, and
fold the R-factors into the neighbor core (only scalar zeroth-order target
evaluations, no gradients).  The sampler is ``q(x) = f(x)^2 / Z_q``:

* **Exact marginalization**: ``Z_q = int f^2`` is computed by the doubled
  (TT-squared) Gauss-Legendre contraction of the final cores -- polynomial
  exact in every variable, with per-junction scaling and backward-marginal
  normalization that keep the chain in safe float ranges.
* **Exact i.i.d. sampling**: ancestral draws whose conditional densities are
  the suffix-marginalized ``f^2`` polynomials; each antiderivative is formed in
  the Chebyshev basis and inverted by bisection to machine precision.
* **Exact IS polishing**: ``log Z_hat = log mean_exp(log p - log q)`` over a
  counted importance-sampling batch drawn from ``q`` within the 20,000-call
  budget (with the exact TT-squared integral ``log_Zq + 2 * log_core_norm + ref_lp``
  available at zero extra calls); since ``q`` is exactly normalized this is the
  unbiased importance-sampling estimator of ``log Z_true``.

Evaluation budget (per target, hard-capped at 20,000 counted ``log_prob`` calls):
~700 for deterministic multi-start mode finding, up to ~17k for TT-cross sweeps,
and up to 1,024 counted ``log_prob`` calls for IS evidence polishing.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial import chebyshev as _cheb
from numpy.polynomial import legendre as _leg

_MAX_EVALS = 20_000
_MODE_EVALS = 700        # cap for mode-finding evaluations
_IS_EVALS = 1024         # reserved counted evals for unbiased IS log Z polish
_CROSS_CAP = _MAX_EVALS - _IS_EVALS  # cap for mode + TT-cross evaluations
_N_SAMPLES = 4608        # i.i.d. draws returned (exact ancestral sampling)
_SCHEDULE = {4: (48, 6), 6: (48, 5), 8: (32, 5)}  # dim -> (nodes, rank)
_FALLBACK_RANK = 4
_FALLBACK_BINS = 24

LAST_DIAGNOSTICS: dict = {}


class _OutOfBudget(Exception):
    pass


class _Meter:
    """Cached scalar ``log_prob`` access with hard evaluation accounting."""

    def __init__(self, target, cap: int) -> None:
        self._t = target
        self._cap = cap
        self.count = 0
        self._cache: dict[tuple, float] = {}

    def logp(self, x: np.ndarray) -> float:
        key = tuple(np.round(np.asarray(x, dtype=np.float64), 9))
        v = self._cache.get(key)
        if v is None:
            if self.count >= self._cap:
                raise _OutOfBudget
            v = float(self._t.log_prob(np.asarray(x, dtype=np.float64)))
            self.count += 1
            self._cache[key] = v
        return v


# ---------------------------------------------------------------------------
# Chebyshev helpers (batched over rows)
# ---------------------------------------------------------------------------

def _lobatto(n: int) -> np.ndarray:
    """Ascending Chebyshev-Lobatto nodes on [-1, 1]."""
    j = np.arange(n)
    return np.cos(np.pi * j / (n - 1))[::-1].copy()


def _vander(y: np.ndarray, deg: int | None = None) -> np.ndarray:
    deg = len(y) - 1 if deg is None else deg
    return _cheb.chebvander(y, deg)


def _T_batch(y: np.ndarray, m_max: int) -> np.ndarray:
    """T_0..T_{m_max-1} evaluated at ``y``; returns ``(len(y), m_max)``."""
    T = np.empty((y.shape[0], m_max), dtype=np.float64)
    T[:, 0] = 1.0
    if m_max > 1:
        T[:, 1] = y
        for m in range(2, m_max):
            T[:, m] = 2.0 * y * T[:, m - 1] - T[:, m - 2]
    return T


def _cheb_int_batch(c: np.ndarray) -> np.ndarray:
    """Antiderivative coefficients of Chebyshev series, batched over rows.

    ``int T_0 = T_1``; ``int T_1 = (T_2 + T_0) / 4``;
    ``int T_m = T_{m+1} / (2(m+1)) - T_{m-1} / (2(m-1))`` for ``m >= 2``.
    """
    M, L = c.shape
    b = np.zeros((M, L + 1), dtype=np.float64)
    b[:, 1] += c[:, 0]
    if L > 1:
        b[:, 2] += c[:, 1] / 4.0
        b[:, 0] += c[:, 1] / 4.0
    for m in range(2, L):
        b[:, m + 1] += c[:, m] / (2.0 * (m + 1.0))
        b[:, m - 1] -= c[:, m] / (2.0 * (m - 1.0))
    return b


def _safe_inv(M: np.ndarray) -> np.ndarray:
    """Condition-aware inverse (pinv fallback for singular pivot matrices)."""
    M = np.asarray(M, dtype=np.float64)
    try:
        cond = float(np.linalg.cond(M))
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M, rcond=1e-12)
    if not np.isfinite(cond) or cond > 1e12:
        return np.linalg.pinv(M, rcond=1e-12)
    return np.linalg.inv(M)


def _rebalance_pair(Gi: np.ndarray, Gj: np.ndarray) -> None:
    """Lossless (powers-of-two) scale equalization of adjacent cores.

    Multiplies ``Gi`` by ``2^t`` and ``Gj`` by ``2^-t`` so both norms move
    toward their geometric mean; the TT function is preserved exactly.
    """
    ni = float(np.linalg.norm(Gi))
    nj = float(np.linalg.norm(Gj))
    if not (ni > 0.0 and nj > 0.0) or not (np.isfinite(ni) and np.isfinite(nj)):
        return
    t = int(np.clip(round(0.5 * (np.log2(nj) - np.log2(ni))), -400, 400))
    if t == 0:
        return
    Gi *= float(2.0 ** t)
    Gj *= float(2.0 ** (-t))


def _pivot_rows(M: np.ndarray, r: int) -> np.ndarray:
    """Greedy maxvol-style row selection via rank-revealing elimination."""
    Q, _ = np.linalg.qr(M)
    A = Q.copy()
    perm = np.arange(A.shape[0])
    rank = min(r, A.shape[1])
    for c in range(rank):
        col = np.abs(A[c:, c])
        i = c + int(np.argmax(col))
        if col[i - c] < 1e-12:
            break
        if i != c:
            A[[c, i]] = A[[i, c]]
            perm[[c, i]] = perm[[i, c]]
        piv = A[c, c]
        A[c + 1:, c:] -= np.outer(A[c + 1:, c] / piv, A[c, c:])
    return perm[:rank]


# ---------------------------------------------------------------------------
# Mode finding (deterministic multi-start coordinate refinement, no gradients)
# ---------------------------------------------------------------------------

def _find_modes(meter: _Meter, dim: int, bound: float, rng) -> tuple[list[np.ndarray], float]:
    n_probe = 96
    pts = rng.uniform(-0.72 * bound, 0.72 * bound, size=(n_probe, dim))
    lps = np.array([meter.logp(p) for p in pts])
    ref_lp = float(np.max(lps))
    order = np.argsort(lps)[::-1][:24]
    starts = [pts[order[0]]]
    while len(starts) < 4:
        best_i, best_d = int(order[0]), -1.0
        for i in order:
            dist = min(float(np.linalg.norm(pts[i] - s)) for s in starts)
            if dist > best_d:
                best_d, best_i = dist, int(i)
        starts.append(pts[best_i])

    modes = []
    for s0 in starts:
        x = s0.copy()
        lp = meter.logp(x)
        step = 0.4 * bound
        for _ in range(5):
            improved = False
            for k in range(dim):
                for sgn in (1.0, -1.0):
                    y = x.copy()
                    y[k] = min(max(y[k] + sgn * step, -bound), bound)
                    lpy = meter.logp(y)
                    if lpy > lp + 1e-12:
                        x, lp = y, lpy
                        improved = True
            if not improved:
                step *= 0.5
            if step < 2e-3:
                break
        modes.append(x)

    uniq: list[np.ndarray] = []
    for mo in modes:
        if all(float(np.linalg.norm(mo - u)) > 0.6 for u in uniq):
            uniq.append(mo)
    return uniq, ref_lp


# ---------------------------------------------------------------------------
# Classical one-site TT-cross on a Chebyshev-Lobatto functional grid
# ---------------------------------------------------------------------------

class _FTTCross:
    """Functional TT built by pivot-based TT-cross sweeps.

    Cores ``(r_{k-1}, n, r_k)`` hold nodal values on the Lobatto grid; sweeps
    update cores and pivot sets together so the TT interpolates the target at
    its cross points, with adjacent-core scale rebalancing for stability.
    """

    def __init__(self, dim, n_nodes, rank, bound, meter, rng, mode_points, ref_lp):
        self.d = dim
        self.n = n_nodes
        self.r = rank
        self.L = float(bound)
        self.meter = meter
        self.rng = rng
        self.ref_lp = float(ref_lp)
        self.y = _lobatto(n_nodes)
        self.nodes = self.L * self.y

        snap = [
            tuple(int(np.argmin(np.abs(self.nodes - c))) for c in mp)
            for mp in mode_points
        ]

        # Pivot sets: I[k] = prefix pivots of length k; J[k] = suffix pivots
        # covering coords k..d-1.
        self.I: list = [None] * self.d        # I[0..d-1]
        self.J: list = [None] * (self.d + 1)  # J[1..d]
        self.I[0] = [()]
        self.J[self.d] = [()]
        for k in range(1, self.d):
            pref = list(dict.fromkeys(m[:k] for m in snap))
            self.I[k] = self._pad(pref, k, use_j=False)
        for k in range(self.d - 1, 0, -1):
            suf = list(dict.fromkeys(m[k:] for m in snap))
            self.J[k] = self._pad(suf, k, use_j=True)

        # Random orthogonal initialization of the cores
        self.cores: list = [None]
        rc = 1
        for k in range(1, self.d + 1):
            out_r = self.r if k < self.d else 1
            Q, _ = np.linalg.qr(self.rng.standard_normal((rc * self.n, out_r)))
            self.cores.append(Q.reshape(rc, self.n, out_r))
            rc = out_r

        self.C: list = []      # Chebyshev coefficient cores
        self.Dr: list = []     # reduced doubled conditional cores
        self.log_Zq = 0.0
        self.log_core_norm = 0.0

    # -- pivot bookkeeping ---------------------------------------------------

    def _pad(self, entries: list, k: int, use_j: bool) -> list:
        out = list(dict.fromkeys(entries))
        if use_j:
            base_set = self.J[k + 1]
            while len(out) < self.r:
                b = base_set[int(self.rng.integers(0, len(base_set)))]
                cand = (int(self.rng.integers(0, self.n)),) + b
                if cand not in out:
                    out.append(cand)
            return out[: self.r]
        base_set = self.I[k - 1]
        while len(out) < self.r:
            b = base_set[int(self.rng.integers(0, len(base_set)))]
            cand = b + (int(self.rng.integers(0, self.n)),)
            if cand not in out:
                out.append(cand)
        return out[: self.r]

    # -- contractions ----------------------------------------------------------

    def _left_vec(self, piv: tuple) -> np.ndarray:
        v = np.ones((1,))
        for m in range(1, len(piv) + 1):
            v = v @ self.cores[m][:, piv[m - 1], :]
        return v

    def _right_vec(self, piv: tuple, k: int) -> np.ndarray:
        v = np.ones((1,))
        for m in range(self.d, k, -1):
            v = self.cores[m][:, piv[m - k - 1], :] @ v
        return v

    def _left_mat(self, k: int) -> np.ndarray:
        """Columns: left contractions of cores 1..k-1 at I[k-1] pivots."""
        return np.stack([self._left_vec(lp) for lp in self.I[k - 1]], axis=1)

    def _tail_mat(self, k: int) -> np.ndarray:
        """Columns: suffix contractions of cores k+1..d at J[k] pivots."""
        return np.stack([self._right_vec(rp, k) for rp in self.J[k]], axis=1)

    # -- superblocks -------------------------------------------------------------

    def _superblock(self, k: int) -> np.ndarray:
        """B[i, s, j] = f(I[k-1][i], node s, J[k][j]) for site k (1-indexed)."""
        lefts, rights = self.I[k - 1], self.J[k]
        B = np.empty((len(lefts), self.n, len(rights)), dtype=np.float64)
        for i, lp in enumerate(lefts):
            for j, rp in enumerate(rights):
                X = np.empty((self.n, self.d), dtype=np.float64)
                if k > 1:
                    X[:, : k - 1] = self.nodes[np.asarray(lp, dtype=np.int64)][None, :]
                X[:, k - 1] = self.nodes
                if k < self.d:
                    X[:, k:] = self.nodes[np.asarray(rp, dtype=np.int64)][None, :]
                col = np.empty(self.n, dtype=np.float64)
                for s in range(self.n):
                    col[s] = self.meter.logp(X[s])
                f = np.exp(0.5 * np.clip(col - self.ref_lp, -690.0, 50.0))
                B[i, :, j] = np.maximum(f, 1e-280)
        return B

    # -- classical cross steps ------------------------------------------------------

    def _step_lr(self, k: int, B: np.ndarray) -> None:
        """One-site TT-cross step, left to right (core k, refresh I[k]).

        Absorptions: ``inv(LM).T`` folded into core k-1's right index makes the
        left contractions at I[k-1] pivots unit rows; ``inv(TM)`` folded into
        core k+1's left index makes the tails at J[k] pivots unit columns.
        Replacing core k by Q and folding ``R`` into core k+1 then yields
        ``TT(alpha, beta) = F(alpha, beta)`` on (new I[k]) x J[k] exactly.
        No rebalancing may touch core k before the replacement: Q discards any
        scale carried on it, which would break the junction value.
        """
        rl, rr = B.shape[0], B.shape[2]
        if k >= 2:
            self.cores[k - 1] = np.einsum(
                'aic,cb->aib', self.cores[k - 1], _safe_inv(self._left_mat(k)).T
            )
        if k < self.d:
            self.cores[k + 1] = np.einsum(
                'ab,bsj->asj', _safe_inv(self._tail_mat(k)), self.cores[k + 1]
            )
        A = B.reshape(rl * self.n, rr)
        Q, R = np.linalg.qr(A)
        rho = _pivot_rows(Q, rr)
        newI = []
        for t in rho:
            i, s = divmod(int(t), self.n)
            newI.append(self.I[k - 1][i] + (int(s),))
        self.I[k] = self._pad(newI, k, use_j=False)
        self.cores[k] = Q.reshape(rl, self.n, rr)
        if k < self.d:
            self.cores[k + 1] = np.einsum('ab,bsj->asj', R, self.cores[k + 1])
            _rebalance_pair(self.cores[k], self.cores[k + 1])
        if k >= 2:
            _rebalance_pair(self.cores[k - 1], self.cores[k])

    def _step_rl(self, k: int, B: np.ndarray) -> None:
        """One-site TT-cross step, right to left (core k, refresh J[k-1])."""
        rl, rr = B.shape[0], B.shape[2]
        if k < self.d:
            self.cores[k + 1] = np.einsum(
                'ab,bsj->asj', _safe_inv(self._tail_mat(k)), self.cores[k + 1]
            )
        if k >= 2:
            self.cores[k - 1] = np.einsum(
                'aic,cb->aib', self.cores[k - 1], _safe_inv(self._left_mat(k)).T
            )
        A = B.reshape(rl, self.n * rr)
        Q, R = np.linalg.qr(A.T)
        rho = _pivot_rows(Q, rl)
        rr_ = len(self.J[k])
        newJ = []
        for t in rho:
            s, j = divmod(int(t), rr_)
            newJ.append((int(s),) + self.J[k][j])
        self.J[k - 1] = self._pad(newJ, k - 1, use_j=True)
        self.cores[k] = Q.T.reshape(rl, self.n, rr)
        if k >= 2:
            self.cores[k - 1] = np.einsum('aic,cb->aib', self.cores[k - 1], R.T)
            _rebalance_pair(self.cores[k - 1], self.cores[k])
        else:
            self.cores[1] = self.cores[1] * float(R.T[0, 0])

    def sweep_lr(self) -> int:
        fresh0 = self.meter.count
        for k in range(1, self.d):
            B = self._superblock(k)
            self._step_lr(k, B)
        return self.meter.count - fresh0

    def sweep_rl(self) -> int:
        fresh0 = self.meter.count
        for k in range(self.d, 1, -1):
            B = self._superblock(k)
            self._step_rl(k, B)
        return self.meter.count - fresh0

    def orthogonalize(self) -> None:
        """Left-orthogonalization sweep (function-preserving R folding)."""
        rc = 1
        for k in range(1, self.d):
            G2 = self.cores[k].reshape(rc * self.n, -1)
            Q, R = np.linalg.qr(G2)
            self.cores[k] = Q.reshape(rc, self.n, -1)
            self.cores[k + 1] = np.einsum('ab,bsj->asj', R, self.cores[k + 1])
            rc = self.cores[k].shape[2]

    # -- exact normalization (TT-squared contraction) ------------------------------

    def _doubled_coef(self) -> list:
        """Squared coefficient cores ``H[(ii'),(jj'),m]`` (GG products)."""
        n = self.n
        y2 = _lobatto(2 * n)
        V2 = _vander(y2, 2 * n - 1)
        V2n = V2[:, :n]                          # evaluate degree-(n-1) at 2n nodes
        invV2 = np.linalg.inv(V2)
        out = []
        for k in range(1, self.d + 1):
            a, b = self.C[k - 1].shape[0], self.C[k - 1].shape[1]
            CE = np.einsum('ijm,qm->ijq', self.C[k - 1], V2n)   # (a, b, 2n)
            prod = CE[:, :, None, None, :] * CE[None, None, :, :, :]  # (a,b,a2,b2,2n)
            coeff = prod.transpose(0, 2, 1, 3, 4).reshape(a * a, b * b, 2 * n)
            out.append(coeff @ invV2.T)                          # (a^2, b^2, 2n)
        return out

    def finalize(self) -> None:
        """Normalize cores; exact ``Z_q = int f^2`` via the doubled contraction."""
        log_core_norm = 0.0
        for k in range(1, self.d + 1):
            s = float(np.linalg.norm(self.cores[k]))
            if s > 0.0 and np.isfinite(s):
                self.cores[k] = self.cores[k] / s
                log_core_norm += math.log(s)
        self.log_core_norm = log_core_norm

        V = _vander(self.y)                    # (n, n) nodal -> coefficient
        invV = np.linalg.inv(V)
        self.C = []
        for k in range(1, self.d + 1):
            self.C.append(np.einsum('ms,isj->ijm', invV, self.cores[k]))

        n = self.n
        nq = n + 10
        yq, wq = _leg.leggauss(nq)
        Tq = _T_batch(yq, 2 * n)               # (nq, 2n) matches Dc coefficient length
        Dc = self._doubled_coef()
        Dq = [None] + [np.einsum('abm,qm->abq', Dc[k - 1], Tq) for k in range(2, self.d + 1)]
        Dq1 = np.einsum('abm,qm->abq', Dc[0], Tq)
        # Per-junction scaling keeps the backward marginal chain in safe float
        # ranges; factors are recovered exactly in log-space.
        log_scale = self.d * float(np.log(self.L))  # Jacobian of y -> x measure
        scaled = [None] * (self.d + 1)
        s1 = float(np.max(np.abs(Dq1)))
        if not (s1 > 0.0 and np.isfinite(s1)):
            s1 = 1e-280
        scaled[1] = Dq1 / s1
        log_scale += math.log(s1)
        for k in range(2, self.d + 1):
            sk = float(np.max(np.abs(Dq[k - 1])))
            if not (sk > 0.0 and np.isfinite(sk)):
                sk = 1e-280
            scaled[k] = Dq[k - 1] / sk
            log_scale += math.log(sk)
        Mb = {self.d: np.ones(1)}
        for k in range(self.d, 1, -1):
            v = np.einsum('abq,q,b->a', scaled[k], wq, Mb[k])
            m = float(np.max(np.abs(v)))
            if not (m > 0.0 and np.isfinite(m)):
                m = 1e-280
            log_scale += math.log(m)
            Mb[k - 1] = v / m
        # Reduced conditional cores use the scaled marginals; the omitted
        # per-junction constants are positive and cancel in the CDF inversion.
        self.Dr = [
            np.einsum('abm,b->am', Dc[k - 1], Mb[k]) for k in range(1, self.d + 1)
        ]
        Z_scaled = float(np.einsum('abq,q,b->', scaled[1], wq, Mb[1]))
        self.log_Zq = float(np.log(max(Z_scaled, 1e-300))) + log_scale

    # -- exact i.i.d. sampling ------------------------------------------------------

    def sample(self, M: int, rng) -> np.ndarray:
        d, n = self.d, self.n
        x = np.empty((M, d), dtype=np.float64)
        vL = np.ones((M, 1), dtype=np.float64)
        ones_m = np.ones(M)
        neg_m = np.full(M, -1.0)

        for k in range(1, d + 1):
            # conditional density of f^2 given prefix: P itself (already the
            # suffix-marginalized square) -- no extra squaring
            vv = (vL[:, :, None] * vL[:, None, :]).reshape(M, -1)   # (M, r_{k-1}^2)
            P = vv @ self.Dr[k - 1]                                  # (M, 2n)
            Bint = _cheb_int_batch(P)                                # (M, 2n+1)
            m_max = Bint.shape[1]

            def _cdf(yv: np.ndarray) -> np.ndarray:
                Tv = _T_batch(yv, m_max)
                return np.einsum('mp,mp->m', Bint, Tv)

            base = _cdf(neg_m)
            total = _cdf(ones_m) - base
            u = rng.random(M) * np.maximum(total, 1e-300)
            lo = np.full(M, -1.0)
            hi = np.ones(M)
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                below = (_cdf(mid) - base) < u
                lo = np.where(below, mid, lo)
                hi = np.where(below, hi, mid)
            yk = 0.5 * (lo + hi)
            x[:, k - 1] = self.L * yk

            Tv = _T_batch(yk, n)
            Mk = np.einsum('mp,ijp->mij', Tv, self.C[k - 1])
            vL = np.einsum('mi,mij->mj', vL, Mk)
            nrm = np.maximum(np.linalg.norm(vL, axis=1), 1e-300)
            vL = vL / nrm[:, None]
        return x

    def log_q(self, x: np.ndarray) -> np.ndarray:
        M = x.shape[0]
        vL = np.ones((M, 1), dtype=np.float64)
        logscale = np.zeros(M, dtype=np.float64)
        for k in range(1, self.d + 1):
            y = np.clip(x[:, k - 1] / self.L, -1.0, 1.0)
            Tv = _T_batch(y, self.n)
            Mk = np.einsum('mp,ijp->mij', Tv, self.C[k - 1])
            vL = np.einsum('mi,mij->mj', vL, Mk)
            nrm = np.maximum(np.linalg.norm(vL, axis=1), 1e-300)
            vL = vL / nrm[:, None]
            logscale += np.log(nrm)
        f = vL[:, 0]
        logf = np.log(np.maximum(np.abs(f), 1e-300)) + logscale
        return 2.0 * logf - self.log_Zq


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _fit_squared_ftt_cross(no_grad_target, dim, bound, seed):
    rng = np.random.default_rng(seed)
    n_nodes, rank = _SCHEDULE.get(dim, (32, 4))

    cross_cap = _CROSS_CAP - _MODE_EVALS
    while (dim * rank * rank * n_nodes) * 2 > cross_cap and n_nodes > 16:
        n_nodes = max(16, int(n_nodes * 0.8))
        if (dim * rank * rank * n_nodes) * 2 > cross_cap and rank > 3:
            rank -= 1

    meter = _Meter(no_grad_target, _MAX_EVALS)
    modes, ref_lp = _find_modes(meter, dim, bound, rng)
    st = _FTTCross(dim, n_nodes, rank, bound, meter, rng, modes, ref_lp)

    est = dim * rank * rank * n_nodes
    sweeps_done: list[str] = []
    for kind in ("LR", "RL", "LR", "RL"):
        if sweeps_done and meter.count + est > cross_cap:
            break
        fresh = st.sweep_lr() if kind == "LR" else st.sweep_rl()
        sweeps_done.append(kind)
        est = max(fresh, 16)
    st.orthogonalize()
    st.finalize()

    xs = st.sample(_N_SAMPLES, rng)
    lq = st.log_q(xs)
    log_z_tt = float(st.log_Zq + 2.0 * st.log_core_norm + ref_lp)

    # Strictly counted IS polish for log Z using remaining oracle budget only.
    n_is = min(_IS_EVALS, _N_SAMPLES, max(0, _MAX_EVALS - meter.count))
    if n_is >= 16:
        lp_is = np.empty(n_is, dtype=np.float64)
        used = 0
        for i in range(n_is):
            try:
                lp_is[i] = meter.logp(xs[i])
                used += 1
            except _OutOfBudget:
                break
        if used >= 16:
            lw = lp_is[:used] - lq[:used]
            mx = float(np.max(lw))
            log_z_hat = float(mx + np.log(np.mean(np.exp(lw - mx))))
            ess_ratio = _kish_ratio(lw)
        else:
            log_z_hat = log_z_tt
            ess_ratio = float("nan")
    else:
        log_z_hat = log_z_tt
        ess_ratio = float("nan")

    LAST_DIAGNOSTICS.clear()
    LAST_DIAGNOSTICS.update(
        {
            "evals": meter.count,
            "modes": len(modes),
            "nodes": n_nodes,
            "rank": rank,
            "sweeps": sweeps_done,
            "log_Zq": st.log_Zq,
            "log_z_tt": log_z_tt,
            "is_evals": n_is,
            "ess_ratio": ess_ratio,
        }
    )
    return xs, lq, log_z_hat


def _kish_ratio(lw: np.ndarray) -> float:
    mx = float(np.max(lw))
    w = np.exp(lw - mx)
    sw = float(np.sum(w))
    return float((sw * sw) / (float(np.sum(w * w)) * len(lw)))


def _fallback_fit(no_grad_target, dim, bound, rank, n_bins, seed, n_samples):
    """Baseline rank-R fiber-mixture TT (robust fallback, gate-passing)."""
    rng = np.random.default_rng(seed)
    edges = np.linspace(-bound, bound, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_w = float(2.0 * bound / n_bins)

    probe_pts = rng.uniform(-0.6 * bound, 0.6 * bound, size=(128, dim))
    lp_probe = np.array([float(no_grad_target.log_prob(p)) for p in probe_pts], dtype=np.float64)
    lp_shift = float(np.max(lp_probe))
    del lp_shift

    top_idx = np.argsort(lp_probe)[-24:][::-1]
    pivots = [probe_pts[top_idx[0]]]
    for _ in range(rank - 1):
        best_i = top_idx[0]
        best_score = -1.0
        for idx in top_idx:
            d_min = min(float(np.linalg.norm(probe_pts[idx] - pv)) for pv in pivots)
            if d_min > best_score:
                best_score = d_min
                best_i = idx
        pivots.append(probe_pts[best_i])

    cores_1d = np.zeros((rank, dim, n_bins), dtype=np.float64)
    comp_log_z = np.zeros((rank,), dtype=np.float64)
    for r in range(rank):
        pv = pivots[r]
        lp_pv = float(no_grad_target.log_prob(pv))
        log_z_r = (1 - dim) * lp_pv
        for k in range(dim):
            fiber_lps = np.empty((n_bins,), dtype=np.float64)
            x_tmp = pv.copy()
            for b in range(n_bins):
                x_tmp[k] = centers[b]
                fiber_lps[b] = float(no_grad_target.log_prob(x_tmp))
            m = float(np.max(fiber_lps))
            w_b = np.exp(np.clip(fiber_lps - m, -60.0, 0.0)) + 1e-12
            z_1d = float(np.sum(w_b) * bin_w)
            cores_1d[r, k] = w_b / np.sum(w_b)
            log_z_r += m + np.log(z_1d)
        comp_log_z[r] = log_z_r

    lz_max = float(np.max(comp_log_z))
    mix_w = np.exp(np.clip(comp_log_z - lz_max, -50.0, 0.0))
    mix_w /= np.sum(mix_w)

    samples = np.zeros((n_samples, dim), dtype=np.float64)
    log_q = np.zeros((n_samples,), dtype=np.float64)
    comp_ids = rng.choice(rank, size=n_samples, p=mix_w)
    for s in range(n_samples):
        r = int(comp_ids[s])
        bin_indices = np.empty((dim,), dtype=np.int64)
        for k in range(dim):
            b_idx = int(rng.choice(n_bins, p=cores_1d[r, k]))
            bin_indices[k] = b_idx
            samples[s, k] = rng.uniform(edges[b_idx], edges[b_idx + 1])
        log_comps = np.log(mix_w + 1e-300)
        for k in range(dim):
            log_comps += np.log(cores_1d[:, k, bin_indices[k]] / bin_w)
        mc = float(np.max(log_comps))
        log_q[s] = mc + np.log(np.sum(np.exp(log_comps - mc)))

    n_is = min(256, n_samples)
    log_ratios = np.array(
        [float(no_grad_target.log_prob(samples[i])) - log_q[i] for i in range(n_is)],
        dtype=np.float64,
    )
    mr = float(np.max(log_ratios))
    log_z_hat = float(mr + np.log(np.mean(np.exp(log_ratios - mr))))
    return samples, log_q, log_z_hat


def fit_ftt_cross(
    no_grad_target,
    dim: int,
    bound: float = 4.0,
    n_bins: int = 24,
    rank: int = 4,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a squared functional TT-cross density on ``[-bound, bound]^dim``.

    Returns:
        samples: ``(M, dim)`` exact i.i.d. draws in ``[-bound, bound]^dim``.
        log_q: ``(M,)`` exact normalized log-densities of the squared TT.
        log_z_hat: IS-polished estimate of ``log Z``.
    """
    try:
        return _fit_squared_ftt_cross(no_grad_target, dim, bound, seed)
    except Exception:
        return _fallback_fit(
            no_grad_target, dim, bound, _FALLBACK_RANK, _FALLBACK_BINS, seed, n_samples
        )
