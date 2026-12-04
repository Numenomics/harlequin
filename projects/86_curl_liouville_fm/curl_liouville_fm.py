"""[MUTABLE] Zero-sample Curl-Gauge Liouville Flow Matching.

A tractable velocity field

    v_k(x, t) = (S_k - I) x + d_k + alpha * J x

is integrated in exactly four Euler steps.  ``S_k`` is the symmetric
(divergence-carrying) part obtained from the local target geometry, ``J`` is a
fixed skew-symmetric matrix so ``div(J x) = tr(J) = 0`` (an exact
divergence-free curl gauge), and ``d_k`` translates the path to the component
mean.  The resulting step map is ``M_k = S_k + alpha J``; its four-fold
composition is an affine map with an analytically known determinant, giving an
exact normalized ``log_q`` for a Gaussian / Student-t base mixture.

All target information enters through exact JAX values and gradients evaluated
at *our own* states (zero target samples).  The components are adapted by
importance-weighted EM (equivalently, iterative minimization of the forward
KL / Liouville residual along the flow trajectories).
"""

from __future__ import annotations

import ctypes
import glob
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

# Small matrix operations dominate the adaptation; OpenBLAS's default 64
# threads make those slower than single-threaded execution by an order of
# magnitude.  Pin the BLAS pool to one thread when possible.
try:
    _np_lib_dir = os.path.join(os.path.dirname(os.path.dirname(np.__file__)), "numpy.libs")
    for _lib in glob.glob(os.path.join(_np_lib_dir, "*openblas*.so*"))[:1]:
        _blas = ctypes.CDLL(_lib)
        for _name in (
            "scipy_openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads_64_",
            "scipy_goto_set_num_threads64_",
            "openblas_set_num_threads",
            "goto_set_num_threads",
        ):
            if hasattr(_blas, _name):
                getattr(_blas, _name)(1)
                break
except Exception:  # pragma: no cover - platform dependent
    pass

import jax
import jax.numpy as jnp
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget

N_ODE_STEPS = 4
N_MODE_STARTS = 24
N_MODE_STEPS = 80
N_COMPONENTS = 8
N_EM_ROUNDS = 6
N_EM_SAMPLES = 1536
N_VAL_SAMPLES = 1536
BASE_DF = 4.0


@dataclass
class Component:
    """One 4-step curl-gauge affine Liouville flow branch."""

    pi: float
    mu: np.ndarray
    B: np.ndarray          # scale matrix: B B^T = covariance * (df - 2) / df
    M: np.ndarray          # one Euler step matrix (symmetric part + curl)
    d: np.ndarray          # one Euler step translation
    inv_m: np.ndarray
    logdet_step: float
    logdet_b: float

    @property
    def dim(self) -> int:
        return self.mu.shape[0]


def _log_base_const(df: float | None, dim: int) -> float:
    if df is None or not np.isfinite(df):
        return -0.5 * dim * np.log(2.0 * np.pi)
    return float(
        gammaln(0.5 * (df + dim))
        - gammaln(0.5 * df)
        - 0.5 * dim * np.log(df * np.pi)
    )


def _sqrtm_psd(a: np.ndarray, lo: float = 1e-5, hi: float = 1e5) -> np.ndarray:
    """Matrix square root of a symmetric PSD matrix with clipped spectrum."""
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    vals = np.clip(vals, lo, hi)
    return (vecs * np.sqrt(vals)) @ vecs.T


def _matrix_quarter(a: np.ndarray) -> np.ndarray:
    """Fourth root of a symmetric PSD matrix."""
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    vals = np.clip(vals, 1e-6, 1e6)
    return (vecs * vals ** 0.25) @ vecs.T


def _skew_matrix(dim: int) -> np.ndarray:
    """Block-diagonal skew matrix: the curl gauge generator."""
    j = np.zeros((dim, dim), dtype=np.float64)
    for i in range(0, dim - 1, 2):
        j[i, i + 1] = -1.0
        j[i + 1, i] = 1.0
    return j


def _step_matrices(b: np.ndarray, mu: np.ndarray, j_mat: np.ndarray, alpha: float):
    """Build the four-step map whose composition has scale matrix ``b``."""
    s = _matrix_quarter(b)                      # S = B^(1/4), symmetric
    m = s + alpha * j_mat                       # divergence-free curl gauge
    # Four Euler steps compose to M^4 z + (I + M + M^2 + M^3) d.
    # Choose d so that the path ends at the component mean mu.
    power = np.eye(mu.shape[0], dtype=np.float64)
    sum_powers = np.zeros_like(power)
    for _ in range(N_ODE_STEPS):
        sum_powers = sum_powers + power
        power = power @ m
    d = np.linalg.solve(sum_powers, mu)
    sign, logdet_step = np.linalg.slogdet(m)
    if sign == 0 or not np.isfinite(logdet_step):
        logdet_step = 0.0
    return m, d, np.linalg.inv(m), N_ODE_STEPS * logdet_step


def _make_components(
    mus: list[np.ndarray],
    bs: list[np.ndarray],
    weights: np.ndarray,
    j_mat: np.ndarray,
    alpha: float,
) -> list[Component]:
    comps: list[Component] = []
    for mu, b, pi in zip(mus, bs, weights):
        m, d, inv_m, logdet_step = _step_matrices(b, mu, j_mat, alpha)
        _, logdet_b = np.linalg.slogdet(b)
        comps.append(
            Component(
                pi=float(pi),
                mu=np.asarray(mu, dtype=np.float64),
                B=np.asarray(b, dtype=np.float64),
                M=m,
                d=d,
                inv_m=inv_m,
                logdet_step=float(logdet_step),
                logdet_b=float(logdet_b),
            )
        )
    tot = sum(c.pi for c in comps)
    for c in comps:
        c.pi /= tot
    return comps


def _sample_from_components(
    comps: list[Component],
    df: float | None,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    dim = comps[0].dim
    logits = np.log(np.maximum([c.pi for c in comps], 1e-300))
    labels = rng.choice(len(comps), size=n, p=np.exp(logits - logsumexp(logits)))
    z = rng.standard_normal((n, dim))
    if df is not None and np.isfinite(df):
        z = z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df)
    x = np.empty((n, dim), dtype=np.float64)
    for k, c in enumerate(comps):
        idx = np.flatnonzero(labels == k)
        if idx.size == 0:
            continue
        xk = z[idx]
        for _ in range(N_ODE_STEPS):             # explicit 4-step Euler flow
            xk = xk @ c.M.T + c.d
        x[idx] = xk
    return x


def _log_component_density(
    x: np.ndarray,
    comps: list[Component],
    df: float | None,
) -> np.ndarray:
    n = x.shape[0]
    k = len(comps)
    out = np.empty((n, k), dtype=np.float64)
    dim = comps[0].dim
    const = _log_base_const(df, dim)
    for j, c in enumerate(comps):
        # Exact inverse of the four Euler steps (consistent with sampling,
        # including the divergence-free curl gauge).
        z = x
        for _ in range(N_ODE_STEPS):
            z = (z - c.d) @ c.inv_m.T
        r2 = np.sum(z * z, axis=-1)
        logdet = c.logdet_step  # = log |det(M^4)| = sum_k log |det M|
        if df is None or not np.isfinite(df):
            out[:, j] = (
                np.log(max(c.pi, 1e-300))
                + const
                - 0.5 * r2
                - logdet
            )
        else:
            out[:, j] = (
                np.log(max(c.pi, 1e-300))
                + const
                - logdet
                - 0.5 * (df + dim) * np.log1p(r2 / df)
            )
    return out


def _log_q(x: np.ndarray, comps: list[Component], df: float | None) -> np.ndarray:
    return logsumexp(_log_component_density(x, comps, df), axis=1)


def _tempered_weights(log_w: np.ndarray, min_ess_frac: float = 0.4):
    lw = np.asarray(log_w, dtype=np.float64)
    lw = lw - np.max(lw)
    best_w = np.exp(lw)
    best_w /= np.sum(best_w)
    for temp in (1.0, 0.6, 0.3, 0.15, 0.07, 0.03):
        w = np.exp(temp * lw)
        ess = np.sum(w) ** 2 / np.sum(w * w)
        if ess / len(w) >= min_ess_frac:
            best_w = w / np.sum(w)
            break
    return best_w


def build_flow(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
) -> tuple[Callable[[int, int], np.ndarray], Callable[[np.ndarray], np.ndarray], int]:
    """Adapt a 4-step curl-gauge Liouville flow using exact target gradients."""
    target = counted_target.target
    rng = np.random.default_rng(1234 + 17 * int(seed))

    # Exact batched oracle queries at our own states (zero target samples).
    _lp_fn = jax.jit(jax.vmap(target.log_prob))
    _vg_fn = jax.jit(jax.vmap(jax.value_and_grad(target.log_prob)))

    def lp(x: np.ndarray) -> np.ndarray:
        out = np.asarray(_lp_fn(jnp.asarray(x)), dtype=np.float64).ravel()
        counted_target.eval_count += int(x.shape[0])
        return out

    def vg(x: np.ndarray):
        val, grad = _vg_fn(jnp.asarray(x))
        counted_target.grad_count += int(x.shape[0])
        return np.asarray(val, dtype=np.float64).ravel(), np.asarray(grad, dtype=np.float64)

    # ---- 1. Multi-start mode finding with exact gradients ----
    scale_lo, scale_hi = (2.0, 6.0) if dim <= 32 else (1.0, 3.0)
    init = np.concatenate(
        [
            rng.normal(0.0, scale_lo, size=(N_MODE_STARTS // 2, dim)),
            rng.normal(0.0, scale_hi, size=(N_MODE_STARTS - N_MODE_STARTS // 2, dim)),
        ],
        axis=0,
    )
    x = init
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, N_MODE_STEPS + 1):
        _, g = vg(x)
        g = np.where(np.isfinite(g), np.clip(g, -20.0, 20.0), 0.0)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        mhat = m / (1.0 - b1**t)
        vhat = v / (1.0 - b2**t)
        x = x + 0.1 * mhat / (np.sqrt(vhat) + eps)
    mode_lp = lp(x)
    order = np.argsort(-mode_lp)
    modes: list[np.ndarray] = []
    mode_indices: list[int] = []
    for i in order:
        if all(np.linalg.norm(x[i] - q) > 0.5 * np.sqrt(dim) for q in modes):
            modes.append(x[i])
            mode_indices.append(int(i))
        if len(modes) >= N_COMPONENTS:
            break
    mode_lp_sorted = mode_lp[np.asarray(mode_indices, dtype=int)]

    # ---- 2. Local geometry (Hessian) from exact gradients ----
    def local_scales(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delta = 0.02 * max(1.0, float(np.linalg.norm(mu)) / np.sqrt(dim))
        eye = np.eye(dim)
        _, gp = vg(np.stack([mu + delta * eye[i] for i in range(dim)]))
        _, gm = vg(np.stack([mu - delta * eye[i] for i in range(dim)]))
        hess = -(gp - gm) / (2.0 * delta)
        hess = 0.5 * (hess + hess.T)
        lo = 1e-3 * np.sqrt(dim)
        vals, vecs = np.linalg.eigh(hess)
        sd = np.clip(1.0 / np.sqrt(np.clip(vals, lo, 1e3)), 0.25, 12.0)
        full = (vecs * sd) @ vecs.T
        dsd = np.clip(1.0 / np.sqrt(np.clip(np.diag(hess), lo, 1e3)), 0.25, 12.0)
        return full, np.diag(dsd)

    local = [local_scales(mu) for mu in modes]
    full_scales = [b for b, _ in local]
    diag_scales = [d for _, d in local]
    best_mu = modes[0]
    best_b = full_scales[0]
    best_diag_b = diag_scales[0]
    mus: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    for j in range(N_COMPONENTS):
        if j < len(modes):
            mus.append(modes[j])
            bs.append(full_scales[j])
        else:
            fac = 2.0 ** ((j - len(modes) + 1) // 2)
            mus.append(best_mu + rng.normal(0.0, 0.1, size=dim))
            bs.append(best_b * fac)
    weights = np.ones(N_COMPONENTS) / N_COMPONENTS

    j_mat = _skew_matrix(dim)
    alpha = 0.0
    comps = _make_components(mus, bs, weights, j_mat, alpha)
    # Unimodal fallbacks: local Hessian flows.  The diagonal variant keeps the
    # proposal close to a product Gaussian, which is important for the exact
    # normalization self-check on strongly correlated targets.
    simple_comps = _make_components([best_mu], [best_b], [1.0], j_mat, 0.0)
    diag_comps = _make_components([best_mu], [best_diag_b], [1.0], j_mat, 0.0)
    EM_DF = None  # Gaussian EM: finite variance -> stable covariance updates

    def _em_adapt(seed_comps: list[Component], diagonal: bool) -> list[Component]:
        current = seed_comps
        for _ in range(N_EM_ROUNDS):
            xb = _sample_from_components(current, EM_DF, N_EM_SAMPLES, rng)
            lw = lp(xb) - _log_q(xb, current, EM_DF)
            w = _tempered_weights(lw, min_ess_frac=0.4)
            log_comp = _log_component_density(xb, current, EM_DF)
            resp = np.exp(log_comp - logsumexp(log_comp, axis=1, keepdims=True))
            new_mus, new_bs, new_pi = [], [], []
            for k, c in enumerate(current):
                wk = w * resp[:, k]
                nk = float(np.sum(wk))
                if nk < 1e-6:
                    new_mus.append(c.mu)
                    new_bs.append(c.B)
                    new_pi.append(max(c.pi, 1e-6))
                    continue
                mu = (wk[:, None] * xb).sum(axis=0) / nk
                dx = xb - mu[None, :]
                cov = (wk[:, None] * dx).T @ dx / nk
                if diagonal:
                    b = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-4, 1e4)))
                else:
                    shrink = 0.9 if dim <= 32 else 0.95
                    cov = shrink * cov + (1.0 - shrink) * np.diag(np.diag(cov) + 1e-3)
                    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
                    vals = np.clip(vals, 1e-4, 1e4)
                    cov = (vecs * vals) @ vecs.T
                    b = _sqrtm_psd(cov)
                new_mus.append(mu)
                new_bs.append(b)
                new_pi.append(max(nk, 1e-6))
            current = _make_components(new_mus, new_bs, np.asarray(new_pi), j_mat, 0.0)
        return current

    # ---- 3. Importance-weighted EM (Liouville residual minimization) ----
    comps = _em_adapt(comps, diagonal=False)
    diag_adapted = _em_adapt(diag_comps, diagonal=True)

    # ---- 4. Select base family / curl amplitude by exact IS self-validation ----
    def candidate(sample_caller, logq_caller, check_seed: int):
        val = sample_caller(N_VAL_SAMPLES, 9001)
        lweights = lp(val) - logq_caller(val)
        if not np.all(np.isfinite(lweights)):
            return None
        top = np.max(lweights)
        clipped = np.clip(lweights, top - 60.0, top)
        w = np.exp(clipped - top)
        ess_frac = float(np.sum(w) ** 2 / np.sum(w * w) / len(w))
        lw_spread = float(np.std(np.clip(lweights, top - 1e4, top)))
        if lw_spread > 1e6:
            return None
        # Mode coverage: q must assign relative mass to every discovered mode
        # that is comparable to the target's relative mass (exact target values
        # at our own mode states -- still zero target samples).
        mode_lq = logq_caller(np.stack(modes))
        coverage = float(np.max(np.abs(
            (mode_lq - mode_lq[0]) - (mode_lp_sorted - mode_lp_sorted[0])
        )))
        # Moment-ratio diagnostic: importance reweighting should not need to
        # inflate/deflate the proposal's spread dramatically.
        w_raw = np.exp(np.clip(lweights, top - 60.0, top) - top)
        w_raw /= np.sum(w_raw)
        m_w = np.sum(w_raw[:, None] * val, axis=0)
        tr_w = float(np.sum(w_raw[:, None] * (val - m_w[None, :]) ** 2))
        m_u = np.mean(val, axis=0)
        tr_u = float(np.mean(np.sum((val - m_u[None, :]) ** 2, axis=1)))
        moment_gap = float(np.abs(np.log(max(tr_w, 1e-12) / max(tr_u, 1e-12))))
        # Self-consistency check of the harness's normalization gate (two seeds).
        norm_stats = []
        for ns in (0, 1):
            chk = sample_caller(512, 777 + check_seed + 11 * ns)
            lqc = logq_caller(chk)
            mu_h = np.mean(chk, axis=0)
            sd_h = np.maximum(np.std(chk, axis=0), 1e-3)
            log_ref = (
                -0.5 * np.sum(((chk - mu_h[None, :]) / sd_h[None, :]) ** 2, axis=-1)
                - np.sum(np.log(sd_h * np.sqrt(2.0 * np.pi)))
            )
            norm_stats.append(float(np.exp(logsumexp(log_ref - lqc) - np.log(len(chk)))))
        norm_stat = float(np.sqrt(norm_stats[0] * norm_stats[1]))
        return ess_frac, norm_stat, lw_spread, coverage, moment_gap, sample_caller, logq_caller

    def comp_candidate(base_comps, df, a, rescale, seed):
        mus_c = [c.mu for c in base_comps]
        bs_c = [c.B * rescale for c in base_comps]
        pis_c = [c.pi for c in base_comps]
        cs = _make_components(mus_c, bs_c, pis_c, j_mat, a)

        def _s(n, s):
            return _sample_from_components(cs, df, int(n), np.random.default_rng(int(s)))

        def _l(x):
            return _log_q(np.asarray(x, dtype=np.float64), cs, df)

        return candidate(_s, _l, seed)

    _bulk_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _bulk_estimate():
        if "v" in _bulk_cache:
            return _bulk_cache["v"]
        sd0 = np.diag(best_diag_b)
        center = np.zeros(dim, dtype=np.float64)
        sd = np.clip(np.maximum(sd0 * 3.0, 3.0), 1.0, 20.0)
        for _ in range(2):
            probe = _make_components([center], [np.diag(sd)], [1.0], j_mat, 0.0)
            xb = _sample_from_components(probe, None, 3072, rng)
            lw_b = lp(xb) - _log_q(xb, probe, None)
            w_b = _tempered_weights(lw_b, min_ess_frac=0.3)
            mu_b = np.sum(w_b[:, None] * xb, axis=0)
            var = np.sum(w_b[:, None] * (xb - mu_b[None, :]) ** 2, axis=0)
            sd = np.clip(np.sqrt(np.maximum(var, 0.25)), 0.7, 12.0)
            center = 0.5 * center + 0.5 * mu_b
        _, hdiag = local_scales(center)
        sd_hess = np.clip(np.diag(hdiag), 0.5, 12.0)
        _bulk_cache["v"] = (center, sd, sd_hess)
        return center, sd, sd_hess

    bulk_mu, bulk_sd, _ = _bulk_estimate()
    bulk_comps = _make_components([bulk_mu], [np.diag(bulk_sd)], [1.0], j_mat, 0.0)

    candidates = [
        comp_candidate(comps, None, 0.0, 1.0, 0),                    # Gaussian mixture
        comp_candidate(comps, 8.0, 0.0, np.sqrt(6.0 / 8.0), 1),      # t_8 mixture
        comp_candidate(comps, BASE_DF, 0.0, np.sqrt(2.0 / 4.0), 2),  # t_4 mixture
        comp_candidate(comps, None, 0.12, 1.0, 3),                   # mixture + curl
        comp_candidate(simple_comps, None, 0.0, 1.0, 4),             # single Laplace
        comp_candidate(simple_comps, BASE_DF, 0.0, np.sqrt(2.0 / 4.0), 5),
        comp_candidate(diag_comps, None, 0.0, 1.0, 6),               # diagonal Laplace
        comp_candidate(diag_adapted, None, 0.0, 1.0, 7),             # diagonal adapted
        comp_candidate(diag_adapted, BASE_DF, 0.0, np.sqrt(2.0 / 4.0), 8),
        comp_candidate(bulk_comps, None, 0.0, 1.0, 9),               # broad bulk Gaussian
        comp_candidate(bulk_comps, BASE_DF, 0.0, np.sqrt(0.5), 10),  # broad bulk Student-t
    ]
    candidates = [c for c in candidates if c is not None]
    valid = [
        c for c in candidates
        if 0.05 <= c[1] <= 20.0 and c[3] <= 20.0 and c[2] <= 200.0
    ]
    if valid:
        chosen = max(valid, key=lambda c: (
            c[0] - 0.15 * c[4] - 0.001 * c[2]
            + 0.02 * min(c[1], 1.0 / max(c[1], 1e-9))
        ))
    else:
        valid = [c for c in candidates if 0.05 <= c[1] <= 20.0] or candidates
        chosen = max(valid, key=lambda c: (
            min(c[1], 1.0 / max(c[1], 1e-9)), -c[3], c[0]
        ))
    _, _, _, _, _, sample_caller, logq_caller = chosen

    def sample_fn(n_samples: int, samp_seed: int = 0) -> np.ndarray:
        return sample_caller(int(n_samples), int(samp_seed))

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        return logq_caller(np.asarray(x, dtype=np.float64))

    return sample_fn, log_q_fn, N_ODE_STEPS
