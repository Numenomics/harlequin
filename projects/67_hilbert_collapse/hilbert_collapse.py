"""Gradient-free Hilbert-curve / QMC tractable density proposal (Project 67).

The proposal is an affine-preconditioned (whitened) Gaussian whose sufficient
statistics are recovered from *value-only* target evaluations on a
Hilbert-ordered scrambled Sobol design.  A Hilbert-indexed piecewise-constant
cell correction is fitted on a second, Hilbert-stratified QMC batch and is
activated only when the data support non-uniform mass along the curve.

Both the plain Gaussian and the corrected density have a closed-form,
normalized ``log_q``: under the whitened Gaussian, ``v = Phi(z)`` is uniform on
the unit cube, so the Hilbert index is uniform over its grid cells and the
``2**b`` leading-bit bins have mass exactly ``2**-b`` each.  Multiplying the
Gaussian by ``K * lam_bin`` therefore preserves normalization.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

_HILBERT_BITS = 6       # Hilbert grid resolution: 2**6 cells per axis
_CELL_BITS = 4          # 2**4 leading-index bins for the adaptive correction
_DESIGN_POW = 10        # 2**10 Hilbert-ordered exploration points
_ADAPT_POW = 11         # 2**11 Hilbert-stratified mass-estimation points
_EXPLORE_SCALE = 4.0    # half-width of the exploratory box in raw coordinates
_SHRINK = 0.5           # shrinkage of cell masses toward the uniform density
_CORRECTION_TOL = 0.05  # skip the correction when cell masses are within 5%


def _hilbert_transform(u: np.ndarray, p: int) -> np.ndarray:
    """Map unit-cube points to Butz-transposed coordinates of a p-bit Hilbert curve.

    Vectorised implementation of the Butz/Skilling point-to-index transform
    generalized to arbitrary dimension.  Interleaving the bits of the returned
    integer matrix (MSB of coordinate 0 first) gives the Hilbert index.
    """
    n, d = u.shape
    x = np.minimum((u * (1 << p)).astype(np.int64), (1 << p) - 1).copy()

    # Inverse undo of the excess work accumulated while walking the curve.
    q = 1 << (p - 1)
    while q > 1:
        hb = q - 1
        for i in range(d):
            flag = (x[:, i] & q) != 0
            t = (x[:, 0] ^ x[:, i]) & hb
            x[:, 0] ^= np.where(flag, hb, t)
            x[:, i] ^= np.where(flag, 0, t)
        q >>= 1

    # Gray encode, then apply the trailing-bit correction.
    for i in range(1, d):
        x[:, i] ^= x[:, i - 1]
    t = np.zeros(n, dtype=np.int64)
    q = 1 << (p - 1)
    while q > 1:
        t ^= np.where((x[:, d - 1] & q) != 0, q - 1, 0)
        q >>= 1
    x ^= t[:, None]
    return x


def _hilbert_bin(u: np.ndarray, p: int, b: int) -> np.ndarray:
    """Return the ``b`` most significant bits of each point's Hilbert index.

    Those bits partition the curve into ``2**b`` contiguous cells.  Because the
    Hilbert index is a bijection on the grid cells, each bin carries exactly
    ``2**-b`` of the mass of a uniform point set in the unit cube.
    """
    x = _hilbert_transform(u, p)
    k = 1 << (b - 1)
    used = 0
    bin_id = np.zeros(len(u), dtype=np.int64)
    for level in range(p):
        for axis in range(x.shape[1]):
            if used >= b:
                return bin_id
            bin_id |= (((x[:, axis] >> (p - 1 - level)) & 1) * k)
            k >>= 1
            used += 1
    return bin_id


def _fit_quadratic_gaussian(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover ``(mean, precision_cholesky)`` from exact quadratic log-density values.

    For ``log p(x) = c + b'x - 0.5 x' P x`` the coefficients on the quadratic
    design ``[1, x_i, x_i x_j (i <= j)]`` identify ``P`` and ``b = P mu``
    directly.  This is a value-only (gradient-free) system-identification step.
    """
    n, d = x.shape
    tri_i, tri_j = np.triu_indices(d)
    a = np.empty((n, 1 + d + len(tri_i)), dtype=np.float64)
    a[:, 0] = 1.0
    a[:, 1 : 1 + d] = x
    col = 1 + d
    for i, j in zip(tri_i, tri_j):
        a[:, col] = x[:, i] * x[:, j]
        col += 1

    dy = np.max(y) - y
    sw = 1.0 / (1.0 + 0.25 * np.maximum(dy, 0.0))
    coef, _, rank, _ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    if rank < a.shape[1]:
        raise np.linalg.LinAlgError("degenerate Hilbert exploration design")

    prec = np.zeros((d, d), dtype=np.float64)
    for value, i, j in zip(coef[1 + d :], tri_i, tri_j):
        if i == j:
            prec[i, j] = -2.0 * value
        else:
            prec[i, j] = prec[j, i] = -value
    prec = 0.5 * (prec + prec.T)
    eigvals, eigvecs = np.linalg.eigh(prec)
    eigvals = np.clip(eigvals, 1e-3, 1e6)
    prec = (eigvecs * eigvals) @ eigvecs.T
    prec = 0.5 * (prec + prec.T)
    chol = np.linalg.cholesky(prec)
    mean = np.linalg.solve(prec, coef[1 : 1 + d])
    return mean, chol


def fit_hilbert_qmc(
    target,
    seed: int = 0,
    n_samples: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Return importance samples and their exact normalized log proposal density.

    The target is queried only through ``log_prob_batch`` (no gradients), with
    at most ``2**_DESIGN_POW + 2**_ADAPT_POW`` evaluations, well below the
    10,000-eval hard budget.
    """
    d = int(target.dim)
    max_evals = int(getattr(target, "max_evals", 10_000))

    m_out = max(6, min(int(np.floor(np.log2(n_samples))), 14))
    m_des = _DESIGN_POW
    m_ad = _ADAPT_POW
    while (1 << m_des) + (1 << m_ad) > max_evals and m_ad > 4:
        m_ad -= 1
    while (1 << m_des) + (1 << m_ad) > max_evals and m_des > 4:
        m_des -= 1

    # 1. Hilbert-ordered scrambled Sobol exploration; fit the affine
    #    preconditioner from the (quadratic) log-density values.
    u_des = qmc.Sobol(d=d, scramble=True, seed=int(seed) & 0xFFFFFFFF).random_base2(m_des)
    keys = _hilbert_bin(u_des, _HILBERT_BITS, min(20, d * _HILBERT_BITS))
    u_des = u_des[np.argsort(keys, kind="stable")]
    x_des = _EXPLORE_SCALE * (2.0 * u_des - 1.0)
    y_des = target.log_prob_batch(x_des)
    mean, chol = _fit_quadratic_gaussian(x_des, y_des)
    chol_inv_t = np.linalg.inv(chol).T      # x = mean + z @ chol_inv_t
    log_sqrt_det = float(np.sum(np.log(np.diag(chol))))

    # 2. Hilbert-stratified adaptive cell masses.  The ratios between the
    #    target and the fitted Gaussian are averaged inside each Hilbert bin.
    u_ad = qmc.Sobol(d=d, scramble=True, seed=(int(seed) + 7) & 0xFFFFFFFF).random_base2(m_ad)
    bin_ad = _hilbert_bin(u_ad, _HILBERT_BITS, _CELL_BITS)
    z_ad = ndtri(np.clip(u_ad, 1e-12, 1.0 - 1e-12))
    x_ad = mean + z_ad @ chol_inv_t.T
    lp_ad = target.log_prob_batch(x_ad)
    lq0_ad = -0.5 * np.einsum("ij,ij->i", z_ad, z_ad) - 0.5 * d * np.log(2.0 * np.pi) + log_sqrt_det
    lw_ad = lp_ad - lq0_ad
    lw_ad = lw_ad - float(np.max(lw_ad))
    ratios = np.exp(np.clip(lw_ad, -60.0, 0.0))
    n_cells = 1 << _CELL_BITS
    cell_mass = np.array(
        [ratios[bin_ad == k].mean() if np.any(bin_ad == k) else 1.0 for k in range(n_cells)]
    )
    cell_mass = n_cells * cell_mass / max(float(cell_mass.sum()), 1e-300)
    lam = ((1.0 - _SHRINK) + _SHRINK * cell_mass) / n_cells
    use_cells = bool(np.max(np.abs(cell_mass - 1.0)) > _CORRECTION_TOL)

    # 3. Final Sobol sample in whitened coordinates.  When the correction is
    #    active, draw distinct QMC points per Hilbert bin from an oversampled
    #    Sobol pool (no resampling duplicates) so the conditional distribution
    #    inside each bin remains uniform and log_q remains exact.
    n_out = 1 << m_out
    if use_cells:
        n_k = np.floor(n_out * lam).astype(int)
        n_k[int(np.argmax(lam))] += n_out - int(n_k.sum())
        max_mult = max(int(np.ceil(np.max(lam) * n_cells)), 1)
        extra_pow = max(1, int(np.ceil(np.log2(max_mult))) + 1)
        m_pool = min(m_out + extra_pow, 16)
        u_pool = qmc.Sobol(d=d, scramble=True, seed=(int(seed) + 1000003) & 0xFFFFFFFF).random_base2(m_pool)
        bin_pool = _hilbert_bin(u_pool, _HILBERT_BITS, _CELL_BITS)
        rng = np.random.default_rng((int(seed) + 555) & 0xFFFFFFFF)
        u_parts = []
        b_parts = []
        for k in range(n_cells):
            need = int(n_k[k])
            if need <= 0:
                continue
            idx = np.flatnonzero(bin_pool == k)
            if idx.size >= need:
                chosen = u_pool[idx[:need]]
            else:
                # Top up with fresh uniform rejection draws in bin k (zero duplicates).
                collected = [u_pool[idx]] if idx.size else []
                got = int(idx.size)
                while got < need:
                    batch = rng.uniform(0.0, 1.0, size=(max(256, (need - got) * n_cells * 2), d))
                    hits = batch[_hilbert_bin(batch, _HILBERT_BITS, _CELL_BITS) == k]
                    if hits.shape[0] > 0:
                        take = hits[: need - got]
                        collected.append(take)
                        got += take.shape[0]
                chosen = np.vstack(collected)
            u_parts.append(chosen)
            b_parts.append(np.full(need, k, dtype=np.int64))
        u_out = np.vstack(u_parts)
        bin_out = np.concatenate(b_parts)
    else:
        u_out = qmc.Sobol(d=d, scramble=True, seed=(int(seed) + 1000003) & 0xFFFFFFFF).random_base2(m_out)
        bin_out = _hilbert_bin(u_out, _HILBERT_BITS, _CELL_BITS)

    z_out = ndtri(np.clip(u_out, 1e-12, 1.0 - 1e-12))
    samples = mean + z_out @ chol_inv_t.T
    log_q = (
        -0.5 * np.einsum("ij,ij->i", z_out, z_out)
        - 0.5 * d * np.log(2.0 * np.pi)
        + log_sqrt_det
    )
    if use_cells:
        log_q = log_q + np.log(n_cells * lam[bin_out])
    return samples, log_q
