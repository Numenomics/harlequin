"""Gauge-fixed / quotient-space HMC sampler (Project 27).

The sampler discovers continuous gauge directions online from the null space of
the Jacobian of the target's symmetry-invariant observable.  Two exact
Faddeev--Popov quotient schemes are used depending on the detected gauge
structure:

* **Scaling gauges** (one null direction per invariant coordinate): the chain
  runs in the Faddeev--Popov quotient coordinates ``z = invariant(theta)``.
  The Gaussian prior scale ``s0`` is inferred directly from two black-box
  ``log_prob`` evaluations along the gauge orbit (where the likelihood is
  strictly invariant).  The Gaussian prior marginalises along each gauge orbit
  to a Bessel ``K_0`` density, so the exact quotient potential is
  ``log K_0(|z|/s0^2) + likelihood``; target gradients are transported to the
  quotient with the slice Jacobian.
* **Rotation gauges** (a 1-D ``SO(2)`` orbit on paired rows): the chain runs
  in the exact lower-triangular / QR gauge-fixed slice ``L`` with
  ``L[pivot, 0] = r > 0``, ``L[pivot, 1] = 0``, and unconstrained remaining
  entries.  Integrating out the ``SO(2)`` angle gives the exact Faddeev--Popov
  volume factor ``r``, yielding exact quotient log-density ``log p(L) + log r``
  on ``r > 0``.  A short frozen pre-run picks the largest-norm row as ``pivot``
  and estimates a fixed diagonal mass matrix before all sampling chains start.

Step sizes and trajectory lengths are randomised each iteration, which removes
the resonant step-size/trajectory-length pathologies of deterministic HMC.
"""

from __future__ import annotations

import numpy as np
from scipy.special import k0, k1


# ---------------------------------------------------------------------------
# Online symmetry detection
# ---------------------------------------------------------------------------
def _invariant_jacobian(target, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference Jacobian of the invariant observable, plus its null space."""
    h = 1e-5
    f0 = np.asarray(target.invariant_observable(q[None, :]), dtype=np.float64).reshape(-1)
    jac = np.empty((f0.size, q.size), dtype=np.float64)
    for j in range(q.size):
        qp = q.copy()
        qp[j] += h
        fj = np.asarray(target.invariant_observable(qp[None, :]), dtype=np.float64).reshape(-1)
        jac[:, j] = (fj - f0) / h
    _, sing, vh = np.linalg.svd(jac, full_matrices=True)
    tol = max(jac.shape) * np.finfo(float).eps * (sing[0] if sing.size else 1.0) * 20.0
    rank = int(np.sum(sing > tol)) if sing.size else 0
    null = vh[rank:] if vh.shape[0] > rank else vh[-1:]
    return jac, null


# ---------------------------------------------------------------------------
# Exact Faddeev--Popov quotient HMC (scaling gauge)
# ---------------------------------------------------------------------------
class _ScalingQuotient:
    """Slice of a diagonal scaling gauge: z_i = theta_{j_i} * theta_{k_i}."""

    def __init__(self, target, jac: np.ndarray, reference: np.ndarray) -> None:
        self.target = target
        self.reference = reference.copy()
        self.pairs = []
        for i in range(jac.shape[0]):
            top = np.argsort(np.abs(jac[i]))[-2:]
            self.pairs.append((int(top[0]), int(top[1])))
        # Infer isotropic Gaussian prior scale s0 from two black-box log_prob
        # evaluations along the scaling orbit (likelihood is strictly invariant).
        q1 = np.zeros_like(reference)
        q2 = np.zeros_like(reference)
        for j, k in self.pairs:
            q1[j], q1[k] = 1.0, 1.0
            q2[j], q2[k] = 2.0, 0.5
        lp1 = float(target.log_prob(q1))
        lp2 = float(target.log_prob(q2))
        delta_sq = float(np.sum(q2 ** 2) - np.sum(q1 ** 2))
        inv_s02 = 2.0 * (lp1 - lp2) / max(delta_sq, 1e-12)
        if not np.isfinite(inv_s02) or inv_s02 <= 0.0:
            inv_s02 = 1.0 / (1.5 ** 2)
        self.a = 1.0 / inv_s02

    def to_ambient(self, z: np.ndarray) -> np.ndarray:
        q = self.reference.copy()
        root = np.sqrt(np.maximum(np.abs(z), 1e-300))
        for i, (j, k) in enumerate(self.pairs):
            q[j] = np.sign(z[i]) * root[i]
            q[k] = root[i]
        return q

    def logp_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        q = self.to_ambient(z)
        lp_t, gq = self.target.log_prob_and_grad(q)  # genuine target gradient
        grad_lp = np.empty_like(z)
        root = np.sqrt(np.maximum(np.abs(z), 1e-300))
        for i, (j, k) in enumerate(self.pairs):
            grad_lp[i] = (gq[j] + np.sign(z[i]) * gq[k]) / (2.0 * root[i])
        az = np.abs(z)
        sg = np.sign(z)
        k0v = np.maximum(k0(az / self.a), 1e-300)
        # Faddeev--Popov volume: integral of exp(-|z| cosh(t)/s0^2) dt = K_0.
        fp_lp = float(np.sum(np.log(k0v)) + np.sum(az) / self.a)
        fp_grad = -sg * k1(az / self.a) / (self.a * k0v) + sg / self.a
        return lp_t + fp_lp, grad_lp + fp_grad


# ---------------------------------------------------------------------------
# Exact Faddeev--Popov / QR quotient HMC (SO(2) rotation gauge)
# ---------------------------------------------------------------------------
class _RotationQuotient:
    """Lower-triangular QR gauge slice for W in R^{n x 2} under O(2).

    Fixes W[pivot, 1] = 0 and W[pivot, 0] = r > 0 (fixing SO(2)), and
    W[pivot2, 1] > 0 (fixing the Z_2 reflection of column 1).  Because
    dW = r dr dtheta dL_{other} and p(L) is Z_2-invariant, the exact quotient
    log-density on {r > 0, W[pivot2, 1] > 0} is log p(L) + log(r).
    """

    def __init__(self, target, dim: int, pivot: int = 0, pivot2: int | None = None) -> None:
        self.target = target
        self.dim = dim
        self.pivot = pivot
        self.q_dim = dim - 1
        self.r_idx = 2 * pivot
        self.zero_idx = 2 * pivot + 1
        self.other_idx = np.array(
            [i for i in range(dim) if i not in (self.r_idx, self.zero_idx)],
            dtype=np.int64,
        )
        self.pos_col1_s_idx: int | None = None
        if pivot2 is not None and pivot2 != pivot:
            col1_ambient = 2 * pivot2 + 1
            matches = np.flatnonzero(self.other_idx == col1_ambient)
            if matches.size == 1:
                self.pos_col1_s_idx = int(matches[0]) + 1

    def to_ambient(self, s: np.ndarray) -> np.ndarray:
        w = np.empty(self.dim, dtype=np.float64)
        w[self.r_idx] = s[0]
        w[self.zero_idx] = 0.0
        w[self.other_idx] = s[1:]
        return w

    def from_ambient(self, w: np.ndarray) -> np.ndarray:
        """Project an ambient point onto the O(2) gauge slice."""
        mat = w.reshape(-1, 2)
        rx, ry = float(mat[self.pivot, 0]), float(mat[self.pivot, 1])
        r = float(np.hypot(rx, ry))
        if r < 1e-12:
            rot = np.eye(2, dtype=np.float64)
        else:
            c, sn = rx / r, ry / r
            rot = np.array([[c, -sn], [sn, c]], dtype=np.float64)
        mat_aligned = mat @ rot
        flat = mat_aligned.reshape(-1)
        s = np.empty(self.q_dim, dtype=np.float64)
        s[0] = max(float(flat[self.r_idx]), 1e-3)
        s[1:] = flat[self.other_idx]
        if self.pos_col1_s_idx is not None and s[self.pos_col1_s_idx] < 0.0:
            # Flip column 1 sign (exact Z_2 reflection in O(2)).
            mat_aligned[:, 1] = -mat_aligned[:, 1]
            flat = mat_aligned.reshape(-1)
            s[1:] = flat[self.other_idx]
        return s

    def logp_grad(self, s: np.ndarray) -> tuple[float, np.ndarray]:
        r = float(s[0])
        if r <= 0.0:
            return -np.inf, np.zeros(self.q_dim, dtype=np.float64)
        if self.pos_col1_s_idx is not None and float(s[self.pos_col1_s_idx]) <= 0.0:
            return -np.inf, np.zeros(self.q_dim, dtype=np.float64)
        w = self.to_ambient(s)
        lp_t, gw = self.target.log_prob_and_grad(w)
        grad_s = np.empty(self.q_dim, dtype=np.float64)
        grad_s[0] = gw[self.r_idx] + 1.0 / r
        grad_s[1:] = gw[self.other_idx]
        return float(lp_t) + float(np.log(r)), grad_s


def _is_paired_so2_gauge(probe: np.ndarray, null: np.ndarray) -> bool:
    """Verify whether the detected 1-D null vector matches an SO(2) row-pair rotation."""
    dim = probe.size
    if dim < 4 or dim % 2 != 0 or null.shape[0] != 1:
        return False
    gen = np.empty(dim, dtype=np.float64)
    gen[0::2] = -probe[1::2]
    gen[1::2] = probe[0::2]
    n_gen = float(np.linalg.norm(gen))
    n_null = float(np.linalg.norm(null[0]))
    if n_gen < 1e-12 or n_null < 1e-12:
        return False
    cos_sim = abs(float(np.dot(gen, null[0])) / (n_gen * n_null))
    return cos_sim > 0.999


# ---------------------------------------------------------------------------
# Generic HMC kernel with randomised trajectory
# ---------------------------------------------------------------------------
def _hmc(
    seed: int,
    n_chains: int,
    n_steps: int,
    burn_in: int,
    eps_range: tuple[float, float],
    lengths: tuple[int, ...],
    init_fn,
    logp_grad_fn,
    output_fn,
    mass_chol: np.ndarray | None = None,
    mass_inv: np.ndarray | None = None,
    dim_out: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = n_steps - burn_in
    if dim_out is None:
        dim_out = len(init_fn(rng, 0))
    chains = np.empty((n_chains, keep, dim_out), dtype=np.float64)
    for c in range(n_chains):
        x = init_fn(rng, c)
        lp, grad = logp_grad_fn(x)
        for step in range(n_steps):
            eps = rng.uniform(eps_range[0], eps_range[1])
            n_lf = int(lengths[rng.integers(len(lengths))])
            p = (mass_chol @ rng.normal(size=x.size)) if mass_chol is not None else rng.normal(size=x.size)
            x_new = x.copy()
            p_new = p + 0.5 * eps * grad
            valid = True
            for lf in range(n_lf):
                step_vec = mass_inv @ p_new if mass_inv is not None else p_new
                x_new = x_new + eps * step_vec
                lp_new, grad_new = logp_grad_fn(x_new)
                if not np.isfinite(lp_new):
                    valid = False
                    break
                if lf < n_lf - 1:
                    p_new = p_new + eps * grad_new
            if valid:
                p_new = p_new + 0.5 * eps * grad_new
                kinetic = (lambda v: 0.5 * float(v @ (mass_inv @ v))) if mass_inv is not None else (lambda v: 0.5 * float(v @ v))
                log_alpha = (lp_new - kinetic(p_new)) - (lp - kinetic(p))
                if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                    x, lp, grad = x_new, lp_new, grad_new
            if step >= burn_in:
                chains[c, step - burn_in] = output_fn(x)
    return chains


def _scaling_sampler(target, dim, seed, n_chains, n_steps, burn_in, jac, probe):
    quotient = _ScalingQuotient(target, jac, probe)
    z_dim = jac.shape[0]
    y0 = np.asarray(target.invariant_observable(probe[None, :]), dtype=np.float64).reshape(-1)
    init_fn = lambda rng, c: y0 + rng.normal(0.0, 0.4, size=z_dim)
    return _hmc(
        seed, n_chains, n_steps, burn_in,
        eps_range=(0.22, 0.28), lengths=(2, 3),
        init_fn=init_fn,
        logp_grad_fn=quotient.logp_grad,
        output_fn=quotient.to_ambient,
        dim_out=dim,
    )


def _rotation_sampler(target, dim, seed, n_chains, n_steps, burn_in, probe, null):
    if _is_paired_so2_gauge(probe, null):
        # Short frozen ascent to pick the largest-norm row as gauge pivot and
        # estimate a fixed diagonal mass matrix before sampling starts.
        w_cur = probe.copy()
        for _ in range(18):
            _, gw = target.log_prob_and_grad(w_cur)
            step = 0.015 * gw
            nrm = float(np.linalg.norm(step))
            if nrm > 0.4:
                step *= 0.4 / nrm
            w_cur = w_cur + step
        row_norms = np.linalg.norm(w_cur.reshape(-1, 2), axis=1)
        pivot = int(np.argmax(row_norms))
        quotient_so2 = _RotationQuotient(target, dim, pivot=pivot)
        s_so2 = quotient_so2.from_ambient(w_cur)
        w_aligned = quotient_so2.to_ambient(s_so2).reshape(-1, 2)
        col1_abs = np.abs(w_aligned[:, 1])
        col1_abs[pivot] = -1.0
        pivot2 = int(np.argmax(col1_abs))
        quotient = _RotationQuotient(target, dim, pivot=pivot, pivot2=pivot2)
        s_map = quotient.from_ambient(w_cur)

        # Two damped Newton steps in quotient coordinates to land near the mode,
        # then use the positive-definite negative Hessian as a frozen mass matrix.
        h_fd = 1e-3
        for newton_it in range(2):
            _, g0 = quotient.logp_grad(s_map)
            hess = np.empty((quotient.q_dim, quotient.q_dim), dtype=np.float64)
            for j in range(quotient.q_dim):
                sp = s_map.copy()
                sp[j] += h_fd
                _, gp = quotient.logp_grad(sp)
                hess[:, j] = -(gp - g0) / h_fd
            hess = 0.5 * (hess + hess.T)
            eigvals, eigvecs = np.linalg.eigh(hess)
            eigvals = np.clip(np.where(np.isfinite(eigvals), eigvals, 1.0), 0.5, 400.0)
            mass_inv = (eigvecs * (1.0 / eigvals)[None, :]) @ eigvecs.T
            if newton_it == 0:
                delta = mass_inv @ g0
                dn = float(np.linalg.norm(delta))
                if dn > 0.8:
                    delta *= 0.8 / dn
                cand = s_map + delta
                if cand[0] > 0.1:
                    s_map = cand
        mass = (eigvecs * eigvals[None, :]) @ eigvecs.T
        mass_chol = np.linalg.cholesky(mass)
        init_chol = (eigvecs * (0.35 / np.sqrt(eigvals))[None, :]) @ eigvecs.T

        def init_fn(rng, c):
            s = s_map + init_chol @ rng.normal(size=quotient.q_dim)
            s[0] = max(float(s[0]), 0.1)
            if quotient.pos_col1_s_idx is not None:
                s[quotient.pos_col1_s_idx] = max(float(s[quotient.pos_col1_s_idx]), 0.05)
            return s

        return _hmc(
            seed, n_chains, n_steps, burn_in,
            eps_range=(0.55, 0.72), lengths=(2,),
            init_fn=init_fn,
            logp_grad_fn=quotient.logp_grad,
            output_fn=quotient.to_ambient,
            mass_chol=mass_chol,
            mass_inv=mass_inv,
            dim_out=dim,
        )
    # Generic fallback for non-paired 1-D gauges.
    init_fn = lambda rng, c: rng.normal(0.0, 0.8, size=dim)
    return _hmc(
        seed, n_chains, n_steps, burn_in,
        eps_range=(0.07, 0.095), lengths=(3, 4),
        init_fn=init_fn,
        logp_grad_fn=target.log_prob_and_grad,
        output_fn=lambda x: x,
        dim_out=dim,
    )


def run_gauge_sampler(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.05,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run gauge-fixed quotient-space HMC, returning (n_chains, n_keep, dim)."""
    probe = np.random.default_rng(seed).normal(0.0, 0.8, size=dim)
    jac, null = _invariant_jacobian(target, probe)
    gauge_dim = int(null.shape[0])
    if gauge_dim > max(1, dim // 4):
        return _scaling_sampler(target, dim, seed, n_chains, n_steps, burn_in, jac, probe)
    return _rotation_sampler(target, dim, seed, n_chains, n_steps, burn_in, probe, null)
