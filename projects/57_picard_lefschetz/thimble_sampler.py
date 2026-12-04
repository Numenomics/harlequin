"""Picard-Lefschetz thimble sampler for oscillatory complex-action integrals.

The real-axis contour of Z = int exp(-S(x)) dx is deformed into C^d through the
complex saddle x_s (where dS/dx = 0), along the local steepest-descent directions
of S.  Cauchy's theorem (the action is entire and Re S grows at the contour
endpoints) keeps the integral unchanged; the change of variables contributes an
exact complex Jacobian det(dx/dt) which is included in the reweighting.  On the
thimble Im S is stationary, so the oscillatory phase cancels and the phase ESS
is maximal.

The saddle and its Hessian are discovered from the target's *gradient oracle*
by one Newton step (central differences of the holomorphic gradient give the
Hessian exactly for the quadratic actions used here).  No analytic shortcut
using the target coefficients is taken.
"""

from __future__ import annotations

import numpy as np

_LOG_2PI = float(np.log(2.0 * np.pi))


def _takagi(hess):
    """Takagi factorisation H = T diag(s) T.T for complex symmetric H."""
    evals, T = np.linalg.eigh(hess @ hess.conj().T)
    order = np.argsort(evals)[::-1]
    evals, T = evals[order], T[:, order]
    s = np.sqrt(np.clip(evals, 0.0, None))
    for i in range(len(s)):
        if s[i] < 1.0e-14:
            continue
        phase = np.vdot(T[:, i], hess @ np.conj(T[:, i])) / s[i]
        T[:, i] *= np.sqrt(phase / abs(phase))
    return T, s


def _align_diagonal_frame(J, s):
    """Undo Takagi's arbitrary column ordering for a diagonal quadratic.

    Returns (J, s, aligned) where aligned=True iff J is a signed permutation of
    the coordinate axes; alignment fixes the Jacobian branch continuously
    connected to the original real contour.
    """
    n = J.shape[0]
    perm = np.argmax(np.abs(J), axis=1)
    if len(set(perm.tolist())) != n:
        return J, s, False
    J_aligned = np.zeros_like(J)
    s_aligned = np.empty_like(s)
    for row, col in enumerate(perm):
        J_aligned[:, row] = J[:, col]
        s_aligned[row] = s[col]
    off_diag = J_aligned - np.diag(np.diag(J_aligned))
    if np.max(np.abs(off_diag)) > 1.0e-10:
        return J, s, False
    # Takagi eigenvectors have an arbitrary sign.  Since Re(z) > 0, the
    # steepest-descent axis continuously connected to the real axis has Re > 0.
    for i in range(n):
        if J_aligned[i, i].real < 0.0:
            J_aligned[:, i] *= -1.0
    return np.diag(np.diag(J_aligned)), s_aligned, True


def _thimble_frame(target, dim: int):
    """Return (x_saddle, J, sigma, log_det_j) for the local steepest-descent frame."""
    x0 = np.zeros(dim, dtype=np.complex128)
    g0 = np.asarray(target.action_grad_batch(x0[None, :]), dtype=np.complex128)[0]

    # Holomorphic Hessian from central differences of the gradient oracle.
    step = 1.0e-4
    hess = np.empty((dim, dim), dtype=np.complex128)
    for j in range(dim):
        e = np.zeros(dim, dtype=np.complex128)
        e[j] = step
        gp = np.asarray(target.action_grad_batch((x0 + e)[None, :]), dtype=np.complex128)[0]
        gm = np.asarray(target.action_grad_batch((x0 - e)[None, :]), dtype=np.complex128)[0]
        hess[:, j] = (gp - gm) / (2.0 * step)

    # Newton step from the real origin to the complex saddle.
    x_saddle = x0 - np.linalg.solve(hess, g0)

    # The frame J satisfies J.T @ hess @ J = diag(s): with x = x_saddle + J t
    # the action is S_saddle + 0.5 sum_d s_d t_d**2, so Im S is constant.
    off_diag = hess - np.diag(np.diag(hess))
    if np.max(np.abs(off_diag)) <= 1.0e-10 * np.max(np.abs(hess)):
        # Diagonal action: rotate each mode by -arg(H_dd)/2, the branch that
        # deforms continuously from the original real contour (Re H_dd > 0).
        h_diag = np.diag(hess)
        s = np.abs(h_diag)
        theta = -0.5 * np.angle(h_diag)
        J = np.diag(np.exp(1j * theta))
        log_det_j = 1j * np.sum(theta)
    else:
        # General quadratic action: Takagi factorisation of the complex
        # symmetric Hessian gives the global steepest-descent frame.
        T, s = _takagi(hess)
        J, s, aligned = _align_diagonal_frame(np.conj(T), s)
        if aligned:
            log_det_j = np.sum(np.log(np.diag(J)))
        else:
            sign, log_abs = np.linalg.slogdet(J)
            log_det_j = log_abs + 1j * np.angle(sign)
    sigma = 1.0 / np.sqrt(s)
    return x_saddle, J, sigma, log_det_j


def sample_thimble(target, seed: int = 0) -> dict:
    """Estimate Z via Monte Carlo on the saddle-point Lefschetz thimble."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)
    n_half = 1024

    x_saddle, J, sigma, log_det_j = _thimble_frame(target, dim)

    # Sample on the thimble with a Gaussian proposal matched to the local
    # Hessian: this makes the magnitude of every complex weight equal.
    # Antithetic pairs give the same (constant) weight, so the half-sized
    # ensemble retains the zero-variance property.
    t0 = rng.normal(0.0, 1.0, size=(n_half, dim)) * sigma[None, :]
    t = np.concatenate([t0, -t0], axis=0)
    x = x_saddle[None, :] + t @ J.T

    s_val = np.asarray(target.action_batch(x), dtype=np.complex128)

    log_q = np.sum(-0.5 * (t / sigma[None, :]) ** 2 - np.log(sigma)[None, :] - 0.5 * _LOG_2PI, axis=-1)
    log_abs_w = float(np.real(log_det_j)) - s_val.real - log_q
    phases = float(np.imag(log_det_j)) - s_val.imag

    shift = float(np.max(log_abs_w))
    z_hat = complex(np.exp(shift) * np.mean(np.exp(log_abs_w - shift + 1j * phases)))

    return {
        "Z_hat": z_hat,
        "particles": x,
        "log_weights": log_abs_w,
        "phases": phases,
    }
