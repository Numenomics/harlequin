"""Reference measure pi_0 for the tempering path: a defensive Gaussian mixture.

pi_0 = (1 - a) N(m0, s0^2 I) + a/K sum_k N(mu_k, c^2 H_k^{-1}), where mu_k are distinct
local modes found by a batched ascent scout and H_k is the negative Hessian there.

Geometric tempering from a broad Gaussian loses narrow modes: a mode of scale s keeps
relative mass ~ s^{d (1 - beta)} along the path, so it is extinct long before beta = 1. Laplace
components keep particles in every scouted basin for the whole path. pi_0 is a normalised
density, so every weight stays exact. The scout is the opposite of wbpce's MAP collapse:
modes seed the *reference*, while the typical set is still reached by tempering and MAMS.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

LOG_2PI = np.log(2.0 * np.pi)


class Reference:
    def __init__(self, m0, s0, modes=(), covs=(), a=0.5):
        self.d = len(m0)
        self.means = [np.asarray(m0, float)] + [np.asarray(m) for m in modes]
        covs = [s0**2 * np.eye(self.d)] + [np.asarray(c) for c in covs]
        self.chols = [np.linalg.cholesky(c) for c in covs]
        self.precs = [np.linalg.inv(c) for c in covs]
        k = len(modes)
        self.logw = np.log(np.array([1.0 - a] + [a / k] * k)) if k else np.zeros(1)
        self.logdets = [2 * np.sum(np.log(np.diag(L))) for L in self.chols]

    @property
    def n_modes(self):
        return len(self.means) - 1

    def sample(self, n, rng):
        comp = rng.choice(len(self.means), size=n, p=np.exp(self.logw))
        z = rng.standard_normal((n, self.d))
        out = np.empty((n, self.d))
        for k in range(len(self.means)):
            m = comp == k
            out[m] = self.means[k] + z[m] @ self.chols[k].T
        return out

    def __call__(self, X):
        """(log pi_0(X), grad log pi_0(X))."""
        lps, grads = [], []
        for m, P, ld, lw in zip(self.means, self.precs, self.logdets, self.logw):
            r = X - m
            Pr = r @ P
            lps.append(lw - 0.5 * np.sum(r * Pr, 1) - 0.5 * ld - 0.5 * self.d * LOG_2PI)
            grads.append(-Pr)
        lps = np.stack(lps)
        lp = logsumexp(lps, 0)
        resp = np.exp(lps - lp)
        return lp, np.einsum("kn,knd->nd", resp, np.stack(grads))


def scout_modes(vg, X0, aux0, n_iter=150, tol_grad=1e-4, merge_maha=3.0, inflate=1.2):
    """Batched ascent with per-point adaptive steps, then finite-difference Laplace fits.

    ``vg(X, aux) -> (lp, grad, aux)`` counts its own cost. Returns (modes, covs).
    """
    X, aux = X0.copy(), aux0
    lp, g, aux = vg(X, aux)
    step = np.full(len(X), 0.1 / (np.linalg.norm(g, axis=1) + 1e-12))
    stall = 0
    for _ in range(n_iter):
        Xn = X + step[:, None] * g
        lpn, gn, auxn = vg(Xn, aux)
        ok = lpn > lp
        lp_old = lp
        X = np.where(ok[:, None], Xn, X)
        lp, g = np.where(ok, lpn, lp), np.where(ok[:, None], gn, g)
        aux = np.where(ok[:, None], np.asarray(auxn), np.asarray(aux))
        gain = np.where(ok, lpn - lp_old, 0.0)
        step = np.where(ok, step * 1.3, step * 0.4)
        stall = stall + 1 if np.nanmax(gain) < 1e-8 else 0
        if stall >= 3:  # every chain has stopped improving
            break
    d = X.shape[1]
    order = np.argsort(-lp)
    modes, covs, precs = [], [], []
    for i in order:
        if not np.isfinite(lp[i]):
            continue
        # central finite-difference Hessian from gradients
        hstep = 1e-4 * (1.0 + np.abs(X[i]))
        E = np.diag(hstep)
        P = np.concatenate([X[i] + E, X[i] - E])
        _, gp, _ = vg(P, np.repeat(np.asarray(aux)[i : i + 1], 2 * d, 0))
        H = (gp[:d] - gp[d:]) / (2 * hstep[:, None])
        negH = -0.5 * (H + H.T)
        lam = np.linalg.eigvalsh(negH)
        if lam.min() <= 0:  # saddle or flat: not a usable Laplace component
            continue
        if any((X[i] - m) @ Pm @ (X[i] - m) < merge_maha**2 for m, Pm in zip(modes, precs)):
            continue
        modes.append(X[i].copy())
        precs.append(negH)
        covs.append(inflate**2 * np.linalg.inv(negH))
    return modes, covs
