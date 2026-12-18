"""Shift C: Fisher-preconditioned microcanonical dynamics in branchless lockstep.

All K chains move together on the velocity sphere ||u|| = 1 (isokinetic / ESH dynamics),
using the minimal-norm (Omelyan) splitting B(l e) A(e/2) B((1-2l) e) A(e/2) B(l e).

* ``mams_sweep``: Metropolis-adjusted microcanonical (MAMS) trajectories with a full
  velocity refresh. These are exactly pi_beta-invariant, so they emit Delta log w = 0. The
  step size adapts between trajectories toward a target acceptance rate.
* ``laps_warmup``: unadjusted MCLMC with partial refresh. The step size is set from the
  energy-error variance per dimension (EEVPD), and the sweep stops when the moving-window
  second moments settle ("adjustment is best served warm"). It is only a burn-in: weights
  are never trusted across it, and a MAMS window always follows.

Targets with fewer than 4 dimensions are padded with independent N(0, 1) coordinates (exact
and free), because the isokinetic sphere degenerates for d <= 2.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

LAMBDA_MN = 0.1931833275037836
MIN_DIM = 4


@jax.jit
def _b_update(u, g, tau):
    """ESH velocity update with momentum step tau (BlackJAX isokinetic form)."""
    D = u.shape[1]
    gn = jnp.linalg.norm(g, axis=1, keepdims=True) + 1e-300
    e = g / gn
    ue = jnp.sum(u * e, 1, keepdims=True)
    delta = tau * gn / (D - 1)
    zeta = jnp.exp(-delta)
    nu = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u
    dr = delta - jnp.log(2.0) + jnp.log(1 + ue + (1 - ue) * zeta**2)
    return nu / jnp.linalg.norm(nu, axis=1, keepdims=True), (dr * (D - 1))[:, 0]


class Tempered:
    """log pi_beta = (1 - beta) log pi_0 + beta log p in whitened coordinates x = xbar + C y."""

    def __init__(self, red, beta, ref, xbar, C):
        self.red, self.beta, self.ref = red, beta, ref
        self.xbar, self.C = xbar, C
        self.d = C.shape[0]
        self.pad = max(0, MIN_DIM - self.d)
        self.cost = 0.0

    def x_of(self, y):
        return self.xbar + y[:, : self.d] @ self.C.T

    def combine(self, X, lt, gt, y):
        lp0, g0 = self.ref(X)
        b = self.beta
        lpb = (1 - b) * lp0 + b * lt if b < 1 else lt
        gx = (1 - b) * g0 + b * gt if b < 1 else gt
        lpb = np.where(np.isfinite(lpb), lpb, -np.inf)
        gy = gx @ self.C
        if self.pad:
            yp = y[:, self.d :]
            lpb = lpb - 0.5 * np.sum(yp**2, 1)
            gy = np.concatenate([gy, -yp], 1)
        return lpb, np.nan_to_num(gy)

    def __call__(self, y, aux):
        X = self.x_of(y)
        lt, gt, aux, c = self.red.value_and_grad(jnp.asarray(X), aux, warm=True)
        self.cost += c
        lt, gt = np.asarray(lt), np.asarray(gt)
        lpb, gy = self.combine(X, lt, gt, y)
        return lpb, gy, lt, gt, aux


def _integrate(tp, y, u, g, lpb, lt, gt, aux, eps, n_steps):
    kin = np.zeros(len(y))
    for _ in range(n_steps):
        for tau, dt in ((LAMBDA_MN * eps, 0.5 * eps), ((1 - 2 * LAMBDA_MN) * eps, 0.5 * eps)):
            u, k = _b_update(jnp.asarray(u), jnp.asarray(g), tau)
            u, kin = np.asarray(u), kin + np.asarray(k)
            y = y + dt * u
            lpb, g, lt, gt, aux = tp(y, aux)
        u, k = _b_update(jnp.asarray(u), jnp.asarray(g), LAMBDA_MN * eps)
        u, kin = np.asarray(u), kin + np.asarray(k)
    return y, u, g, lpb, lt, gt, aux, kin


def mams_sweep(X, lt, gt, aux, tp: Tempered, eps, n_traj, rng, L=None, acc_target=0.9, adapt=True, collect=False):
    """n_traj MAMS trajectories for all chains. Returns the state, eps, mean acceptance and draws."""
    K = X.shape[0]
    D = tp.d + tp.pad
    L = L if L is not None else np.sqrt(D)
    Cinv = np.linalg.inv(tp.C)
    accs, draws = [], []
    for _ in range(n_traj):
        y0 = (X - tp.xbar) @ Cinv.T
        if tp.pad:
            y0 = np.concatenate([y0, rng.standard_normal((K, tp.pad))], 1)
        lpb0, g0 = tp.combine(X, lt, gt, y0)
        u = rng.standard_normal((K, D))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        n_steps = int(max(1, round(L * rng.uniform(0.7, 1.3) / eps)))
        y1, _, _, lpb1, lt1, gt1, aux1, kin = _integrate(tp, y0, u, g0, lpb0, lt, gt, aux, eps, n_steps)
        dE = kin - (lpb1 - lpb0)
        acc_p = np.where(np.isfinite(dE), np.exp(np.minimum(0.0, -np.nan_to_num(dE, nan=np.inf))), 0.0)
        acc = rng.random(K) < acc_p
        X = np.where(acc[:, None], tp.x_of(y1), X)
        lt = np.where(acc, lt1, lt)
        gt = np.where(acc[:, None], gt1, gt)
        aux = jnp.where(jnp.asarray(acc)[:, None], aux1, aux)
        a = float(np.mean(acc_p))
        accs.append(a)
        if adapt:
            eps *= float(np.exp(1.5 * (a - acc_target)))
        if collect:
            draws.append(X.copy())
    return X, lt, gt, aux, eps, float(np.mean(accs)), draws


def laps_warmup(X, lt, gt, aux, tp: Tempered, eps, rng, max_steps=400, window=25, eevpd_target=5e-4, tol=0.03):
    """Unadjusted lockstep MCLMC until moving-window second moments settle."""
    K = X.shape[0]
    D = tp.d + tp.pad
    L = np.sqrt(D)
    Cinv = np.linalg.inv(tp.C)
    y = (X - tp.xbar) @ Cinv.T
    if tp.pad:
        y = np.concatenate([y, rng.standard_normal((K, tp.pad))], 1)
    lpb, g = tp.combine(X, lt, gt, y)
    u = rng.standard_normal((K, D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    prev, steps = None, 0
    while steps < max_steps:
        acc_m2 = np.zeros(D)
        for _ in range(window):
            lpb_old = lpb
            y, u, g, lpb, lt, gt, aux, kin = _integrate(tp, y, u, g, lpb, lt, gt, aux, eps, 1)
            dE = kin - (lpb - lpb_old)
            eevpd = float(np.nanmean(dE**2)) / D
            eps *= float(np.clip((eevpd_target / max(eevpd, 1e-300)) ** (1 / 6), 0.7, 1.3))
            c = np.exp(-eps / L)
            u = c * u + np.sqrt(1 - c**2) * rng.standard_normal(u.shape) / np.sqrt(D)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            acc_m2 += np.mean(y**2, 0)
            steps += 1
        m2 = acc_m2 / window
        if prev is not None and np.max(np.abs(m2 - prev) / (prev + 1e-12)) < tol:
            break
        prev = m2
    return tp.x_of(y), lt, gt, aux, eps, steps
