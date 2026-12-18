"""Shift B: Sylvester-exact Stein-Poisson transport steps, plus the Fisher-SPD metric.

Along the geometric path log pi_beta = (1 - beta) log pi_0 + beta log p, one step fits the
velocity field

    v(x) = d * (x - xbar) + b + U V^T (x - xbar) + sum_j alpha_j kappa(x, zeta_j),

with V the top-r principal directions of the weighted swarm and kappa an IMQ kernel in the
Fisher metric M. The Liouville residual

    R(x) = d/dbeta log pi_beta(x) + div v(x) + v(x) . grad log pi_beta(x) - c

is linear in (d, b, U, A, c), so the fit is one weighted ridge solve. The map
f(x) = x + h v(x) has Jacobian diag(1 + h d) + h [U, A] [V, G(x)]^T, so Sylvester's
identity gives the exact log-determinant from an (r+P) x (r+P) matrix. The kernel part is
scaled down until the global contraction bound holds (h ||D^-1|| Lip(v - diag) <= 0.8);
then f is a global diffeomorphism and the weight update is exact importance sampling,
whatever the quality of the fit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

IMQ_GRAD_BOUND = 2.0 / (3.0 * np.sqrt(3.0))  # sup_r r / (c0^2 + r^2)^{3/2} * c0^2


# ----------------------------------------------------------------------------- Fisher-SPD metric


def weighted_cov(X, w):
    m = w @ X
    Xc = X - m
    return m, (Xc * w[:, None]).T @ Xc


def spd_sqrt_and_invsqrt(A):
    lam, V = np.linalg.eigh(0.5 * (A + A.T))
    lam = np.maximum(lam, 1e-300)
    return (V * np.sqrt(lam)) @ V.T, (V / np.sqrt(lam)) @ V.T


def fisher_metric(X, S, w, shrink=1e-3):
    """M = Sigma_x^{-1} # Sigma_s, the SPD geometric mean (exact precision for a Gaussian)."""
    d = X.shape[1]
    _, Sx = weighted_cov(X, w)
    _, Ss = weighted_cov(S, w)
    Sx = (1 - shrink) * Sx + shrink * np.trace(Sx) / d * np.eye(d)
    Ss = (1 - shrink) * Ss + shrink * np.trace(Ss) / d * np.eye(d)
    rx, irx = spd_sqrt_and_invsqrt(Sx)
    inner_sqrt, _ = spd_sqrt_and_invsqrt(rx @ Ss @ rx)
    M = irx @ inner_sqrt @ irx
    return 0.5 * (M + M.T)


# ----------------------------------------------------------------------------- landmarks


def systematic(w, n, rng):
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n)


def landmarks(X, w, M, P, c0, rng):
    """Pivoted Cholesky on the IMQ Gram matrix of typical-set candidates (drawn by weight)."""
    cand = X[np.unique(systematic(w, 6 * P, rng))]
    L = np.linalg.cholesky(M)
    Y = cand @ L  # ||x - y||_M = ||L^T (x - y)||
    n = len(Y)
    P = min(P, n)
    diag = np.full(n, 1.0 / c0)
    R = np.zeros((P, n))
    piv = []
    for k in range(P):
        j = int(np.argmax(diag))
        if diag[j] < 1e-10 / c0:
            break
        piv.append(j)
        col = (c0**2 + np.sum((Y - Y[j]) ** 2, 1)) ** -0.5
        col = (col - R[:k, j] @ R[:k]) / np.sqrt(diag[j])
        R[k] = col
        diag = np.maximum(diag - col**2, 0.0)
    return cand[piv]


# ----------------------------------------------------------------------------- velocity features


def _kernel(X, Z, M, c0):
    D = X[:, None, :] - Z[None]  # (K, P, d)
    MD = D @ M
    kap = (c0**2 + jnp.sum(D * MD, -1)) ** -0.5  # (K, P)
    G = -(kap**3)[..., None] * MD  # grad_x kappa: (K, P, d)
    return kap, G


@jax.jit
def features(X, S, xbar, V, Z, M, c0):
    K, d = X.shape
    Xc = X - xbar
    p = Xc @ V  # (K, r)
    kap, G = _kernel(X, Z, M, c0)
    f_d = Xc * S + 1.0
    f_b = S
    f_u = (S[:, :, None] * p[:, None, :] + V[None]).reshape(K, -1)  # (l, k)
    f_a = (S[:, :, None] * kap[:, None, :] + jnp.swapaxes(G, 1, 2)).reshape(K, -1)  # (l, j)
    return jnp.concatenate([f_d, f_b, f_u, f_a], axis=1)


def unpack(theta, d, r, P):
    dd, b = theta[:d], theta[d : 2 * d]
    U = theta[2 * d : 2 * d + d * r].reshape(d, r)
    A = theta[2 * d + d * r :].reshape(d, P)
    return dd, b, U, A


def basins(X, w, M, rng, n_sub=400, link=1.5):
    """Single-linkage basins of the weighted swarm in the Fisher metric.

    Edges join subsample points closer than ``link`` times the median nearest-neighbour
    distance; every particle takes the label of its nearest subsample point.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    L = np.linalg.cholesky(M)
    sub = np.unique(systematic(w, min(n_sub, len(X)), rng))
    Ys, Ya = X[sub] @ L, X @ L
    dist = np.sqrt(np.maximum(np.sum(Ys**2, 1)[:, None] + np.sum(Ys**2, 1)[None] - 2 * Ys @ Ys.T, 0.0))
    np.fill_diagonal(dist, np.inf)
    thr = link * np.median(dist.min(1))
    _, lab = connected_components(csr_matrix(dist < thr), directed=False)
    da = np.sum(Ya**2, 1)[:, None] + np.sum(Ys**2, 1)[None] - 2 * Ya @ Ys.T
    return lab[np.argmin(da, 1)]


def fit_velocity(X, S, dlogpi, w, xbar, V, Z, M, c0, ridge, labels=None):
    """Weighted ridge solve of the Liouville residual; returns the parameter vector and fit R^2.

    With basin ``labels`` the constant c becomes one reaction constant per basin (eliminated
    by within-basin weighted centering). This is the Feynman-Kac split: the velocity field
    transports shape inside a basin, and the weights carry the free-energy change between
    basins, which no mass-conserving field could move across a void.
    """
    F = np.asarray(features(X, S, xbar, V, Z, M, c0))
    y = -np.asarray(dlogpi)
    labels = np.zeros(len(X), int) if labels is None else labels
    Fc, yc = F.copy(), y.copy()
    for k in np.unique(labels):
        m = labels == k
        wk = w[m] / max(w[m].sum(), 1e-300)
        Fc[m] -= wk @ F[m]
        yc[m] -= wk @ y[m]
    scale = np.sqrt(w @ Fc**2) + 1e-12
    Fs = Fc / scale
    sw = np.sqrt(w)[:, None]
    A_ = Fs * sw
    by = yc * sw[:, 0]
    n_par = Fs.shape[1]
    if n_par <= A_.shape[0]:
        theta = np.linalg.solve(A_.T @ A_ + ridge * np.eye(n_par), A_.T @ by)
    else:
        alpha = np.linalg.solve(A_ @ A_.T + ridge * np.eye(A_.shape[0]), by)
        theta = A_.T @ alpha
    resid = by - A_ @ theta
    r2 = 1.0 - (resid @ resid) / max(by @ by, 1e-300)
    return theta / scale, float(r2)


# ----------------------------------------------------------------------------- Sylvester step


@jax.jit
def _apply(X, xbar, dd, b, U, V, A, Z, M, c0, h, gamma):
    kap, G = _kernel(X, Z, M, c0)
    Xc = X - xbar
    v = dd * Xc + b + (Xc @ V) @ U.T + gamma * kap @ A.T
    Y = X + h * v
    Dg = 1.0 + h * dd  # (d,)
    Ut = jnp.concatenate([h * U, h * gamma * A], axis=1)  # (d, r+P)
    VtDU = V.T @ (Ut / Dg[:, None])  # (r, r+P)
    GtDU = jnp.einsum("kpd,dq->kpq", G, Ut / Dg[:, None])  # (K, P, r+P)
    Kmat = jnp.concatenate([jnp.broadcast_to(VtDU, (X.shape[0],) + VtDU.shape), GtDU], axis=1)
    Kmat = Kmat + jnp.eye(Kmat.shape[1])[None]
    _, logabs = jnp.linalg.slogdet(Kmat)
    return Y, jnp.sum(jnp.log(jnp.abs(Dg))) + logabs


def transport_step(X, S, dlogpi, w, M, h_max, rng, r=8, P=48, ridge=1e-3, contraction=0.8, max_disp=1.0, reaction=True):
    """One Sylvester-exact step. Returns (Y, log|det J_f|, info)."""
    K, d = X.shape
    r = min(r, d)
    xbar, C = weighted_cov(X, w)
    lam, vec = np.linalg.eigh(C)
    V = vec[:, ::-1][:, :r]
    # IMQ scale: half the median squared M-distance between swarm points
    idx = rng.choice(K, size=min(K, 256), replace=False)
    Xs = X[idx]
    Lm = np.linalg.cholesky(M)
    Ys = Xs @ Lm
    sq = np.sum((Ys[:, None] - Ys[None]) ** 2, -1)
    c0 = float(np.sqrt(0.5 * np.median(sq[np.triu_indices(len(Ys), 1)])) + 1e-12)
    Z = landmarks(X, w, M, P, c0, rng)
    P = len(Z)
    labels = basins(X, w, M, rng) if reaction else None
    theta, r2 = fit_velocity(X, S, dlogpi, w, xbar, V, Z, M, c0, ridge, labels)
    dd, b, U, A = unpack(theta, d, r, P)
    # global diffeomorphism: h ||D^{-1}|| (||U V^T|| + gamma sum_j ||alpha_j|| sup||grad kappa||) <= contraction
    h = h_max
    if np.min(1.0 + h * dd) < 0.2:  # keep the diagonal part orientation-preserving and well conditioned
        h = min(h, 0.8 / max(-np.min(dd), 1e-300))
    dinv = 1.0 / np.min(1.0 + h * dd)
    lip_uv = np.linalg.norm(U, 2)  # ||U V^T|| = ||U|| for orthonormal V
    if h * dinv * lip_uv > 0.5 * contraction:
        h = 0.5 * contraction / (dinv * lip_uv)
        dinv = 1.0 / np.min(1.0 + h * dd)
    # sup_x ||A G(x)^T|| <= min(sum_j ||alpha_j||, sqrt(P) ||A||_2) * sup ||grad kappa||
    a_norm = min(np.sum(np.linalg.norm(A, axis=0)), np.sqrt(P) * np.linalg.norm(A, 2))
    lip_k = a_norm * np.sqrt(np.linalg.norm(M, 2)) * IMQ_GRAD_BOUND / c0**2
    room = contraction / (h * dinv) - lip_uv
    gamma = float(np.clip(room / max(lip_k, 1e-300), 0.0, 1.0))
    # trust region: no particle moves more than max_disp in the Fisher metric (first-order
    # Liouville accuracy; keeps particles inside their basin)
    kap, _ = _kernel(jnp.asarray(X), jnp.asarray(Z), jnp.asarray(M), c0)
    Xc = X - xbar
    vx = dd * Xc + b + (Xc @ V) @ U.T + gamma * np.asarray(kap) @ A.T
    # local scale: score covariance = average local precision (between-basin spread inflates
    # Sigma_x and therefore M, but not Sigma_s)
    _, Ss = weighted_cov(S, w)
    Ss = Ss + 1e-6 * np.trace(Ss) / d * np.eye(d)
    disp = np.sqrt(np.max(np.einsum("ki,ij,kj->k", vx, Ss, vx)))
    if h * disp > max_disp:
        h = max_disp / disp
    Y, logdet = _apply(
        jnp.asarray(X), xbar, jnp.asarray(dd), jnp.asarray(b), jnp.asarray(U), jnp.asarray(V),
        jnp.asarray(A), jnp.asarray(Z), jnp.asarray(M), c0, h, gamma,
    )
    return np.asarray(Y), np.asarray(logdet), {"r2": r2, "n_basins": 1 if labels is None else int(labels.max() + 1), "h": float(h), "gamma": gamma, "c0": c0, "P": P}
