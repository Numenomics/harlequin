"""Ensemble-fitted transport (Upgrade 3): C-component mixture of affine x triangular maps.

Each component c owns x = mu_c + L_c u and a triangular location-scale map between u and the
latent z (in a variance-DAG order pi_c):

    h_k = (W_k^T u_{pi(1:k-1)} - o_k) / sd_k          (rank r <= 3 bottleneck)
    z_k = (u_{pi(k)} - mu_k(h_k)) exp(-g_k(h_k))
    mu_k(h) = m0_k + a_k^T h + b_k^T phi_q(h)          (Huberized quadratic, linear for |h| > 15)
    g_k(h)  = soft_clamp(c0_k + c_k^T h, 15)           (linear log-scale, soft-clamped at +-15)

The inverse is forward substitution and log|dx/dz| = log|det L_c| + sum_k g_k. Fitting uses
only particle positions (moments, power iterations, ridge least squares), never gradients.

With C > 1 components the latent state is (c, z) and the pulled-back target is

    pi_z(c, z) = p(T_c z) |det J_c(z)| r_c(T_c z),

where r_c(x) is a fixed responsibility (Student-t mixture). Its x-marginal is exactly p,
because sum_c r_c(x) = 1. A component swap at fixed z therefore needs only C evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

EULER_LOGCHI2 = 1.2703628454614782  # -E[log chi^2_1]


@dataclass(frozen=True)
class TransportConfig:
    rank: int = 3
    g_max: float = 15.0  # soft-clamp bound on g_k(h), preventing exp overflow (exp(15) ~ 3.3e6)
    q_cap: float = 15.0  # Huberized quadratic crossover |h| = q_cap (exact h^2 for |h| <= 10)
    c_max: int = 1  # mixture components (BIC picks 1..c_max)
    tri: bool = True
    tri_max_dim: int = 128
    tri_min_particles: int = 96
    resp_nu: float = 4.0
    max_overlap: float = 0.05


# ----------------------------------------------------------------------------- evaluation


def _huber_quad(h, cap=15.0):
    """Exact quadratic h^2 for |h| << cap, linear cap * |h| in extreme tails."""
    return (h * h) / jnp.sqrt(1.0 + (h / cap) ** 2)


def _huber_quad_np(h, cap=15.0):
    return (h * h) / np.sqrt(1.0 + (h / cap) ** 2)


def _soft_clamp(x, bound=15.0):
    """Smooth odd clamp: exact identity inside [-bound+3, bound-3], saturates at +-bound."""
    # M - softplus(M - x) + softplus(-x - M) for x >= 0 (cancellation-free for huge |x|)
    pos = bound - jax.nn.softplus(bound - x) + jax.nn.softplus(-x - bound)
    neg = -bound + jax.nn.softplus(bound + x) - jax.nn.softplus(x - bound)
    return jnp.where(x >= 0.0, pos, neg)


def _soft_clamp_np(x, bound=15.0):
    sp = lambda t: np.logaddexp(0.0, t)
    pos = bound - sp(bound - x) + sp(-x - bound)
    neg = -bound + sp(bound + x) - sp(x - bound)
    return np.where(x >= 0.0, pos, neg)


def _comp(params, c):
    return jax.tree.map(lambda a: a[c], params["comp"])


def _features(h, q_cap):
    return h, _huber_quad(h, q_cap), h


def _h_all(p, up):
    return (jnp.einsum("kjr,j->kr", p["W"], up) - p["o"]) / p["sd"]


def tri_forward(p, up, g_max=15.0, q_cap=15.0):
    """Whitened, permuted u -> latent z. Returns (z, sum_g)."""
    h = _h_all(p, up)
    lin, quad, sc = _features(h, q_cap)
    mu = p["m0"] + jnp.sum(p["a"] * lin + p["b"] * quad, -1)
    g = _soft_clamp(p["c0"] + jnp.sum(p["cc"] * sc, -1), g_max)
    return (up - mu) * jnp.exp(-g), jnp.sum(g)


def tri_inverse(p, z, g_max=15.0, q_cap=15.0):
    """Latent z -> whitened, permuted u by forward substitution. Returns (u, sum_g)."""
    d = z.shape[0]

    def body(carry, k):
        up, sg = carry
        h = (p["W"][k].T @ up - p["o"][k]) / p["sd"][k]
        lin, quad, sc = _features(h, q_cap)
        mu = p["m0"][k] + jnp.sum(p["a"][k] * lin + p["b"][k] * quad)
        g = _soft_clamp(p["c0"][k] + jnp.sum(p["cc"][k] * sc), g_max)
        return (up.at[k].set(z[k] * jnp.exp(g) + mu), sg + g), None

    (up, sg), _ = jax.lax.scan(body, (jnp.zeros_like(z), jnp.zeros((), z.dtype)), jnp.arange(d))
    return up, sg


def to_x(params, c, z):
    """(c, z) -> x and log|det dx/dz|."""
    p = _comp(params, c)
    if params["has_tri"]:
        up, sg = tri_inverse(p, z, params.get("g_max", 15.0), params.get("q_cap", 15.0))
    else:
        up, sg = z, 0.0
    u = jnp.zeros_like(up).at[p["perm"]].set(up)
    return p["mu"] + p["L"] @ u, p["logdetL"] + sg


def to_z(params, c, x):
    p = _comp(params, c)
    u = p["Linv"] @ (x - p["mu"])
    up = u[p["perm"]]
    if params["has_tri"]:
        z, sg = tri_forward(p, up, params.get("g_max", 15.0), params.get("q_cap", 15.0))
    else:
        z, sg = up, 0.0
    return z, p["logdetL"] + sg


def log_resp(params, x):
    """log r_c(x) for all c, shape (C,). Zero vector when C == 1."""
    comp = params["comp"]
    C = comp["mu"].shape[0]
    if C == 1:
        return jnp.zeros(1, x.dtype)
    nu = params["resp_nu"]
    d = x.shape[0]
    q = jnp.sum(jnp.einsum("cij,cj->ci", comp["Linv"], x[None] - comp["mu"]) ** 2, -1)
    lt = (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
        - comp["logdetL"]
        - 0.5 * (nu + d) * jnp.log1p(q / nu)
    )
    lj = params["logw"] + lt
    return lj - logsumexp(lj)


# ----------------------------------------------------------------------------- fitting


def shrink_cov(X, w=None):
    n, d = X.shape
    w = np.full(n, 1.0 / n) if w is None else w / w.sum()
    mu = w @ X
    Xc = X - mu
    S = (Xc * w[:, None]).T @ Xc
    n_eff = 1.0 / np.sum(w * w)
    alpha = d / (d + n_eff)
    S = (1 - alpha) * S + alpha * np.diag(np.diag(S))
    S += 1e-10 * np.trace(S) / d * np.eye(d)
    return mu, S


def _gmm_bic(Y, C, rng, iters=80):
    """EM for a full-covariance Gaussian mixture in whitened space; returns (bic, resp)."""
    n, d = Y.shape
    # k-means++ seeding
    centers = [Y[rng.integers(n)]]
    for _ in range(C - 1):
        d2 = np.min([np.sum((Y - c) ** 2, 1) for c in centers], axis=0)
        centers.append(Y[rng.choice(n, p=d2 / d2.sum())])
    mus = np.array(centers)
    covs = np.array([np.eye(d)] * C)
    logw = np.full(C, -np.log(C))
    ll_old = -np.inf
    for _ in range(iters):
        lj = np.empty((n, C))
        for c in range(C):
            Lc = np.linalg.cholesky(covs[c])
            sol = np.linalg.solve(Lc, (Y - mus[c]).T)
            lj[:, c] = logw[c] - 0.5 * np.sum(sol**2, 0) - np.sum(np.log(np.diag(Lc))) - 0.5 * d * np.log(2 * np.pi)
        m = lj.max(1, keepdims=True)
        ll_i = (m + np.log(np.exp(lj - m).sum(1, keepdims=True)))[:, 0]
        R = np.exp(lj - ll_i[:, None])
        Nk = R.sum(0) + 1e-12
        logw = np.log(Nk / n)
        mus = (R.T @ Y) / Nk[:, None]
        for c in range(C):
            Yc = Y - mus[c]
            covs[c] = (Yc * R[:, c : c + 1]).T @ Yc / Nk[c] + 1e-3 * np.eye(d)
        ll = ll_i.sum()
        if abs(ll - ll_old) < 1e-6 * abs(ll):
            break
        ll_old = ll
    n_par = C * (d + d * (d + 1) / 2) + C - 1
    return -2 * ll + n_par * np.log(n), R, mus, covs


def _max_overlap(mus, covs):
    """Largest pairwise Bhattacharyya coefficient between fitted components."""
    best = 0.0
    for i in range(len(mus)):
        for j in range(i + 1, len(mus)):
            S = 0.5 * (covs[i] + covs[j])
            dm = mus[i] - mus[j]
            db = 0.125 * dm @ np.linalg.solve(S, dm) + 0.5 * (
                np.linalg.slogdet(S)[1] - 0.5 * (np.linalg.slogdet(covs[i])[1] + np.linalg.slogdet(covs[j])[1])
            )
            best = max(best, float(np.exp(-db)))
    return best


def _power_top(Pm, wts, iters=30, rng=None):
    """Top-|eigen| vector of M = P^T diag(wts) P / n without forming M."""
    n, k = Pm.shape
    v = rng.normal(size=k) if rng is not None else np.ones(k)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        mv = Pm.T @ (wts * (Pm @ v)) / n
        lam = float(v @ mv)
        nv = np.linalg.norm(mv)
        if nv < 1e-14:
            return v, 0.0
        v = mv / nv
    return v, lam


def _ridge(F, y, lam=1e-3):
    n = F.shape[0]
    A = F.T @ F + lam * n * np.eye(F.shape[1])
    A[0, 0] -= lam * n  # do not shrink the intercept
    return np.linalg.solve(A, F.T @ y)


def _bic_keep(rss_full, rss_null, n, extra):
    return n * np.log(rss_full / n) + extra * np.log(n) < n * np.log(rss_null / n)


def variance_dag_order(U):
    """Order coordinates so that spread/mean modulators precede the coordinates they modulate."""
    n, d = U.shape

    def zs(A):
        A = A - A.mean(0)
        return A / (A.std(0) + 1e-12)

    A1, A2, A3 = zs(U), zs(np.abs(U)), zs(U**2)
    B1, B2 = zs(np.log(U**2 + 1e-6)), zs(U)
    D = np.maximum.reduce([np.abs(A1.T @ B1), np.abs(A2.T @ B1), np.abs(A3.T @ B2)]) / n
    np.fill_diagonal(D, 0.0)
    D = np.clip(D - 3.0 / np.sqrt(n), 0.0, None)  # noise floor
    score = D.sum(1) - D.sum(0)
    return np.argsort(-score, kind="stable")


def fit_triangular(U, cfg: TransportConfig, rng):
    n, d = U.shape
    r = cfg.rank
    perm = variance_dag_order(U)
    Up = U[:, perm]
    W = np.zeros((d, d, r))
    o = np.zeros((d, r))
    sd = np.ones((d, r))
    a = np.zeros((d, r))
    b = np.zeros((d, r))
    cc = np.zeros((d, r))
    m0 = np.zeros(d)
    c0 = np.zeros(d)
    m0[0] = Up[:, 0].mean()
    c0[0] = np.log(Up[:, 0].std() + 1e-12)
    for k in range(1, d):
        Pm = Up[:, :k]
        y = Up[:, k]
        yc = y - y.mean()
        ell = np.log(yc**2 + 1e-12 * yc.var() + 1e-300)
        ellc = ell - ell.mean()
        dirs = []
        v1, _ = _power_top(Pm, yc, rng=rng)  # rotated banana (w^T u)^2 -> mean
        dirs.append(v1)
        v2 = Pm.T @ ellc / n  # funnel: linear log-spread dependence
        if np.linalg.norm(v2) > 1e-12:
            dirs.append(v2 / np.linalg.norm(v2))
        v3, _ = _power_top(Pm, ellc, rng=rng)  # |w^T u| -> spread
        dirs.append(v3)
        # Orthonormalize directions (avoids collinear columns when k < r)
        raw_W = np.array(dirs[:r]).T  # (k, <=r)
        Q_w, R_w = np.linalg.qr(raw_W, mode="reduced")
        keep_w = np.abs(np.diag(R_w)) > 1e-6
        Wk = Q_w[:, keep_w] if np.any(keep_w) else Q_w[:, :1]
        rk = Wk.shape[1]
        Hraw = Pm @ Wk
        ok, sk = Hraw.mean(0), Hraw.std(0) + 1e-12
        H = (Hraw - ok) / sk
        # location
        F = np.column_stack([np.ones(n), H, _huber_quad_np(H, cfg.q_cap)])
        beta = _ridge(F, y)
        res = y - F @ beta
        if not _bic_keep(np.sum(res**2), np.sum(yc**2), n, 2 * rk):
            beta = np.zeros(1 + 2 * rk)
            beta[0] = y.mean()
            res = yc
        # log-scale: linear in h (soft-clamped at +-g_max during evaluation)
        le = np.log(res**2 + 1e-12 * res.var() + 1e-300)
        G = np.column_stack([np.ones(n), H])
        gam = _ridge(G, le)
        rss_full = np.sum((le - G @ gam) ** 2)
        rss_null = np.sum((le - le.mean()) ** 2)
        cvec = 0.5 * gam[1:]
        if not _bic_keep(rss_full, rss_null, n, rk):
            cvec = np.zeros(rk)
        # If location was kept only due to heteroscedastic outliers (e.g. funnel mouth),
        # re-check location in log-scale-whitened residuals so funnel children stay clean.
        if np.any(cvec != 0.0) and np.any(beta[1:] != 0.0):
            s_inv = np.exp(-_soft_clamp_np(H @ cvec, cfg.g_max))
            if not _bic_keep(np.sum((res * s_inv) ** 2), np.sum((yc * s_inv) ** 2), n, 2 * rk):
                beta = np.zeros(1 + 2 * rk)
                beta[0] = y.mean()
                res = yc
                le = np.log(res**2 + 1e-12 * res.var() + 1e-300)
                gam = _ridge(G, le)
                cvec = 0.5 * gam[1:] if _bic_keep(np.sum((le - G @ gam) ** 2), np.sum((le - le.mean()) ** 2), n, rk) else np.zeros(rk)
        tot = np.sum(np.abs(cvec))
        if tot > cfg.g_max:
            cvec *= cfg.g_max / tot
        zk = res * np.exp(-_soft_clamp_np(H @ cvec, cfg.g_max))
        W[k, :k, :rk] = Wk
        o[k, :rk], sd[k, :rk] = ok, sk
        m0[k] = beta[0]
        a[k, :rk] = beta[1 : 1 + rk]
        b[k, :rk] = beta[1 + rk :]
        cc[k, :rk] = cvec
        c0[k] = float(np.clip(np.log(zk.std() + 1e-12), -cfg.g_max, cfg.g_max))
    return dict(perm=perm, W=W, o=o, sd=sd, a=a, b=b, cc=cc, m0=m0, c0=c0)


def _identity_tri(d, r):
    return dict(
        perm=np.arange(d), W=np.zeros((d, d, r)), o=np.zeros((d, r)), sd=np.ones((d, r)),
        a=np.zeros((d, r)), b=np.zeros((d, r)), cc=np.zeros((d, r)), m0=np.zeros(d), c0=np.zeros(d),
    )


def fit_transport(X, cfg: TransportConfig, seed: int = 0):
    """Fit the mixture-of-triangular transport from an unweighted particle cloud X (K, d)."""
    X = np.asarray(X, np.float64)
    K, d = X.shape
    rng = np.random.default_rng(seed)
    mu, S = shrink_cov(X)
    Lg = np.linalg.cholesky(S)
    Y = np.linalg.solve(Lg, (X - mu).T).T
    C, R = 1, np.ones((K, 1))
    if cfg.c_max > 1 and K >= 20 * d:
        best = None
        for c in range(1, cfg.c_max + 1):
            bic, Rc, mus, covs = _gmm_bic(Y, c, rng)
            # A mixture must earn its place by separated basins. Overlapping components
            # usually mean one non-Gaussian basin (funnel, banana), which the triangular
            # map handles and an affine mixture does not.
            if c > 1 and _max_overlap(mus, covs) > cfg.max_overlap:
                continue
            if best is None or bic < best[0] - 10.0:
                best = (bic, Rc, c)
        _, R, C = best
        if C > 1 and R.sum(0).min() < 2 * d + 2:
            C, R = 1, np.ones((K, 1))
    use_tri = cfg.tri and d <= cfg.tri_max_dim
    comps = []
    logw = np.log(R.sum(0) / K)
    hard = R.argmax(1)
    for c in range(C):
        mu_c, S_c = shrink_cov(X, R[:, c] + 1e-12)
        L_c = np.linalg.cholesky(S_c)
        Linv = np.linalg.inv(L_c)
        tri = _identity_tri(d, cfg.rank)
        idx = np.where(hard == c)[0]
        if use_tri and C == 1 and len(idx) >= max(cfg.tri_min_particles, 2 * d):
            U = (X[idx] - mu_c) @ Linv.T
            tri = fit_triangular(U, cfg, rng)
        comps.append(dict(mu=mu_c, L=L_c, Linv=Linv, logdetL=np.sum(np.log(np.diag(L_c))), **tri))
    stacked = {k: jnp.asarray(np.stack([c_[k] for c_ in comps])) for k in comps[0]}
    params = dict(
        comp=stacked,
        logw=jnp.asarray(logw),
        resp_nu=cfg.resp_nu,
        has_tri=bool(use_tri and C == 1),
        g_max=cfg.g_max,
        q_cap=cfg.q_cap,
    )
    return params, C


def assign_components(key, params, X):
    """Draw c ~ r(. | x) for each particle (exact initialisation of the (c, z) state)."""
    lr = jax.vmap(lambda x: log_resp(params, x))(X)
    return jax.random.categorical(key, lr, axis=-1).astype(jnp.int32)
