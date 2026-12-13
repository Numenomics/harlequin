"""[MUTABLE] Contact-Geometry / Nose-Hoover Thermostatted HMC (Project 90).

Augments whitened phase space (z, p) with a Nose-Hoover thermostat variable
xi ~ N(0, Q^{-1}) and contact volume-compression variable s tracking

    ds / dt = -d * xi,      Delta s = log |det J| = -d * integral xi dt.

The extended target density is

    pi_ext(z, p, xi) propto exp(-H(z, p, xi)),
    H(z, p, xi) = U(z) + 0.5 * ||p||^2 + 0.5 * Q * xi^2,

where U(z) = -log p(mu + L z) in frozen warmup-whitened coordinates.
Each trajectory integrates L steps of the symmetric, time-reversible
palindromic Nose-Hoover / contact splitting:

    Psi_h = D(h/2) o C(h/2) o B(h/2) o A(h) o B(h/2) o C(h/2) o D(h/2)

where:
- D(tau): thermostat kick       xi <- xi + tau * (||p||^2 - d) / Q   (log|det| = 0)
- C(tau): conformal contraction p  <- exp(-tau * xi) * p             (log|det| = -d * tau * xi)
- B(tau): potential kick        p  <- p + tau * grad_z log p(z)      (log|det| = 0)
- A(tau): position drift        z  <- z + tau * p                    (log|det| = 0)

With the involution R(z, p, xi) = (z, -p, -xi), every elementary map satisfies
R o X(tau) o R = X(tau)^{-1}, so R o Psi_h^L is an exact involution with exact
log-Jacobian determinant Delta s = sum (-d * (h/2) * xi). The exact
Metropolis-Hastings acceptance ratio is

    log alpha = H(z_0, p_0, xi_0) - H(z_1, p_1, xi_1) + Delta s.

Between trajectories, Horowitz GHMC applies exact N(0, I) x N(0, Q^{-1})
partial refreshment followed by R o K_MH: on accept we keep (+p_1, +xi_1) and
on reject we negate to (-p_0, -xi_0), preserving pi_ext exactly.
"""

from __future__ import annotations

import numpy as np

# ---- Frozen hyper-parameters -------------------------------------------------
_W1_DEFAULT = 140      # warmup iterations (per chain) for non-quadratic targets
_W1A = 55              # short probe used to classify curvature constancy
_N_LEAP = 5            # base contact-integrator steps
_JITTER = 2            # trajectory length L ~ U{_N_LEAP-_JITTER, _N_LEAP+_JITTER}
_H_SQRT = 0.48         # fixed step for exactly-whitened quadratic targets
_H_WARM = 0.85         # safety factor on warmup-adapted step (non-quadratic)
_H_MIN, _H_MAX = 0.02, 0.85
_CORR = 0.2            # partial refreshment correlation c for (p, xi)
_THERMO_MASS_MULT = 2.0  # thermal mass Q = _THERMO_MASS_MULT * max(dim, 1)
_GAUSS_TOL = 0.02      # relative Hessian drift below which target is quadratic
_INIT_SCALE = 0.4


def _fd_hessian(target, q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Central finite-difference Hessian of log p at q."""
    d = len(q)
    H = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        eps = 1e-5 * max(float(scales[i]), 1e-3)
        qp = q.copy()
        qp[i] += eps
        qm = q.copy()
        qm[i] -= eps
        _, gp = target.value_and_grad(qp)
        _, gm = target.value_and_grad(qm)
        H[:, i] = (np.asarray(gp) - np.asarray(gm)) / (2.0 * eps)
    return 0.5 * (H + H.T)


def _cov_from_hessian(H: np.ndarray, eig_clip: tuple[float, float]) -> np.ndarray:
    """Covariance = inverse of the (negative) Hessian of log p, eigen-clipped."""
    lam, V = np.linalg.eigh(-H)
    lam = np.clip(lam, eig_clip[0], eig_clip[1])
    out = V @ np.diag(1.0 / lam) @ V.T
    return 0.5 * (out + out.T)


def _clip_cov_relative(cov: np.ndarray, lo: float = 1e-3, hi: float = 1e3) -> np.ndarray:
    """Clip covariance eigenvalues to [lo, hi] * median."""
    cov = 0.5 * (cov + cov.T)
    lam, V = np.linalg.eigh(cov)
    med = float(np.median(lam))
    if not np.isfinite(med) or med <= 0:
        med = max(float(np.mean(lam)), 1e-12)
    lam = np.clip(lam, lo * med, hi * med)
    out = V @ np.diag(lam) @ V.T
    return 0.5 * (out + out.T)


def _safe_chol(cov: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor with progressive jitter / eigen fallback."""
    n = len(cov)
    jitter = 1e-10 * max(float(np.trace(cov)), 1.0)
    for _ in range(10):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(n))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    lam, V = np.linalg.eigh(cov)
    lam = np.clip(lam, 1e-8, None)
    return np.linalg.cholesky(V @ np.diag(lam) @ V.T + 1e-8 * np.eye(n))


def _eval_z(target, mu: np.ndarray, Lmat: np.ndarray, z: np.ndarray):
    """Return (log p, grad_q, grad_z) at q = mu + L z; grad_z = L^T grad_q."""
    q = mu + Lmat @ z
    lp, gq = target.value_and_grad(q)
    lp = float(lp)
    gq = np.asarray(gq, dtype=np.float64)
    if not np.isfinite(lp) or not np.all(np.isfinite(gq)):
        return lp, gq, None
    return lp, gq, Lmat.T @ gq


def _contact_nose_hoover_z(
    target,
    mu: np.ndarray,
    Lmat: np.ndarray,
    z: np.ndarray,
    p: np.ndarray,
    xi: float,
    gz0: np.ndarray,
    h: float,
    nsteps: int,
    Q: float,
):
    """Symmetric palindromic Contact / Nose-Hoover integrator in whitened z.

    Integrates L steps of:
        D(h/2) o C(h/2) o B(h/2) o A(h) o B(h/2) o C(h/2) o D(h/2)

    Returns ``(z_new, p_new, xi_new, lp_new, gz_new, delta_s)`` where
    ``delta_s = log |det J| = sum(-d * (h/2) * xi)`` is the exact contact
    phase-space volume compression log-Jacobian, and ``(p_new, xi_new)`` are
    the un-flipped endpoint momenta/friction. Returns ``None`` on divergence.
    """
    dim = len(z)
    zc = z.copy()
    pc = p.copy()
    xic = float(xi)
    gz = gz0
    lp = 0.0
    delta_s = 0.0
    half_h = 0.5 * h

    for _ in range(nsteps):
        # D(h/2): thermostat kick
        xic = xic + half_h * (float(np.dot(pc, pc)) - dim) / Q
        if not np.isfinite(xic) or abs(xic) > 50.0:
            return None

        # C(h/2): conformal momentum contraction (exact log|det| = -d * (h/2) * xi)
        scale = float(np.exp(-half_h * xic))
        pc = pc * scale
        delta_s -= dim * half_h * xic

        # B(h/2): potential kick
        pc = pc + half_h * gz

        # A(h): position drift
        zc = zc + h * pc
        lp, _, gz = _eval_z(target, mu, Lmat, zc)
        if gz is None or not np.all(np.isfinite(pc)):
            return None

        # B(h/2): potential kick
        pc = pc + half_h * gz

        # C(h/2): conformal momentum contraction (exact log|det| = -d * (h/2) * xi)
        scale = float(np.exp(-half_h * xic))
        pc = pc * scale
        delta_s -= dim * half_h * xic

        # D(h/2): thermostat kick
        xic = xic + half_h * (float(np.dot(pc, pc)) - dim) / Q
        if not np.isfinite(xic) or not np.all(np.isfinite(pc)) or abs(xic) > 50.0:
            return None

    return zc, pc, xic, lp, gz, delta_s


def _warm_block(
    target,
    rng: np.random.Generator,
    q: np.ndarray,
    lp: float,
    gq: np.ndarray,
    eps: float,
    diag: np.ndarray,
    draws: list[np.ndarray],
    dim: int,
    it0: int,
    n_iters: int,
    total_w1: int,
    base_Lw: int,
    collect_from: int,
):
    """Advance one chain's diagonal-preconditioned warmup by ``n_iters`` steps."""
    thr_diag = int(0.6 * total_w1)
    for k in range(n_iters):
        it = it0 + k
        p = rng.normal(0.0, 1.0, size=dim)
        lp0, g0 = lp, gq
        qc = q.copy()
        pc = p.copy()
        step_vec = eps * diag
        pc = pc + 0.5 * step_vec * g0
        ok = True
        lp_n = lp0
        gq_n = g0
        for i in range(base_Lw):
            qc = qc + step_vec * pc
            lp_n, gq_n = target.value_and_grad(qc)
            lp_n = float(lp_n)
            gq_n = np.asarray(gq_n, dtype=np.float64)
            if (
                not np.isfinite(lp_n)
                or not np.all(np.isfinite(gq_n))
                or not np.all(np.isfinite(pc))
            ):
                ok = False
                break
            if i < base_Lw - 1:
                pc = pc + step_vec * gq_n
        acc = 0.0
        if ok:
            pc = pc + 0.5 * step_vec * gq_n
            if np.all(np.isfinite(pc)):
                H0 = -lp0 + 0.5 * float(np.dot(p, p))
                H1 = -lp_n + 0.5 * float(np.dot(pc, pc))
                loga = H0 - H1
                if np.isfinite(loga) and np.log(rng.uniform()) < loga:
                    q, lp, gq = qc, lp_n, gq_n
                    acc = 1.0
        eps *= np.exp(0.1 * (acc - 0.7))
        eps = float(np.clip(eps, 1e-6, 5.0))
        if it >= collect_from:
            draws.append(q.copy())
        if it == thr_diag and draws:
            arr = np.asarray(draws[-max(10, len(draws) // 2) :])
            diag = np.clip(np.std(arr, axis=0), 0.05, 20.0)
    return q, lp, gq, eps, diag


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Run Contact / Nose-Hoover Thermostatted HMC; return draws of shape (C, S, dim)."""
    rng = np.random.default_rng(seed)
    w1 = max(_W1_DEFAULT, int(n_warmup))
    w1a = int(min(_W1A, w1))
    base_L = _N_LEAP
    jit = _JITTER
    collect_from = max(10, min(w1 // 2, w1a - max(5, w1a // 10)))

    # ---- Stage 1a: short diagonal warmup / curvature probe -------------------
    chains_state = []
    for _c in range(n_chains):
        q = rng.normal(0.0, _INIT_SCALE, size=dim)
        lp, gq, _ = _eval_z(target, np.zeros(dim), np.eye(dim), q)
        if not np.isfinite(lp):
            lp = -np.inf
        eps = _H_SQRT / np.sqrt(max(dim, 1)) * 3.0
        diag = np.ones(dim)
        draws: list[np.ndarray] = []
        q, lp, gq, eps, diag = _warm_block(
            target, rng, q, lp, gq, eps, diag, draws, dim, 0, w1a, w1, base_L, collect_from
        )
        chains_state.append([q, lp, gq, eps, diag, draws])

    # ---- Frozen preconditioner (all adaptation finishes before sampling) -----
    all_draws = np.concatenate([np.asarray(s[5]) for s in chains_state], axis=0)
    mean_q = np.mean(all_draws, axis=0)
    diag_var = np.var(all_draws, axis=0)
    diag_std = np.sqrt(np.clip(diag_var, 1e-8, None))

    Hm = _fd_hessian(target, mean_q, diag_std)
    hcov = _clip_cov_relative(_cov_from_hessian(Hm, (1e-6, 1e6)))
    Hs = _fd_hessian(target, chains_state[0][0], diag_std)
    hcov_s = _clip_cov_relative(_cov_from_hessian(Hs, (1e-6, 1e6)))
    gvar = np.linalg.norm(hcov - hcov_s) / (np.linalg.norm(hcov) + 1e-12)
    is_quadratic = bool(gvar < _GAUSS_TOL)

    if (not is_quadratic) and (w1 > w1a):
        for c in range(n_chains):
            q, lp, gq, eps, diag, draws = chains_state[c]
            q, lp, gq, eps, diag = _warm_block(
                target,
                rng,
                q,
                lp,
                gq,
                eps,
                diag,
                draws,
                dim,
                w1a,
                w1 - w1a,
                w1,
                base_L,
                collect_from,
            )
            chains_state[c] = [q, lp, gq, eps, diag, draws]
        all_draws = np.concatenate([np.asarray(s[5]) for s in chains_state], axis=0)
        mean_q = np.mean(all_draws, axis=0)
        diag_var = np.var(all_draws, axis=0)

    if is_quadratic:
        cov = hcov
        h = _H_SQRT
    else:
        cov = np.diag(np.clip(diag_var, 1e-8, None))
        h_warm = float(np.mean([s[3] for s in chains_state]))
        h = float(np.clip(h_warm * _H_WARM, _H_MIN, _H_MAX))

    Lmat = _safe_chol(cov)
    Linv = np.linalg.inv(Lmat)
    mu = mean_q
    zstates = [Linv @ (s[0] - mu) for s in chains_state]

    # ---- Stage 2: Exact Contact / Nose-Hoover Thermostatted HMC --------------
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
    Q = _THERMO_MASS_MULT * float(max(dim, 1))
    xi_std = 1.0 / np.sqrt(Q)
    c_fric = float(_CORR)
    r_fric = float(np.sqrt(max(1e-12, 1.0 - c_fric * c_fric)))

    for c in range(n_chains):
        z = zstates[c]
        lp, _, gz = _eval_z(target, mu, Lmat, z)
        p_prev = rng.normal(0.0, 1.0, size=dim)
        xi_prev = float(rng.normal(0.0, xi_std))

        for it in range(n_samples):
            nsteps = max(1, base_L + int(rng.integers(-jit, jit + 1)))

            # Exact N(0, I) x N(0, Q^{-1}) partial refreshment
            p = c_fric * p_prev + r_fric * rng.normal(0.0, 1.0, size=dim)
            xi = c_fric * xi_prev + r_fric * float(rng.normal(0.0, xi_std))

            H0 = -lp + 0.5 * float(np.dot(p, p)) + 0.5 * Q * (xi * xi)
            out = _contact_nose_hoover_z(target, mu, Lmat, z, p, xi, gz, h, nsteps, Q)
            if out is not None:
                zc, pc, xic, lp_n, gz_n, delta_s = out
                H1 = -lp_n + 0.5 * float(np.dot(pc, pc)) + 0.5 * Q * (xic * xic)
                # Exact Contact-MH log-acceptance including volume compression delta_s
                log_alpha = (H0 - H1) + delta_s
                if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                    # Horowitz GHMC: keep un-flipped (+pc, +xic) on accept
                    z = zc
                    lp = lp_n
                    gz = gz_n
                    p_prev = pc
                    xi_prev = xic
                else:
                    # Horowitz GHMC: negate (-p, -xi) on reject
                    p_prev = -p
                    xi_prev = -xi
            else:
                p_prev = -p
                xi_prev = -xi

            chains[c, it] = mu + Lmat @ z
    return chains
