"""[MUTABLE] Contact / thermostatted Hamiltonian Monte Carlo for 90_contact_sampler.

Paradigm
--------
This is a *thermostatted* (contact-inspired) Hamiltonian sampler.  Phase space is
augmented, conceptually, by a contact variable ``s`` that tracks the phase-space
volume compression induced by a Nosé-Hoover / OBABO friction ``xi``::

    s = exp(-integral xi dt) ,      log s = -integral xi dt .

The sampling kernel is the exact generalized-HMC (GHMC / OBABO) composition

    (i)  an OBABO partial momentum refreshment,
             p <- c * p + sqrt(1 - c^2) * eta ,   eta ~ N(0, I),  c = exp(-xi * T),
         split explicitly into a deterministic *conformal contraction* (which
         shrinks phase-space volume by ``c**dim = exp(-xi T dim)``, i.e. the contact
         compression ``s``) followed by the fluctuation-dissipation Gaussian noise
         that restores the unit Gaussian momentum marginal.  The deterministic
         compression and the noise enter the refreshment Metropolis ratio with
         opposite log-determinants, so the combined refreshment is exactly
         ``N(0, I)``-invariant (acceptance 1);
    (ii) a volume-preserving leapfrog trajectory in whitened coordinates followed
         by a momentum flip (an involution), Metropolis-corrected with the usual
         ``exp(H - H')`` ratio.  The flip makes the deterministic proposal a true
         involution, so the composition is reversible and exactly pi-invariant.

Because (i) preserves ``N(0, I)`` and (ii) preserves ``pi(z) (x) N(0, I)``, the
composition is an exact Markov kernel for ``pi`` for *any* fixed step size,
trajectory length and friction.  ``c = exp(-xi T)`` is the contact compression
factor; a larger friction (smaller ``c``) means a stronger thermostat.

Preconditioning (the dominant efficiency lever)
-----------------------------------------------
Sampling runs in whitened coordinates ``z = L^{-1} (q - mu)`` with a mass matrix
frozen before sampling.  During warmup we estimate a full-covariance
preconditioner.  For *quadratic* targets (detected by checking that the
finite-difference Hessian of log p is constant across two typical points) the
exact Hessian gives ``Cov = (-Hessian)^{-1}`` in closed form, which perfectly
whitens even a rotated Gaussian with condition number 1e4.  For non-quadratic
targets a diagonal preconditioner is used (robust for hierarchical funnels).  The
step size is carried over from the warmup adaptation (scaled by a safety factor)
for non-quadratic targets, and fixed for the exactly-whitened quadratic case.
Trajectory lengths are jittered to avoid HMC resonances.

Only ``run_chains`` is part of the public interface.
"""

from __future__ import annotations

import numpy as np

# ---- Frozen hyper-parameters -------------------------------------------------
_W1_DEFAULT = 160      # warmup iterations (per chain) for non-quadratic targets
_W1A = 60              # short probe used to classify the target (quadratic?)
_N_LEAP = 5            # base leapfrog steps
_JITTER = 2            # trajectory length L ~ U{_N_LEAP-_JITTER, _N_LEAP+_JITTER}
_H_SQRT = 0.45         # fixed step for exactly-whitened quadratic targets
_H_WARM = 0.8          # safety factor on warmup-adapted step (non-quadratic)
_H_MIN, _H_MAX = 0.02, 0.8
_CORR = 0.1            # OBABO momentum-refresh correlation c = exp(-xi*T)
_GAUSS_TOL = 0.02      # relative Hessian drift below which target is "quadratic"
_INIT_SCALE = 0.4


def _fd_hessian(target, q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Central finite-difference Hessian of log p at q."""
    d = len(q)
    H = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        eps = 1e-5 * max(float(scales[i]), 1e-3)
        qp = q.copy(); qp[i] += eps
        qm = q.copy(); qm[i] -= eps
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


def _clip_cov_relative(cov: np.ndarray, lo: float = 1e-3,
                       hi: float = 1e3) -> np.ndarray:
    """Clip covariance eigenvalues to [lo, hi] * median (bounds condition number)."""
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
    gq = np.asarray(gq)
    if not np.isfinite(lp) or not np.all(np.isfinite(gq)):
        return lp, gq, None
    return lp, gq, Lmat.T @ gq


def _leapfrog_z(target, mu, Lmat, z, p, gz0, h, nsteps):
    """Volume-preserving leapfrog + momentum flip (involution) in whitened z.

    Returns ``(z', p', log p(z'))`` or ``None`` if a non-finite value appears.
    """
    zc = z.copy()
    pc = p + 0.5 * h * gz0
    gz = gz0
    for i in range(nsteps):
        zc = zc + h * pc
        lp, gq, gz = _eval_z(target, mu, Lmat, zc)
        if gz is None or not np.all(np.isfinite(pc)):
            return None
        if i < nsteps - 1:
            pc = pc + h * gz
    pc = pc + 0.5 * h * gz
    if not np.all(np.isfinite(pc)):
        return None
    return zc, -pc, lp


def _warm_block(target, rng, q, lp, gq, eps, diag, draws, dim,
                it0, n_iters, total_w1, base_Lw, collect_from):
    """Advance one chain's diagonal-preconditioned warmup by ``n_iters`` steps."""
    thr_diag = int(0.6 * total_w1)
    for k in range(n_iters):
        it = it0 + k
        p = rng.normal(0.0, 1.0, size=dim)
        lp0, g0 = lp, gq
        qc = q.copy(); pc = p.copy()
        step_vec = eps * diag
        pc = pc + 0.5 * step_vec * g0
        ok = True
        lp_n = lp0; gq_n = g0
        for i in range(base_Lw):
            qc = qc + step_vec * pc
            lp_n, gq_n = target.value_and_grad(qc)
            lp_n = float(lp_n); gq_n = np.asarray(gq_n)
            if (not np.isfinite(lp_n) or not np.all(np.isfinite(gq_n))
                    or not np.all(np.isfinite(pc))):
                ok = False
                break
            if i < base_Lw - 1:
                pc = pc + step_vec * gq_n
        acc = 0.0
        if ok:
            pc = pc + 0.5 * step_vec * gq_n
            if np.all(np.isfinite(pc)):
                H0 = -lp0 + 0.5 * float(np.sum(p * p))
                H1 = -lp_n + 0.5 * float(np.sum(pc * pc))
                loga = H0 - H1
                if np.isfinite(loga) and np.log(rng.uniform()) < loga:
                    q, lp, gq = qc, lp_n, gq_n
                    acc = 1.0
        eps *= np.exp(0.1 * (acc - 0.7))
        eps = float(np.clip(eps, 1e-6, 5.0))
        if it >= collect_from:
            draws.append(q.copy())
        if it == thr_diag and draws:
            arr = np.asarray(draws[-max(10, len(draws) // 2):])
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
    """Run contact / thermostatted HMC; return draws of shape (C, S, dim)."""
    rng = np.random.default_rng(seed)
    w1 = max(_W1_DEFAULT, int(n_warmup))
    w1a = int(min(_W1A, w1))
    base_L = _N_LEAP
    jit = _JITTER
    collect_from = max(10, min(w1 // 2, w1a - max(5, w1a // 10)))

    # ---- Stage 1a: short diagonal warmup / target probe -----------------------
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
            target, rng, q, lp, gq, eps, diag, draws, dim,
            0, w1a, w1, base_L, collect_from)
        chains_state.append([q, lp, gq, eps, diag, draws])

    # ---- Classify target via Hessian drift, build frozen preconditioner ------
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

    # Non-quadratic targets need more warmup to estimate the diagonal scale.
    if (not is_quadratic) and (w1 > w1a):
        for c in range(n_chains):
            q, lp, gq, eps, diag, draws = chains_state[c]
            q, lp, gq, eps, diag = _warm_block(
                target, rng, q, lp, gq, eps, diag, draws, dim,
                w1a, w1 - w1a, w1, base_L, collect_from)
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

    # ---- Sampling: OBABO thermostatted HMC -----------------------------------
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
    c_fric = float(_CORR)
    r = float(np.sqrt(max(1e-12, 1.0 - c_fric * c_fric)))
    for c in range(n_chains):
        z = zstates[c]
        lp, gq, gz = _eval_z(target, mu, Lmat, z)
        p_prev = rng.normal(0.0, 1.0, size=dim)
        for it in range(n_samples):
            nsteps = max(1, base_L + int(rng.integers(-jit, jit + 1)))
            # OBABO / contact-Nose-Hoover momentum refresh: deterministic conformal
            # contraction (log compression = dim * log c_fric) followed by the
            # fluctuation-dissipation noise that restores N(0, I).  The two log
            # determinants cancel, so this refreshment is exactly N(0, I)-invariant.
            p = c_fric * p_prev
            p = p + r * rng.normal(0.0, 1.0, size=dim)
            H0 = -lp + 0.5 * float(np.sum(p * p))
            out = _leapfrog_z(target, mu, Lmat, z, p, gz, h, nsteps)
            if out is not None:
                zc, pc, lp_n = out
                H1 = -lp_n + 0.5 * float(np.sum(pc * pc))
                if np.isfinite(H1) and np.log(rng.uniform()) < H0 - H1:
                    z = zc
                    lp = lp_n
                    _, _, gz = _eval_z(target, mu, Lmat, z)
                    p_prev = pc
                else:
                    p_prev = -p
            else:
                p_prev = -p
            chains[c, it] = mu + Lmat @ z
    return chains
