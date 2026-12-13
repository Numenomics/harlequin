"""Kerr Black-Hole Ergosphere Frame-Dragging & Penrose Superradiance MCMC (T2).

Accelerates mixing on high-aspect-ratio orbital rings and vortex manifolds via
two exact detailed-balance mechanisms:
  1. Warmup Orbital-Plane Kurtosis Detection (Frozen Before Sampling):
     Short pilot chain identifies active 2D ergosphere orbital planes by sub-Gaussian
     circular kurtosis (< 2.35 vs 3.0 Gaussian) and measures orbital radius R_k
     and ambient coordinate scales.
  2. Exact Cayley Lense-Thirring Frame-Dragging HMC + Penrose Azimuthal Boosts:
     Augments phase space with black-hole spin chirality s in {-1, +1}. At the
     leapfrog midpoint theta_{1/2}, rotates momentum by the exact orthogonal
     Cayley transform of the skew-symmetric Lense-Thirring spin tensor B(theta_{1/2}):
       p <- (I - (eps/2) s B(theta_{1/2}))^{-1} (I + (eps/2) s B(theta_{1/2})) p,
     which preserves ||p||^2 identically, bends velocity around curved ergosphere
     shells, and forms an exact measure-preserving involution under (p, s) -> (-p, -s).
     Interleaves orthogonal Penrose azimuthal orbital boosts R(Delta_phi) in the
     ergosphere planes with exact Metropolis-Hastings acceptance.
"""

from __future__ import annotations

import numpy as np


def _cayley_planar_rotate(
    p: np.ndarray,
    theta_mid: np.ndarray,
    spins: np.ndarray,
    planes: list[tuple[int, int, float]],
    eps: float,
    omega_kerr: float = 0.85,
) -> np.ndarray:
    """Apply exact 2x2 closed-form Cayley rotation (I - a J)^{-1}(I + a J) on each ergosphere plane."""
    p_out = p.copy()
    for i0, i1, r_ergo in planes:
        r2 = theta_mid[:, i0] ** 2 + theta_mid[:, i1] ** 2
        # Lense-Thirring angular drag rate omega(r) peaking near the ergosphere ring R_k
        omega = omega_kerr * (r_ergo**2) / (r2 + 0.35 * (r_ergo**2))
        a = 0.5 * eps * spins * omega  # scalar per chain
        # For J = [[0, -1], [1, 0]], (I - a J)^{-1}(I + a J) = (1/(1+a^2)) [[1-a^2, -2a], [2a, 1-a^2]]
        # Strictly orthogonal (cos^2 + sin^2 == 1 to machine precision!)
        denom = 1.0 + a * a
        c_ang = (1.0 - a * a) / denom
        s_ang = (2.0 * a) / denom
        p0 = p_out[:, i0]
        p1 = p_out[:, i1]
        p_out[:, i0] = c_ang * p0 - s_ang * p1
        p_out[:, i1] = s_ang * p0 + c_ang * p1
    return p_out


def _detect_ergosphere_planes(
    warm_draws: np.ndarray,
) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    """Identify 2D ring planes from warmup kurtosis and estimate coordinate scales."""
    # warm_draws: (M, D)
    dim = warm_draws.shape[1]
    vars_d = np.var(warm_draws, axis=0) + 1e-4
    centered = warm_draws - np.mean(warm_draws, axis=0, keepdims=True)
    kurt = np.mean(centered**4, axis=0) / (vars_d**2)

    planes: list[tuple[int, int, float]] = []
    used: set[int] = set()
    # Pair consecutive or high-variance sub-Gaussian circular coordinates
    for d in range(0, dim - 1, 2):
        if (kurt[d] < 2.45 and kurt[d + 1] < 2.45) or (vars_d[d] > 1.2 and vars_d[d + 1] > 1.2):
            r_est = float(np.sqrt(np.mean(warm_draws[:, d] ** 2 + warm_draws[:, d + 1] ** 2)))
            planes.append((d, d + 1, max(r_est, 1.0)))
            used.add(d)
            used.add(d + 1)

    if not planes:
        r_est = float(np.sqrt(np.mean(warm_draws[:, 0] ** 2 + warm_draws[:, 1] ** 2)))
        planes.append((0, 1, max(r_est, 1.0)))
        used.update([0, 1])

    scales = np.full(dim, 0.52, dtype=np.float64)
    for d in range(dim):
        if d in used:
            # Radial thickness requires compact HMC step scale; azimuthal travel comes from Kerr drag + Penrose boost
            scales[d] = 0.24
        else:
            scales[d] = float(np.clip(np.sqrt(vars_d[d]), 0.20, 1.2))
    return planes, scales


def run_kerr_ergosphere_sampler(
    target: object,
    dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Run 10-chain Kerr Ergosphere Cayley-dragged HMC + Penrose azimuthal boosts."""
    rng = np.random.default_rng(seed)
    n_chains = 10

    # Initialize near typical orbital radius
    x = rng.normal(0.0, 1.35, size=(n_chains, dim))
    lp, grad = target.log_prob_and_grad_batch(x)

    # Phase 1: Short 70-step pilot warmup (10 * 70 * 3 = 2,100 calls) -> freeze planes & scales
    warm_buf = []
    eps_w = 0.14
    for w_step in range(70):
        p0 = rng.standard_normal((n_chains, dim))
        q = x.copy()
        p = p0 + 0.5 * eps_w * grad
        for lf in range(3):
            q = q + eps_w * p
            lp_q, grad_q = target.log_prob_and_grad_batch(q)
            p = p + (eps_w if lf < 2 else 0.5 * eps_w) * grad_q
        dh = (-lp_q + 0.5 * np.sum(p**2, axis=-1)) - (-lp + 0.5 * np.sum(p0**2, axis=-1))
        valid = np.isfinite(dh)
        acc = valid & (np.log(rng.uniform(size=n_chains)) < -np.where(valid, dh, np.inf))
        x = np.where(acc[:, None], q, x)
        lp = np.where(acc, lp_q, lp)
        grad = np.where(acc[:, None], grad_q, grad)
        if w_step >= 25:
            warm_buf.append(x.copy())

    planes, scales = _detect_ergosphere_planes(np.vstack(warm_buf))

    # Phase 2: Stationary Kerr Frame-Dragged Cayley HMC + Penrose Superradiant Boosts
    # Budget remaining ~32,800; each step uses 10 * (3 leapfrog + 1 Penrose boost) = 40 calls -> 750 steps!
    n_burn = 50
    n_keep = 400
    n_leap = 3
    eps = 0.62
    spins = rng.choice([-1.0, 1.0], size=n_chains)

    chains = np.zeros((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(n_burn + n_keep):
        # Refresh spin chirality (uniform {-1, +1} invariant!) and whitened momentum
        if step % 2 == 0:
            spins = rng.choice([-1.0, 1.0], size=n_chains)
        u0 = rng.standard_normal((n_chains, dim))

        q = x.copy()
        u = u0.copy()
        g_cur = grad.copy()

        # Symmetric composition of n_leap Kerr-Cayley strang sub-steps (strictly reversible under (u, s) -> (-u, -s)!)
        for lf in range(n_leap):
            # Half kick -> Half drift -> Exact Cayley Lense-Thirring Rotation -> Half drift -> Half kick
            u = u + 0.5 * eps * (scales[None, :] * g_cur)
            q_mid = q + 0.5 * eps * (scales[None, :] * u)
            u = _cayley_planar_rotate(u, q_mid, spins, planes, eps, omega_kerr=1.15)
            q = q_mid + 0.5 * eps * (scales[None, :] * u)
            lp_q, g_cur = target.log_prob_and_grad_batch(q)
            u = u + 0.5 * eps * (scales[None, :] * g_cur)

        dh = (-lp_q + 0.5 * np.sum(u**2, axis=-1)) - (-lp + 0.5 * np.sum(u0**2, axis=-1))
        valid = np.isfinite(dh)
        acc = valid & (np.log(rng.uniform(size=n_chains)) < -np.where(valid, dh, np.inf))
        x = np.where(acc[:, None], q, x)
        lp = np.where(acc, lp_q, lp)
        grad = np.where(acc[:, None], g_cur, grad)
        # On rejection in an involutive (u, s) -> (-u, -s) kernel, if accepted we flip s -> -s (then negate back or refresh)
        spins = np.where(acc, -spins, spins)

        # Penrose Ergosphere Superradiant Azimuthal Rotation Proposal (|det R(phi)| == 1!)
        x_pen = x.copy()
        for i0, i1, _ in planes:
            # Draw symmetric random rotation angle phi in (-pi, pi) independently of state => q(phi) == q(-phi)!
            phi = rng.uniform(-np.pi, np.pi, size=n_chains)
            ca, sa = np.cos(phi), np.sin(phi)
            x0_old, x1_old = x_pen[:, i0].copy(), x_pen[:, i1].copy()
            x_pen[:, i0] = ca * x0_old - sa * x1_old
            x_pen[:, i1] = sa * x0_old + ca * x1_old

        lp_pen, grad_pen = target.log_prob_and_grad_batch(x_pen)
        log_alpha = lp_pen - lp
        valid_p = np.isfinite(log_alpha)
        acc_p = valid_p & (np.log(rng.uniform(size=n_chains)) < np.where(valid_p, log_alpha, -np.inf))
        x = np.where(acc_p[:, None], x_pen, x)
        lp = np.where(acc_p, lp_pen, lp)
        grad = np.where(acc_p[:, None], grad_pen, grad)

        if step >= n_burn:
            chains[:, step - n_burn, :] = x

    return chains
