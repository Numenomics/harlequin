"""SU(3) Quark Color-Confinement & Spin-Exchange MCMC Sampler (T2).

Groups 12 chains into B = 4 Red-Green-Blue baryon triplets (theta_R, theta_G, theta_B)
carrying spin helicities s_c in {-1, +1}. Sweeps through colors c in {R, G, B},
updating active color c conditioned strictly on the frozen complementary diquarks
(c', c''):
  1. Asymptotic-Freedom + Cornell Flux-Tube Preconditioned HMC:
     Local diquark separation sets per-coordinate asymptotic-freedom scales
     (shrinking automatically inside deep funnel throats), while the diquark
     separation vector delta = theta_{c'} - theta_{c''} adds a rank-1 flux-tube
     alignment operator L_b(z) = s_b * z + gamma * ((delta . z) / ||delta||) * delta.
     Because L_b depends only on frozen complementary colors, symplectic leapfrog
     + MH preserves exact marginal invariance p(theta).
  2. Gluon Spin-Flip Involutive Reflection:
     Reflects active quark theta_c across intra-baryon or inter-baryon diquark
     midpoints (theta'_c = 2 * mu_diquark - theta_c, s'_c = -s_c) with |det J| = 1
     and exact Metropolis-Hastings acceptance, tunneling across pinched throats.
"""

from __future__ import annotations

import numpy as np


def _apply_qcd_operator(
    v: np.ndarray,
    scales: np.ndarray,
    tube_dir: np.ndarray,
    tube_gain: np.ndarray,
) -> np.ndarray:
    """Apply symmetric operator L_b(v) = scales * v + tube_gain * (tube_dir . v) * tube_dir."""
    proj = np.sum(tube_dir * v, axis=-1, keepdims=True)
    return scales * v + tube_gain * proj * tube_dir


def run_quark_qcd_sampler(
    target: object,
    dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Run 12-chain (4 SU(3) RGB baryons) color-confinement & spin-exchange MCMC."""
    rng = np.random.default_rng(seed)
    n_baryons = 4
    n_colors = 3
    n_chains = n_baryons * n_colors  # 12

    # Shape: (3 colors, 4 baryons, dim)
    q_rgb = rng.normal(0.0, 1.1, size=(n_colors, n_baryons, dim))
    spins = rng.choice([-1, 1], size=(n_colors, n_baryons))

    lp_rgb = np.zeros((n_colors, n_baryons), dtype=np.float64)
    grad_rgb = np.zeros((n_colors, n_baryons, dim), dtype=np.float64)
    for c in range(n_colors):
        lp_rgb[c], grad_rgb[c] = target.log_prob_and_grad_batch(q_rgb[c])

    n_leap = 2
    eps = 0.34

    n_burn = 100
    n_keep = 360
    total_sweeps = n_burn + n_keep

    chains = np.zeros((n_chains, n_keep, dim), dtype=np.float64)

    for sweep in range(total_sweeps):
        do_gluon_reflection = (sweep % 2) == 0

        for c in range(n_colors):
            c1 = (c + 1) % n_colors
            c2 = (c + 2) % n_colors

            q1 = q_rgb[c1]  # (B, D) frozen complementary color 1
            q2 = q_rgb[c2]  # (B, D) frozen complementary color 2

            # Sort frozen complementary pool into 4 locally confined diquarks (0 dependence on q_rgb[c]!)
            comp_pool = np.vstack([q1, q2])  # (2*B, D)
            pool_var = np.var(comp_pool, axis=0) + 0.02
            sort_idx = np.argsort(comp_pool[:, 0])
            comp_sorted = comp_pool[sort_idx]
            dq_a = comp_sorted[0::2]  # (B, D)
            dq_b = comp_sorted[1::2]  # (B, D)

            # Assign each active quark an independent random confined diquark channel
            perm = rng.integers(0, n_baryons, size=n_baryons)
            pa, pb = dq_a[perm], dq_b[perm]

            delta_qq = pa - pb
            local_var = 0.5 * (delta_qq**2)
            scales = np.clip(
                np.sqrt(0.82 * local_var + 0.18 * pool_var[None, :]),
                0.02,
                6.5,
            )

            d_norm = np.linalg.norm(delta_qq, axis=-1, keepdims=True)
            tube_dir = delta_qq / (d_norm + 1e-10)
            tube_gain = np.clip(0.42 * d_norm / np.sqrt(dim), 0.0, 2.5)
            eps_vec = rng.uniform(0.18, 0.46, size=(n_baryons, 1))

            # (1) Symplectic HMC in complementary-diquark QCD metric (L_b = L_b^T)
            x = q_rgb[c]
            lp = lp_rgb[c]
            grad = grad_rgb[c]

            u0 = rng.standard_normal((n_baryons, dim))
            q_cur = x.copy()
            u = u0 + 0.5 * eps_vec * _apply_qcd_operator(grad, scales, tube_dir, tube_gain)
            for lf in range(n_leap):
                q_cur = q_cur + eps_vec * _apply_qcd_operator(u, scales, tube_dir, tube_gain)
                lp_q, grad_q = target.log_prob_and_grad_batch(q_cur)
                force_u = _apply_qcd_operator(grad_q, scales, tube_dir, tube_gain)
                if lf < n_leap - 1:
                    u = u + eps_vec * force_u
                else:
                    u = u + 0.5 * eps_vec * force_u

            dh = (-lp_q + 0.5 * np.sum(u**2, axis=-1)) - (-lp + 0.5 * np.sum(u0**2, axis=-1))
            valid = np.isfinite(dh)
            acc = valid & (np.log(rng.uniform(size=n_baryons)) < -np.where(valid, dh, np.inf))

            x = np.where(acc[:, None], q_cur, x)
            lp = np.where(acc, lp_q, lp)
            grad = np.where(acc[:, None], grad_q, grad)

            # (2) Gluon Spin-Flip Involutive Reflection across diquark midpoint
            if do_gluon_reflection:
                use_partner = rng.uniform(size=n_baryons) < 0.5
                partner_idx = (np.arange(n_baryons) + 1) % n_baryons
                mid_own = 0.5 * (q1 + q2)
                mid_partner = 0.5 * (q1[partner_idx] + q2[partner_idx])
                fulcrum = np.where(use_partner[:, None], mid_partner, mid_own)

                x_refl = 2.0 * fulcrum - x
                lp_refl, grad_refl = target.log_prob_and_grad_batch(x_refl)
                log_alpha = lp_refl - lp
                valid_r = np.isfinite(log_alpha)
                acc_r = valid_r & (
                    np.log(rng.uniform(size=n_baryons)) < np.where(valid_r, log_alpha, -np.inf)
                )
                x = np.where(acc_r[:, None], x_refl, x)
                lp = np.where(acc_r, lp_refl, lp)
                grad = np.where(acc_r[:, None], grad_refl, grad)
                spins[c] = np.where(acc_r, -spins[c], spins[c])

            q_rgb[c] = x
            lp_rgb[c] = lp
            grad_rgb[c] = grad

        if sweep >= n_burn:
            chains[:, sweep - n_burn, :] = q_rgb.reshape(n_chains, dim)

    return chains
