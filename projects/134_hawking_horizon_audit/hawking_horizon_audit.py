"""Black-Hole Event-Horizon & Hawking-Flux Certified Enclosure Auditor (T1).

Produces mathematically rigorous lower and upper bounds (lo, hi) on unbounded
R^D integrals log_Z and E_p[theta_0^2] within <= 1,000 jet queries:
  1. Optimal Anharmonic Hawking Event-Horizon Radius R*:
     Uses the convexity inequality r^4 >= 2*R^2*r^2 - R^4 outside [-R, R]^D to
     derive an O(R^2)-accelerating effective surface gravity m_eff(R), selecting
     the smallest horizon R* whose exterior Hawking tail mass is < 1e-6.
  2. Priority-Queue 2nd-Order Diagonal-erf Taylor Shells:
     Inside [-R*, R*]^D, integrates the separable positive-curvature 2nd-order
     expansion U_sep(delta) = U(c) + sum_d (g_d delta_d + 0.5*kappa_d*delta_d^2)
     AND (c_0 + delta_0)^2 exp(-U_sep(delta)) analytically in closed form via
     exact truncated-Gaussian moments, bounding off-diagonal Hessian, negative
     saddle curvature, and exact cubic/quartic Taylor remainders by exp(+/-Delta).
     Adaptively bisects the highest-uncertainty horizon shells via a max-heap.
"""

from __future__ import annotations

import heapq
import numpy as np
from scipy.special import erf, log_ndtr


def _certified_exterior_tail(
    target: object,
    r_hor: float,
) -> tuple[float, float]:
    """Rigorous analytical upper bound on int_{R^D \\ [-R, R]^D} (1, x_0^2) exp(-U(x)) dx."""
    dim = target.dim
    lmin = target.lambda_min_quad
    bnorm = target.b_norm
    c4_min = target.c4_min

    eps_b = 0.45
    m_eff = lmin - eps_b + (4.0 * c4_min / dim) * (r_hor**2)
    if m_eff <= 0.25:
        return np.inf, np.inf

    u_const = -(c4_min / dim) * (r_hor**4) - 0.5 * (bnorm**2) / eps_b
    if -u_const - 0.5 * m_eff * (r_hor**2) > 200.0:
        return np.inf, np.inf

    gauss_1d = np.sqrt(2.0 * np.pi / m_eff)
    inside_frac_1d = float(erf(r_hor * np.sqrt(0.5 * m_eff)))
    tail_prob_1d = float(max(0.0, 2.0 * np.exp(log_ndtr(-r_hor * np.sqrt(m_eff)))))
    # Exact 1 - (1 - tail)^D without catastrophic cancellation
    ext_prob = 1.0 - ((1.0 - tail_prob_1d) ** dim) if tail_prob_1d > 1e-8 else dim * tail_prob_1d

    pref = float(np.exp(-u_const))
    z_ext_hi = float(pref * (gauss_1d**dim) * ext_prob)

    m2_tail_1d = (
        (2.0 / m_eff) * r_hor * float(np.exp(-0.5 * m_eff * (r_hor**2)))
        + (1.0 / m_eff) * gauss_1d * tail_prob_1d
    )
    m2_full_1d = (1.0 / m_eff) * gauss_1d
    m2_ext_hi = float(
        pref
        * (
            m2_tail_1d * (gauss_1d ** (dim - 1))
            + (dim - 1) * m2_full_1d * tail_prob_1d * (gauss_1d ** max(dim - 2, 0))
        )
    )
    return z_ext_hi, m2_ext_hi


def _choose_optimal_horizon(target: object) -> float:
    """Find smallest Event Horizon R* where Hawking exterior tail mass <= 1e-6."""
    for r_try in np.linspace(1.8, 5.5, 149):
        z_ext, m2_ext = _certified_exterior_tail(target, float(r_try))
        if np.isfinite(z_ext) and np.isfinite(m2_ext) and max(z_ext, m2_ext) <= 1e-6:
            return float(r_try)
    return 4.5


def _log_diff_exp(log_a: float, log_b: float) -> float:
    """Compute log(exp(log_a) - exp(log_b)) accurately for log_a > log_b."""
    if log_b >= log_a:
        return -np.inf
    return float(log_a + np.log(-np.expm1(log_b - log_a)))


def _exact_1d_quad_moments(
    c_d: float,
    h_d: float,
    g_d: float,
    kappa_d: float,
    need_m2: bool,
) -> tuple[float, float]:
    """Exact closed-form log(I_0) and I_2 / I_0 for int_{-h}^h (1, (c+u)^2) exp(-g*u - 0.5*k*u^2) du."""
    if kappa_d > 1e-6:
        sig = 1.0 / np.sqrt(kappa_d)
        m = -g_d / kappa_d
        alpha = (-h_d - m) / sig
        beta = (h_d - m) / sig

        # Stable log(Phi(beta) - Phi(alpha)) via symmetry when alpha, beta > 0
        if alpha >= 0.0:
            la = float(log_ndtr(-alpha))
            lb = float(log_ndtr(-beta))
            log_dphi = _log_diff_exp(la, lb)
        else:
            lb = float(log_ndtr(beta))
            la = float(log_ndtr(alpha))
            log_dphi = _log_diff_exp(lb, la)

        log_pref = 0.5 * (g_d * g_d) / kappa_d + 0.5 * np.log(2.0 * np.pi) + np.log(sig)
        log_i0 = float(log_pref + log_dphi)

        if not need_m2:
            return log_i0, 0.0

        # Ratios phi(alpha)/dPhi and phi(beta)/dPhi in log-space prevent underflow!
        log_phi_a = -0.5 * (alpha * alpha) - 0.5 * np.log(2.0 * np.pi)
        log_phi_b = -0.5 * (beta * beta) - 0.5 * np.log(2.0 * np.pi)
        ra = float(np.exp(log_phi_a - log_dphi))
        rb = float(np.exp(log_phi_b - log_dphi))

        e_t1 = ra - rb
        e_t2 = 1.0 + alpha * ra - beta * rb
        cm = c_d + m
        e_x2 = float(max(0.0, cm * cm + 2.0 * cm * sig * e_t1 + (sig * sig) * e_t2))
        return log_i0, e_x2

    # Zero-curvature linear exponential case kappa_d == 0: int_{-h}^h (1, (c+u)^2) exp(-g u) du
    gh = g_d * h_d
    agh = abs(gh)
    if agh < 1e-4:
        # Exact series + tiny certified positive buffer not needed; use closed form for >=1e-4
        i0 = 2.0 * h_d * (1.0 + (gh**2) / 6.0 + (gh**4) / 120.0)
        log_i0 = float(np.log(i0))
        if not need_m2:
            return log_i0, 0.0
        # Exact E[(c+u)^2] under exp(-g u) on [-h, h]
        e_u1 = -g_d * (h_d**2) / 3.0 * (1.0 - (gh**2) / 15.0)
        e_u2 = (h_d**2) / 3.0 * (1.0 + (gh**2) / 10.0)
        e_x2 = float(max(0.0, c_d * c_d + 2.0 * c_d * e_u1 + e_u2))
        return log_i0, e_x2

    # Exact closed-form integration by parts for int_{-h}^h u^k exp(-g u) du
    # Shift by max(|gh|) for overflow safety
    ep = np.exp(agh - gh)   # exp(-g*(-h) - agh) = exp(+gh - agh) -> wait: at u=-h, exp(+gh)
    em = np.exp(-gh - agh)  # at u=+h, exp(-gh)
    # Specifically: e^{+gh} = exp(gh - agh) * exp(agh), e^{-gh} = exp(-gh - agh) * exp(agh)
    s_plus = np.exp(gh - agh)
    s_minus = np.exp(-gh - agh)
    j0_s = (s_plus - s_minus) / g_d
    log_i0 = float(agh + np.log(j0_s))
    if not need_m2:
        return log_i0, 0.0

    # int_{-h}^h u e^{-g u} du = [(-h)*e^{gh} - h*e^{-gh}] / (-g) + j0 / g? Check:
    # d/du [-(u/g + 1/g^2) e^{-g u}] = (u + 1/g - 1/g) e^{-g u} = u e^{-g u}!
    # Evaluated from -h to +h: -(h/g + 1/g^2)e^{-gh} + (-h/g + 1/g^2)e^{+gh}
    j1_s = (-(h_d / g_d + 1.0 / (g_d**2)) * s_minus + (-h_d / g_d + 1.0 / (g_d**2)) * s_plus)
    # d/du [-(u^2/g + 2u/g^2 + 2/g^3) e^{-g u}] = u^2 e^{-g u}!
    j2_s = (
        -(h_d**2 / g_d + 2.0 * h_d / (g_d**2) + 2.0 / (g_d**3)) * s_minus
        + (h_d**2 / g_d - 2.0 * h_d / (g_d**2) + 2.0 / (g_d**3)) * s_plus
    )
    e_u1 = j1_s / j0_s
    e_u2 = j2_s / j0_s
    e_x2 = float(max(0.0, c_d * c_d + 2.0 * c_d * e_u1 + e_u2))
    return log_i0, e_x2


def _make_shell_record(
    c: np.ndarray,
    h: np.ndarray,
    u_val: float,
    g: np.ndarray,
    hess: np.ndarray,
    c4_max: float,
    uid: int,
) -> tuple[float, int, dict[str, object]]:
    """Compute certified 2nd-order diagonal-erf bounds and axis refinement priority for box [c-h, c+h]."""
    dim = len(c)
    diag_h = np.diag(hess)
    kappa = np.maximum(diag_h, 0.0)
    nu = np.maximum(-diag_h, 0.0)

    off_abs = np.abs(hess).copy()
    np.fill_diagonal(off_abs, 0.0)

    delta_off = 0.5 * float(h @ off_abs @ h)
    delta_neg = 0.5 * float(np.sum(nu * (h**2)))
    delta_high = float(c4_max * np.sum(4.0 * np.abs(c) * (h**3) + (h**4)))
    delta_tot = delta_off + delta_neg + delta_high + 1e-13

    log_i0_sum = -float(u_val)
    e_x0_sq = 0.0
    for d in range(dim):
        ld, ex2 = _exact_1d_quad_moments(
            float(c[d]), float(h[d]), float(g[d]), float(kappa[d]), need_m2=(d == 0)
        )
        log_i0_sum += ld
        if d == 0:
            e_x0_sq = ex2

    iz_base = float(np.exp(np.clip(log_i0_sum, -600.0, 200.0)))
    im2_base = iz_base * e_x0_sq

    span_factor = float(np.exp(min(delta_tot, 50.0)) - np.exp(-min(delta_tot, 50.0)))
    err_priority = (iz_base + im2_base) * span_factor

    # Per-axis contribution to Delta(B) determines optimal split coordinate
    axis_err = (
        h * (off_abs @ h)
        + nu * (h**2)
        + c4_max * (12.0 * np.abs(c) * (h**3) + 4.0 * (h**4))
    )
    split_axis = int(np.argmax(axis_err + 1e-8 * h))

    rec = {
        "c": c,
        "h": h,
        "iz_lo": float(np.exp(np.clip(log_i0_sum - delta_tot, -650.0, 250.0))),
        "iz_hi": float(np.exp(np.clip(log_i0_sum + delta_tot, -650.0, 250.0))),
        "im2_lo": float(e_x0_sq * np.exp(np.clip(log_i0_sum - delta_tot, -650.0, 250.0))),
        "im2_hi": float(e_x0_sq * np.exp(np.clip(log_i0_sum + delta_tot, -650.0, 250.0))),
        "split_axis": split_axis,
    }
    return -err_priority, uid, rec


def certify_hawking_enclosures(target: object) -> dict[str, tuple[float, float]]:
    """Adaptive Event-Horizon + Priority-Queue 2nd-Order Diagonal-erf Enclosures (T1)."""
    dim = target.dim
    c4_max = float(target.c4_max)
    r_hor = _choose_optimal_horizon(target)
    z_ext_hi, m2_ext_hi = _certified_exterior_tail(target, r_hor)

    # Initial coarse horizon partition: 6^2 = 36 boxes in 2D, 4^3 = 64 boxes in 3D
    n_init = 6 if dim == 2 else 4
    edges = np.linspace(-r_hor, r_hor, n_init + 1)
    h0 = 0.5 * (edges[1] - edges[0])
    c_1d = 0.5 * (edges[:-1] + edges[1:])

    if dim == 2:
        gx, gy = np.meshgrid(c_1d, c_1d, indexing="ij")
        init_c = np.column_stack([gx.ravel(), gy.ravel()])
    else:
        gx, gy, gz = np.meshgrid(c_1d, c_1d, c_1d, indexing="ij")
        init_c = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    u_init, g_init, h_init = target.query_jets(init_c)
    heap: list[tuple[float, int, dict[str, object]]] = []
    uid = 0
    for i in range(len(init_c)):
        item = _make_shell_record(
            init_c[i], np.full(dim, h0), float(u_init[i]), g_init[i], h_init[i], c4_max, uid
        )
        uid += 1
        heapq.heappush(heap, item)

    # Batched priority-queue adaptive bisection (pop top-K worst shells per batch for speed!)
    max_evals = getattr(target, "max_evals", 1000)
    while target.eval_count + 2 <= max_evals and heap:
        rem = max_evals - target.eval_count
        k_pop = min(len(heap), rem // 2, 24)
        if k_pop <= 0:
            break

        popped = [heapq.heappop(heap)[2] for _ in range(k_pop)]
        child_centers = []
        child_halves = []
        for rec in popped:
            c_old = np.asarray(rec["c"], dtype=np.float64)
            h_old = np.asarray(rec["h"], dtype=np.float64)
            ax = int(rec["split_axis"])
            h_new = h_old.copy()
            h_new[ax] *= 0.5

            c_left = c_old.copy()
            c_left[ax] -= h_new[ax]
            c_right = c_old.copy()
            c_right[ax] += h_new[ax]

            child_centers.extend([c_left, c_right])
            child_halves.extend([h_new, h_new])

        c_arr = np.array(child_centers, dtype=np.float64)
        u_ch, g_ch, h_ch = target.query_jets(c_arr)
        for j in range(len(c_arr)):
            item = _make_shell_record(
                c_arr[j], child_halves[j], float(u_ch[j]), g_ch[j], h_ch[j], c4_max, uid
            )
            uid += 1
            heapq.heappush(heap, item)

    z_lo = sum(float(item[2]["iz_lo"]) for item in heap)
    z_hi = sum(float(item[2]["iz_hi"]) for item in heap) + z_ext_hi
    num_lo = sum(float(item[2]["im2_lo"]) for item in heap)
    num_hi = sum(float(item[2]["im2_hi"]) for item in heap) + m2_ext_hi

    m2_lo = num_lo / max(z_hi, 1e-300)
    m2_hi = num_hi / max(z_lo, 1e-300)
    return {
        "log_z_bounds": (float(np.log(max(z_lo, 1e-300))), float(np.log(max(z_hi, 1e-300)))),
        "m2_x0_bounds": (float(m2_lo), float(m2_hi)),
    }
