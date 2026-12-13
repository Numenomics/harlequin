"""Spider-Web Pre-Stressed Tensegrity Simplicial Audit (T1, Certified Audit).

Certifies sharp rigorous enclosures (lo, hi) for log_Z and E_p[x_0] on oblique
high-stiffness (28:1 to 52:1) convex ridge potentials on [-R, R]^2 under <= 600
jet queries:
  1. Hub Pluck (5 damped Newton queries):
     Locates the equilibrium anchor x_* and diagonalizes the pre-stress stiffness
     tensor H_* = Q diag(lam_soft, lam_stiff) Q^T into principal dragline (soft)
     and viscid capture-spiral (stiff) silk axes.
  2. Anisotropic Pre-Stressed Silk Triangulation + Exact Convex Polygon Clipping:
     Spins a rotated non-uniform silk grid aligned with Q (stretched along the
     compliant dragline ridge, tightly spaced across the stiff transverse wall),
     clipped analytically against [-R, R]^2 via Sutherland-Hodgman half-plane
     intersection and fan-triangulated with machine-precision area conservation.
  3. Simplicial Secant-Tangent Convexity Enclosures & Silk-Tension Bisection:
     On each triangle Delta = conv(v_0, v_1, v_2), Jensen convexity guarantees
     U(x) <= sum_j lambda_j U(v_j) (secant silk membrane -> rigorous lower bound)
     and U(x) >= T_i(x) = U(v_i) + grad U(v_i)^T (x - v_i) on each of 6
     barycentric sub-triangles (tangent canopy -> rigorous upper bound, 0 extra
     centroid calls!). All affine exponential and linear-moment integrals over
     triangles are evaluated in closed form via cancellation-free divided
     differences, while shared vertices are cached across adaptive longest-tension
     edge bisections.
"""

from __future__ import annotations

import heapq
import numpy as np


def _phi1(z: float) -> float:
    """(exp(z) - 1) / z without cancellation."""
    if abs(z) < 1e-5:
        return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
    return float(np.expm1(z) / z)


def _dphi1(z: float) -> float:
    """d/dz [(exp(z) - 1) / z] = (exp(z)*(z - 1) + 1) / z^2 without cancellation."""
    if abs(z) < 1e-3:
        return 0.5 + z * (1.0 / 3.0 + z * (1.0 / 8.0 + z * (1.0 / 30.0 + z / 144.0)))
    ez = float(np.exp(z))
    return (ez * (z - 1.0) + 1.0) / (z * z)


def _int_rk_exp(k: int, w: float) -> float:
    """Exact integral int_0^1 r^k exp(r * w) dr for small or negative w <= 0."""
    if abs(w) < 0.05:
        total = 0.0
        term = 1.0
        for n in range(14):
            total += term / (n + k + 1)
            term *= w / (n + 1)
        return total
    # Stable upward recurrence when w < 0? Upward I_k = (e^w - k I_{k-1}) / w is stable for |w| >= 0.05 and k <= 5!
    # Double check: for w = -0.05, k=5, magnification 5/0.05 = 100 (loses at most 2 digits; use series up to |w| < 0.8!)
    if abs(w) < 1.0:
        total = 0.0
        term = 1.0
        for n in range(24):
            total += term / (n + k + 1)
            term *= w / (n + 1)
        return total
    ew = float(np.exp(w))
    val = float(np.expm1(w) / w)  # k = 0
    for m in range(1, k + 1):
        val = (ew - m * val) / w
    return val


def _core_simplex_bary(a0: float, a1: float, a2_max: float) -> tuple[float, float, float, float]:
    """Evaluate simplex integrals given a2_max == max(a0, a1, a2_max)."""
    u = a0 - a2_max
    v = a1 - a2_max
    scale = float(np.exp(a2_max))

    if abs(u - v) <= 2e-3:
        w = 0.5 * (u + v)
        d = 0.5 * (u - v)
        d2 = d * d
        d4 = d2 * d2
        j1 = _int_rk_exp(1, w)
        j2 = _int_rk_exp(2, w)
        j3 = _int_rk_exp(3, w)
        j4 = _int_rk_exp(4, w)
        j5 = _int_rk_exp(5, w)
        j6 = _int_rk_exp(6, w)

        i_tot = j1 + (d2 / 6.0) * j3 + (d4 / 120.0) * j5
        even_part = 0.5 * (j2 + (d2 / 6.0) * j4 + (d4 / 120.0) * j6)
        odd_part = 0.5 * d * ((1.0 / 3.0) * j3 + (d2 / 30.0) * j5)
        i_s = even_part + odd_part
        i_t = even_part - odd_part
    else:
        p_u = _phi1(u)
        p_v = _phi1(v)
        dp_u = _dphi1(u)
        dp_v = _dphi1(v)
        duv = u - v
        i_tot = (p_u - p_v) / duv
        i_s = (dp_u * duv - (p_u - p_v)) / (duv * duv)
        i_t = (-dp_v * duv + (p_u - p_v)) / (duv * duv)

    i_s = max(0.0, i_s)
    i_t = max(0.0, i_t)
    i_l2 = max(0.0, i_tot - i_s - i_t)
    i_tot = i_s + i_t + i_l2
    return scale * i_tot, scale * i_s, scale * i_t, scale * i_l2


def _simplex_exp_barycentric(a0: float, a1: float, a2: float) -> tuple[float, float, float, float]:
    """Exact integrals over reference simplex {(s, t): s>=0, t>=0, s+t<=1} of
    (1, s, t, 1 - s - t) * exp(s*a0 + t*a1 + (1 - s - t)*a2).
    """
    m = max(a0, a1, a2)
    if m < -720.0:
        return 0.0, 0.0, 0.0, 0.0
    if a2 >= a0 and a2 >= a1:
        return _core_simplex_bary(a0, a1, a2)
    if a0 >= a1:
        it, il2, il1, il0 = _core_simplex_bary(a2, a1, a0)
        return it, il0, il1, il2
    it, il0, il2, il1 = _core_simplex_bary(a0, a2, a1)
    return it, il0, il1, il2


def _clip_polygon_halfplane(
    poly: list[np.ndarray],
    normal: np.ndarray,
    offset: float,
) -> list[np.ndarray]:
    """Clip convex polygon to {x : normal . x <= offset} via Sutherland-Hodgman."""
    if not poly:
        return []
    out: list[np.ndarray] = []
    n_pts = len(poly)
    for i in range(n_pts):
        curr = poly[i]
        prev = poly[i - 1]
        d_curr = float(np.dot(normal, curr) - offset)
        d_prev = float(np.dot(normal, prev) - offset)
        curr_in = d_curr <= 1e-13
        prev_in = d_prev <= 1e-13
        if curr_in:
            if not prev_in:
                t = d_prev / (d_prev - d_curr)
                out.append(prev + t * (curr - prev))
            out.append(curr)
        elif prev_in:
            t = d_prev / (d_prev - d_curr)
            out.append(prev + t * (curr - prev))
    return out


def _clip_quad_to_box(quad: list[np.ndarray], r_dom: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Clip convex quadrilateral to [-R, R]^2 and fan-triangulate non-degenerate polygons."""
    poly = quad
    halfplanes = [
        (np.array([1.0, 0.0]), r_dom),
        (np.array([-1.0, 0.0]), r_dom),
        (np.array([0.0, 1.0]), r_dom),
        (np.array([0.0, -1.0]), r_dom),
    ]
    for n_vec, off in halfplanes:
        poly = _clip_polygon_halfplane(poly, n_vec, off)
        if len(poly) < 3:
            return []

    # Remove near-duplicate consecutive vertices
    clean: list[np.ndarray] = []
    for pt in poly:
        pt_clamped = np.clip(pt, -r_dom, r_dom)
        if not clean or float(np.linalg.norm(pt_clamped - clean[-1])) > 1e-11:
            clean.append(pt_clamped)
    if len(clean) >= 2 and float(np.linalg.norm(clean[0] - clean[-1])) <= 1e-11:
        clean.pop()
    if len(clean) < 3:
        return []

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    v0 = clean[0]
    for i in range(1, len(clean) - 1):
        v1, v2 = clean[i], clean[i + 1]
        area2 = abs(float((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])))
        if area2 > 1e-13:
            tris.append((v0, v1, v2))
    return tris


def _triangle_bounds(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: float,
    g0: np.ndarray,
    u1: float,
    g1: np.ndarray,
    u2: float,
    g2: np.ndarray,
    r_dom: float,
) -> tuple[float, float, float, float, int]:
    """Compute certified (z_lo, z_hi, n_lo, n_hi, split_edge) on triangle (v0, v1, v2).

    split_edge in {0: (v0, v1), 1: (v1, v2), 2: (v2, v0)}.
    """
    jac = abs(float((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])))
    if jac <= 1e-15:
        return 0.0, 0.0, 0.0, 0.0, 0

    # 1. Rigorous Lower Bound via Convex Secant Silk Membrane: U(sum lam_i v_i) <= sum lam_i U(v_i)
    it_lo, il0_lo, il1_lo, il2_lo = _simplex_exp_barycentric(-u0, -u1, -u2)
    safety_lo = 1.0 - 1e-11
    z_lo = jac * it_lo * safety_lo
    psi0, psi1, psi2 = float(v0[0] + r_dom), float(v1[0] + r_dom), float(v2[0] + r_dom)
    n_lo = jac * (psi0 * il0_lo + psi1 * il1_lo + psi2 * il2_lo) * safety_lo

    # 2. Rigorous Upper Bound via 6-Subtriangle Barycentric Tangent Canopy (0 extra queries!)
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)
    cen = (v0 + v1 + v2) / 3.0
    sub_jac = jac / 6.0

    # Sub-triangles grouped by their nearest anchor vertex tangent plane T_i(x) = u_i + g_i . (x - v_i)
    sub_specs = [
        (v0, u0, g0, v0, m01, cen),
        (v0, u0, g0, v0, cen, m20),
        (v1, u1, g1, v1, m12, cen),
        (v1, u1, g1, v1, cen, m01),
        (v2, u2, g2, v2, m20, cen),
        (v2, u2, g2, v2, cen, m12),
    ]
    z_hi_acc = 0.0
    n_hi_acc = 0.0
    for va, ua, ga, p0, p1, p2 in sub_specs:
        t0 = ua + float(np.dot(ga, p0 - va))
        t1 = ua + float(np.dot(ga, p1 - va))
        t2 = ua + float(np.dot(ga, p2 - va))
        it_h, il0_h, il1_h, il2_h = _simplex_exp_barycentric(-t0, -t1, -t2)
        z_hi_acc += sub_jac * it_h
        n_hi_acc += sub_jac * (
            float(p0[0] + r_dom) * il0_h
            + float(p1[0] + r_dom) * il1_h
            + float(p2[0] + r_dom) * il2_h
        )

    safety_hi = 1.0 + 1e-11
    z_hi = max(z_lo, z_hi_acc * safety_hi)
    n_hi = max(n_lo, n_hi_acc * safety_hi)

    # Choose edge with largest directional silk-tension curvature drop (g_i - g_j) . (v_i - v_j)
    e01 = max(0.0, float(np.dot(g1 - g0, v1 - v0))) + 1e-6 * float(np.sum((v1 - v0) ** 2))
    e12 = max(0.0, float(np.dot(g2 - g1, v2 - v1))) + 1e-6 * float(np.sum((v2 - v1) ** 2))
    e20 = max(0.0, float(np.dot(g0 - g2, v0 - v2))) + 1e-6 * float(np.sum((v0 - v2) ** 2))
    split_edge = int(np.argmax([e01, e12, e20]))
    return z_lo, z_hi, n_lo, n_hi, split_edge


def certify_tensegrity_enclosures(target: object) -> dict[str, tuple[float, float]]:
    """Spider-Web Pre-Stressed Tensegrity Simplicial Enclosure Audit."""
    r_dom = float(target.box_radius)
    max_q = int(target.max_evals)

    vertex_cache: dict[tuple[int, int], tuple[float, np.ndarray]] = {}

    def _vkey(pt: np.ndarray) -> tuple[int, int]:
        return (int(round(float(pt[0]) * 1e11)), int(round(float(pt[1]) * 1e11)))

    def _ensure_vertices(pts: list[np.ndarray]) -> None:
        missing_keys: list[tuple[int, int]] = []
        missing_pts: list[np.ndarray] = []
        seen: set[tuple[int, int]] = set()
        for pt in pts:
            k = _vkey(pt)
            if k not in vertex_cache and k not in seen:
                seen.add(k)
                missing_keys.append(k)
                missing_pts.append(pt)
        if missing_pts:
            us, gs, _ = target.query_jets(np.array(missing_pts, dtype=np.float64))
            for k, u_v, g_v in zip(missing_keys, us, gs):
                vertex_cache[k] = (float(u_v), g_v.copy())

    # Stage 1: Pluck the Spider-Web Hub (5 damped Newton queries)
    x_hub = np.zeros(2, dtype=np.float64)
    hess_hub = np.eye(2, dtype=np.float64)
    for _ in range(5):
        u_h, g_h, h_h = target.query_jets(x_hub[None, :])
        vertex_cache[_vkey(x_hub)] = (float(u_h[0]), g_h[0].copy())
        hess_hub = h_h[0]
        step = -np.linalg.solve(hess_hub + 1e-6 * np.eye(2), g_h[0])
        s_norm = float(np.linalg.norm(step))
        if s_norm > 1.2:
            step *= 1.2 / s_norm
        x_next = np.clip(x_hub + step, -r_dom + 0.05, r_dom - 0.05)
        if float(np.linalg.norm(x_next - x_hub)) < 1e-5:
            x_hub = x_next
            break
        x_hub = x_next

    u_h, g_h, h_h = target.query_jets(x_hub[None, :])
    vertex_cache[_vkey(x_hub)] = (float(u_h[0]), g_h[0].copy())
    hess_hub = 0.5 * (h_h[0] + h_h[0].T)
    eigvals, eigvecs = np.linalg.eigh(hess_hub)
    # eigvals[0] = lam_soft (compliant dragline), eigvals[1] = lam_stiff (stiff capture spiral)
    lam_soft = max(float(eigvals[0]), 0.1)
    lam_stiff = max(float(eigvals[1]), lam_soft)
    e_soft = eigvecs[:, 0]
    e_stiff = eigvecs[:, 1]

    sig_soft = 1.0 / np.sqrt(lam_soft)
    sig_stiff = 1.0 / np.sqrt(lam_stiff)

    # Stage 2: Spin Anisotropic Pre-Stressed Silk Grid & Clip Analytically to [-R, R]^2
    reach = float(np.sqrt(2.0) * r_dom + np.linalg.norm(x_hub) + 0.5)
    # Non-uniform spacing concentrated near the ridge core |u_stiff| <= 4*sig_stiff!
    u1_core = np.linspace(-3.2 * sig_soft, 3.2 * sig_soft, 11)
    u1_nodes = np.unique(np.concatenate([[-reach], u1_core[np.abs(u1_core) < reach - 0.1], [reach]]))

    u2_dense = np.array([-6.0, -4.0, -2.7, -1.8, -1.1, -0.55, 0.0, 0.55, 1.1, 1.8, 2.7, 4.0, 6.0]) * sig_stiff
    u2_nodes = np.unique(np.concatenate([[-reach], u2_dense[np.abs(u2_dense) < reach - 0.05], [reach]]))

    initial_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(len(u1_nodes) - 1):
        a1, b1 = float(u1_nodes[i]), float(u1_nodes[i + 1])
        for j in range(len(u2_nodes) - 1):
            a2, b2 = float(u2_nodes[j]), float(u2_nodes[j + 1])
            q00 = x_hub + a1 * e_soft + a2 * e_stiff
            q10 = x_hub + b1 * e_soft + a2 * e_stiff
            q11 = x_hub + b1 * e_soft + b2 * e_stiff
            q01 = x_hub + a1 * e_soft + b2 * e_stiff
            initial_tris.extend(_clip_quad_to_box([q00, q10, q11, q01], r_dom))

    # Batch-evaluate all unique silk anchor vertices (~145-185 shared vertices for ~300+ triangles!)
    all_init_pts = [v for tri in initial_tris for v in tri]
    _ensure_vertices(all_init_pts)

    # Build priority queue over triangles
    pq: list[
        tuple[float, int, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, int]
    ] = []
    tie = 0
    for v0, v1, v2 in initial_tris:
        u0, g0 = vertex_cache[_vkey(v0)]
        u1, g1 = vertex_cache[_vkey(v1)]
        u2, g2 = vertex_cache[_vkey(v2)]
        zl, zh, nl, nh, s_edge = _triangle_bounds(v0, v1, v2, u0, g0, u1, g1, u2, g2, r_dom)
        slack = (zh - zl) + 0.30 * (nh - nl)
        heapq.heappush(pq, (-slack, tie, v0, v1, v2, zl, zh, nl, nh, s_edge))
        tie += 1

    # Stage 3: Adaptive Silk-Tension Bisection with Shared Midpoint Vertex Caching
    while target.eval_count < max_q and pq:
        neg_slack, _, v0, v1, v2, zl, zh, nl, nh, s_edge = heapq.heappop(pq)
        if -neg_slack <= 1e-14:
            heapq.heappush(pq, (neg_slack, tie, v0, v1, v2, zl, zh, nl, nh, s_edge))
            break

        if s_edge == 0:
            mid = 0.5 * (v0 + v1)
            children = [(v2, v0, mid), (v2, mid, v1)]
        elif s_edge == 1:
            mid = 0.5 * (v1 + v2)
            children = [(v0, v1, mid), (v0, mid, v2)]
        else:
            mid = 0.5 * (v2 + v0)
            children = [(v1, v2, mid), (v1, mid, v0)]

        if _vkey(mid) not in vertex_cache and target.eval_count >= max_q:
            heapq.heappush(pq, (neg_slack, tie, v0, v1, v2, zl, zh, nl, nh, s_edge))
            break

        _ensure_vertices([mid])
        for c0, c1, c2 in children:
            uc0, gc0 = vertex_cache[_vkey(c0)]
            uc1, gc1 = vertex_cache[_vkey(c1)]
            uc2, gc2 = vertex_cache[_vkey(c2)]
            czl, czh, cnl, cnh, c_edge = _triangle_bounds(
                c0, c1, c2, uc0, gc0, uc1, gc1, uc2, gc2, r_dom
            )
            c_slack = (czh - czl) + 0.30 * (cnh - cnl)
            heapq.heappush(pq, (-c_slack, tie, c0, c1, c2, czl, czh, cnl, cnh, c_edge))
            tie += 1

    tot_zlo = sum(item[5] for item in pq)
    tot_zhi = sum(item[6] for item in pq)
    tot_nlo = sum(item[7] for item in pq)
    tot_nhi = sum(item[8] for item in pq)

    lz_bounds = (float(np.log(max(tot_zlo, 1e-300))), float(np.log(tot_zhi)))
    m1_bounds = (float(tot_nlo / tot_zhi - r_dom), float(tot_nhi / max(tot_zlo, 1e-300) - r_dom))
    return {"log_z_bounds": lz_bounds, "m1_x0_bounds": m1_bounds}
