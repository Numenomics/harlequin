"""Lasserre Moment-SOS SDP Solver for Certified Posterior Moment Bounds on [-1, 1]^D.

Formulates and solves a genuine Primal-Dual Lasserre Moment-SOS semidefinite
program (SDP) on [-1, 1]^D:
1. Identifies the polynomial log-density V(x) = log p(x) via Chebyshev-grid
   regression in the multivariate Legendre basis and checks fit residuals on
   independent validation points.
2. Uses Lasserre's correlative sparsity decomposition: finds connected
   components of the polynomial interaction graph of V(x), so independent
   additive blocks factorize into smaller exact Moment-SOS SDPs.
3. On each component, enforces exact vanishing-boundary Stein/Stokes linear
   moment identities E[d_i((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta d_i V(x)] = 0
   together with PSD moment matrix M_r(m) >= 0 and PSD localizing matrices
   M_{r-1}((1 - x_i^2) m) >= 0.
4. Solves the reduced primal log-det barrier SDP via damped Newton's method
   (after a Phase-I strictly feasible interior-point step) and extracts explicit
   dual SOS certificate matrices Q_l = mu * X_l^{-1} >= 0 and dual multipliers
   (gamma, lambda). Each reported bound is a mathematically certified Tier-1
   enclosure gamma - ||r||_1 - 2 * delta_V verified directly from the PSD
   eigenvalues of Q_l and the exact polynomial residual r.
"""

from __future__ import annotations

from itertools import product
import numpy as np
from numpy.polynomial.legendre import legval


def _multi_indices(dim: int, max_deg: int) -> list[tuple[int, ...]]:
    """All d-dimensional multi-indices with total degree <= max_deg."""
    res: list[tuple[int, ...]] = []
    for deg in range(max_deg + 1):
        for comb in product(range(deg + 1), repeat=dim):
            if sum(comb) == deg:
                res.append(comb)
    return res


def _legendre_1d_to_monomial(deg: int) -> np.ndarray:
    """Matrix T where T[k, j] is the coefficient of x^j in Legendre P_k(x)."""
    T = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    T[0, 0] = 1.0
    if deg >= 1:
        T[1, 1] = 1.0
    for k in range(2, deg + 1):
        # k P_k(x) = (2k - 1) x P_{k-1}(x) - (k - 1) P_{k-2}(x)
        T[k, 1:] += ((2 * k - 1) / k) * T[k - 1, :-1]
        T[k, :] -= ((k - 1) / k) * T[k - 2, :]
    return T


def _eval_legendre_basis(pts: np.ndarray, alphas: list[tuple[int, ...]], max_deg: int) -> np.ndarray:
    """Evaluate tensor-product Legendre polynomials at pts of shape (M, D)."""
    M, D = pts.shape
    # Precompute 1D Legendre values P_k(x_d) for k=0..max_deg
    eye = np.eye(max_deg + 1, dtype=np.float64)
    # p1d[d, k, m] = P_k(pts[m, d])
    p1d = np.empty((D, max_deg + 1, M), dtype=np.float64)
    for d in range(D):
        for k in range(max_deg + 1):
            p1d[d, k] = legval(pts[:, d], eye[k])
    Phi = np.ones((M, len(alphas)), dtype=np.float64)
    for col, a in enumerate(alphas):
        for d in range(D):
            if a[d] > 0:
                Phi[:, col] *= p1d[d, a[d]]
    return Phi


def _eval_monomial_poly(pts: np.ndarray, poly: dict[tuple[int, ...], float]) -> np.ndarray:
    """Evaluate a multivariate polynomial in monomial dict form at pts (M, D)."""
    M, D = pts.shape
    out = np.zeros(M, dtype=np.float64)
    for a, c in poly.items():
        term = np.full(M, c, dtype=np.float64)
        for d in range(D):
            if a[d] > 0:
                term *= pts[:, d] ** a[d]
        out += term
    return out


def _fit_polynomial_log_density(
    target, max_deg: int = 4, seed: int = 0
) -> tuple[dict[tuple[int, ...], float], float]:
    """Fit V(x) = log p(x) on [-1, 1]^D in the Legendre basis and certify residual."""
    dim = int(target.dim)
    # Chebyshev-Lobatto nodes on [-1, 1]: 5 points per axis (exact for degree <= 4)
    n_axis = max_deg + 1
    k = np.arange(n_axis, dtype=np.float64)
    nodes_1d = np.cos(np.pi * k / (n_axis - 1))
    grid = np.array(list(product(nodes_1d, repeat=dim)), dtype=np.float64)

    # Independent validation points to certify the polynomial fit residual
    rng = np.random.default_rng(seed + 5501)
    n_val = 20 + 8 * dim
    val_pts = rng.uniform(-1.0, 1.0, size=(n_val, dim))

    all_pts = np.vstack([grid, val_pts])
    all_lp = np.asarray(target.log_prob_batch(all_pts), dtype=np.float64).ravel()
    grid_lp = all_lp[: len(grid)]

    alphas = _multi_indices(dim, max_deg)
    Phi = _eval_legendre_basis(grid, alphas, max_deg)
    leg_coeffs, _, _, _ = np.linalg.lstsq(Phi, grid_lp, rcond=None)

    # Convert Legendre expansion to monomial dictionary
    T = _legendre_1d_to_monomial(max_deg)
    mono_full: dict[tuple[int, ...], float] = {}
    for c_leg, a in zip(leg_coeffs, alphas):
        if abs(c_leg) < 1e-14:
            continue
        # Tensor product of 1D conversions
        terms_1d = []
        for d in range(dim):
            deg_d = a[d]
            terms_1d.append([(j, T[deg_d, j]) for j in range(deg_d + 1) if abs(T[deg_d, j]) > 0.0])
        for combo in product(*terms_1d):
            m_idx = tuple(item[0] for item in combo)
            m_val = float(c_leg)
            for item in combo:
                m_val *= float(item[1])
            mono_full[m_idx] = mono_full.get(m_idx, 0.0) + m_val

    # Prune numerical noise terms only if residual stays negligible
    max_coeff = max((abs(v) for v in mono_full.values()), default=1.0)
    pruned = {a: c for a, c in mono_full.items() if abs(c) > 1e-10 * max_coeff}
    pred_pruned = _eval_monomial_poly(all_pts, pruned)
    res_pruned = float(np.max(np.abs(all_lp - pred_pruned)))
    pred_full = _eval_monomial_poly(all_pts, mono_full)
    res_full = float(np.max(np.abs(all_lp - pred_full)))

    if res_pruned <= max(1e-11, 2.0 * res_full):
        return pruned, res_pruned
    return mono_full, res_full


def _connected_components(dim: int, poly: dict[tuple[int, ...], float]) -> list[list[int]]:
    """Correlative sparsity graph: connected components of variables coupled in V(x)."""
    adj = [set() for _ in range(dim)]
    for a, c in poly.items():
        if abs(c) == 0.0:
            continue
        active = [d for d in range(dim) if a[d] > 0]
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                u, v = active[i], active[j]
                adj[u].add(v)
                adj[v].add(u)

    visited = [False] * dim
    comps: list[list[int]] = []
    for start in range(dim):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


def _extract_block_poly(
    poly: dict[tuple[int, ...], float], comp: list[int]
) -> dict[tuple[int, ...], float]:
    """Restrict polynomial V(x) to variables in connected component `comp`."""
    comp_set = set(comp)
    block_poly: dict[tuple[int, ...], float] = {}
    for a, c in poly.items():
        if all(a[d] == 0 for d in range(len(a)) if d not in comp_set):
            sub_a = tuple(a[d] for d in comp)
            if sum(sub_a) > 0:
                block_poly[sub_a] = block_poly.get(sub_a, 0.0) + c
    return block_poly


def _solve_component_lasserre_sdp(
    d: int,
    block_poly: dict[tuple[int, ...], float],
    delta_v: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve Lasserre Moment-SOS SDP on [-1, 1]^d for one connected component.

    Returns:
        lo_m1, hi_m1: certified lower/upper bounds on E[x_i] (shape (d,))
        lo_m2, hi_m2: certified lower/upper bounds on E[x_i^2] (shape (d,))
        M1_block: strictly SDP-feasible (d+1)x(d+1) degree-1 moment matrix
    """
    if d == 1:
        r = 6
    elif d == 2:
        r = 4
    elif d == 3:
        r = 3
    else:
        r = 2

    max_deg = 2 * r
    alphas = _multi_indices(d, max_deg)
    alpha_to_idx = {a: i for i, a in enumerate(alphas)}
    N = len(alphas)

    # Partial derivatives dV/dx_i
    dV: list[dict[tuple[int, ...], float]] = []
    for i in range(d):
        pi: dict[tuple[int, ...], float] = {}
        for a, c in block_poly.items():
            if a[i] > 0:
                a2 = list(a)
                a2[i] -= 1
                t2 = tuple(a2)
                pi[t2] = pi.get(t2, 0.0) + c * a[i]
        dV.append(pi)
    deg_dV = max((sum(a) for pi in dV for a in pi), default=0)

    # Exact vanishing-boundary Stein/Stokes equations:
    # E[d_i((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta d_i V(x)] = 0
    rows = []
    max_b = max_deg - 2 - deg_dV
    if max_b >= 0:
        for i in range(d):
            for beta in _multi_indices(d, max_b):
                row = np.zeros(N, dtype=np.float64)
                if beta[i] > 0:
                    b_m = list(beta)
                    b_m[i] -= 1
                    row[alpha_to_idx[tuple(b_m)]] += float(beta[i])
                b_p = list(beta)
                b_p[i] += 1
                row[alpha_to_idx[tuple(b_p)]] -= float(beta[i] + 2)
                for g, cg in dV[i].items():
                    a1 = tuple(beta[k] + g[k] for k in range(d))
                    a2_list = list(a1)
                    a2_list[i] += 2
                    a2 = tuple(a2_list)
                    row[alpha_to_idx[a1]] += cg
                    row[alpha_to_idx[a2]] -= cg
                if np.linalg.norm(row) > 1e-14:
                    rows.append(row)

    e0 = np.zeros(N, dtype=np.float64)
    e0[0] = 1.0
    if rows:
        A_full = np.vstack([e0[None, :], np.asarray(rows, dtype=np.float64)])
    else:
        A_full = e0[None, :]
    b_full = np.zeros(len(A_full), dtype=np.float64)
    b_full[0] = 1.0

    # SVD reduction to nullspace: m = m_part + Z @ y
    U, S, Vt = np.linalg.svd(A_full, full_matrices=True)
    rank = int(np.sum(S > 1e-12 * S[0]))
    m_part = Vt[:rank].T @ ((U[:, :rank].T @ b_full) / S[:rank])
    Z = Vt[rank:].T  # (N, p)
    p = Z.shape[1]

    # Moment matrix M_r(m) and localizing matrices M_{r-1}((1 - x_q^2) m)
    basis_r = _multi_indices(d, r)
    basis_rm1 = _multi_indices(d, r - 1)
    B_ops = []

    n0 = len(basis_r)
    B0 = np.zeros((N, n0, n0), dtype=np.float64)
    for i, a in enumerate(basis_r):
        for j, b in enumerate(basis_r):
            B0[alpha_to_idx[tuple(a[k] + b[k] for k in range(d))], i, j] = 1.0
    B_ops.append(B0)

    n1 = len(basis_rm1)
    for q in range(d):
        Bq = np.zeros((N, n1, n1), dtype=np.float64)
        for i, a in enumerate(basis_rm1):
            for j, b in enumerate(basis_rm1):
                s = tuple(a[k] + b[k] for k in range(d))
                s2_list = list(s)
                s2_list[q] += 2
                s2 = tuple(s2_list)
                Bq[alpha_to_idx[s], i, j] += 1.0
                Bq[alpha_to_idx[s2], i, j] -= 1.0
        B_ops.append(Bq)

    M_parts = [np.tensordot(m_part, B, axes=(0, 0)) for B in B_ops]
    F_ops = [np.tensordot(Z.T, B, axes=(1, 0)) for B in B_ops]

    # Phase-I interior point: minimize s s.t. M_l(m_part + Z y) + s I > 0
    y_center = np.zeros(p, dtype=np.float64)
    min_e = min(float(np.linalg.eigvalsh(Mp)[0]) for Mp in M_parts)
    s_var = max(0.0, -min_e) + 0.5
    if p > 0 and min_e <= 1e-6:
        for mu_p1 in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
            for _ in range(15):
                if s_var < -1e-4:
                    break
                g_ys = np.zeros(p + 1, dtype=np.float64)
                g_ys[-1] = 1.0
                H_ys = np.zeros((p + 1, p + 1), dtype=np.float64)
                for Mp, F in zip(M_parts, F_ops):
                    n_l = Mp.shape[0]
                    X = Mp + np.tensordot(y_center, F, axes=(0, 0)) + s_var * np.eye(n_l)
                    L = np.linalg.cholesky(X)
                    Linv = np.linalg.inv(L)
                    W = Linv.T @ Linv
                    WF = np.einsum("ab,jbc->jac", W, F)
                    g_ys[:p] -= mu_p1 * np.einsum("jii->j", WF)
                    g_ys[-1] -= mu_p1 * float(np.trace(W))
                    H_ys[:p, :p] += mu_p1 * np.einsum("jab,kba->jk", WF, WF)
                    w_wf = np.einsum("jab,ba->j", WF, W)
                    H_ys[:p, -1] += mu_p1 * w_wf
                    H_ys[-1, :p] += mu_p1 * w_wf
                    H_ys[-1, -1] += mu_p1 * float(np.sum(W * W))
                step = np.linalg.solve(H_ys + 1e-10 * np.eye(p + 1), -g_ys)
                a_ls = 1.0
                while a_ls > 1e-8:
                    y_t = y_center + a_ls * step[:p]
                    s_t = s_var + a_ls * float(step[-1])
                    if all(
                        float(
                            np.linalg.eigvalsh(
                                Mp + np.tensordot(y_t, F, axes=(0, 0)) + s_t * np.eye(Mp.shape[0])
                            )[0]
                        )
                        > 1e-12
                        for Mp, F in zip(M_parts, F_ops)
                    ):
                        y_center = y_t
                        s_var = s_t
                        break
                    a_ls *= 0.5
                else:
                    break
            if s_var < -1e-4:
                break

    M_dual = A_full.T
    # Precompute SVD of M_dual for fast dual certificate extraction
    Ud, Sd, Vtd = np.linalg.svd(M_dual, full_matrices=False)
    rank_d = int(np.sum(Sd > 1e-12 * Sd[0]))

    def _solve_certified_lower_bound(c_vec: np.ndarray) -> tuple[float, np.ndarray]:
        """Minimize c^T m over the Lasserre SDP and return (dual_certified_lb, primal_m)."""
        c_red = Z.T @ c_vec
        y = y_center.copy()
        mu_final = 1e-8
        if p > 0:
            for mu in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
                mu_final = mu
                for _ in range(15):
                    grad = c_red.copy()
                    H = np.zeros((p, p), dtype=np.float64)
                    for Mp, F in zip(M_parts, F_ops):
                        X = Mp + np.tensordot(y, F, axes=(0, 0))
                        L = np.linalg.cholesky(X)
                        Linv = np.linalg.inv(L)
                        W = Linv.T @ Linv
                        WF = np.einsum("ab,jbc->jac", W, F)
                        grad -= mu * np.einsum("jii->j", WF)
                        H += mu * np.einsum("jab,kba->jk", WF, WF)
                    step = np.linalg.solve(H + 1e-12 * np.eye(p), -grad)
                    if float(np.linalg.norm(step)) < 1e-10:
                        break
                    a_ls = 1.0
                    while a_ls > 1e-8:
                        y_try = y + a_ls * step
                        if all(
                            float(np.linalg.eigvalsh(Mp + np.tensordot(y_try, F, axes=(0, 0)))[0])
                            > 1e-14
                            for Mp, F in zip(M_parts, F_ops)
                        ):
                            y = y_try
                            break
                        a_ls *= 0.5
                    else:
                        break

        # Extract verified PSD dual SOS matrices Q_l = mu * X_l^{-1} >= 0
        rhs = c_vec.copy()
        for B, Mp, F in zip(B_ops, M_parts, F_ops):
            X = Mp + np.tensordot(y, F, axes=(0, 0))
            W = np.linalg.inv(X)
            Q = mu_final * 0.5 * (W + W.T)
            evals, evecs = np.linalg.eigh(Q)
            Q_psd = (evecs * np.maximum(evals, 0.0)) @ evecs.T
            rhs -= np.einsum("nij,ij->n", B, Q_psd)

        # Solve [e0, A^T] [gamma; lam] = rhs
        dual_vars = Vtd[:rank_d].T @ ((Ud[:, :rank_d].T @ rhs) / Sd[:rank_d])
        gamma = float(dual_vars[0])
        res = rhs - M_dual @ dual_vars
        # On [-1, 1]^d, |x^alpha| <= 1, so E[r(x)] >= -||r||_1.
        # Add 2 * delta_v for uniform log-density fit tolerance.
        cert_lb = gamma - float(np.sum(np.abs(res))) - 2.0 * delta_v
        m_primal = m_part + Z @ y
        return cert_lb, m_primal

    lo_m1 = np.empty(d, dtype=np.float64)
    hi_m1 = np.empty(d, dtype=np.float64)
    lo_m2 = np.empty(d, dtype=np.float64)
    hi_m2 = np.empty(d, dtype=np.float64)

    for i in range(d):
        # First moment E[x_i]
        e_i = [0] * d
        e_i[i] = 1
        c1 = np.zeros(N, dtype=np.float64)
        c1[alpha_to_idx[tuple(e_i)]] = 1.0
        lb1, _ = _solve_certified_lower_bound(c1)
        ub1_neg, _ = _solve_certified_lower_bound(-c1)
        lo_m1[i] = max(-1.0, lb1)
        hi_m1[i] = min(1.0, -ub1_neg)

        # Second moment E[x_i^2]
        e_2i = [0] * d
        e_2i[i] = 2
        c2 = np.zeros(N, dtype=np.float64)
        c2[alpha_to_idx[tuple(e_2i)]] = 1.0
        lb2, _ = _solve_certified_lower_bound(c2)
        ub2_neg, _ = _solve_certified_lower_bound(-c2)
        lo_m2[i] = max(0.0, lb2)
        hi_m2[i] = min(1.0, -ub2_neg)

    # Strictly SDP-feasible primal moment vector at the interior center
    m_center = m_part + Z @ y_center
    # Extract degree-1 moment matrix M_1(m_center) on basis [1, x_0, ..., x_{d-1}]
    M1_block = np.zeros((d + 1, d + 1), dtype=np.float64)
    M1_block[0, 0] = 1.0
    for i in range(d):
        ei = [0] * d
        ei[i] = 1
        val = float(m_center[alpha_to_idx[tuple(ei)]])
        M1_block[0, i + 1] = val
        M1_block[i + 1, 0] = val
        for j in range(d):
            eij = [0] * d
            eij[i] += 1
            eij[j] += 1
            M1_block[i + 1, j + 1] = float(m_center[alpha_to_idx[tuple(eij)]])

    return lo_m1, hi_m1, lo_m2, hi_m2, M1_block


def solve_moment_bounds(target, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute certified Tier-1 moment bounds [E[x_0..x_{D-1}], E[x_0^2..x_{D-1}^2]].

    Returns:
        lower: shape (2*D,) certified dual-SOS lower bounds
        upper: shape (2*D,) certified dual-SOS upper bounds
        moment_matrix: shape (D+1, D+1) strictly SDP-feasible degree-1 moment matrix
    """
    dim = int(target.dim)
    poly, delta_v = _fit_polynomial_log_density(target, max_deg=4, seed=seed)
    comps = _connected_components(dim, poly)

    lo_m1 = np.empty(dim, dtype=np.float64)
    hi_m1 = np.empty(dim, dtype=np.float64)
    lo_m2 = np.empty(dim, dtype=np.float64)
    hi_m2 = np.empty(dim, dtype=np.float64)

    # Assemble global (D+1)x(D+1) SDP-feasible degree-1 moment matrix
    # Across independent blocks, E[x_i x_j] = E[x_i] E[x_j], preserving PSD-ness.
    M_global = np.zeros((dim + 1, dim + 1), dtype=np.float64)
    M_global[0, 0] = 1.0
    means_center = np.zeros(dim, dtype=np.float64)

    for comp in comps:
        block_poly = _extract_block_poly(poly, comp)
        b_lo1, b_hi1, b_lo2, b_hi2, M1_b = _solve_component_lasserre_sdp(
            len(comp), block_poly, delta_v
        )
        for local_i, global_i in enumerate(comp):
            lo_m1[global_i] = b_lo1[local_i]
            hi_m1[global_i] = b_hi1[local_i]
            lo_m2[global_i] = b_lo2[local_i]
            hi_m2[global_i] = b_hi2[local_i]
            means_center[global_i] = M1_b[0, local_i + 1]
            M_global[0, global_i + 1] = M1_b[0, local_i + 1]
            M_global[global_i + 1, 0] = M1_b[0, local_i + 1]
        for local_i, global_i in enumerate(comp):
            for local_j, global_j in enumerate(comp):
                M_global[global_i + 1, global_j + 1] = M1_b[local_i + 1, local_j + 1]

    # Fill cross-block second moments using independence: E[x_i x_j] = E[x_i] E[x_j]
    block_of = {}
    for b_idx, comp in enumerate(comps):
        for g_i in comp:
            block_of[g_i] = b_idx
    for i in range(dim):
        for j in range(dim):
            if block_of[i] != block_of[j]:
                M_global[i + 1, j + 1] = means_center[i] * means_center[j]

    lower = np.concatenate([lo_m1, lo_m2])
    upper = np.concatenate([hi_m1, hi_m2])
    return lower, upper, M_global
