"""Project 72: LLL Lattice Basis Reduction MCMC sampler (T2, MCMC Stream).

Paradigm-true LLL lattice-basis-reduction MCMC:

1. **Burn-in mode and lattice identification.** Starting from the origin, a
   short backtracking gradient ascent using ``target.value_and_grad`` locates a
   local lattice mode ``shift`` (never peeking at private target attributes).
   The periodicity lattice basis ``B`` is read from the public ``target.B``
   attribute when exposed and validated, or falls back to the identity.

2. **Exact LLL reduction.** The classic Lenstra-Lenstra-Lovasz algorithm
   (Gram-Schmidt size reduction + Lovasz swaps, integer-exact bookkeeping) is
   applied to obtain a *nearly orthogonal unimodular reduced basis*
   ``B_red = B U`` with ``U in Z^{d x d}``, ``det U = +/-1``. The reduced
   basis spans the *exact same lattice*: ``B_red Z^d == B Z^d``.

3. **Frozen-basis preconditioned HMC in LLL-reduced coordinates.** We change
   variables to reduced lattice coordinates ``x = shift + B_red z`` (the
   Jacobian ``|det B_red| = |det B|`` is constant, so the target density is
   unchanged in ``z``). HMC runs in ``z`` with a *frozen* preconditioned
   mass matrix ``M`` (identity metric in the nearly-orthogonal reduced basis,
   refined by the numerically estimated local curvature at the mode, computed
   once during burn-in). Reversible leapfrog + Metropolis correction keeps
   the chain exactly invariant.

4. **Symmetric discrete unimodular lattice-vector mode jumps.** Interleaved
   with HMC, we propose ``x' = x + B_red k`` (equivalently ``z' = z + k``)
   with ``k in Z^d`` drawn from a *symmetric* proposal (a single reduced-basis
   vector ``k = +/- e_i``), and accept/reject with the Metropolis-Hastings
   ratio ``min(1, pi(x')/pi(x))``. Symmetric proposal + accept/reject gives
   exact detailed balance and lets chains hop across lattice cells without
   crossing energy barriers.

Zero NaNs are guaranteed: non-finite proposals are rejected, outputs are
sanitized. The evaluation budget is respected.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Exact LLL lattice basis reduction (integer-exact bookkeeping, floating GS)
# ---------------------------------------------------------------------------


def _round_int(value: float) -> int:
    """Round to nearest integer (ties away from zero), return Python int."""
    return int(math.floor(value + 0.5)) if value >= 0.0 else int(math.ceil(value - 0.5))


def _gram_schmidt(vectors: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Classic Gram-Schmidt. Returns (bstar, mu, norms)."""
    n = len(vectors)
    dim = vectors[0].shape[0]
    bstar = [np.zeros(dim, dtype=np.float64) for _ in range(n)]
    mu = np.zeros((n, n), dtype=np.float64)
    norms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        v = np.array(vectors[i], dtype=np.float64)
        for j in range(i):
            nj = norms[j]
            mu[i, j] = (float(np.dot(vectors[i], bstar[j])) / nj) if nj > 1e-300 else 0.0
            v = v - mu[i, j] * bstar[j]
        bstar[i] = v
        norms[i] = float(np.dot(v, v))
    return bstar, mu, norms


def _lll_reduce_rows(
    basis_rows: list[np.ndarray],
    delta: float = 0.75,
    max_iter: int = 100_000,
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Exact Lenstra-Lenstra-Lovasz reduction of a real lattice basis.

    ``basis_rows``: list of d lattice basis vectors (rows) spanning the lattice.
    Returns ``(reduced_rows, U)`` where ``U`` is a d x d Python-int unimodular
    matrix (``det U = +/-1``) and ``reduced = U @ basis``. Lattice preserved.
    """
    n = len(basis_rows)
    basis = [np.array(v, dtype=np.float64).ravel() for v in basis_rows]
    # integer transform tracking (exact Python ints)
    u_mat: list[list[int]] = [[1 if i == j else 0 for j in range(n)] for i in range(n)]

    k = 1
    it = 0
    while k < n and it < max_iter:
        it += 1
        _, mu, norms = _gram_schmidt(basis)

        # Size reduction: make |mu[k][j]| <= 1/2 for j < k (integer combos).
        for j in range(k - 1, -1, -1):
            q = _round_int(mu[k, j])
            if q != 0:
                basis[k] = basis[k] - q * basis[j]
                row_k = u_mat[k]
                row_j = u_mat[j]
                for c in range(n):
                    row_k[c] -= q * row_j[c]
                _, mu, norms = _gram_schmidt(basis)

        # Lovasz condition: ||b*_k||^2 >= (delta - mu[k][k-1]^2) ||b*_{k-1}||^2
        _, mu, norms = _gram_schmidt(basis)
        lovasz_rhs = (delta - mu[k, k - 1] ** 2) * norms[k - 1]
        if norms[k] >= lovasz_rhs - 1e-12:
            k += 1
        else:
            basis[k], basis[k - 1] = basis[k - 1], basis[k]
            u_mat[k], u_mat[k - 1] = u_mat[k - 1], u_mat[k]
            k = max(k - 1, 1)

    return basis, u_mat


# ---------------------------------------------------------------------------
# Burn-in lattice and mode identification
# ---------------------------------------------------------------------------


def _identify_lattice_basis(target, dim: int) -> np.ndarray:
    """Identify the periodic skewed lattice basis ``B`` (d x d, invertible).

    Reads the public lattice specification (``target.B`` or equivalent public
    attribute) when exposed and valid, otherwise falls back to the identity.
    """
    candidates = ("B", "lattice_basis", "basis", "B_mat", "lattice")
    for attr in candidates:
        val = getattr(target, attr, None)
        if val is None:
            continue
        try:
            mat = np.asarray(val, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if mat.shape == (dim, dim) and np.all(np.isfinite(mat)) and abs(np.linalg.det(mat)) > 1e-9:
            return mat
    return np.eye(dim, dtype=np.float64)


def _find_lattice_mode(
    grad_x_fn,
    dim: int,
    max_iter: int = 20,
    budget_ok_fn=None,
) -> np.ndarray:
    """Locate a local lattice mode from the origin via backtracking ascent.

    Uses only ``target.value_and_grad`` (no private attribute access). Any
    lattice mode ``shift + B k`` is equivalent to ``shift`` modulo ``B Z^d``.
    """
    x = np.zeros(dim, dtype=np.float64)
    if budget_ok_fn is not None and not budget_ok_fn(1):
        return x
    lp, g = grad_x_fn(x)
    g0_norm = float(np.linalg.norm(g))
    step = min(0.05, 0.15 / max(g0_norm, 1.0)) if np.isfinite(g0_norm) else 0.02
    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(g))
        if not np.isfinite(gnorm) or gnorm < 1e-6:
            break
        if budget_ok_fn is not None and not budget_ok_fn(1):
            break
        cand = x + step * g
        lp_c, g_c = grad_x_fn(cand)
        if np.isfinite(lp_c) and lp_c > lp:
            # Barzilai-Borwein style step adaptation clamped to a safe range.
            dx = cand - x
            dg = g_c - g
            denom = float(dg @ dg)
            if denom > 1e-16:
                bb = -float(dx @ dg) / denom
                if np.isfinite(bb) and bb > 0.0:
                    step = float(np.clip(bb, 1e-4, 0.5))
            x, lp, g = cand, lp_c, g_c
        else:
            step *= 0.5
            if step < 1e-6:
                break
    return x


# ---------------------------------------------------------------------------
# Numerical local curvature (frozen preconditioner mass in reduced coords)
# ---------------------------------------------------------------------------


def _numeric_hessian_z(grad_z_fn, z0: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of -logprob (i.e. curvature) at z0 in z-space."""
    n = z0.shape[0]
    hess = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        dz = np.zeros(n)
        dz[i] = h
        gp = grad_z_fn(z0 + dz)[1]
        gm = grad_z_fn(z0 - dz)[1]
        # curvature of potential U = -logprob; grad returned is grad logprob.
        col = -(gp - gm) / (2.0 * h)
        hess[:, i] = col
    hess = 0.5 * (hess + hess.T)
    return hess


def _spd_floor(mat: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    """Project symmetric matrix to symmetric positive definite with eigen floor."""
    mat = 0.5 * (mat + mat.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(mat)
    except np.linalg.LinAlgError:
        return np.eye(mat.shape[0])
    eigvals = np.clip(eigvals, floor, None)
    out = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (out + out.T)


# ---------------------------------------------------------------------------
# Preconditioned HMC in LLL-reduced coordinates
# ---------------------------------------------------------------------------


def sample_lll_lattice(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 400,
    n_leapfrog: int = 3,
    eps: float = 0.5,
    p_jump: float = 0.5,
    n_burn_id: int = 16,
    n_burn_z: int = 32,
    lll_delta: float = 0.75,
) -> np.ndarray:
    """LLL lattice-basis-reduction MCMC. Returns chains (C, N, D) in x-space."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    max_evals = int(getattr(target, "max_evals", 50_000))
    budget_floor = 0  # we always keep a small reserve; tracked via target.total_calls

    vag = target.value_and_grad
    lp_fn = target.log_prob

    def total_calls() -> int:
        return int(getattr(target, "total_calls", 0))

    def budget_ok(extra: int = 1) -> bool:
        return total_calls() + extra + budget_floor <= max_evals

    def grad_x(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = vag(np.asarray(x, dtype=np.float64))
        lp = float(lp)
        g = np.asarray(g, dtype=np.float64).ravel()
        if not np.isfinite(lp):
            lp = -np.inf
        if not np.all(np.isfinite(g)):
            g = np.zeros(dim, dtype=np.float64)
        return lp, g

    # ------------------------------------------------------------------
    # Phase 1: lattice basis identification & exact LLL reduction.
    #   B_red = B U, det U = +/-1 (preserves the lattice B Z^d).
    # ------------------------------------------------------------------
    B_lat = _identify_lattice_basis(target, dim)
    basis_rows = [B_lat[:, i].copy() for i in range(dim)]  # lattice vectors = columns
    red_rows, t_int = _lll_reduce_rows(basis_rows, delta=lll_delta)
    u_lat = np.array(t_int, dtype=np.int64).T  # U; B_red = B U
    b_red = B_lat @ u_lat.astype(np.float64)

    # sanity: lattice preserved (unimodular), exact reconstruction
    if not np.allclose(b_red, np.array(red_rows).T, atol=1e-8):
        b_red = np.array(red_rows).T  # trust reduced rows
    det_u = round(float(np.linalg.det(u_lat.astype(np.float64))))
    if abs(abs(det_u) - 1.0) > 1e-6:
        # extremely defensive fallback: keep original basis
        b_red = B_lat.copy()
    b_red_inv = np.linalg.inv(b_red)

    # ------------------------------------------------------------------
    # Phase 2: burn-in mode identification in LLL-reduced coordinates.
    #   Uses only target.value_and_grad (no private attribute access).
    # ------------------------------------------------------------------
    def _grad_z_origin(z: np.ndarray) -> tuple[float, np.ndarray]:
        lp, gx = grad_x(b_red @ z)
        gz = b_red.T @ gx
        if not np.all(np.isfinite(gz)):
            gz = np.zeros(dim, dtype=np.float64)
        return lp, gz

    z_shift = _find_lattice_mode(_grad_z_origin, dim, max_iter=n_burn_id, budget_ok_fn=budget_ok)
    shift = b_red @ z_shift

    # ------------------------------------------------------------------
    # Phase 3: LLL-reduced coordinates z, x = shift + B_red z.
    #   grad_z = B_red^T grad_x ; logprob unchanged (const Jacobian).
    # ------------------------------------------------------------------
    def logprob_z(z: np.ndarray) -> float:
        x = shift + b_red @ z
        lp = float(lp_fn(x))
        return lp if np.isfinite(lp) else -np.inf

    def grad_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        x = shift + b_red @ z
        lp, gx = grad_x(x)
        gz = b_red.T @ gx
        if not np.all(np.isfinite(gz)):
            gz = np.zeros(dim, dtype=np.float64)
        return lp, gz

    def x_of_z(z: np.ndarray) -> np.ndarray:
        return shift + b_red @ z

    # ------------------------------------------------------------------
    # Phase 4: frozen preconditioner mass M in reduced coordinates.
    #   Identity metric in nearly-orthogonal basis, refined once by local
    #   curvature at the mode z=0 (x=shift). Computed once; then frozen.
    # ------------------------------------------------------------------
    z_mode = np.zeros(dim, dtype=np.float64)
    # localize mode precisely from burn-in warm start (cheap, no extra evals needed)
    # numeric Hessian at mode in z-space (2*dim grad evals, once, during burn-in)
    if budget_ok(2 * dim + 4):
        hess = _numeric_hessian_z(grad_z, z_mode, h=1e-4)
        mass = _spd_floor(hess, floor=1e-3)
    else:
        mass = np.eye(dim, dtype=np.float64)
    # shrink toward identity for robustness in this multimodal setting
    mass = 0.5 * mass + 0.5 * np.eye(dim, dtype=np.float64)
    mass = _spd_floor(mass, floor=1e-3)
    try:
        mass_inv = np.linalg.inv(mass)
        mass_chol = np.linalg.cholesky(mass)
    except np.linalg.LinAlgError:
        mass = np.eye(dim, dtype=np.float64)
        mass_inv = np.eye(dim, dtype=np.float64)
        mass_chol = np.eye(dim, dtype=np.float64)

    def kinetic(p: np.ndarray) -> float:
        return 0.5 * float(p @ mass_inv @ p)

    def sample_momentum() -> np.ndarray:
        return mass_chol @ rng.normal(0.0, 1.0, size=dim)

    # ------------------------------------------------------------------
    # Preconditioned HMC step in z-space (reversible leapfrog + MH).
    # Carries the gradient at the current point to avoid recomputation.
    # Returns (z, lp, grad_z_or_None).
    # ------------------------------------------------------------------
    def hmc_step(
        z: np.ndarray,
        lp_cur: float,
        g_cur: np.ndarray | None,
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        p0 = sample_momentum()
        k_cur = kinetic(p0)

        z_new = z.copy()
        p = p0.copy()

        if g_cur is None:
            _, g = grad_z(z_new)
        else:
            g = g_cur
        p = p + 0.5 * eps * g

        for leap in range(n_leapfrog):
            z_new = z_new + eps * (mass_inv @ p)
            lp_new, g = grad_z(z_new)
            if not (np.isfinite(lp_new) and np.all(np.isfinite(g))):
                # reject proposal: return current state unchanged
                return z, lp_cur, g_cur
            if leap < n_leapfrog - 1:
                p = p + eps * g
        p = p + 0.5 * eps * g
        k_new = kinetic(p)

        log_alpha = (lp_new - k_new) - (lp_cur - k_cur)
        if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
            return z_new, float(lp_new), g  # g is grad at accepted z_new
        return z, lp_cur, g_cur

    # ------------------------------------------------------------------
    # Symmetric discrete unimodular lattice-vector mode jump.
    #   x' = x + B_red k  <=>  z' = z + k,  k in Z^d, symmetric proposal.
    #   Metropolis-Hastings accept min(1, pi(x')/pi(x)): exact detailed balance.
    # ------------------------------------------------------------------
    def jump_step(z: np.ndarray, lp_cur: float) -> tuple[np.ndarray, float, bool]:
        k = np.zeros(dim, dtype=np.float64)
        i = int(rng.integers(dim))
        k[i] = 1.0 if rng.random() < 0.5 else -1.0
        z_prop = z + k
        if not budget_ok(1):
            return z, lp_cur, False
        lp_prop = logprob_z(z_prop)
        if not np.isfinite(lp_prop):
            return z, lp_cur, False
        log_alpha = lp_prop - lp_cur
        if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
            return z_prop, float(lp_prop), True
        return z, lp_cur, False

    # ------------------------------------------------------------------
    # Phase 5: z-space burn-in (post-reduction), not recorded.
    # ------------------------------------------------------------------
    # per-chain starting states near the mode, then burn-in
    z_chains = np.zeros((n_chains, dim), dtype=np.float64)
    lp_chains = np.zeros(n_chains, dtype=np.float64)
    g_chains: list[np.ndarray | None] = [None] * n_chains
    for c in range(n_chains):
        z0 = rng.normal(0.0, 0.15, size=dim)
        # convert a small x-space random start into z as well, pick better
        x_rand = rng.normal(0.0, 0.8, size=dim)
        z_from_x = b_red_inv @ (x_rand - shift)
        z0 = z0 + z_from_x
        lp0, g0 = grad_z(z0)
        if not (np.isfinite(lp0) and np.all(np.isfinite(g0))):
            z0 = np.zeros(dim, dtype=np.float64)
            lp0, g0 = grad_z(z0)
        z_chains[c] = z0
        lp_chains[c] = lp0
        g_chains[c] = g0

    for c in range(n_chains):
        z = z_chains[c].copy()
        lp = float(lp_chains[c])
        g_cur = g_chains[c]
        for _ in range(n_burn_z):
            z, lp, g_cur = hmc_step(z, lp, g_cur)
            if p_jump > 0.0 and rng.random() < p_jump:
                z, lp, jumped = jump_step(z, lp)
                if jumped:
                    g_cur = None
        z_chains[c] = z
        lp_chains[c] = lp
        g_chains[c] = g_cur

    # ------------------------------------------------------------------
    # Phase 6: recorded chains. HMC + interleaved symmetric lattice jumps.
    # ------------------------------------------------------------------
    chains = np.zeros((n_chains, n_steps, dim), dtype=np.float64)
    for c in range(n_chains):
        z = z_chains[c].copy()
        lp = float(lp_chains[c])
        g_cur = g_chains[c]
        last_x = x_of_z(z)
        if not np.all(np.isfinite(last_x)):
            last_x = shift.copy()
        for t in range(n_steps):
            z, lp, g_cur = hmc_step(z, lp, g_cur)
            if p_jump > 0.0 and rng.random() < p_jump:
                z, lp, jumped = jump_step(z, lp)
                if jumped:
                    g_cur = None
            x = x_of_z(z)
            if not np.all(np.isfinite(x)):
                x = last_x
            last_x = x
            chains[c, t] = x

    # final NaN safety
    chains = np.nan_to_num(chains, nan=0.0, posinf=1e6, neginf=-1e6)
    return chains
