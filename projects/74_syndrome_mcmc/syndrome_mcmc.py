"""Syndrome-Decoded Combinatorial Jumps + Locally-Balanced MCMC for binary targets.

The sampler operates strictly on valid binary states ``x in {0, 1}^D`` and
evaluates the counted target oracle at every Metropolis-Hastings transition:

1. *Binary warm-up & parity-check discovery.*  Parallel chains run locally-
   balanced multi-bit DMALA moves during burn-in (all queries strictly in
   ``{0, 1}^D``), tuning the DMALA step penalty ``tau`` before freezing it.
   From the warm-up binary states, strongly correlated spin pairs define a
   binary parity-check matrix ``H in GF(2)^{K x D}``.  Exact GF(2) Gauss-Jordan
   elimination computes the nullspace ``ker(H)`` of syndrome-preserving
   multi-bit codewords ``c`` satisfying ``H c = 0 (mod 2)``.

2. *Frozen-kernel sampling.*  Each recorded transition applies a fixed
   random-scan mixture of two exact discrete Metropolis-Hastings kernels that
   share the cached ``(log_prob, grad)`` state (1 oracle call per chain step):
     (a) *Locally-balanced syndrome codeword jump*: selects a multi-bit
         codeword ``c in C`` (from ``ker(H)`` plus the global spin flip) using
         the first-order locally-balanced score ``0.5 * sum_{i: c_i=1} (1-2x_i) g_i(x)``,
         proposes ``y = x XOR c``, and MH-corrects against ``target.value_and_grad(y)``.
     (b) *Multi-bit locally-balanced DMALA*: flips each bit independently with
         probability ``sigmoid(0.5 * (1-2x_i) g_i(x) - tau)`` and MH-corrects
         against ``target.value_and_grad(y)``, ensuring irreducibility across
         all ``2^D`` states and exact Tier-2 detailed balance on arbitrary
         (including higher-order parity) binary targets.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _gf2_nullspace(H: np.ndarray) -> np.ndarray:
    """Compute a basis for ker(H) over GF(2) via Gauss-Jordan elimination."""
    m, d = H.shape
    if m == 0:
        return np.eye(d, dtype=np.int8)
    A = (H.copy() & 1).astype(np.int8)
    pivots: list[int] = []
    row = 0
    for col in range(d):
        pivot = -1
        for r in range(row, m):
            if A[r, col] == 1:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != row:
            A[[row, pivot]] = A[[pivot, row]]
        for r in range(m):
            if r != row and A[r, col] == 1:
                A[r] ^= A[row]
        pivots.append(col)
        row += 1
        if row == m:
            break

    pivot_set = set(pivots)
    free_cols = [c for c in range(d) if c not in pivot_set]
    basis = []
    for fc in free_cols:
        vec = np.zeros(d, dtype=np.int8)
        vec[fc] = 1
        for r, pc in enumerate(pivots):
            if A[r, fc] == 1:
                vec[pc] = 1
        basis.append(vec)
    if not basis:
        return np.zeros((0, d), dtype=np.int8)
    return np.asarray(basis, dtype=np.int8)


def _discover_codebook(warmup_states: np.ndarray, max_checks: int | None = None) -> np.ndarray:
    """Learn parity checks H from binary warm-up states and build a codeword codebook."""
    _, dim = warmup_states.shape
    s = 2.0 * warmup_states - 1.0
    corr = np.abs((s.T @ s) / max(len(s), 1))
    np.fill_diagonal(corr, 0.0)

    # Greedily form disjoint strong-correlation parity checks h_k = e_i XOR e_j.
    if max_checks is None:
        max_checks = max(1, dim // 2)
    flat_order = np.argsort(-corr, axis=None)
    used: set[int] = set()
    checks: list[np.ndarray] = []
    for flat in flat_order:
        i, j = (int(a) for a in np.unravel_index(flat, corr.shape))
        if i >= j or i in used or j in used:
            continue
        if corr[i, j] < 0.20 and len(checks) >= 1:
            break
        row = np.zeros(dim, dtype=np.int8)
        row[i] = 1
        row[j] = 1
        checks.append(row)
        used.update((i, j))
        if len(checks) >= max_checks:
            break

    H = np.asarray(checks, dtype=np.int8) if checks else np.zeros((0, dim), dtype=np.int8)
    basis = _gf2_nullspace(H)

    # Build a fixed codebook of multi-bit codewords from ker(H):
    # - basis vectors (each preserves all learned parity checks)
    # - pairwise XORs of basis vectors (larger multi-bit syndrome-preserving jumps)
    # - global spin flip (all-ones vector)
    codewords_set: dict[bytes, np.ndarray] = {}

    def _add(vec: np.ndarray) -> None:
        v = (vec & 1).astype(np.int8)
        if int(v.sum()) >= 2:
            codewords_set[v.tobytes()] = v

    for b in basis:
        _add(b)
    n_b = len(basis)
    for a in range(n_b):
        for b in range(a + 1, n_b):
            _add(basis[a] ^ basis[b])
    if dim >= 2:
        _add(np.ones(dim, dtype=np.int8))

    # Fallback if dim == 1 or no weight >= 2 codewords exist: single-bit flips.
    if not codewords_set:
        for i in range(dim):
            v = np.zeros(dim, dtype=np.int8)
            v[i] = 1
            codewords_set[v.tobytes()] = v

    return np.asarray(list(codewords_set.values()), dtype=np.float64)


def _eval_batch_val_grad(target, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate target.value_and_grad for each binary row of X."""
    n = X.shape[0]
    lps = np.empty(n, dtype=np.float64)
    grads = np.empty_like(X, dtype=np.float64)
    for i in range(n):
        lp, g = target.value_and_grad(X[i])
        lps[i] = float(lp)
        grads[i] = np.asarray(g, dtype=np.float64).ravel()
    return lps, grads


def _dmala_step(
    target,
    rng: np.random.Generator,
    x: np.ndarray,
    lp: np.ndarray,
    grad: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One exact locally-balanced multi-bit DMALA MH transition (1 oracle call/chain)."""
    delta_x = (1.0 - 2.0 * x) * grad
    p_fwd = np.clip(_sigmoid(0.5 * delta_x - tau), 1e-12, 1.0 - 1e-12)
    flip = rng.random(x.shape) < p_fwd
    y = np.where(flip, 1.0 - x, x)

    lp_y, grad_y = _eval_batch_val_grad(target, y)
    delta_y = (1.0 - 2.0 * y) * grad_y
    p_rev = np.clip(_sigmoid(0.5 * delta_y - tau), 1e-12, 1.0 - 1e-12)

    log_q_fwd = np.sum(np.where(flip, np.log(p_fwd), np.log1p(-p_fwd)), axis=1)
    log_q_rev = np.sum(np.where(flip, np.log(p_rev), np.log1p(-p_rev)), axis=1)
    log_alpha = (lp_y - lp) + (log_q_rev - log_q_fwd)

    u = np.log(np.maximum(rng.random(x.shape[0]), 1e-300))
    acc = np.isfinite(log_alpha) & (u < log_alpha)
    x_new = np.where(acc[:, None], y, x)
    lp_new = np.where(acc, lp_y, lp)
    grad_new = np.where(acc[:, None], grad_y, grad)
    return x_new, lp_new, grad_new, float(np.mean(acc))


def _codeword_jump_step(
    target,
    rng: np.random.Generator,
    x: np.ndarray,
    lp: np.ndarray,
    grad: np.ndarray,
    codebook: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One exact locally-balanced syndrome codeword jump (1 oracle call/chain)."""
    n_chains = x.shape[0]
    # First-order locally-balanced score for each codeword c in codebook.
    delta_x = (1.0 - 2.0 * x) * grad
    weights = np.sum(codebook, axis=1)
    logits_fwd = 0.5 * (delta_x @ codebook.T) - 0.10 * weights[None, :]
    logits_fwd -= np.max(logits_fwd, axis=1, keepdims=True)
    probs_fwd = np.exp(logits_fwd)
    probs_fwd /= np.sum(probs_fwd, axis=1, keepdims=True)

    cdf = np.cumsum(probs_fwd, axis=1)
    u_pick = rng.random((n_chains, 1))
    pick = np.minimum(np.sum(cdf < u_pick, axis=1), codebook.shape[0] - 1)

    chosen = codebook[pick]
    y = np.abs(x - chosen)  # XOR on {0.0, 1.0}

    lp_y, grad_y = _eval_batch_val_grad(target, y)
    delta_y = (1.0 - 2.0 * y) * grad_y
    logits_rev = 0.5 * (delta_y @ codebook.T) - 0.10 * weights[None, :]
    logits_rev -= np.max(logits_rev, axis=1, keepdims=True)
    probs_rev = np.exp(logits_rev)
    probs_rev /= np.sum(probs_rev, axis=1, keepdims=True)

    row_idx = np.arange(n_chains)
    q_fwd = np.maximum(probs_fwd[row_idx, pick], 1e-300)
    q_rev = np.maximum(probs_rev[row_idx, pick], 1e-300)
    log_alpha = (lp_y - lp) + (np.log(q_rev) - np.log(q_fwd))

    u = np.log(np.maximum(rng.random(n_chains), 1e-300))
    acc = np.isfinite(log_alpha) & (u < log_alpha)
    x_new = np.where(acc[:, None], y, x)
    lp_new = np.where(acc, lp_y, lp)
    grad_new = np.where(acc[:, None], grad_y, grad)
    return x_new, lp_new, grad_new


def sample_syndrome_mcmc(
    target,
    seed: int = 0,
    n_chains: int = 16,
    n_steps: int = 2950,
    n_burn: int = 120,
    codeword_prob: float = 0.65,
) -> np.ndarray:
    """Run exact syndrome-decoded combinatorial + DMALA MCMC; return (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    max_evals = getattr(target, "max_evals", 50_000) or 50_000

    # Fit chain count and step budget comfortably inside max_evals.
    # Each step costs exactly n_chains oracle calls (+ n_chains for init).
    total_steps_cap = max((max_evals - 2 * n_chains) // n_chains, 20)
    n_burn = min(n_burn, max(10, total_steps_cap // 8))
    n_steps = min(n_steps, max(10, total_steps_cap - n_burn))

    x = rng.integers(0, 2, size=(n_chains, dim)).astype(np.float64)
    lp, grad = _eval_batch_val_grad(target, x)

    # Phase 1: Binary DMALA warm-up to tune tau and collect states for parity discovery.
    tau = 1.2
    warmup_buf: list[np.ndarray] = []
    for t in range(n_burn):
        x, lp, grad, acc_rate = _dmala_step(target, rng, x, lp, grad, tau)
        # Adapt tau during first 75% of burn-in toward ~0.55 acceptance, then freeze.
        if t < (3 * n_burn) // 4:
            if acc_rate < 0.45:
                tau = min(tau + 0.08, 4.0)
            elif acc_rate > 0.65:
                tau = max(tau - 0.08, 0.25)
        if t >= n_burn // 3:
            warmup_buf.append(x.copy())

    warmup_states = np.vstack(warmup_buf) if warmup_buf else x.copy()
    codebook = _discover_codebook(warmup_states)

    # Phase 2: Frozen-kernel exact discrete MCMC (1 oracle call per chain per step).
    chains = np.empty((n_chains, n_steps, dim), dtype=np.float64)
    for t in range(n_steps):
        if rng.random() < codeword_prob:
            x, lp, grad = _codeword_jump_step(target, rng, x, lp, grad, codebook)
        else:
            x, lp, grad, _ = _dmala_step(target, rng, x, lp, grad, tau)
        chains[:, t] = x

    return chains
