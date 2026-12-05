"""Speculative Binary Lookahead Tree-MH MCMC solver (Project 32).

Implements exact Speculative Tree Metropolis-Hastings (Byrd et al. 2010;
Strid 2010) using the cheap diagonal surrogate draft kernel:

1. From each chain's current state x_0, drafts a full binary decision tree of
   depth D (2^D - 1 candidate proposals per chain) using preconditioned
   surrogate MALA. Each tree node branches into its accept child (proposal y)
   and reject child (repeated current state x).
2. Evaluates the exact target log-density at all n_chains * (2^D - 1) tree
   proposals in a SINGLE parallel call to target.log_prob_and_grad_batch.
3. Traverses the exact serial MH decision path from root to leaf of depth D,
   computing exact MH ratios with the target log-density and forward/reverse
   surrogate MALA transition densities, recording EVERY post-MH state
   (including repeated states on rejection, avoiding the jump-chain bug).

Every batch advances every chain by exactly D serial MH steps with the exact
same joint distribution as serial Metropolis-Hastings targeting pi(x).
"""

from __future__ import annotations

import numpy as np


def run_speculative_mcmc(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 640,
    burn_in: int = 160,
    depth: int = 8,
    step_size: float = 0.75,
) -> tuple[np.ndarray, int]:
    """Speculative binary lookahead tree-MH with exact serial-path verification."""
    rng = np.random.default_rng(seed)
    n_nodes = (1 << depth) - 1  # 2^D - 1 internal nodes / proposals per chain
    n_total_steps = burn_in + n_steps
    n_batches = (n_total_steps + depth - 1) // depth

    # Recover diagonal surrogate marginal scales (free wrt exact batch_count)
    _, g_basis = target.draft_log_prob_and_grad(np.eye(dim, dtype=np.float64))
    prec_diag = np.maximum(np.abs(np.diag(g_basis)), 1e-6)
    scales = 1.0 / np.sqrt(prec_diag)  # (D,)
    scales2 = scales * scales
    inv_scales2 = 1.0 / scales2
    s = float(step_size)
    s2 = s * s
    inv_2s2 = 0.5 / s2

    # Initialize chains from surrogate marginal distribution
    q = rng.normal(0.0, 1.0, size=(n_chains, dim)) * scales[None, :]
    lp, _ = target.log_prob_and_grad_batch(q)
    lp = np.asarray(lp, dtype=np.float64)
    _, gd_cur = target.draft_log_prob_and_grad(q)

    chains = np.empty((n_chains, n_steps, dim), dtype=np.float64)
    step_count = 0
    accepted_transitions = 0

    for _ in range(n_batches):
        # ---- Build depth-D binary lookahead tree per chain (cheap surrogate) ----
        # node_state[c, v] is the state at node v (0 <= v < n_nodes)
        # node_prop[c, v] is the candidate proposed from node v
        node_state = np.empty((n_chains, n_nodes, dim), dtype=np.float64)
        node_gd_state = np.empty((n_chains, n_nodes, dim), dtype=np.float64)
        node_prop = np.empty((n_chains, n_nodes, dim), dtype=np.float64)
        node_gd_prop = np.empty((n_chains, n_nodes, dim), dtype=np.float64)

        node_state[:, 0, :] = q
        node_gd_state[:, 0, :] = gd_cur

        # Fill tree level by level (vectorized across chains and nodes in each level)
        for lvl in range(depth):
            start = (1 << lvl) - 1
            end = (1 << (lvl + 1)) - 1
            width = end - start

            st = node_state[:, start:end, :]  # (C, W, D)
            gd = node_gd_state[:, start:end, :]  # (C, W, D)

            # Preconditioned surrogate MALA proposal:
            # y = x + 0.5 * s^2 * (scales^2 * gd) + s * scales * z
            mean_fwd = st + (0.5 * s2) * (gd * scales2[None, None, :])
            noise = rng.normal(size=(n_chains, width, dim))
            prop = mean_fwd + s * (noise * scales[None, None, :])
            node_prop[:, start:end, :] = prop

            _, gd_p = target.draft_log_prob_and_grad(prop.reshape(-1, dim))
            gd_p = np.asarray(gd_p, dtype=np.float64).reshape(n_chains, width, dim)
            node_gd_prop[:, start:end, :] = gd_p

            if lvl + 1 < depth:
                # Populate children for next level:
                # left child (2*v + 1) = accept -> prop; right child (2*v + 2) = reject -> st
                next_start = (1 << (lvl + 1)) - 1
                node_state[:, next_start::2, :][:, :width, :] = prop
                node_gd_state[:, next_start::2, :][:, :width, :] = gd_p
                node_state[:, next_start + 1::2, :][:, :width, :] = st
                node_gd_state[:, next_start + 1::2, :][:, :width, :] = gd

        # ---- Single parallel batch evaluation of all 2^D - 1 proposals ----
        lp_prop, _ = target.log_prob_and_grad_batch(node_prop.reshape(-1, dim))
        lp_prop = np.asarray(lp_prop, dtype=np.float64).reshape(n_chains, n_nodes)

        # ---- Exact serial MH traversal through the binary lookahead tree ----
        node_idx = np.zeros(n_chains, dtype=int)
        chain_arange = np.arange(n_chains)

        for _ in range(depth):
            st = node_state[chain_arange, node_idx, :]
            gd_s = node_gd_state[chain_arange, node_idx, :]
            pr = node_prop[chain_arange, node_idx, :]
            gd_p = node_gd_prop[chain_arange, node_idx, :]
            lp_p = lp_prop[chain_arange, node_idx]

            # Exact forward & reverse preconditioned MALA log-densities
            mean_fwd = st + (0.5 * s2) * (gd_s * scales2[None, :])
            mean_rev = pr + (0.5 * s2) * (gd_p * scales2[None, :])
            log_q_fwd = -inv_2s2 * np.sum(((pr - mean_fwd) ** 2) * inv_scales2[None, :], axis=-1)
            log_q_rev = -inv_2s2 * np.sum(((st - mean_rev) ** 2) * inv_scales2[None, :], axis=-1)

            log_alpha = (lp_p + log_q_rev) - (lp + log_q_fwd)
            acc = np.log(rng.random(n_chains)) < np.minimum(0.0, log_alpha)

            # Update accepted chains; rejected chains stay at q (exact MH)
            q[acc] = pr[acc]
            lp[acc] = lp_p[acc]
            gd_cur[acc] = gd_p[acc]
            accepted_transitions += int(np.sum(acc))

            # Advance tree index: accept -> 2*v + 1, reject -> 2*v + 2
            node_idx = np.where(acc, 2 * node_idx + 1, 2 * node_idx + 2)

            # Record EVERY post-MH state (including repeated states on rejection!)
            step_count += 1
            if step_count > burn_in:
                rec_idx = step_count - burn_in - 1
                if rec_idx < n_steps:
                    chains[:, rec_idx, :] = q

    return chains, accepted_transitions
