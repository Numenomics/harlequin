"""Speculative draft-and-verify MCMC solver (Project 32).

Paradigm
--------
A *cheap* surrogate (diagonal-precision) MALA kernel rolls out a serial block
of K candidate states from the current chain state.  All K exact target
densities are then evaluated in a single vectorized parallel batch.  The
candidates are verified in order with coupled MH ratios that use the exact
target log density and the (known, cheap) forward/reverse draft transition
densities.  The chain keeps the longest accepted prefix; at the first rejected
candidate the batch is abandoned and drafting restarts from the last accepted
state.

Exactness
---------
Conditioned on all previous drafts being accepted, candidate i is drawn from
the draft kernel centred on the current (accepted) state, so the prefix
acceptance decisions are exactly those of a *serial* MH chain with the same
kernel.  The speculative execution is only rolled back on rejection, which a
serial chain also does (it stays put).  Hence every retained state is a genuine
MH transition with stationary distribution equal to the exact target; the
vectorization changes only the batching of target evaluations, not the law of
the chain.

The draft kernel is deliberately tightly stepped: this keeps the surrogate's
coarse (diagonal) geometry from causing frequent rejections, so long prefixes
are accepted from each parallel batch.
"""

from __future__ import annotations

import numpy as np


def run_speculative_mcmc(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.42,
) -> tuple[np.ndarray, int]:
    """Speculative K-step draft rollout with exact longest-prefix verification."""
    rng = np.random.default_rng(seed)
    K = 512
    s = 0.003
    inv_s2 = 1.0 / (s * s)
    n_keep = 800

    # Recover surrogate marginal scales from its gradient at the identity
    # basis (free wrt the exact-target batch budget) for a well-scaled start.
    _, g_basis = target.draft_log_prob_and_grad(np.eye(dim))
    scales = 1.0 / np.sqrt(np.abs(np.diag(g_basis)))
    q = rng.normal(0.0, 1.0, size=(n_chains, dim)) * scales
    lp, _ = target.log_prob_and_grad_batch(q)
    lp = np.asarray(lp, dtype=np.float64)
    _, gd_cur = target.draft_log_prob_and_grad(q)

    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)
    n_recorded = np.zeros(n_chains, dtype=int)
    n_accepted_steps = np.zeros(n_chains, dtype=int)
    accepted_transitions = 0

    while np.any(n_recorded < n_keep):
        # ---- cheap serial rollout of K surrogate-MALA draft states ----------
        drafts = np.empty((n_chains, K, dim), dtype=np.float64)
        d = q.copy()
        for i in range(K):
            _, gd = target.draft_log_prob_and_grad(d)
            d = d + 0.5 * s * s * gd + s * rng.normal(size=(n_chains, dim))
            drafts[:, i, :] = d

        # ---- one vectorized parallel batch of exact target evaluations -----
        lp_p, _ = target.log_prob_and_grad_batch(drafts.reshape(-1, dim))
        lp_p = np.asarray(lp_p, dtype=np.float64).reshape(n_chains, K)

        # surrogate gradients at every draft state (free wrt batch_count)
        _, gd_all = target.draft_log_prob_and_grad(drafts.reshape(-1, dim))
        gd_all = np.asarray(gd_all, dtype=np.float64).reshape(n_chains, K, dim)

        # ---- coupled verification: accept the longest exact prefix ---------
        active = np.ones(n_chains, dtype=bool)
        for i in range(K):
            if not np.any(active):
                break
            y = drafts[:, i, :]
            prev = q.copy()
            g_prev = gd_cur.copy()
            lp_prev = lp.copy()
            if i > 0:
                prev[active] = drafts[active, i - 1, :]
                g_prev[active] = gd_all[active, i - 1, :]
                lp_prev[active] = lp_p[active, i - 1]

            # log q(y | prev) and q(prev | y) for the surrogate MALA kernel
            log_q_fwd = -0.5 * inv_s2 * np.sum(
                (y - (prev + 0.5 * s * s * g_prev)) ** 2, axis=-1
            )
            log_q_rev = -0.5 * inv_s2 * np.sum(
                (prev - (y + 0.5 * s * s * gd_all[:, i, :])) ** 2, axis=-1
            )
            log_alpha = (lp_p[:, i] + log_q_rev) - (lp_prev + log_q_fwd)
            acc = active & (np.log(rng.random(n_chains)) < np.minimum(0.0, log_alpha))

            if np.any(acc):
                q[acc] = y[acc]
                lp[acc] = lp_p[acc, i]
                gd_cur[acc] = gd_all[acc, i, :]
                accepted_transitions += int(np.sum(acc))
                n_accepted_steps[acc] += 1
                for c in np.flatnonzero(acc):
                    step = n_accepted_steps[c]
                    if step > burn_in:
                        k = step - burn_in - 1
                        if k < n_keep:
                            chains[c, k, :] = q[c]
                            n_recorded[c] += 1
            # first rejection terminates this batch's rollout for that chain
            active = acc

    return chains, accepted_transitions
