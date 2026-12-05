# 32 · Speculative draft-and-verify MCMC

A speculative binary lookahead tree Metropolis-Hastings sampler that drafts a full depth-8 decision tree with a cheap preconditioned surrogate MALA kernel, evaluates all $2^8 - 1 = 255$ candidate states per chain in one parallel batch, and traverses the exact serial MH path including repeated states on rejection.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.164 held-in / 0.203 held-out, baseline $-0.098$ / $-0.154$ |
| Score | Minimum ESS across coordinates per exact-target batch minus $0.5 \times$ SWD, higher is better |

## The idea

Serial Metropolis-Hastings makes one exact target call per Markov step. When exact target evaluations can be vectorized into parallel batches, speculative lookahead trades parallel width for lower batch latency. Prefix-only speculation stops at the first rejection, so at optimal mixing step sizes ($\alpha \approx 0.5$ to $0.6$) it only gains about 2 to 3 steps per batch. Binary lookahead tree-MH (Byrd et al. 2010; Strid 2010) instead pre-drafts both the accept and reject branches up to depth $D$, evaluates all $2^D - 1$ proposals in one batch, and then walks the exact serial MH trajectory through the tree.

`run_speculative_mcmc` in `speculative_mcmc.py` runs 4 chains with `depth = 8`, `step_size = 0.75`, `burn_in = 160`, and `n_steps = 640` (100 tree batches plus 1 initialization batch). It reads the diagonal surrogate precision from `target.draft_log_prob_and_grad(np.eye(dim))` to set per-coordinate scales `scales`, builds the depth-8 binary tree level by level with preconditioned surrogate MALA proposals, evaluates all $4 \times 255 = 1020$ proposals in one call to `target.log_prob_and_grad_batch`, and walks from root to leaf. At every depth step, it computes the exact MH ratio with the target log-density and forward/reverse surrogate MALA transition densities, moves to the accept child ($2v + 1$) or reject child ($2v + 2$), and records the post-MH state (including repeated states on rejection).

## Tricks

- Drafting the full binary tree of accept and reject branches advances every chain by exactly $D = 8$ serial MH steps per parallel batch regardless of rejections, eliminating the prefix truncation penalty at mixing step sizes.
- Preconditioning the surrogate MALA proposal by `scales = 1 / sqrt(diag(draft_prec))` balances step sizes across the 10 target coordinates using only free surrogate calls.
- Recording the post-MH state at every step of the root-to-leaf walk repeats the current state on rejection, fixing the jump-chain bias and preserving the exact stationary distribution $\pi(x)$.
- Level-by-level vectorized tree construction evaluates all surrogate gradients for each tree level in one batched call to `target.draft_log_prob_and_grad`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each depth-8 tree batch produces a sequence of 8 states with the exact same joint distribution as 8 steps of serial Metropolis-Hastings using the preconditioned surrogate MALA proposal, so the stationary distribution is exact $\pi(x)$. |
| Where it can break | The batch width grows as $2^D - 1$, so deep trees become expensive in total evaluations per batch if the parallel hardware cannot absorb $2^D - 1$ points. If the diagonal surrogate poorly approximates a strongly correlated target, acceptance drops and mixing slows, though stationarity stays exact. |
| What the harness checks | No NaNs and shape `(C >= 2, N, dim)`. At most 2000 exact batches per target. SWD $\le 0.5$ and moment error (mean and standard deviation) $\le 0.5$ against 1024 exact reference draws. Wall time $\le 10$ s. |
| Measured | Min-ESS per batch 0.247 held-in and 0.355 held-out (baseline 0.026 and 0.018). SWD 0.166 held-in and 0.305 held-out (baseline 0.248 and 0.345). |

## Good to know

- `harness.py` scores `min_ess(chains) / batch_count - 0.5 * swd` directly from the returned chains and enforces `max_swd = 0.5` and `max_moment_err = 0.5`, preventing small-step chain freezing.
- Each run uses 101 exact batches (102,004 total exact point evaluations across 4 chains) in under 1 second.
- The surrogate is the diagonal of the true precision matrix supplied by `SpeculativeTarget`. A real application must supply its own fast approximate gradient model.
- This is a local MCMC sampler that requires first-order surrogate gradients and zeroth-order batched exact log-densities. It gives no $\log Z$.

## Files

- `speculative_mcmc.py`: the speculative binary lookahead tree-MH sampler (`run_speculative_mcmc`). This is the file the research loop edits.
- `harness.py`: the two 10D targets, diagonal surrogate, batch counter, gates, and `min_ess/batch` score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
