# Project 32: Speculative MCMC (`speculative_mcmc.py`)

## Objective
Maximize `accepted_transitions_per_batch - 0.5 * swd` by speculatively drafting multi-step Markov proposals using `target.draft_log_prob_and_grad` and verifying `K` states in parallel via `target.log_prob_and_grad_batch`.

## Files
- **Mutable**: `speculative_mcmc.py` (`run_speculative_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `accepted_transitions_per_batch - 0.5 * swd`
- **Hard Gate**: Exact distributional match to serial target chain (`swd <= 1.5`, `moment_err <= 1.5`), zero NaNs, `<= 2,000` batches, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Serial MALA (`block_size K = 1`, 1 state per chain per batch).
- **Ideas**: Speculative / lookahead tree-MH or multi-step draft chains (`K >= 4`) with exact Gumbel-max / coupled MH verification over `K` parallel batch evaluations.
