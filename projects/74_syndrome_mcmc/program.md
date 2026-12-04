# Project 74: Syndrome MCMC (`syndrome_mcmc.py`)

## Objective
Maximize `min_ess_per_eval + 0.2 * mean_hamming_jump - 2.0 * tvd` on correlated binary / parity-constrained Ising models with exact enumerable ground truth.

## Files
- **Mutable**: `syndrome_mcmc.py` (`sample_syndrome_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_per_eval + 0.2 * mean_hamming_jump - 2.0 * tvd`
- **Hard Gate**: Exact discrete detailed balance (bounded TVD on enumerable instance), valid `{0, 1}` states, zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Single-site Gibbs-with-Gradients (GWG).
- **Ideas**: Syndrome-decoding multi-bit block proposals, Hamming-ball locally balanced proposals (DMALA / PAS), or parity-preserving cluster flips.
