# Project 69: Suwa-Todo Continuous (`suwa_todo_cont.py`)

## Objective
Maximize `mean(min_ess_per_1k) - 0.5 * mean(swd) - 0.5 * mean(reject_rate)` on continuous correlated targets while preserving exact continuous global balance.

## Files
- **Mutable**: `suwa_todo_cont.py` (`sample_suwa_todo_cont`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd) - 0.5 * mean(reject_rate)`
- **Hard Gate**: Exact continuous global balance (bounded SWD & moments), zero NaNs, `<= 100,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard reversible Multiple-Try Metropolis (MTM) with `K = 8` candidate proposals per step.
- **Ideas**: Continuous Suwa-Todo / Birkhoff-polytope non-reversible optimal transport transition among `K` candidates, preconditioned directional MTM, or persistent-momentum lifted MTM.
