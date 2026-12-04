# Project 85: Fleming-Viot (`fleming_viot.py`)

## Objective
Minimize `-mean(mode_tvd + 0.5 * swd)` on brutally separated multimodal targets under a matched gradient budget.

## Files
- **Mutable**: `fleming_viot.py` (`run_fleming_viot`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(mode_tvd + 0.5 * swd)`
- **Hard Gate**: Bounded mode-weight recovery & SWD, finite normalized weights, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Parallel MALA chains initialized from a broad prior (`log_w = 0`).
- **Directions**: Fleming-Viot branching/killing particle system across soft-constrained regions, quasi-stationary distribution (QSD) resampling, or annealed Fleming-Viot with exact importance weights.
