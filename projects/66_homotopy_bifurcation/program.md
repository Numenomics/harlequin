# Project 66: Homotopy Bifurcation (`homotopy_bifurcation.py`)

## Objective
Maximize `mode_recall + 0.5 * mean(ess/M) - 0.2 * mean(swd)` on 4–8 mode landscapes with zero prior knowledge of the mode count.

## Files
- **Mutable**: `homotopy_bifurcation.py` (`fit_homotopy_mixture`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mode_recall + 0.5 * mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Valid normalized mixture `log_q`, zero NaNs, T2 bounded SWD & moment error, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-start Adam optimization + mode deduplication + local diagonal Laplace mixture + exact normalized mixture `log_q`.
- **Ideas**: Temperature-homotopy continuation (annealed bifurcation tracking), Newton/L-BFGS full-covariance Laplace mixture, or Student-t defensive mixture tails.
