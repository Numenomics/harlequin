# Project 48: Optimal-Transport Ensemble Fusion (`ot_fusion.py`)

## Objective
Maximize `mean(ess/M) - 0.5 * mean(swd)` when fusing 3 heterogeneous imperfect samplers (Laplace, diagonal VI, short MALA) polished by exact Importance Sampling.

## Files
- **Mutable**: `ot_fusion.py` (`fuse_ensembles`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.5 * mean(swd)`
- **Hard Gate**: Valid normalized importance weights, bounded SWD & moment error (`gate_asymptotic_exact`), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Equal-weight mixture of the 3 ensembles polished by exact IS.
- **Ideas**: Entropic OT / Sinkhorn barycenter transport of ensembles, adaptive mixture weighting (MIS / balance heuristic), or local transport + IS polishing.
