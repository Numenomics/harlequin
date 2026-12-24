# Project 72: LLL Lattice Sampler (`lll_sampler.py`)

## Objective
Maximize `min_ess_wrapped_per_1k - 0.5 * swd_wrapped` on periodic / skewed-lattice multimodal posteriors evaluated on wrapped periodic observables.

## Files
- **Mutable**: `lll_sampler.py` (`sample_lll_lattice`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_wrapped_per_1k - 0.5 * swd_wrapped`
- **Hard Gate**: Exact invariance on periodic/wrapped observables (`T2` bounded SWD & moment error), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard Euclidean HMC in `x`-space.
- **Ideas**: LLL lattice-basis reduction preconditioning, discrete unimodular lattice-vector mode jumps (`x' = x + B k`), or toroidal HMC.
