# Project 42: Fractional / Levy MCMC (`levy_sampler.py`)

## Objective
Maximize `min_ess_per_1k - 0.5 * swd` on heavy-tailed (`student_t_10d`) and multimodal (`gmm_4mode_10d`) targets while preserving exact MH detailed balance.

## Files
- **Mutable**: `levy_sampler.py` (`run_levy_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_per_1k - 0.5 * swd`
- **Hard Gate**: Exact MH detailed balance (`gate_asymptotic_exact`: bounded SWD and moment error), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard Gaussian-proposal MALA.
- **Ideas**: Alpha-stable / Student-t heavy-tailed Levy proposals with exact MH ratio, fractional Langevin / Riesz score dynamics, or mixture of local MALA and heavy-tailed Levy jumps.
