# Project 26: Function-Space MCMC (`func_sampler.py`)

## Objective
Maximize fine-resolution (`d = 256`) effective sample size per evaluation and posterior accuracy on 1D spatial Gaussian-prior inverse problems while maintaining resolution independence against `d = 32`.

## Files
- **Mutable**: `func_sampler.py` (`run_pcn`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_fine_per_1k - 0.5 * swd_fine`
- **Hard Gate**: Exact detailed balance (`swd_fine <= 1.5`), resolution independence (`ess(d=256) >= 0.5 * ess(d=32)`), zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: Preconditioned Crank-Nicolson (pCN).
- **Ideas**: Dimension-independent likelihood-informed (DILI) pCN, infinite-dimensional MALA (inf-MALA), or Karhunen-Loève subspace-preconditioned pCN.
