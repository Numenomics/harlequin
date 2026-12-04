# Project 30: Generative Twisting (`twister.py`)

## Objective
Maximize normalized ESS (`mean(ess/32)`) and minimize SWD vs the exact analytical posterior using strictly `32` particles conditioned on an analytical GMM pretrained diffusion prior.

## Files
- **Mutable**: `twister.py` (`run_twisted_smc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/32) - 0.5 * mean(swd)`
- **Hard Gate**: Strictly `32` particles, normalized finite weights, bounded SWD (`<= 2.0`) and moment error (`<= 2.0`), `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Basic Diffusion Posterior Sampling (DPS) wrapped in 32-particle SMC.
- **Ideas**: Twisted Diffusion Sampler (TDS) with exact Gaussian-approximated twisting potentials `psi_t(x_t)`, Feynman-Kac Radon-Nikodym path weights, or PiGDM / pseudoinverse guidance.
