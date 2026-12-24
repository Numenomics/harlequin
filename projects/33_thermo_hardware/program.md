# Project 33: Thermodynamic / Analog Hardware Sampling (`thermo_sampler.py`)

## Objective
Minimize SWD and marginal variance error (`-mean(swd + 0.5 * var_err)`) when sampling strictly through an immutable 6-bit quantized, 5%-mismatched analog hardware simulator.

## Files
- **Mutable**: `thermo_sampler.py` (`run_thermo_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * var_err)`
- **Hard Gate**: Must call `hardware.analog_grad` (`call_count > 0`, `<= 15,000`), T3 bounded stability (`max_abs <= 1e4`), zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Uncalibrated overdamped Langevin dynamics (ULA) with fixed step size.
- **Ideas**: Online gain/offset mismatch estimation & calibration, dithered / error-feedback quantization, or underdamped Langevin with adaptive temperature compensation.
