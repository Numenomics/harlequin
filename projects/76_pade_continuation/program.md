# Project 76: Padé Continuation (`pade_continuation.py`)

## Objective
Minimize `-mean(err_logz + err_mean + err_var)` at `beta = 1.0` using **only** high-temperature queries (`beta <= 0.35`).

## Files
- **Mutable**: `pade_continuation.py` (`estimate_pade_continuation`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(err_logz + err_mean + err_var)`
- **Hard Gate**: Strict `beta <= 0.35` query gate (`PhaseViolationError` if exceeded), finite `log_Z`, `mean`, and `var`, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Padé-[1/1] analytic continuation from `beta in [0.05, 0.20, 0.35]` to `beta = 1.0`.
- **Directions**: Borel-Padé resummation, higher-order Padé approximants on cumulants / log-partition derivatives, or conformal mapping in the `beta`-plane before Padé continuation.
