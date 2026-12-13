# Project 129: Special-Relativistic Lorentz-Invariant HMC (`relativistic_hmc.py`)

## Objective
Maximize `ess_per_1k - 1.5 * swd` on stiff quartic/sextic-wall canyons, super-Gaussian funnels, and heavy-tail/stiff-wall hybrid posteriors while preserving exact invariance (`T2`).

## Files
- **Mutable**: `relativistic_hmc.py` (`run_relativistic_hmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_per_1k - 1.5 * swd`
- **Hard Gate**: Bounded SWD (`<= 4.5`) and moment error (`<= 4.5`), `C >= 6` chains, zero NaNs, `<= 40,000` target evaluations per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Newtonian Gaussian-momentum leapfrog HMC (`K(p) = 0.5 ||p||^2`).
- **Ideas**: Einstein-Dirac relativistic kinetic energy $K_{\text{rel}}(p) = m c^2 (\sqrt{1 + p^\top M^{-1} p / (m^2 c^2)} - 1)$ enforcing universal speed limit $\|M^{1/2} \dot{\theta}\| < c$ against explosive quartic/sextic gradient kicks, exact $D$-dimensional Maxwell-Jüttner momentum refreshment via closed-form log-concave Gamma rejection sampling, and warmup diagonal metric $M$ calibration.
