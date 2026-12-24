# Project 139: Floquet Discrete Time-Crystal Subharmonic Samplers (`floquet_time_crystal.py`)

## Objective
Maximize `ess_per_1k - 1.5 * swd` on rotated multi-frequency anharmonic phonon lattices (condition numbers up to `1,600:1` with cubic-quartic stiffness) while preserving exact invariance (`T2`, MCMC Stream).

## Files
- **Mutable**: `floquet_time_crystal.py` (`run_floquet_time_crystal`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_per_1k - 1.5 * swd`
- **Hard Gate**: Bounded SWD (`<= 4.5`) and moment error (`<= 4.5`), `C >= 6` chains, non-frozen chain variance guard, zero NaNs, `<= 35,000` evaluations per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard isotropic leapfrog HMC (step size capped by fastest optical phonon mode, leaving slow acoustic modes strongly correlated).
- **Ideas**: Calibrate and freeze the crystal phonon eigenbasis $(Q, \hat{\omega})$ via a `< 50`-call warmup probe, then drive stroboscopic symplectic leapfrog cycles tuned to the **Period-2 Discrete Time-Crystal Subharmonic Phase** $\Phi_F = L\epsilon \approx \frac{3\pi}{4}$ ($\cos \Phi_F < 0$), inducing antithetic period-doubled oscillations ($\rho_1 < 0$) and super-efficient `min_ess > C * N` with exact Metropolis-Hastings acceptance.
