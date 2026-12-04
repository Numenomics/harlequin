# 09: Involutive MCMC & Mode Teleportation

You are researching **Involutive MCMC** (Neklyudov et al. 2020) and learned/analytical mode-teleporting involutions for separated multimodal posteriors.

## Setup
- **Representation**: MCMC Stream (`harness.py` / `T2`)
- **Mutable file**: `involution.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gmm_4mode_10d`
  - Held-out: `gmm_8mode_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd`
- **Hard Gate**:
  - Numerical involution check (`||T(T(z)) - z|| < 1e-10`) on `involution_map`
  - Exact MH detailed balance (`gate_asymptotic_exact`), zero NaNs, wall-clock `< 20.0s`
- **Baseline**: Standard HMC + isotropic random-walk mixture.

## Research Directions
- Design mode-jumping involutions (e.g., reflection/translation across estimated mode pairs or flow-warped involutions) with exact Jacobian correction `|det dT/dz|`.
- Combine local HMC exploration with high-acceptance involutive teleportation proposals.
