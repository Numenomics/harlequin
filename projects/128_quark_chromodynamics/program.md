# Project 128: SU(3) Quark Color-Confinement & Spin-Exchange Samplers (`quark_qcd_sampler.py`)

## Objective
Maximize `ess_per_1k - 1.5 * swd` on multiscale curved-funnel, twisted-valley, and pinched-hourglass posteriors while preserving exact marginal invariance (`T2`).

## Files
- **Mutable**: `quark_qcd_sampler.py` (`run_quark_qcd_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_per_1k - 1.5 * swd`
- **Hard Gate**: Bounded SWD (`<= 4.5`) and moment error (`<= 4.5`), `C >= 6` chains, zero NaNs, `<= 45,000` target evaluations per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Independent multi-chain isotropic leapfrog HMC.
- **Ideas**: Group chains into SU(3) Red-Green-Blue baryon triplets $(\theta_R, \theta_G, \theta_B)$ with spin helicity $s_c \in \{-1, +1\}$; update one color charge at a time using a complementary-diquark asymptotic-freedom scale + rank-1 Cornell flux-tube mass matrix $\Sigma_{\text{QCD}}(\theta_{c'}, \theta_{c''})$ and involutive diquark-midpoint color-reflection slingshots $\theta_c' = \theta_{c'} + \theta_{c''} - \theta_c$.
