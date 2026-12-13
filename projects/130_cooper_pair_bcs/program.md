# Project 130: Superconducting BCS Cooper-Pair Antipodal Samplers (`cooper_pair_bcs.py`)

## Objective
Maximize `ess_ratio - 0.5 * abs(log_z_hat - true_log_z) - 0.5 * swd - 0.1 * min(khat, 2.0)` on multi-vortex ring, Josephson multi-junction, and Abrikosov hexagonal-lattice posteriors (`T2`).

## Files
- **Mutable**: `cooper_pair_bcs.py` (`run_cooper_pair_bcs`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_ratio - 0.5 * abs(log_z_hat - true_log_z) - 0.5 * swd - 0.1 * min(khat, 2.0)`
- **Hard Gate**: Normalized particle weights, zero NaNs, `|log_z_hat - true_log_z| <= 2.0`, `swd <= 3.0`, `moment_err <= 3.0`, `<= 30,000` target calls, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Unpaired normal-metal Annealed Importance Sampling (AIS) with linear temperature ladder and independent single-particle MALA steps.
- **Ideas**: BCS Cooper-pair singlet condensation $(\theta_{i,+}, \theta_{i,-}) = (\mu_F \pm L_F z_i)$ with opposite-momentum $(\mathbf{k}, -\mathbf{k})$ preconditioned leapfrog rejuvenation, ESS-adaptive critical-temperature annealing schedule (zero extra target calls via cached $\log p$), and Andreev antipodal hole retro-reflection $\theta' = 2\mu_F - \theta$ for barrier-free Josephson mode equilibration.
