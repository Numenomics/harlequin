# 90: Contact Hamiltonian Monte Carlo (`contact_sampler.py`)

You are researching **Contact / Thermostatted Hamiltonian Monte Carlo** — augmenting phase space with a contact variable `s` / Nosé–Hoover–like friction `xi` to explore ill-conditioned and multi-scale hierarchical targets while preserving exact detailed balance (including the contact phase-space volume factor `exp(-int xi dt)` when thermostatted).

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `contact_sampler.py` (`run_chains`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `ill_cond_gaussian_100d`, `eight_schools`
  - Held-out: `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact detailed balance (bounded SWD & moment error via `gate_asymptotic_exact` + `gate_tunable_stability`)
  - Zero NaNs/Infs, budget cap respected (`<= 150,000` evals), `wall <= 15s`
- **Baseline**: Standard velocity-Verlet HMC with full momentum refreshment and warmup diagonal preconditioning.

## Research Directions
- Contact / Nosé–Hoover / conformal symplectic integrators with exact Metropolis–Hastings acceptance including the phase-space compression factor `exp(-int xi dt)`.
- Multi-scale momentum refreshment or partial refreshment + contact friction to accelerate slow modes without hurting fast modes.
