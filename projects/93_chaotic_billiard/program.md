# 93: Chaotic Billiard Deterministic MCMC (`chaotic_billiard.py`)

You are researching **Zero-PRNG Deterministic Chaotic Heat-Bath / Billiard MCMC** — replacing per-step PRNG calls with deterministic chaotic mixing (e.g., Sinai billiard reflections, Arnold cat-map momentum rotations, or deterministic Nosé–Hoover / chaotic heat-bath thermostats after the initial seed) while preserving exact marginal invariance.

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `chaotic_billiard.py` (`run_chains`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `student_t_10d`
  - Held-out: `ill_cond_gaussian_100d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact marginal invariance (bounded SWD & moment error via `gate_asymptotic_exact` + `gate_tunable_stability`)
  - Zero NaNs/Infs, budget cap respected (`<= 150,000` evals), `wall <= 15s`
- **Baseline**: Standard randomized HMC with Gaussian momentum refreshment.

## Research Directions
- Deterministic chaotic momentum mixing (Arnold cat map / baker's map on auxiliary torus variables + inverse normal CDF, or orthogonal chaotic billiard reflections).
- Measure-preserving deterministic Metropolis–Hastings acceptance via a chaotic quasi-uniform state variable.
