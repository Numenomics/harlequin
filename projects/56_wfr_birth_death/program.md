# 56: Wasserstein–Fisher–Rao (WFR) Birth–Death Particle Flows

You are researching **Wasserstein–Fisher–Rao (WFR) Birth–Death Particle Flows** on separated multimodal mixtures and non-Gaussian targets.

## Setup
- **Representation**: MCMC Stream / Particle Flow (`harness_mcmc_stream.py` / `T3`)
- **Mutable file**: `wfr_flow.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gmm_4mode_10d`, `rosenbrock_10d`
  - Held-out: `gmm_8mode_20d`, `student_t_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `-(mean(swd) + mean(mode_tvd_or_var_err))`
- **Hard Gate**:
  - Strictly `64` particles (`(64, dim)`)
  - `<= 500` gradient steps (`<= 32,000` per-particle gradient evaluations via `CountedTarget`)
  - Zero NaNs/Infs, no single-mode collapse on multimodal GMM targets (`>= 2` distinct modes populated)
  - Wall-clock time `< 20.0s`
- **Baseline**: Pure RBF-kernel SVGD (64 particles, 500 gradient steps, zero birth–death).

## Research Directions
- Augment Wasserstein (SVGD) transport with Fisher–Rao birth–death (or continuous-time weight/teleportation) updates based on local log-density vs. KDE log-density discrepancy `log p(x_i) - log q_KDE(x_i)`.
- Balance birth–death rates with annealed bandwidths or score-matching weights so particles escape isolated low-weight modes and match true mode proportions within 500 steps.
