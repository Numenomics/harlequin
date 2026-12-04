# 08: Active Bayesian Quadrature & QMC Integration

You are researching **Active Bayesian Quadrature / Warped QMC** estimators for posterior expectations (`mean`, `var`, `q95`, `log_Z`) under a strict `<= 1,000` target evaluation budget.

## Setup
- **Representation**: Functional (`harness.py` / `T2`)
- **Mutable file**: `quadrature.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `gmm_4mode_10d`
  - Held-out: `student_t_10d`, `gmm_8mode_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(rmse_mean + rmse_var + rmse_q95 + 0.1 * err_logz)`
- **Hard Gate**:
  - Strictly `<= 1,000` target evaluations (`MeteredTarget`)
  - Finite estimates for `mean`, `var`, `q95`, `log_Z`, wall-clock `< 20.0s`
- **Baseline**: Scrambled Sobol QMC importance sampling (512 points).

## Research Directions
- Combine a fast Laplace / adaptive Gaussian or Student-t warp with Sobol QMC points and control variates (e.g., Stein / zero-variance control variates).
- Use sequential active Bayesian quadrature / kernel herding to place points where posterior mass and integrand uncertainty are highest.
