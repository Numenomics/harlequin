# 80: Matrix-Controlled Stochastic Localization

You are researching **Matrix-Controlled Stochastic Localization (SL) with Exact Girsanov Reweighting** — adaptively choosing observation covariance `C_t` along multimodal/high-variance directions and attaching exact Girsanov path-space Radon–Nikodym weights for unbiased `log Z` and multimodal recovery.

## Setup
- **Representation**: Weighted Particles (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `matrix_sl.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gmm_4mode_10d`, `rosenbrock_10d`, `eight_schools`
  - Held-out: `gmm_8mode_20d`, `student_t_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(is_ess / M) - 0.2 * mean(swd) - 0.5 * mean(mode_tvd_where_applicable)`
- **Hard Gate**:
  - Unbiased `log_Z` on analytical Gaussian check (`check_unbiased_z`, `tol_sigma=3.5`)
  - Finite weights & draws, normalized weights, `gate_asymptotic_exact`, budget cap respected (`<= 120,000` evals), wall-clock time `< 25.0s`
- **Baseline**: Isotropic annealed importance sampling (AIS) with MH-corrected Langevin transitions and exact Jarzynski/path weights.

## Research Directions
- Formulate Stochastic Localization with a matrix-valued observation schedule `dY_t = C_t^{1/2} X dt + dW_t` where `C_t` is adapted from particle ensemble covariance (`Cov(X | Y_t)`).
- Compute exact Girsanov path-space log-weights (or discrete-time Radon–Nikodym ratios) so `log_Z` remains strictly unbiased.
- Align `C_t` eigenvectors with multimodal separation axes to accelerate mode splitting and minimize mode-weight TVD.
