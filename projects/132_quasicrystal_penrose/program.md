# Project 132: Cut-and-Project Quasicrystal Phason Integrators (`quasicrystal_integrator.py`)

## Objective
Maximize `-(abs(log_z_err) + mean_rmse + var_rmse + 0.2 * abs(quad_err))` on sheared anharmonic, tilted double-shoulder, and correlated quartic posteriors under a strict `<= 512` evaluation budget (`T2`, Functional).

## Files
- **Mutable**: `quasicrystal_integrator.py` (`estimate_quasicrystal_functionals`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-(|log_Z_hat - log_Z_true| + RMSE(mean) + RMSE(var) + 0.2 * |E[q]_hat - E[q]_true|)`
- **Hard Gate**: `<= 512` target calls, finite `log_z`, `mean`, `var`, `quad_expect`, strictly positive variances (`var > 0`), total error `<= 5.0`, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Diagonal Laplace proposal around MAP + plain i.i.d. Monte Carlo importance sampling (`512` calls total).
- **Ideas**: Full-Hessian preconditioning chart via $D$ gradient-difference probes, De Bruijn $2D$-superspace Cut-and-Project aperiodic quasicrystal ($\mathbb{R}^{2D} = E_\parallel \oplus E_\perp$ rotated at golden slope $\tan\vartheta = \phi^{-1}$ with random phason shift $\delta \in [0,1)^{2D}$ and perp-space acceptance window), and zero-extra-call first/second-order Stein control variates $\partial_d \log p(\theta)$ and $1 + (\theta_d - \mu_d)\partial_d \log p(\theta)$.
