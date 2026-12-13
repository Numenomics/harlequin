# Project 135: Holographic AdS/CFT Poincaré Bulk-Boundary Samplers (`holographic_ads_cft.py`)

## Objective
Maximize `mean(ess_ratio) - 0.8 * mean(log_z_rmse) - 0.4 * mean(swd)` across $R = 8$ independent replicates on sharp multiscale UV-boundary multimodal posteriors while maintaining **strict finite-sample unbiasedness** $\mathbb{E}[\hat{Z}] = Z_{\text{true}}$ (`T0`, Weighted Particles).

## Files
- **Mutable**: `holographic_ads_cft.py` (`run_holographic_ads_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess_ratio) - 0.8 * mean(rmse(log_Z_hat - log_Z_true)) - 0.4 * mean(swd)`
- **Hard Gate**: `T0` finite-sample unbiasedness on $Z$ across $R = 8$ independent replicates (`check_unbiased_z(..., tol_sigma=3.5)`), normalized weights, zero NaNs, `swd <= 3.0`, `<= 8,000` target evaluations per replicate, `wall <= 12s`.

## Baseline & Directions
- **Baseline**: Flat Euclidean linear-$\beta$ Annealed Importance Sampling ($\beta_k = k/L$) with fixed step-size MALA transitions.
- **Ideas**: Lift the $D$-dimensional UV boundary target into $(D+1)$-dimensional Anti-de Sitter (AdS) Poincaré half-space $ds^2 = (d\theta^2 + dz^2)/z^2$; slice uniformly in hyperbolic radial proper distance $\rho = \log z$ ($z_k = z_{\text{IR}}(z_{\text{UV}}/z_{\text{IR}})^{k/L}$, gravitational redshift $\beta(z_k) \propto z_k^{-2}$) with deterministic non-adaptive weights so $\mathbb{E}[\hat{Z}] \equiv Z_{\text{true}}$ holds strictly (`T0`); scale symplectic HMC step velocities by the Poincaré inverse metric $\sqrt{g^{\theta\theta}(z_k)} = z_k$ and interleave Ryu-Takayanagi bulk geodesic inversions.
