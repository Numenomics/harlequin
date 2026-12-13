# Project 131: Physarum Slime-Mold Vascular Network Transport (`physarum_transport.py`)

## Objective
Maximize `mean(ess_ratio) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(swd)` on thin branched Y-junction, figure-eight loop, rail-web, and double-helix filamentary posteriors under `<= 1,600` target evaluations (`T2`).

## Files
- **Mutable**: `physarum_transport.py` (`fit_and_sample_physarum`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess / M) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(resampled_swd)`
- **Hard Gate**: Exact normalized `log_q` (`|log_z_hat - true_log_z| <= 2.0`), `swd <= 2.0`, `moment_err <= 2.0`, `<= 1,600` target evaluations during fit, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-probe isotropic Gaussian mixture proposal centered on high-density pilot points.
- **Ideas**: Chemotactic spore settlement onto the posterior ridge, $k$-NN protoplasmic mesh with midpoint nutrient sensing, Kirchhoff-Poiseuille pressure-flux shuttle streaming ($dD_{ij}/dt = f(|Q_{ij}|) - \gamma D_{ij}$) to prune cross-void shortcuts and thicken ridge highways, and anisotropic vascular-cylinder Gaussian components aligned with surviving tube tangents $e_{ij} = v_j - v_i$.
