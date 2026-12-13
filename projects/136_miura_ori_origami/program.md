# Project 136: Miura-Ori Rigid Origami Crease-Folding Flows (`miura_ori_origami.py`)

## Objective
Maximize `mean(ess_ratio) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(swd)` on sharp kinked V-chevron, W-accordion pleat, ReLU-cone, and multi-hinge origami posteriors under a gradient-free `<= 1,200` evaluation budget (`T2`, Tractable Density).

## Files
- **Mutable**: `miura_ori_origami.py` (`fit_and_sample_miura_ori`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess / M) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(resampled_swd)`
- **Hard Gate**: Exact normalized `log_q` (`|log_z_hat - true_log_z| <= 2.0`), finite `khat`, `swd <= 2.5`, `moment_err <= 2.5`, `<= 1,200` gradient-free `log_prob` calls, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Full-covariance smooth Gaussian importance proposal fitted from pilot evaluations.
- **Ideas**: Two-stage Miura-Ori piecewise-affine crease bijection combining asymmetric dihedral marginal scale folds ($x_j = c_j + \sigma_{j,+}\max(0, z_j) - \sigma_{j,-}\max(0, -z_j)$) with triangular mountain/valley accordion hinge shears ($\sum_m w_m \max(0, x_j - c_m)$), yielding exact closed-form piecewise-constant Jacobians and sharp crease alignment.
