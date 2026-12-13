# Project 142: Bat FM-Chirp Biosonar Glint Tomography (`bat_biosonar.py`)

## Objective
Maximize `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd` on dense-$O(D)$-rotated 8D–10D curved acoustic meniscus shells and multi-glint moth-swarm posteriors under a strict **gradient-free (`allow_grad = False`) `<= 1,000` evaluation fit budget** (`T2`, Tractable Density).

## Files
- **Mutable**: `bat_biosonar.py` (`fit_and_sample_bat_biosonar`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd`
- **Hard Gate**: `allow_grad = False`, `<= 1,000` `log_prob` evaluations during fit, `|log_z_hat - true_log_z| <= 2.0`, finite `pareto_khat`, `swd <= 2.5`, `moment_err <= 2.5`, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Random $D$-dimensional pilot probing + tempered full-covariance Gaussian proposal (collapses in 8D–10D when curved shells and localized glints sit off-origin under dense $O(D)$ rotations).
- **Ideas**: Mimic microbat echolocation: emit broad CF search calls, use $D$-point binaural pinna stencils to steer directional acoustic beams along the arrival wavevector in all $D$ dimensions, fire chirped 1D range profiles for pulse-compressed glint localization and radial curvature extraction, and assemble an exact normalized Acoustic Diffraction-Cone Gaussian Mixture calibrated by AMIS.
