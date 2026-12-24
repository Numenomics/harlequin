# 97: Perturb-and-MAP Importance Sampling (`perturb_map.py`)

You are researching **Perturb-and-MAP Importance Sampling** — randomized prior / linear-perturbation optimization `x*(eta) = argmax_x [log p(x) + eta^T x]` paired with exact implicit-differentiation Jacobian determinants `log |det(-H(x*))|` for normalized `log_q` on skewed and hierarchical targets.

## Setup
- **Representation**: Tractable Density (`harness_tractable_density.py` / `T2`)
- **Mutable file**: `perturb_map.py` (`fit_and_sample_perturb_map`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `skew_hier_4d`, `funnel_4d`
  - Held-out: `skew_hier_6d`, `funnel_6d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**:
  - Exact normalized `log_q` / IS unbiasedness (`log_Z` error `<= 2.5`), bounded SWD & moment error
  - Zero NaNs/Infs, `wall <= 10s`
- **Baseline**: Isotropic Gaussian Perturb-and-MAP around MAP.

## Research Directions
- Full-covariance / anisotropic Perturb-and-MAP with exact implicit-diff Jacobian or triangular/radial flow transport.
- Adaptive perturbation noise covariance matched to the local posterior Hessian.
