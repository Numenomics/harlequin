# 91: Active Subspace Importance Sampling (`active_subspace.py`)

You are researching **Active Subspace Importance Sampling** on 50D–100D inverse problems with a low-rank `r = 4` active likelihood subspace and a prior-dominated orthogonal complement.

## Setup
- **Representation**: Tractable Density (`harness_tractable_density.py` / `T2`)
- **Mutable file**: `active_subspace.py` (`fit_and_sample_active_subspace`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `active_inv_50d`, `active_nonlinear_60d`
  - Held-out: `active_inv_80d`, `active_inv_100d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**:
  - Exact full-space normalized `log_q` / IS unbiasedness (zero truncation bias from orthogonal complement)
  - Bounded `log_Z` error (`<= 2.5`), bounded SWD & moment error, zero NaNs, `wall <= 10s`
- **Baseline**: Full-dimensional diagonal Laplace IS.

## Research Directions
- Identify the `r`-dimensional active subspace via randomized SVD / eigendecomposition of the Gauss–Newton or gradient outer-product matrix `E[g g^T]`.
- Construct a full-space proposal `q(x) = q_active(U^T x) * p_prior(U_perp^T x)` (or rotated Laplace / normalizing flow in the `r`-D active subspace + exact prior in the `(d-r)`-D orthogonal complement) so `log_q(x)` is exact and normalized over all `d` dimensions.
