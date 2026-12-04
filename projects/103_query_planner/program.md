# 103: Query-Driven Lazy Inference (SQL Query Optimizer for Bayes)

You are researching **Query-Driven Lazy Inference** — given a high-dimensional posterior `p(theta)` (50D–100D) and a specific downstream query functional `g(theta)` (linear contrast `a^T theta`, tail indicator `1{a^T theta > c}`, or quadratic risk `(a^T theta)^2`), inspect `g` / `grad g` and estimate `E_p[g(theta)]` with minimal MSE per target evaluation.

## Setup
- **Representation**: Weighted Particles / Functional Estimation (`T0` unbiasedness)
- **Mutable file**: `query_planner.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets & Queries**:
  - Held-in: `gauss50_linear`, `gauss50_tail`, `student60_quad`
  - Held-out: `gauss100_tail`, `hier50_quad`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(log10(mse + 1e-12))` across held-in and held-out query suites.
- **Hard Gate**:
  - Strict unbiasedness (`gate_t0_finite_unbiased`, `tol_sigma=3.5` across 10 replicates per query)
  - Finite estimates, budget cap respected (`<= 5,000` evals per query), wall-clock time `< 20.0s`
- **Baseline**: Query-blind Laplace-diagonal Gaussian Importance Sampling targeting `p(theta)` directly.

## Research Directions
- **Query-tilted importance sampling**: Exponentially tilt or shift the proposal along `grad g` / the contrast direction `a` (for tail indicators, center the proposal near the boundary `a^T theta = c`) with exact de-tilting weights `p(theta) / q_tilted(theta)` for zero bias.
- **Zero-variance / Stein control variates**: Use `grad log p(theta)` (available via `value_and_grad`) to construct control variates `grad log p . phi + div phi` that dramatically reduce variance on linear and quadratic functionals.
- **Subspace / Rao-Blackwellized projection**: Concentrate adaptive proposal covariance along the query-active subspace while keeping the orthogonal complement well-behaved.
