# 86: Curl-Gauge Liouville Flow Matching

You are researching **Curl-Gauge Liouville Flow Matching (zero-sample trajectory straightening)** — parameterizing a velocity field `v_phi(x, t)` (optionally with a divergence-free curl gauge) that minimizes the Liouville PDE residual without target samples, integrated in strictly `<= 4` Euler/RK steps, and returning an exact normalized `(sample_fn, log_q_fn)` via exact flow divergence (`int div v dt`) for Importance Sampling polishing.

## Setup
- **Representation**: Tractable Density (`harness_tractable_density.py` / `T2`)
- **Mutable file**: `curl_liouville_fm.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `gmm_4mode_10d`, `ill_cond_gaussian_100d`
  - Held-out: `student_t_10d`, `neals_funnel_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(is_ess / M) - 0.2 * mean(swd) - 0.1 * mean(min(k_hat, 2.0))`
- **Hard Gate**:
  - Strictly `<= 4` ODE integration steps
  - Exact normalized `log_q_fn` (self-consistency check), zero NaNs/Infs, `gate_asymptotic_exact`, budget cap respected (`<= 50,000` evals), wall-clock time `< 25.0s`
- **Baseline**: Simple 4-step curl-free diagonal affine velocity flow from `N(0, I)` to a Laplace-approximated target with exact analytical divergence + IS polish.

## Research Directions
- Parameterize `v_phi(x, t) = grad_x psi_phi(x, t) + curl_gauge(x, t)` (e.g., antisymmetric skew-matrix field `J(x, t) grad h(x, t)` whose divergence is zero or analytically tractable) to straighten curved trajectories without changing `div v`.
- Train `phi` solely by minimizing the Liouville PDE residual `|| d/dt log q_t(x) + div(v_phi) + <grad log q_t - grad log pi, v_phi> ||^2` along simulated `N(0, I)` trajectories (zero target samples needed).
- Achieve high IS-ESS and low Pareto `k_hat` in 4 ODE steps.
