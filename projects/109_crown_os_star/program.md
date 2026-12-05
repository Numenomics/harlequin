# 109: CROWN-Accelerated Piecewise-Tilted A* / OS* Sampling (Tier 0 Exact via Verification Bounds)

You are researching **CROWN-Accelerated Piecewise-Tilted OS* Sampling** — bridging neural-network backward linear bound propagation (CROWN) over JAX computation graphs (`jaxpr`) into exact continuous OS* rejection sampling on unbounded $\mathbb{R}^d$.

## Setup
- **Track**: Track M — Verified Exact Sampling (Rollout: Wave 4)
- **Representation**: Exact Sample Stream (`harness_mcmc_stream.py` | `T0` Finite-Sample Unbiased)
- **Mutable file**: `crown_os_star.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets** (decomposed as $\log \tilde{p}(x) = i(x) + o(x)$ with Gaussian base $i(x)$ and global ceiling $M_{\text{global}} \ge \sup o(x)$):
  - Held-in: `bimodal_gmm_8d` (8D multimodal), `logistic_reg_10d` (10D Bayesian logistic), `student_t_reg_12d` (12D heavy-tailed non-log-concave)
  - Held-out: `trimodal_mix_10d` (10D trimodal), `small_tanh_bnn_16d` (16D 1-hidden-layer tanh BNN posterior)

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(log1p(splits_per_draw)) - 0.5 * mean(log1p(proposals_per_draw)) - 0.05 * split_wall_sec`
- **Hard Gate**:
  - Certified upper-bound soundness ($a_k^\top x + c_k \ge o(x)$ on 100% of probed points, zero violations)
  - `gate_t0_finite_unbiased` (`tol_sigma=3.5` across 8 seeds $\times$ 48 exact i.i.d. draws)
  - `swd <= 1.0` against reference draws, zero NaNs, budget cap (`<= 500,000` evals), wall-clock time `<= 60.0s`
- **Baseline**: Naive forward interval-arithmetic (IBP) flat-box OS* with widest-axis midpoint splitting.

## Research Directions
- **Backward CROWN Linear Relaxation**: Propagate certified linear envelopes $o(x) \le a_B^\top x + c_B$ through `jaxpr` primitives (exact VJP for affine ops, midpoint McCormick for bilinear `mul`/`dot_general`, secant/tangent relaxations for convex/concave/S-shaped ops, fused `softplus` for `log1p(exp(z))`).
- **Piecewise-Tilted Gaussian Absorption**: Absorb $a_B^\top x$ directly into the factorized Gaussian base $i(x)$ so box integration and truncated sampling stay $O(d)$ closed-form while relaxation error drops from $O(w)$ to $O(w^2)$.
- **Exact Unbounded Coverage**: Split $\mathbb{R}^d = \Omega_0 \sqcup \Omega_{\text{tail}}$ with $d$ disjoint exterior slabs so draws are 100% Tier 0 exact with zero truncation bias.
- **Monotonic Volume Shrinkage & Gradient-Gap Branching**: Keep $\min(U_{\text{crown}}, U_{\text{parent}}, U_{\text{global}})$ per child box and split along $j^* = \arg\max_j |a_{k,j} - \partial_j o(x)|(u_{k,j} - l_{k,j})$.
