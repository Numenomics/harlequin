# 123: GPU-Resident Waste-Free Surrogate-Compiled Delayed-Acceptance SMC (MegaKernel Surrogate-SMC)

You are researching **MegaKernel Surrogate-SMC** — tempered SMC whose inner mutation kernel is compiled entirely onto a stage-frozen surrogate of the log target, so that the exact oracle is evaluated exactly once per particle per temperature rung and every proposal is filtered by an exact Christen–Fox delayed-acceptance correction.

## Setup
- **Track**: Track N — Neural & Surrogate Accelerators
- **Representation**: Weighted Particle Cloud (`harness_weighted_particles.py` | `T2` Asymptotically Exact; $\hat{Z}$ consistent, not finite-sample unbiased, because kernels adapt to the same particles)
- **Mutable file**: `megakernel_smc.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites**:
  - Held-in: `bimodal_gauss_2d` (two well-separated modes), `corr_gauss_6d` (correlated Gaussian linear model) — exact analytical $\log Z$ and exact reference draws
  - Held-out: `student_t_5d` (Student-$t_8$ likelihood under a Gaussian prior, $\log Z$ by 1-D quadrature), `funnel_6d` (Neal funnel as the exact posterior, $Z = 1$; heterogeneous-curvature stress test)

## Metric & Gates
- **Primary Metric** (higher is better): `-|mean logZ - logZ_true| - 0.5 * SWD`
- **Hard Gate** (per target):
  - Surrogate quality: mean gradient $R^2$ above the per-target floor
  - $\hat{Z}$ consistency: $|\overline{\log\hat{Z}} - \log Z_{\text{true}}| \le$ tolerance and the $Z$-space z-score $\le 3$
  - Posterior accuracy: SWD against exact reference draws $\le 20\%$ of the prior-to-posterior SWD
  - Efficiency: surrogate SWD $\le$ exact-SMC SWD at the same number of exact-oracle evaluations
  - $t$-PoE family: the same SWD bar (quadratic-vs-$t$-PoE cloud SWD reported)
  - $K$ rule: on the funnel the oracle-free adaptation reaches $K \le 2$; on the Gaussian it keeps $K > 2$
  - Single chain: on the bimodal target, SMC SWD $\le$ single-chain DA-MCMC SWD on the same posterior and exact budget
- **Baseline**: standard tempered SMC with exact preconditioned-MALA mutation (4 steps/rung) on the same fixed ladder.

## Research Directions
- **Stage-frozen surrogate**: at rung $\beta_t$ fit $\tilde\ell_t$ strictly from the stage $t-1$ cloud $(\theta_i, \ell_i, \nabla\ell_i)$ by a single weighted ridge / score-matching linear solve. Because $\tilde\ell_t$ is independent of stage $t$'s mutation RNG, exact Markov invariance is preserved.
- **Fused inner proposals + batched exact filter**: run $K$ HMC steps entirely on $\tilde\ell_t$ inside one device-resident kernel, then a single batched exact oracle evaluation and the exact delayed-acceptance filter $\alpha_{\text{DA}} = \min(1, e^{\beta_t[(\ell-\tilde\ell)(\theta^*) - (\ell-\tilde\ell)(\theta)]})$.
- **Heavy-tailed $t$-PoE family**: a structured product of Student-$t$ experts with positive coefficients, fitted by the same linear solve, as a robust alternative to the local quadratic.
- **Waste-free recycling + principled $K$**: Rao–Blackwellized recycling of rejected exact evaluations and oracle-free online adaptation of $K$ from the frozen surrogate fit (dropping to $K=1$ when the surrogate degrades).
- **Open questions**: does the surrogate survive abrupt phase transitions, and does exact-eval efficiency actually beat exact tempered SMC at equal budget?
