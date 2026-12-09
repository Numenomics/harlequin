# 123 · MegaKernel Surrogate-SMC

Tempered SMC whose inner mutation kernel is compiled entirely onto a stage-frozen surrogate of the log target, so the exact oracle is evaluated exactly once per particle per temperature rung and every proposal is filtered by an exact Christen–Fox delayed-acceptance correction.

| | |
| :--- | :--- |
| Output | Weighted particles `(N, D)` + `log_weights` + `log_Z_hat` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact (`T0` unbiased $\hat{Z}$ on a frozen ladder) |
| Status | PoC. Score -0.122 held-in / -8.074 held-out (the held-out score is dominated by the funnel stress test). 9 of 21 checks fail, mostly on the heavy-tailed and funnel targets |
| Score | $-\|\overline{\log\hat Z} - \log Z_{\text{true}}\| - 0.5\,\text{SWD}$. Higher is better |

## The idea

On an expensive oracle, tempered SMC throws away the dense geometric information in its own particle cloud $\{(\theta_i, \ell(\theta_i), \nabla\ell(\theta_i))\}$ at every temperature step, then pays exact oracle calls for every inner leapfrog step of the mutation. `megakernel_smc.py` reuses that cloud:

1. **Stage-frozen surrogate.** At rung $\beta_t$ it fits $\tilde\ell_t$ strictly from the stage $t-1$ cloud by one weighted ridge / score-matching linear solve. Two families are supported: a local **quadratic** $c + b^\top u + \tfrac12 u^\top A u$ (with $A$ projected onto the negative-definite cone so the surrogate is proper) and a structured heavy-tailed **$t$-PoE** $\sum_k a_k f_k(u)$ with positive Student-$t$ experts. Both are fitted in whitened coordinates and are therefore scale-free.
2. **Fused inner proposals.** $K$ HMC steps run entirely on the surrogate bridge $\tilde\pi_\beta \propto p_0\exp(\beta\tilde\ell_t)$ inside JAX-jitted kernels. No exact oracle call happens here.
3. **One batched exact evaluation + exact DA filter.** All $N$ proposals are evaluated in a single batched call, then filtered with
$$\alpha_{\text{DA}}(\theta\to\theta^*) = \min\!\Big(1, \exp\big(\beta_t[(\ell-\tilde\ell_t)(\theta^*) - (\ell-\tilde\ell_t)(\theta)]\big)\Big).$$
Because $\tilde\ell_t$ is independent of stage $t$'s mutation RNG, the inner kernel is exactly $\tilde\pi_\beta$-invariant and the filter makes the composite kernel exactly $\pi_\beta$-invariant.
4. **Waste-free recycling + $K$ adaptation.** Rejected exact evaluations are recycled Rao–Blackwellized, $(1-\alpha)$ on the previous state and $\alpha$ on the proposal, instead of being discarded. $K$ and the step size adapt across rungs from oracle-free quantities only (surrogate gradient $R^2$ and the previous rung's DA acceptance), so exactness is untouched and $K$ drops to 1 when the surrogate degrades.

## Tricks

- **Score matching as a linear solve.** Value and gradient residuals share one design matrix, so the surrogate is a single weighted ridge least-squares solve per rung; the gradient rows are what make it a *score*-matched rather than merely interpolating surrogate.
- **Proper-surrogate projection.** Clipping the fitted Hessian eigenvalues to a negative floor (in whitened units) prevents a noisy fit from producing an improper surrogate whose mode lies far outside the cloud.
- **Heavy-tailed $t$-PoE.** Positive Student-$t$ experts around farthest-point centres give polynomial tails and a bounded gradient, a more robust alternative to the quadratic when the cloud spans very different curvature.
- **Oracle-free adaptation.** $K$, the step size and the whitening scale are functions of the frozen fit and of the previous rung only, which is exactly the condition the delayed-acceptance argument needs.
- **Rao–Blackwellized recycling.** A rejected exact evaluation still carries information: the $2N$ augmented set with weights $w_i(1-\alpha_i)$ and $w_i\alpha_i$ has the same weighted expectation as the accepted set and a much higher effective size.

## Guarantees

| | |
| :--- | :--- |
| In theory | For a surrogate frozen within a rung, the composite kernel (surrogate HMC + exact DA filter) is exactly $\pi_\beta$-invariant; hence the SMC weights give an unbiased $Z$ estimate on a frozen ladder and the particle cloud converges to the exact posterior as $N\to\infty$ (`T2`). |
| Where it can break | Across abrupt phase transitions $\tilde\ell_t$ lags, $\bar\alpha_{\text{DA}}$ drops and the method degenerates toward $K=1$; a single quadratic loses fidelity in $d\gtrsim 200$ and on strongly non-Gaussian geometry such as the funnel neck. A delayed-acceptance filter can only *reject* a bad proposal, never repair it, so a surrogate whose support is narrower than the target's tails under-disperses the cloud. |
| What the harness checks | Per target: surrogate gradient $R^2$ above a floor; $\|\overline{\log\hat Z}-\log Z_{\text{true}}\|$ and $Z$-space unbiasedness across replicates; SWD against exact reference draws; efficiency (SWD no worse than exact tempered SMC at the *same* number of exact evaluations); the $t$-PoE variant's SWD; on the funnel, $K$ fallback to $\le 2$; on the bimodal target, SWD better than a single-chain DA-MCMC at a comparable budget. |
| Measured | 21 checks, 12 PASS / 9 FAIL (`gate_pass = False`), Colab CPU, 139 s wall, $N=512$. `bimodal_2d`: SWD 0.351, mode TVD 0.044, $\log Z$ error 0.001, surrogate $R^2$ 0.55. `corr_gauss_6d`: SWD 0.073, $\log Z$ error 0.031, $R^2$ 0.97. `student_t_5d`: SWD 1.39, $\log Z$ error 0.077 ($Z$-space $z=3.25$), $R^2$ 0.92. `funnel_6d`: whitened SWD 1.63, $\log\hat Z=14.56$ vs 0, $R^2=-8.04$, $K$ fell to 1, DA acceptance 0.92. Budget-matched efficiency: PASS on `corr_gauss_6d` (0.073 vs 0.077) and `funnel_6d` (1.63 vs 1.73), FAIL on `bimodal_2d` (0.351 vs 0.246) and `student_t_5d` (1.39 vs 1.26). |

## Scope of this PoC

Implemented faithfully:
- Stage-frozen surrogate fitted only from the stage $t-1$ cloud $(θ_i, \ell_i, \nabla\ell_i)$, in both the quadratic and $t$-PoE families, via one weighted ridge / score-matching linear solve.
- Fused inner kernel run entirely on the surrogate bridge (JAX-jitted HMC), with a single batched exact oracle evaluation per rung and the exact delayed-acceptance filter.
- Oracle-free $K$ and step-size adaptation, and Rao–Blackwellized recycling of rejected exact evaluations.
- Tempered-SMC driver, an exact tempered-SMC baseline (preconditioned MALA), and a single-chain DA-MCMC baseline; four synthetic targets with analytic or quadrature ground truth.

Simplified or skipped (and why):
- **ChEES-HMC → plain HMC** with a fixed leapfrog count (3). ChEES's adaptation machinery is orthogonal to the DA argument and would not change the exactness or the qualitative efficiency result.
- **GPU-resident / Vulkan mega-kernel → JAX on CPU.** The "device-resident" aspect is a performance claim, not a mathematical one; the runs above are CPU.
- **Waste-free sub-chain retention (Dau & Chopin) → RB recycling.** In this architecture the scarce resource is the exact oracle, and the recycling step is the waste-free mechanism that acts on it. Full sub-chain recycling of surrogate states would also need an exact correction per retained state.
- **Stiff-ODE and hierarchical-GLM benchmarks → synthetic targets only.** Those targets have no exact ground truth in a few minutes of compute; the task's acceptance test 2 is only partially covered.
- **Adaptive $K$ is a heuristic**, not a derived optimal-control rule; the issue's "principled $K$ adaptation" is only sketched.

## Good to know

- The exact-invariance claim held up: on the Gaussian linear model every check passes, and on the bimodal target the posterior, mode weights and $\log Z$ are all accurate. The delayed-acceptance construction is sound.
- The **efficiency** claim did **not** hold up at these scales: at an identical exact-evaluation budget, exact preconditioned MALA is as good or better on 2 of 4 targets. In low dimension one exact gradient step is very informative, so reusing one batched evaluation across $K$ surrogate steps does not buy accuracy here. The surrogate method does win on the funnel (1.63 vs 1.73) and ties on the Gaussian.
- The **heavy-tailed / funnel** cases expose the real failure mode: a surrogate that cannot represent the target's tails yields an under-dispersed cloud, and the DA filter cannot repair it, only reject it. On the funnel the $Z$ estimate is unbiased in $Z$ but useless in $\log$ ($\log\hat Z=14.6$ with a $Z$-space $z$ of 1.0). This is the regime the issue itself flags as a known limit.
- `results.tsv` rows were produced by the Colab run; `git_commit` is `unknown` because the Colab sandbox has no git checkout.

## Files

- `megakernel_smc.py`: stage-frozen quadratic / $t$-PoE surrogate fits, fused surrogate HMC inner kernel, exact delayed-acceptance filter with recycling and oracle-free adaptation, plus the exact tempered-SMC and single-chain DA-MCMC baselines. Mutable.
- `harness.py`: analytic/quadrature target suite with exact reference draws, the checks above, and the score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
