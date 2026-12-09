# 123 · MegaKernel Surrogate-SMC

Tempered SMC whose inner mutation kernel is compiled entirely onto a stage-frozen surrogate of the log target, so the exact oracle is evaluated exactly once per particle per temperature rung and every proposal is filtered by an exact Christen–Fox delayed-acceptance correction.

| | |
| :--- | :--- |
| Output | Weighted particles `(N, D)` + `log_weights` + `log_Z_hat` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact; $\hat Z$ is consistent, not finite-sample unbiased (kernels adapt to the particles they move) |
| Status | PoC. Score -0.093 held-in / -0.304 held-out (the baseline row is -SWD of exact MALA SMC at 3.8x the exact budget: -0.110 / -0.155). 4 of 23 checks fail: equal-budget efficiency on two targets, the t-PoE SWD bar on the bimodal target, and the funnel surrogate $R^2$ floor |
| Score | $-\|\overline{\log\hat Z} - \log Z_{\text{true}}\| - 0.5\,\text{SWD}$. Higher is better |

## The idea

On an expensive oracle, tempered SMC throws away the dense geometric information in its own particle cloud $\{(\theta_i, \ell(\theta_i), \nabla\ell(\theta_i))\}$ at every temperature step, then pays exact oracle calls for every inner leapfrog step of the mutation. `megakernel_smc.py` reuses that cloud:

1. **Stage-frozen surrogate.** At rung $\beta_t$ it fits $\tilde\ell_t$ strictly from the stage $t-1$ cloud by one weighted ridge / score-matching linear solve. Two families are supported: a local **quadratic** $c + b^\top u + \tfrac12 u^\top A u$ (with $A$ projected onto the negative-definite cone so the surrogate is proper) and a structured heavy-tailed **$t$-PoE** $\sum_k a_k f_k(u)$ with positive Student-$t$ experts. Both are fitted in whitened coordinates and are therefore scale-free.
2. **Fused inner proposals.** $K$ HMC steps run entirely on the surrogate bridge $\tilde\pi_\beta \propto p_0\exp(\beta\tilde\ell_t)$ inside JAX-jitted kernels. No exact oracle call happens here.
3. **One batched exact evaluation + exact DA filter.** All $N$ proposals are evaluated in a single batched call, then filtered with
$$\alpha_{\text{DA}}(\theta\to\theta^*) = \min\!\Big(1, \exp\big(\beta_t[(\ell-\tilde\ell_t)(\theta^*) - (\ell-\tilde\ell_t)(\theta)]\big)\Big).$$
Because $\tilde\ell_t$ is independent of stage $t$'s mutation RNG, the inner kernel is exactly $\tilde\pi_\beta$-invariant and the filter makes the composite kernel exactly $\pi_\beta$-invariant.
4. **Recycling + $K$ adaptation.** The DA accept/reject step is replaced by its Rao–Blackwellized version: both states are kept with weights $(1-\alpha)$ and $\alpha$, then $N$ are resampled from the $2N$. $K$ and the step size adapt across rungs from oracle-free quantities only (surrogate gradient $R^2$ and the previous rung's DA acceptance), so exactness is untouched and $K$ drops to 1 when the surrogate degrades.

## Tricks

- **Score matching as a linear solve.** Value and gradient residuals share one design matrix, so the surrogate is a single weighted ridge least-squares solve per rung; the gradient rows are what make it a *score*-matched rather than merely interpolating surrogate.
- **Proper-surrogate projection.** Clipping the fitted Hessian eigenvalues to a negative floor (in whitened units) prevents a noisy fit from producing an improper surrogate whose mode lies far outside the cloud.
- **Heavy-tailed $t$-PoE.** Positive Student-$t$ experts around farthest-point centres give polynomial tails and a bounded gradient, a more robust alternative to the quadratic when the cloud spans very different curvature.
- **Oracle-free adaptation.** $K$, the step size and the whitening scale are functions of the frozen fit and of the previous rung only, which is exactly the condition the delayed-acceptance argument needs.
- **Rao–Blackwellized recycling.** A rejected exact evaluation still carries information: the $2N$ augmented set with weights $w_i(1-\alpha_i)$ and $w_i\alpha_i$ has the same weighted expectation as the post-MH cloud. The gain over plain accept/reject is not measured here.
- **Symmetric score-matching design.** The quadratic is parameterized by one coefficient per pair $j \le k$, so the value rows and the gradient rows of the solve describe the same symmetric $A$.

## Guarantees

| | |
| :--- | :--- |
| In theory | For a surrogate frozen within a rung, the composite kernel ($K$ repeats of one reversible surrogate HMC kernel + exact DA filter) is exactly $\pi_\beta$-invariant; the surrogate, step size and step count are fitted from the same particles they then move, so this adaptation breaks the standard finite-sample unbiasedness argument for $\hat Z$ (it would need kernels fitted in an independent pilot pass). $\hat Z$ is consistent and the cloud converges to the exact posterior as $N\to\infty$ (`T2`). The harness's unbiasedness check is an empirical test in $Z$. Jensen gives only $\mathbb{E}[\log\hat Z] \le \log\mathbb{E}[\hat Z]$; this equals $\log Z$ only if $\hat Z$ is unbiased, which is not guaranteed here. |
| Where it can break | Across abrupt phase transitions $\tilde\ell_t$ lags, $\bar\alpha_{\text{DA}}$ drops and the method degenerates toward $K=1$; a single quadratic loses fidelity in $d\gtrsim 200$ and on strongly non-Gaussian geometry such as the funnel neck. A delayed-acceptance filter can only *reject* a bad proposal, never repair it, so a surrogate whose support is narrower than the target's tails under-disperses the cloud. |
| What the harness checks | Four targets with analytic or quadrature $\log Z$ and exact reference draws: `bimodal_gauss_2d`, `corr_gauss_6d` (held in), `student_t_5d` (Student-$t_8$ likelihood, Gaussian prior), `funnel_6d` (the likelihood is funnel / prior, so the posterior is exactly the normalized Neal funnel and $Z=1$) (held out). Per target: surrogate gradient $R^2$ floor; $\|\overline{\log\hat Z}-\log Z\|$ and a $Z$-space z-score over 5 replicates; SWD $\le 20\%$ of the prior-to-posterior SWD (so a method that barely moves the prior fails); efficiency (SWD no worse than exact tempered SMC at the *same* number of exact evaluations); $t$-PoE SWD under the same bar; $K$ drops to $\le 2$ on the funnel and stays $> 2$ on the Gaussian; on the bimodal target, SWD better than single-chain DA-MCMC on the same posterior at the same exact budget. |
| Measured | 23 checks, 19 PASS / 4 FAIL (`gate_pass = False`), Colab CPU, 239 s, $N=512$, 16 rungs, 8704 exact evaluations per run. `bimodal_gauss_2d`: SWD 0.282 (bar 0.313), mode TVD 0.040, $\log Z$ error 0.013, $R^2$ 0.53. `corr_gauss_6d`: SWD 0.064 (bar 0.087), $\log Z$ error 0.001, $R^2$ 0.97, final $K=12$. `student_t_5d`: SWD 0.109 (bar 0.198), $\log Z$ error 0.008. `funnel_6d`: whitened SWD 0.254, $\overline{\log\hat Z} = -0.417$ vs 0 ($Z$-space $z=2.58$), $R^2$ 0.021 (floor 0.05, FAIL), $K$ fell to 1. Equal-budget efficiency vs exact MALA SMC: PASS on `corr_gauss_6d` (0.064 vs 0.076) and `funnel_6d` (0.254 vs 0.287), FAIL on `bimodal_gauss_2d` (0.282 vs 0.179) and `student_t_5d` (0.109 vs 0.101). $t$-PoE: FAIL on `bimodal_gauss_2d` (0.357 vs bar 0.313), PASS elsewhere. Single-chain DA-MCMC on the bimodal target: SWD 0.771, mode TVD 0.137 (SMC wins). |

## Scope of this PoC

Implemented faithfully:
- Stage-frozen surrogate fitted only from the stage $t-1$ cloud $(θ_i, \ell_i, \nabla\ell_i)$, in both the quadratic and $t$-PoE families, via one weighted ridge / score-matching linear solve.
- Fused inner kernel run entirely on the surrogate bridge (JAX-jitted HMC), with a single batched exact oracle evaluation per rung and the exact delayed-acceptance filter.
- Oracle-free $K$ and step-size adaptation, and Rao–Blackwellized recycling of rejected exact evaluations.
- Tempered-SMC driver on a fixed ladder, an exact tempered-SMC baseline (preconditioned MALA), and a single-chain DA-MCMC baseline on the same posterior (adapts its surrogate during the first quarter of the budget, then freezes it, so the kept draws come from an exact chain); four synthetic targets with analytic or quadrature ground truth.

Simplified or skipped (and why):
- **ChEES-HMC → plain HMC** with a fixed leapfrog count (3). ChEES's adaptation machinery is orthogonal to the DA argument and would not change the exactness or the qualitative efficiency result.
- **GPU-resident / Vulkan mega-kernel → JAX on CPU.** The "device-resident" aspect is a performance claim, not a mathematical one; the runs above are CPU.
- **Waste-free sub-chain retention (Dau & Chopin) → RB recycling.** In this architecture the scarce resource is the exact oracle, and the recycling step is the waste-free mechanism that acts on it. Full sub-chain recycling of surrogate states would also need an exact correction per retained state.
- **Stiff-ODE and hierarchical-GLM benchmarks → synthetic targets only.** Those targets have no exact ground truth in a few minutes of compute; the task's acceptance test 2 is only partially covered.
- **Adaptive $K$ is a heuristic**, not a derived optimal-control rule; the issue's "principled $K$ adaptation" is only sketched. The funnel is a curvature stress test, not a phase transition between adjacent rungs.
- **No ESS/exact-eval or wall-clock speedup measurement.** Efficiency is SWD at an equal exact-evaluation budget.
- **The surrogate $R^2$ is in-sample** (computed on the cloud it was fitted to).

## Good to know

- An earlier version of this PoC had four ground-truth and baseline bugs. The funnel "likelihood" divided by $N(0,I)$ while the prior was $N(0,\mathrm{diag}(9,1,\dots))$, so the target was improper ($Z=\infty$) and $\log\hat Z = 14.6$ meant nothing. The Student-$t$ reference draws came from the convolution $N(0, \sigma_0^2 + s_u^2)$ instead of the posterior (a product of Gaussians), so its SWD of 1.39 measured the wrong distribution. The single-chain baseline used an $N(0,I)$ prior (and, before its surrogate existed, no prior at all) and got a quarter of the exact budget. All four are fixed; ground truth for the first three targets is cross-checked against prior importance sampling.
- The exact-invariance claim holds up: $\log Z$ is accurate on all four proper targets, including the funnel within $2.6$ $Z$-space standard errors. The negative $\log Z$ error on the funnel is the expected Jensen bias of a high-variance $\hat Z$.
- The **efficiency** claim does not hold up at these scales: at an identical exact budget, one exact MALA step per rung is better on the bimodal and Student-$t$ targets. In low dimension one exact gradient step is very informative, so reusing one batched evaluation across $K$ surrogate steps buys little. The surrogate method wins on the Gaussian (where the quadratic is exact) and the funnel.
- The SMC cloud does beat a single DA-MCMC chain on the bimodal target at equal budget (SWD 0.28 vs 0.77): the chain's surrogate is fitted around one mode and rarely crosses.
- `results.tsv` rows come from Colab runs; `git_commit` is `unknown` because the runner has no git checkout. Rows before 2026-12-09T08:47 are from the buggy targets.

## Files

- `megakernel_smc.py`: stage-frozen quadratic / $t$-PoE surrogate fits, surrogate HMC inner kernel, exact delayed-acceptance filter with recycling and oracle-free adaptation, plus the exact tempered-SMC and single-chain DA-MCMC baselines. Mutable.
- `harness.py`: analytic/quadrature target suite with exact reference draws, the checks above, and the score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
