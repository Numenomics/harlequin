# 29 · Multi-fidelity telescoping MCMC

A three-level sampler for inverse problems with coarse, medium and fine solvers that fits a quadratic model of the fine log-density, audits it with a few fine evaluations, and draws i.i.d. samples from the Gaussian it defines when the audit passes.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | PoC. Score 4260 held-in / 3270 held-out, baseline 0.329 / $-0.154$ |
| Score | Fine-level ESS per 1000 coarse-equivalent cost units, minus $0.5 \times$ SWD, higher is better |

## The idea

The target offers the same log-posterior at three grid resolutions, with costs 1, 10 and 100 per evaluation and a total budget of 10,000 units. Multilevel delayed-acceptance MCMC would screen proposals on the cheap levels and pay for the fine level only on survivors. The program brief lists that as the intended direction.

`run_multifidelity_mcmc` in `multifidelity.py` does something simpler. It runs a short adaptive MALA chain on the coarse level to get a base point $\theta_b$. It fits $\log \pi(x) = c - \tfrac{1}{2} x^\top P x + b^\top x$ at each level from $d + 1$ gradient evaluations around $\theta_b$ (forward differences with step 0.7) and sums the level fits as $P_0 + (P_1 - P_0) + (P_2 - P_1)$. It then checks the summed model against the true fine value and gradient at 4 points drawn at radii 0.5 to 3 posterior standard deviations. If every relative residual is below $10^{-6}$, it returns 4096 i.i.d. draws from $N(P^{-1} b, P^{-1})$ with uniform weights. Otherwise it falls back to importance sampling from a Gaussian fitted to the coarse chain, reweighted by the fine density.

## Tricks

- For a Gaussian target the gradient is affine, so $d + 1$ gradients recover $P$ and $b$ exactly whatever the finite-difference step.
- The audit (called a delayed-acceptance certificate in the code) costs 4 fine evaluations. If it passes, all 4096 draws are free, and the cost is about 900 to 1200 units in total.
- If the audit fails, the code switches to self-normalized importance sampling with up to 128 fine evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the fine log-density is exactly quadratic, the draws are exact i.i.d. posterior draws. The fallback is consistent for any target as the number of particles grows. |
| Where it can break | The audit checks 4 points. A non-quadratic target that agrees with the quadratic model at those points to $10^{-6}$ would pass, and the draws would then be biased. The self-normalized fallback is biased at finite sample size, so the `T0` claim does not hold on that path. With at most 128 particles and a coarse-level proposal, its weights can also collapse. |
| What the harness checks | Finite, normalized weights. The weighted mean of the first coordinate lies within 3.5 standard errors of the exact fine posterior mean across 4 replicates. Total cost $\le 10{,}000$ units and wall time $\le 10$ s. SWD is computed and enters the score but has no gate. |
| Measured | ESS per 1000 cost units 4262 held-in and 3265 held-out. SWD 0.035 held-in and 0.097 held-out against 1024 exact draws. |

## Good to know

- All three harness levels are linear-Gaussian, so the fine log-posterior is exactly quadratic and the audit always passes. The score measures how cheaply the code can identify a Gaussian. It does not exercise the multilevel machinery.
- The telescoping sum cancels to the fine fit $(P_2, b_2, c_2)$. The coarse and medium fits cost $(d + 1) \times 11$ units and do not change the result. The coarse chain only supplies the base point and the fallback proposal.
- There is no delayed-acceptance MCMC in the code. No proposal is ever screened on a coarse level and then accepted or rejected on the fine level.
- The method needs gradients at every level. It gives no $\log Z$.

## Files

- `multifidelity.py`: the sampler (`run_multifidelity_mcmc`). This is the file the research loop edits.
- `harness.py`: the three-level PDE targets, the cost meter, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
