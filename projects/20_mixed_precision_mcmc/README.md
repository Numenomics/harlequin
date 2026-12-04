# 20 · Exact mixed-precision MCMC

HMC whose leapfrog steps use a cheap `bfloat16` gradient and whose accept step uses the exact `float64` log density, so the chain still targets the `float64` posterior.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 59.0 held-in / 66.0 held-out, baseline 0.50 / 3.50 |
| Score | Minimum ESS per 1000 units of `float64`-equivalent cost, higher is better |

## The idea

The harness offers the target at three precisions with a fixed cost per call: `float64` costs 1, `bfloat16` costs 0.25, simulated FP8 E4M3 costs 0.125. Most of the cost of HMC is in the leapfrog gradients, and they do not need to be exact. Leapfrog with any deterministic position-dependent force is volume preserving and reversible under a momentum flip. So the proposal stays symmetric when the force is the gradient of a quantized density, and a Metropolis test with the exact `float64` Hamiltonian at the two end points keeps the `float64` posterior invariant. This is the same argument that makes surrogate-trajectory HMC exact.

`run_chain` in `quantized_hmc.py` runs 10 leapfrog steps with `target_bf16` gradients, while positions and momenta stay in `float64`. One `target_fp64.log_prob` call at the end point decides acceptance. Each step costs $10 \times 0.25 + 1 = 3.5$ units. The all-`float64` baseline paid 12 units per step.

## Tricks

- The accepted state keeps the `bfloat16` gradient from the trajectory end, so the next trajectory starts without a new gradient call. This is valid because the force field is the same deterministic function at every step.
- The dense mass matrix is a Laplace metric. After the first 60% of warmup, the code builds the Hessian of $-\log p$ at the current point by central differences of the `float64` gradient ($2d$ calls). It symmetrizes it, takes absolute eigenvalues, and clips them to $[10^{-3}, 10^{3}]$ times the largest. This took the minimum ESS on `ill_cond_gaussian_100d` from about 5 to about 1970.
- Warmup has two phases. Phase 1 adapts a diagonal mass matrix from running variances and the step size by dual averaging. Phase 2 switches to the dense Laplace metric and adapts the step size again, starting from the phase 1 value. The target acceptance rate is 0.80.
- All adaptation happens in warmup. Sampling uses a fixed step size and a fixed metric, so the kept draws come from one fixed kernel.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact `float64` posterior invariance for any deterministic inner force. Draws are exact in the long-run limit. |
| Where it can break | Quantization does not bias the chain, but a poor inner force lowers acceptance. The Laplace metric is local. It comes from one point, so on targets whose curvature changes a lot (funnels, heavy tails) it can be a poor global preconditioner. The sampler is local and does not cross between separated modes. |
| What the harness checks | Standardized SWD $\le 2.0$ and mean error $\le 0.45\sigma$ against cached reference draws on every target, output shape, no NaN, cost $\le 150\,000$ units per target, wall time $\le 45$ s. |
| Measured | Mean minimum ESS 1024 held-in and 1115 held-out, at a mean cost of 17 125 and 16 917 units. Worst standardized SWD 0.35 held-in and 1.39 held-out. 4 chains of 800 draws per target. |

## Good to know

- Most of the gain comes from the Laplace metric and the step size target, not from the cheaper gradients. Switching to `bfloat16` alone took the held-in score only from 0.50 to 0.61.
- The held-out SWD of 1.39 is close to the gate limit. The baseline had 1.42, so it reflects the targets (`student_t_10d`, `hier_logistic`) and the short chains more than this method.
- Phase 1 also accumulates a full covariance of the draws. The current code computes it but does not use it. The docstring still describes a shrunk covariance metric and 12 leapfrog steps. The code uses the finite-difference Hessian and 10 steps.
- Wall time was 34 s against a 45 s limit. A variant with a shorter phase 1 failed the wall-time gate at 47.7 s.
- The FP8 target is never used.

## Files

- `quantized_hmc.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the three precision wrappers and their cost accounting, the reference checks, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
