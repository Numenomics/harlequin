# 84 · Krylov-Magnus exponential symplectic HMC

HMC that splits the potential into a quadratic reference and a nonlinear residual, flows the quadratic part exactly and kicks only the residual. The code uses a dense Hessian and a full eigendecomposition. The Krylov subspace and the Magnus expansion in the title are not built.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 497 held-in / 23.7 held-out, baseline -1.60 / 15.5 |
| Score | Mean over targets of min split-ESS per 1000 counted target calls, $- 0.5 \times$ mean SWD. Higher is better |

## The idea

Leapfrog step size is limited by the stiffest direction of the target. If $U = -\log p$ is close to a quadratic $U_{\text{ref}} = \tfrac12 (q - \mu)^\top A (q - \mu)$, the flow of $U_{\text{ref}}$ can be solved exactly with cosines and sines of the eigenvalues of $A$. Only the residual $R = U - U_{\text{ref}}$ then needs explicit steps, so the step size is set by how fast $R$ changes and not by the stiffness. This is the splitting used in split HMC. `program.md` proposes to get $A$ from a rank-$m$ Lanczos subspace of Hessian-vector products.

`run_chains` in `krylov_magnus_hmc.py` runs 4 chains. Each chain does 25 warm-up iterations of diagonal-mass HMC (8 leapfrog steps each), takes $\mu$ as the mean of those 25 states, and applies two guarded Newton steps. $A$ is the full negative Hessian from `jax.hessian`, with its eigenvalues clipped to $[10^{-4}, 10^4]$ times the largest. A 30-step probe then tunes the substep time of the exponential kernel. If at least half the chains reach mean acceptance $\ge 0.95$ with substep $\ge 0.5$, all chains sample with the exponential kernel. Otherwise they run 475 more warm-up iterations and sample with diagonal-mass leapfrog.

## Tricks

- Each exponential proposal is 2 Strang substeps: half-kick by $-\nabla R$, exact quadratic flow, half-kick. Every piece is an exact Hamiltonian flow, so the proposal is symplectic and reversible and the MH correction is exact.
- The 2 substep times are drawn independently and uniformly from $[0, 2\epsilon]$. This makes the kernel a mixture of reversible kernels and breaks resonance between modes of different frequency.
- On a Gaussian target $R = 0$, so the proposal is the exact flow and is always accepted. With random times the draws are close to independent.
- The fallback leapfrog kernel jitters its step size by $\pm 30\%$ per proposal, which is again a mixture of reversible kernels.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both kernels are MH-corrected and reversible. The warm-up and kernel choice end before sampling starts, so the sampling chain has the target as its invariant law and is exact in the limit of long runs. |
| Where it can break | On targets far from one quadratic (funnels) the probe rejects the exponential kernel and the chains fall back to leapfrog, which mixes slowly there. The reference $\mu$ and $A$ come from only 25 warm-up states per chain, so a poor reference also sends the chains to the fallback. Neither case biases the draws. |
| What the harness checks | No NaNs, the right shape, all draws within $\pm 10^6$, scaled mean error $\le 3.5$, SWD $\le 25$ on the funnels and $\le 5$ elsewhere, at most 150,000 counted calls per target, wall time $\le 25$ s. |
| Measured | Min ESS per 1000 counted calls 500.4 held-in and 27.9 held-out. SWD 6.00 and 8.32, unstandardized. Wall time 19.71 s. |

## Good to know

- The held-in score comes almost entirely from `ill_cond_gaussian_100d`, where the reference quadratic is exact. The run notes give about 1,498 ESS per 1000 calls there. The notes of iteration 4 give 1.67 on `neals_funnel_20d` and 53.6 on `hier_logistic`.
- The 4 chains run under `jax.vmap`. The `CountedTarget` counter records one call per batched call, not one per chain. Checked directly: a `jax.vmap` over 256 points adds 1 to the counter, and `jax.hessian` of `log_prob` adds 1. The ESS-per-call score is therefore about 4 times too high, and a dense $100 \times 100$ Hessian is charged as one call.
- Cost is $O(d^3)$ per chain for the eigendecomposition and needs the full Hessian. It is not the $O(d)$ Krylov scheme of `program.md`.
- The method needs gradients and Hessians of $\log p$. It is local and gives no $\log Z$.

## Files

- `krylov_magnus_hmc.py`: the warm-up, the probe and both kernels. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
