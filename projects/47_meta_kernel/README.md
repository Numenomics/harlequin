# 47 · Meta-learned dimension-agnostic transition kernels

One HMC kernel class, with the same settings for every dimension, that preconditions itself with a finite-difference Hessian and uses a fixed trajectory angle chosen to make successive draws antithetic.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 498 held-in / 332 held-out, baseline 20.0 / 21.3 |
| Score | Mean min-ESS per 1000 gradient evaluations $- 0.5 \cdot$ mean SWD, higher is better |

## The idea

The brief asks for a single kernel that works across $d = 4, 10, 20$ without per-dimension tuning. The title suggests a kernel meta-learned across tasks. The code learns nothing across tasks. `MetaKernel` adapts to each target once, before sampling, with fixed rules.

`_adapt` draws a random point $q_0$, estimates the Hessian of $\log p$ by forward differences of the gradient ($d + 1$ gradient calls), and uses the negated, symmetrized Hessian as the HMC mass matrix $M$ after clipping its eigenvalues to $[\max(10^{-3}, 10^{-3} \cdot \text{median}), 10^3]$. One Newton step $q_0 + M^{-1}\nabla \log p(q_0)$ gives the start point for all 4 chains. HMC then runs with $L = \max(2, \operatorname{round}(0.4\sqrt d))$ leapfrog steps and step size $\varepsilon = 0.78\pi / L$.

## Tricks

- With $M$ equal to the precision, the target is a standard normal in whitened coordinates, and the exact Hamiltonian flow is a rotation. A total angle $\varepsilon L = 0.78\pi$ (about 140 degrees) sends each draw to the far side of the mean, so successive draws are negatively correlated and the estimated ESS reaches the number of draws.
- With the settings in the file, $L = 2$ for all three dimensions, so each draw costs 2 gradients. The step $\varepsilon \approx 1.22$ is below the leapfrog stability limit of 2 for a unit-frequency oscillator.
- For a Gaussian target the Newton step lands exactly on the mode, so the chains start at the posterior mean and need no burn-in.
- All adaptation happens before the first kept draw, so the sampling phase is a fixed MH kernel.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a fixed mass matrix and exact MH acceptance leaves the target invariant. Draws are exact in the limit of long run time. |
| Where it can break | The Hessian is taken at one random point. On a non-Gaussian target it does not describe the rest of the space, the 140-degree trajectory is no longer antithetic, and large steps can drive acceptance down. The chains start at one point with no burn-in, so a poor start biases a short run. |
| What the harness checks | No NaNs, chain shape, at most 50,000 gradient evaluations per target, SWD $\le 2.0$ and mean error (norm over $\sqrt d$) $\le 2.0$ (`gate_asymptotic_exact`) on every target, wall time $\le 10$ s. |
| Measured | Best-scoring run (iter2): 498.5 min-ESS per 1000 gradients and SWD 0.057 held-in, 332.0 and SWD 0.056 held-out. The file as it stands matches iter3 ($L = 2$ everywhere, $\varepsilon = 0.39\pi$): 498.5 and SWD 0.063 held-in, 496.9 and SWD 0.072 held-out. |

## Good to know

- All three targets (`ill_cond_gauss_4d`, `ill_cond_gauss_10d`, `ill_cond_gauss_20d`) are Gaussians with condition number 20. For them the finite-difference Hessian is exact up to roundoff, which is the best case for this kernel.
- The score has a ceiling just under 500. `min_ess` clamps the autocorrelation time at 1, so ESS cannot exceed the draw count, and each draw costs 2 gradients. Both iter2 and iter3 reach the ceiling held-in. The antithetic gain shows only as reaching the ceiling.
- iter3 has a held-in score 0.003 below iter2 but a held-out score 165 higher. The scoreboard keeps iter2 because it ranks on held-in.
- It needs gradients of $\log p$ and $d + 1$ extra gradient calls for the Hessian. It is local and gives no $\log Z$.

## Files

- `meta_kernel.py`: the kernel class (`MetaKernel`). This is the file the research loop edits.
- `harness.py`: the Gaussian targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
