# 58 · Shadow-Hamiltonian compensated HMC

Plain leapfrog HMC with exact Metropolis correction, tuned to a larger step size, and one leapfrog step per gradient call. No shadow Hamiltonian is computed.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 17.9 held-in / 22.5 held-out, baseline 0.60 / 4.36 |
| Score | Mean of minimum ESS per 1000 gradient evaluations, minus $0.5\times$ mean SWD. Higher is better. |

## The idea

A symplectic integrator such as leapfrog exactly conserves a shadow Hamiltonian $\tilde H = H + O(h^2)$, not $H$. The gap between $\tilde H$ and $H$ along the trajectory sets the Metropolis rejection rate and so caps the step size. The program brief proposes two ways to push that cap: higher-order or force-gradient integrators, and importance weighting or Metropolis correction with $\tilde H$.

Neither is in the code. `run_chains` in `shadow_hmc.py` runs 4 chains of standard HMC with identity mass matrix, step size $h = 0.18$ and $L = 16$ leapfrog steps, and accepts on the true $H$. There is no step-size or mass-matrix adaptation. The 200 warmup iterations are discarded as burn-in, and 400 draws per chain are kept.

## Tricks

- The value and gradient at each new position come from one `value_and_grad` call, and the log-density at the trajectory end is reused for the Metropolis test. Each leapfrog step costs one counted evaluation. This, together with the larger step and longer trajectory than the baseline, gives the jump in ESS per gradient.
- The step size was chosen by sweeping $h \in \{0.16, 0.18, 0.20\}$ at $L = 16$. $h = 0.20$ gave the best held-in score (17.9). $h = 0.18$ gave 15.4 held-in and 30.9 held-out and is what the file now holds.
- A proposal with a non-finite energy or position is rejected.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a reversible, volume-preserving integrator, momentum refreshment and a Metropolis test on $H$ leaves the posterior invariant. Draws are exact in the limit of long runs. |
| Where it can break | A single global step size without a mass matrix mixes slowly in stiff or badly scaled directions. In funnel-like geometry it can stall in the neck. The chains start close together near the origin, so a missed mode would not show as between-chain disagreement. |
| What the harness checks | Unstandardized SWD $\le 5.0$ and mean error $\le 3.5$ (Euclidean norm divided by $\sqrt d$) against cached reference draws, no NaNs, at most 150,000 target calls per target, wall time $\le 20$ s. |
| Measured | Best logged run ($h = 0.20$): ESS per 1000 gradients 18.6 held-in and 23.4 held-out, SWD 1.42 and 1.81. Current setting ($h = 0.18$): ESS per 1000 gradients 16.0 and 31.8, SWD 1.09 and 1.80. |

## Good to know

- The status line uses the best held-in run ($h = 0.20$). The file holds $h = 0.18$, which the last run restored as the final choice. Its held-in score is lower and its held-out score is higher.
- The gate thresholds (SWD $\le 5$, mean error $\le 3.5$) are loose. Held-out SWD sits at about 1.8 for every setting tried, close to the baseline's 1.86. The ESS gain did not come with a gain in accuracy.
- Gradient evaluations include warmup, so the score charges the 200 burn-in iterations.
- A 5% step-size dither was tried and dropped. It cut the held-out ESS per 1000 gradients to 2.5.
- The method needs $\nabla \log p$. It is local and gives no $\log Z$ estimate.

## Files

- `shadow_hmc.py`: the HMC sampler. This is the file the research loop edits.
- `harness.py`: runs the chains under a counted budget and computes the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
