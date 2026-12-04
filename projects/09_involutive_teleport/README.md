# 09 · Involutive teleportation kernels

An MCMC sampler for separated modes. It finds mode centers by batched gradient ascent, then proposes deterministic reflections that swap two modes, accepted by a Metropolis-Hastings (MH) step, mixed with local HMC.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.471 held-in / 0.387 held-out, baseline -0.914 / -1.18 |
| Score | Mode switch rate minus $2 \times$ mode-weight TVD minus $0.2 \times$ SWD, higher is better |

## The idea

Involutive MCMC (Neklyudov et al. 2020) builds an MH kernel from any map $T$ with $T(T(z)) = z$. The proposal is deterministic, and the acceptance is $\min(1, \frac{\pi(T z)}{\pi(z)} \lvert\det \nabla T(z)\rvert)$. A reflection $R(x) = x - 2 n n^\top (x - m)$ across the perpendicular bisector of two mode centers $c_i, c_j$ is an involution with $\lvert\det\rvert = 1$. It maps $c_i$ onto $c_j$ and back, so one step can move a chain to another mode.

`involution.py` first runs 256 points from $\mathcal{N}(0, 3^2 I)$ through 32 fixed-length gradient-ascent steps and 20 steps with a decaying rate. It keeps the best point in each cluster (merge radius 4) within 25 log-density units of the best. Then 16 chains, started around the found centers, run 600 steps (60 burn-in). Each step is a reflection across a random pair of centers with probability 0.75, a random walk with scale 3 with probability 0.05, and HMC (7 leapfrog steps of 0.3) otherwise.

## Tricks

- The mode pair is drawn uniformly and independently of the state, and each reflection is its own inverse. So each teleport kernel satisfies detailed balance, and the acceptance is the plain density ratio $\pi(Rx)/\pi(x)$.
- The centers are fixed before sampling begins. The kernel does not adapt during the chain, so the usual MCMC theory applies to the mixture.
- Gradient ascent starts with normalized steps of length 0.6. Points far out in the flat tails, where the gradient is tiny, still reach a basin.
- Chains start spread over the found centers, so every mode has chains in it from the first step.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each component (reflection MH, random-walk MH, HMC) leaves the target invariant, and so does their random mixture. The chain is exact in the long-run limit. |
| Where it can break | A reflection maps one mode onto another with the same shape, mirrored. If two modes differ in shape or scale, the reflected point lands off the high-density region and the move is rejected. A mode the ascent phase misses is never a teleport target and can be reached only by the random walk or HMC. |
| What the harness checks | `involution_map` satisfies $\lVert T(T(z)) - z \rVert < 10^{-10}$ at 8 random points. SWD $\le 8$ and scaled mean error $\le 8$. Wall time $\le 20$ s. At most 50,000 evaluations per target. |
| Measured | Mode switch rate 0.498 held-in and 0.437 held-out. Mode-weight TVD 0.005 and 0.019. SWD 0.080 and 0.053. The HMC plus random-walk baseline never switched modes, with TVD 0.35 and 0.51. |

## Good to know

- The test targets are mixtures of isotropic Gaussians with the same $\sigma = 0.6$ in every mode. A bisector reflection maps each mode exactly onto another, which is the best case for this kernel. The merge radius 4 suits centers 8 apart.
- The involution gate tests `involution_map`, which the sampler never calls. The sampler calls `_reflect` with a random pair. The gate cannot fail for any reflection.
- With independent draws the switch rate would be $1 - \sum_k w_k^2$: 0.73 for the 4-mode target and 0.87 for the 8-mode target. The measured rates are below those values.
- The method needs gradients. Mode discovery costs about 13,600 of the 50,000 evaluations. It gives no $\log Z$.

## Files

- `involution.py`: mode discovery, the involution and the sampler. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
