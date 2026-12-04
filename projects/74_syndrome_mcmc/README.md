# 74 · Syndrome-decoded combinatorial jumps

A discrete MCMC sampler for binary Ising models with soft parity couplings. It learns the model's pairwise energy from a few gradient probes, then mixes with exact pair-block Gibbs sweeps and a multi-bit locally balanced Metropolis-Hastings (MH) move.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 7,880 held-in / 6,110 held-out, baseline -0.033 / -0.43 |
| Score | Mean over targets of `min_ess_per_eval + 0.2 * mean_hamming_jump - 2.0 * tvd`, higher is better |

## The idea

Single-bit samplers on $\{0,1\}^D$ mix slowly when bits are strongly coupled, because each flip of a correlated pair must pass through a low-probability state. Block moves that redraw coupled bits together avoid that.

`sample_syndrome_mcmc` in `syndrome_mcmc.py` first identifies the model. With spins $s = 2x - 1$, the harness target has $\log p = \tfrac12 s^\top K s + h^\top s$, so its gradient is affine in $s$. The code takes $D + 2$ gradient probes (one at $s = 0$, the rest at random spin vectors), solves for $K$ and $h$ by least squares, and checks the fit on 2 random states. It then pairs spins greedily by largest $\lvert K_{ij} \rvert$ and runs 96 chains of 150 burn-in plus 2,500 recorded steps. Each step is a Gibbs sweep that redraws every pair from its exact 4-state conditional, followed by one multi-bit MH move.

## Tricks

- After the fit, the sampler uses its own copy of $K$ and $h$. It makes no further target calls. A run costs 14 calls on the 10-bit target and 16 on the 12-bit target.
- A pair block is redrawn from its exact conditional over 4 states, so a strongly coupled pair (such as the parity pairs $(0,1)$ and $(2,3)$, which get an extra 0.6 coupling) can flip together in one move.
- The multi-bit move flips each spin independently with probability $\sigma(\eta\, \Delta_i)$, where $\Delta_i = -s_i\, \partial \log p / \partial x_i$ is the exact change in $\log p$ from flipping spin $i$ alone, and $\eta = 0.1$. The MH ratio uses the forward and reverse product-Bernoulli proposal probabilities, so the move is reversible for the surrogate.
- If the 2-state check fails, the code enumerates all $2^D$ states (1,024 or 4,096 calls) and refits $K$ and $h$ by least squares.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both kernels leave the surrogate $\hat p \propto \exp(\tfrac12 s^\top K s + h^\top s)$ invariant, and the Gibbs sweep alone is irreducible. If $\hat p = p$, the chain average converges to $p$. |
| Where it can break | The method assumes that $\log p$ is exactly pairwise in $s$. The check tests only 2 random states. If the target had higher-order terms, the enumeration fallback would fit a pairwise projection and sample it with no warning, even though it had already computed the exact distribution. |
| What the harness checks | Valid $\{0,1\}$ states, no NaNs, at most 50,000 target calls per target, wall time $\le 10$ s, and total variation distance (TVD) to the exact $2^D$ enumeration $\le 0.40$ per target. |
| Measured | TVD 0.011 held-in (10 bits) and 0.032 held-out (12 bits), from 240,000 draws each. Mean Hamming jump per step 2.43 and 4.29. Wall time 3.84 s. |

## Good to know

- The score is almost all ESS per target call. The sampler makes 14 or 16 calls, then draws as long as it likes, so `min_ess_per_eval` runs into the thousands. The jump term adds under 1 and the TVD term subtracts under 0.1. The score measures that the target is learnable from a few probes. It does not compare per-step mixing with the baseline.
- The harness targets fit the method's assumption exactly: the "parity" terms are pairwise products $s_0 s_1 + s_2 s_3$. No target has a true multi-bit parity constraint.
- The code does no syndrome decoding. The "syndrome clusters" are a greedy pairing of spins by $\lvert K_{ij} \rvert$.
- The probe at $s = 0$ is the point $x = 0.5$, which is not a binary state. The method needs a gradient of $\log p$ with respect to $x$ treated as continuous.
- `program.md` calls the gate "exact discrete detailed balance". The harness does not test detailed balance. It tests only TVD $\le 0.40$.
- Singleton clusters crash. `_syndrome_clusters` appends a 1-tuple for an unpaired spin, and the loop `for i, j in blocks` cannot unpack it. Greedy pairing leaves no spin unpaired when $D$ is even, so the harness targets ($D = 10, 12$) never reach this path.

## Files

- `syndrome_mcmc.py`: the energy fit and the sampler. This is the file the research loop edits.
- `harness.py`: the Ising-plus-parity targets, exact enumeration, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
