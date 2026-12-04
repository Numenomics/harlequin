# 74 · Syndrome-decoded combinatorial jumps

A discrete MCMC project for binary Ising models with parity couplings. The goal is multi-bit jumps chosen by syndrome decoding. The code so far is a single-site Gibbs-with-Gradients baseline.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.033 held-in / -0.43 held-out |
| Score | Mean over targets of `min_ess_per_eval + 0.2 * mean_hamming_jump - 2.0 * tvd`, higher is better |

## The idea

Single-bit samplers on $\{0,1\}^D$ mix slowly when bits are strongly coupled, because each flip of a correlated pair must pass through a low-probability state. `program.md` proposes to propose several bits at once: syndrome-decoding block proposals, Hamming-ball locally balanced proposals (DMALA, PAS) or parity-preserving cluster flips. None of these is built.

`sample_syndrome_mcmc` in `syndrome_mcmc.py` runs single-site Gibbs-with-Gradients (GWG). It uses the gradient of $\log p$ with respect to $x$ to estimate the change in $\log p$ from each possible flip, picks one site from a softmax of half those estimates, flips it, and applies a Metropolis-Hastings correction with the reverse proposal probability.

## Tricks

- The first-order estimate $\nabla_i \log p(x)\,(1 - 2x_i)$ scores all $D$ flips with one gradient call. The factor $1/2$ in the softmax gives the locally balanced $\sqrt{\cdot}$ weighting of GWG.
- The MH ratio includes $q(i \mid x')/q(i \mid x)$, so the chain targets $p$ exactly even though the flip scores are only first-order.
- Nothing further is built. Every step flips at most one bit, so the Hamming jump per step is at most 1.

## Guarantees

| | |
| :--- | :--- |
| In theory | GWG with the MH correction leaves $p$ invariant and is irreducible on $\{0,1\}^D$. The empirical distribution converges to $p$ as the run grows. |
| Where it can break | Short runs. Chains start at a uniform random state and the harness keeps every step, with no burn-in. With 4 chains of 800 steps the empirical state frequencies are noisy. |
| What the harness checks | Valid $\{0,1\}$ states, no NaNs, at most 50,000 target calls per target, wall time $\le 10$ s, and total variation distance (TVD) to the exact $2^D$ enumeration $\le 0.40$ per target. |
| Measured | TVD 0.123 held-in (10 bits) and 0.307 held-out (12 bits). Mean Hamming jump per step 0.79 and 0.87. Wall time 0.32 s. |

## Good to know

- `program.md` calls the gate "exact discrete detailed balance". The harness does not test detailed balance. It tests only TVD $\le 0.40$ against the enumerated distribution.
- TVD is computed from 3,200 draws over 1,024 or 4,096 states. Part of the measured TVD is sampling noise, and it would stay well above zero even for independent exact draws on the 12-bit target.
- The `2.0 * tvd` penalty dominates the score. The ESS-per-call term is small, because each step costs one gradient call. A sampler that moves many bits per step gains through the jump term only if TVD does not grow.
- The sampler needs $\log p$ and its gradient with respect to $x$ treated as continuous. The harness counts each `value_and_grad` as one call.
- Both targets are small enough to enumerate exactly, which is what makes TVD available as ground truth.

## Files

- `syndrome_mcmc.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the Ising-plus-parity targets, exact enumeration, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
