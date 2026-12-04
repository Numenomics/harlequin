# 12 · Multi-flip discrete kernels

Gibbs-with-Gradients (GWG) MCMC on binary vectors that flips one to three bits per step, with an exact Metropolis-Hastings correction for the unordered set of flipped bits.

| | |
| :--- | :--- |
| Output | Correlated draws on $\{0, 1\}^d$ (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.209 held-in / -0.275 held-out, baseline -0.269 / -0.323 |
| Score | Minimum ESS per target call minus $2 \times$ joint TVD to the exact distribution, higher is better |

## The idea

GWG (Grathwohl et al. 2021) treats a binary target as a function on $\mathbb{R}^d$ and uses its gradient to guess which bit flips raise $\log p$. The change from flipping bit $i$ is about $(1 - 2x_i)\,\partial_i \log p(x)$. GWG samples the bit to flip from a softmax of these estimates and corrects with an MH step. The baseline flips one bit per step.

`discrete_kernel.py` draws a flip count $k \in \{1, 2, 3\}$ with probabilities 0.45, 0.35 and 0.20, then draws $k$ distinct bits one after another from the softmax over the bits not yet picked. The logits are $0.65\,(1 - 2x_i)\,\partial_i \log p(x)$, clipped to $\pm 30$. 4 chains run 1,200 steps each and drop the first 200.

## Tricks

- The MH ratio needs the probability of the set of flipped bits, not of the order in which they were drawn. The code sums the sequential probabilities over all $k!$ orderings, which is at most 6 terms. The reverse move uses the logits at the proposed state for the same set.
- The flip count is drawn independently of the state, so its probability cancels in the MH ratio.
- Each step costs one log-density call and one gradient call at the proposed state. The gradient is reused as the forward logits of the next step if the move is accepted.
- The factor 0.65 is larger than the 0.5 of the locally balanced choice $\sqrt{t}$, so the proposal favors high-gain bits more. The MH step keeps the kernel exact. The proposal is not locally balanced in the strict sense.

## Guarantees

| | |
| :--- | :--- |
| In theory | The MH correction uses the exact forward and reverse proposal probabilities, so the chain leaves the target invariant. It is exact in the long-run limit. |
| Where it can break | The gradient is a first-order guess at the flip gain. On strongly coupled targets the guess is poor and acceptance drops, which slows mixing without biasing it. |
| What the harness checks | Draws in $\{0, 1\}$. Mean marginal error $\le 0.08$ and joint TVD $\le 0.25$, both against exact enumeration of all $2^d$ states. Wall time $\le 15$ s. At most 40,000 calls per target. |
| Measured | Joint TVD 0.119 held-in and 0.160 held-out. Minimum ESS per call 0.0278 held-in and 0.0452 held-out. The single-flip baseline had TVD 0.146 and 0.176, ESS per call 0.0219 and 0.0286. |

## Good to know

- The targets are tiny: an 8-site Ising chain, a $3 \times 3$ Ising grid and a 10-dimensional quadratic binary model. With 4,000 draws over 256 to 1,024 states, even independent draws give a joint TVD of roughly 0.1. The TVD term mostly measures sample size and mixing.
- The score counts log-density and gradient calls alike. A run uses about 9,600 of the 40,000 allowed.
- The method needs a gradient of a continuous extension of $\log p$. It gives no normalizing constant.

## Files

- `discrete_kernel.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the binary targets, exact enumeration, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
