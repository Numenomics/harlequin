# 37 · Topological wormhole samplers

An MCMC sampler for separated multimodal targets that finds the modes by multi-start gradient ascent, then alternates local HMC with Metropolis-Hastings jumps that translate the state from one mode to another.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.764 held-in / 0.775 held-out, baseline $-1.12$ / $-0.681$ |
| Score | Mode switch rate per step minus $2 \times$ mode-weight TVD minus $0.2 \times$ SWD, higher is better |

## The idea

HMC cannot cross the low-density gaps between well-separated modes, so the chain sees one mode and the mode weights come out wrong. A wormhole move jumps directly between known modes and lets a Metropolis-Hastings test decide whether to keep the jump.

`run_wormhole_sampler` in `wormhole_sampler.py` first runs gradient ascent from 48 random starts drawn from $N(0, 6^2 I)$, with a budget of 6000 evaluations. It clusters the end points within distance 1 and keeps clusters reached from at least 2 starts as the mode skeleton $c_1, \dots, c_K$. Each of 8 chains starts at a random discovered mode. Every step does one HMC move (5 leapfrog steps, $\epsilon = 0.2$) and one wormhole move: label $x$ by its nearest centre $c_i$, pick $j \ne i$ uniformly, propose $y = x + c_j - c_i$, and accept with $\min(1, p(y)/p(x))$.

## Tricks

- The translation keeps the offset from the centre: $y - c_j = x - c_i$. Where modes have the same local shape, $p(y)/p(x)$ is close to the ratio of mode weights, so most jumps are accepted.
- The jump is reversible only if the reverse move is available. The code checks that $y$ is nearest to $c_j$. If it is not, the move is rejected. With that check the proposal probability is $1/(K - 1)$ in both directions and the plain ratio $p(y)/p(x)$ is the correct acceptance.
- The mode skeleton is fixed before sampling starts, so the wormhole kernel does not adapt during the run.
- The run length is sized to the evaluations left after discovery, within the 50,000 limit.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC and the wormhole move each leave $p$ invariant, and so does their composition. Draws are exact in the limit of long chains, whatever the quality of the mode skeleton. |
| Where it can break | A mode that the ascent does not find gets no wormhole, and HMC alone will rarely reach it. That mode then gets too little weight, with no warning. Modes with different shapes accept few jumps, because the translated point lands in the tail of the new mode. |
| What the harness checks | No NaNs. At most 50,000 evaluations per target. SWD $\le 2.5$ and mean error $\le 2.5$ against cached exact draws. Wall time $\le 10$ s. |
| Measured | Mode switch rate 0.795 held-in and 0.839 held-out. Mode-weight TVD 0.007 and 0.025. SWD 0.085 and 0.070. |

## Good to know

- Both targets are Gaussian mixtures with the same isotropic standard deviation 0.6 in every component, with centres 8 apart. A translation maps each component exactly onto another, which is the best case for this move.
- The switch-rate term grows with every switch, whether or not the switch frequencies are right. Independent exact draws from the 4-mode target would switch at rate $1 - \sum_k w_k^2 = 0.73$. The sampler switches at 0.795, so the term rewards anti-correlated jumps. The TVD term carries the accuracy signal.
- Mode discovery depends on the start scale of 6 covering every basin. A target with modes far outside that range would need a different start distribution.
- The method needs gradients of $\log p$ and gives no $\log Z$.

## Files

- `wormhole_sampler.py`: mode discovery, the wormhole move and local HMC (`run_wormhole_sampler`). This is the file the research loop edits.
- `harness.py`: the target wrapper with the evaluation budget, the mode metrics, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
