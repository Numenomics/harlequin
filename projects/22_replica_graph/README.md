# 22 · Graph-structured non-reversible replica exchange

Parallel tempering between a learned Gaussian-mixture reference and the target, with a direct swap edge between the reference end and the target end of the ladder.

| | |
| :--- | :--- |
| Output | Correlated draws from the $\beta = 1$ replica (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.966 held-in / 0.913 held-out, baseline -0.255 / -0.492 |
| Score | Round-trip rate $- 2 \times$ mode-weight TVD $- 0.2 \times$ SWD, higher is better |

## The idea

Parallel tempering moves states between separated modes by running replicas at $\pi_\beta \propto p_0^{1-\beta} p^\beta$ and swapping neighbours. Non-reversible PT (NRPT, Syed et al.) uses a deterministic even/odd (DEO) swap schedule so that replicas sweep the ladder instead of diffusing. Its speed depends on how far apart $p_0$ and $p$ are. A variational reference $p_0$ close to $p$ shortens that distance.

`run_parallel_tempering` in `replica_graph.py` fits $p_0$ as a mixture of diagonal Gaussians before sampling. At $\beta = 0$ it draws a fresh state from $p_0$ every round. It adds a swap edge between $\beta = 0$ and $\beta = 1$. When $p_0 \approx p$ that swap is almost always accepted, so the cold replica receives a near-independent draw from $p_0$ in every round.

## Tricks

- Modes are found by 60 runs of clipped gradient ascent (22 steps each) from wide random starts. End points closer than 2.0 are merged, and clusters with fewer than 2 members are dropped.
- Each component's variances come from the diagonal curvature of $\log p$ at its center, by central differences of the gradient. The weights are Laplace masses $w_k \propto p(c_k) \sqrt{\det \Sigma_k}$, one target call per mode.
- The $\beta = 0$ replica is refreshed by an exact draw from $p_0$. That is a Gibbs step on $\pi_0 = p_0$ and keeps the joint invariant.
- Local moves are 3 MALA steps per replica per round on $\pi_\beta$, with step size $0.45 / \sqrt{0.15 + \beta}$.
- The interior ladder is respaced once, after 150 burn-in rounds, so that $\int \sigma_H(\beta)\, d\beta$ is equal between rungs, where $H = \log p - \log p_0$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every move (MALA, exact refresh at $\beta = 0$, Metropolis swaps on any edge) leaves the joint product of $\pi_\beta$ invariant. The cold marginal is $p$ whatever $p_0$ is. |
| Where it can break | A mode that the gradient-ascent search misses, or that is dropped because only one start reached it, is absent from $p_0$. The cold chain then reaches it only through local MALA steps, which on these targets means never. The chain gives no warning. |
| What the harness checks | Mode-weight TVD $\le 0.25$ and SWD $\le 3.0$ against cached reference draws, no NaN, at most 120 000 counted calls per target, wall time $\le 15$ s. |
| Measured | Mode-weight TVD 0.010 held-in and 0.033 held-out. SWD 0.067 held-in and 0.105 held-out. Round-trip rate 1.0 on both. One cold chain of 1350 draws per target. |

## Good to know

- The DEO sweep only swaps pairs $(k, k+1)$ for $k = 1, \dots, K-3$. The pairs next to the two ends are never swapped. The interior replicas are therefore cut off from both ends, and the cold chain is in effect an independence Metropolis sampler with proposal $p_0$, plus local MALA. The adaptive ladder only moves the interior replicas.
- The round-trip rate in the score is computed and returned by the sampler, not by the harness. With the hot-cold swap accepted every round, it is 1.0 by construction.
- Both targets (`gmm_4mode_10d`, `gmm_8mode_20d`) are mixtures of isotropic Gaussians with equal scale. The reference family contains the target exactly, which is why every swap is accepted. On a target outside that family the acceptance would drop.
- It needs $\log p$ and its gradient. It gives no estimate of $\log Z$.

## Files

- `replica_graph.py`: the reference fit and the replica exchange driver. This is the file the research loop edits.
- `harness.py`: runs the sampler, computes mode-weight TVD and SWD, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
