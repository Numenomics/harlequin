# 87 · Discrete-jump flow matching (CTMC)

Weighted particles and a $\log Z$ estimate for small binary Ising models. The code is still the baseline: annealed importance sampling (AIS) with Gibbs-with-gradients (GWG) moves.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.616 held-in / 0.647 held-out |
| Score | Mean ESS fraction of the final weights minus 0.5 × mean $\lvert \log \hat Z - \log Z \rvert$, higher is better |

## The idea

The brief asks for energy-based discrete flow matching: a continuous-time Markov chain (CTMC) bridge from a simple distribution on $\{0,1\}^D$ to the target, trained without samples, with exact Radon-Nikodym (Girsanov) importance weights on its paths. None of that is built yet.

The baseline is AIS. It starts from uniform Bernoulli(0.5) draws with $\log Z_0 = D \log 2$ and walks a linear schedule of 25 inverse temperatures $\beta$ from 0 to 1. At each step every particle gains the weight $(\beta_t - \beta_{t-1}) \log \tilde p(x)$ and then makes one Metropolis-Hastings move invariant for $\tilde p^{\beta_t}$. The estimate is $\log \hat Z = \log Z_0 + \operatorname{logsumexp}(\log w) - \log N$.

## Tricks

- The move is a single-site GWG proposal. The flip probability of bit $j$ is a softmax of $\tfrac{1}{2} \beta (1 - 2x_j) \partial_j \log \tilde p$, a first-order guess at the change in log density. The reverse proposal probability enters the acceptance ratio, so the move leaves $\tilde p^{\beta}$ invariant.
- Nothing further is built. There is no resampling, no adaptive schedule and no flow.

## Guarantees

| | |
| :--- | :--- |
| In theory | AIS gives an unbiased estimate of $Z$ for any number of particles, and its weighted particles are consistent for expectations as the number of particles grows. |
| Where it can break | With one flip per temperature and 25 temperatures, the chain may not mix at each level. That costs variance in $\hat Z$ and particle diversity. It does not bias $\hat Z$. |
| What the harness checks | Over 3 seeds per target, $\hat Z$ must lie within 5 standard errors of the true $Z$ from full $2^D$ enumeration. Finite, normalized weights, no NaNs. At most 50,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.660, mean $\lvert \log \hat Z - \log Z \rvert$ 0.089. Held-out: ESS fraction 0.670, error 0.047. Wall 0.10 s. |

## Good to know

- The targets are small and easy: 8 to 12 spins with couplings and fields drawn with standard deviation 0.25. Two of them add a three-spin factor on the first three spins. Full enumeration gives the exact $\log Z$.
- The unbiasedness gate uses only 3 seeds and a 5-sigma tolerance, so it fails only for large errors.
- No gate looks at the particles themselves. There is no SWD or marginal check, only weight ESS and $\log Z$.
- The gradient is that of the quadratic energy extended to the continuous cube. The method needs that gradient or a cheap way to score single flips.
- A run uses $2 \times 25 \times 64 = 3200$ evaluations per seed, well under the budget.

## Files

- `discrete_energy_fm.py`: the AIS-GWG sampler. This is the file the research loop edits.
- `harness.py`: the Ising targets, the exact enumeration, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
