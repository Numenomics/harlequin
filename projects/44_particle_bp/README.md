# 44 · Decentralized particle belief propagation

Damped Gaussian belief propagation plus Gibbs sampling on pairwise Gaussian Markov random fields, with the output draws moment-matched to the BP mean and a Gibbs covariance estimate.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.037 held-in / -0.039 held-out, baseline -0.072 / -0.068 |
| Score | $-(\mathrm{SWD} + 0.5 \cdot \text{marginal error})$, higher is better, 0 is perfect |

## The idea

Belief propagation computes marginals by passing local messages along graph edges. Particle BP represents the messages with weighted particles. The baseline is a mean-field approximation that treats nodes as independent.

The targets here are Gaussian MRFs with potentials $\exp(-\tfrac12 P_i x_i^2 + h_i x_i)$ and $\exp(J_{ij} x_i x_j)$, and the target exposes `node_prec`, `h`, `J` and `edges`. So `run_particle_bp` uses Gaussian BP in information form, where each message is two numbers, and no particles. On a loopy Gaussian graph, converged BP gives exact means but not exact variances, and BP gives no cross-node correlations. Joint draws come from systematic-scan Gibbs with the exact local conditionals $x_i \mid x_{-i} \sim \mathcal N((h_i + \sum_{j \in N(i)} J_{ij} x_j)/P_i,\ 1/P_i)$, started at the BP mean.

## Tricks

- Messages are damped by 0.5 (a convex combination with the previous value) for up to 200 sweeps, for stability on the loopy $3 \times 3$ grid.
- A second, longer Gibbs run (4 chains of 2,000 kept draws) estimates the covariance $\hat\Sigma$. The 2,000 output draws are then whitened and recolored so that their empirical mean is exactly the BP mean and their empirical covariance is exactly $\hat\Sigma$. This cut the marginal error from 0.016 to 0.007 held-in.
- Gibbs runs all chains in parallel as vectors, with 500 burn-in sweeps and thinning by 2.

## Guarantees

| | |
| :--- | :--- |
| In theory | The Gibbs chain alone is asymptotically exact for the Gaussian MRF. Converged Gaussian BP gives exact means. The moment-matched output has the right first two moments up to the Monte Carlo error in $\hat\Sigma$. |
| Where it can break | The moment-matching step is a data-dependent linear map applied to all draws at once, so the output is no longer a Markov chain and is exact only for a Gaussian target. Loopy Gaussian BP can fail to converge when the walk-summability condition fails, and the code does not check convergence. |
| What the harness checks | No NaNs, chain shape, all draws within $\pm 10^4$, sample covariance minimum eigenvalue $> 10^{-4}$, held-out score $\ge -10$ (`gate_t4_projection_generalization`), wall time $\le 10$ s. There is no evaluation budget. |
| Measured | SWD 0.034 and marginal error 0.007 held-in, SWD 0.034 and marginal error 0.010 held-out, against 2048 exact reference draws. |

## Good to know

- The sampler never calls `log_prob`. It reads the potentials directly, so it needs a Gaussian MRF with known parameters.
- The targets are small (`chain_mrf_8d`, `grid_mrf_3x3`), so the remaining error is about the size of the Monte Carlo noise in the 2048 reference draws.
- The marginal error averages the absolute error of the means and of the standard deviations. Moment matching drives the output's own moment noise to zero, which the score rewards directly.
- The output type is a chain, but after moment matching the 4 "chains" are one transformed cloud. ESS is not measured here. It gives no $\log Z$.

## Files

- `particle_bp.py`: Gaussian BP, the Gibbs sampler and the moment matching (`run_particle_bp`). This is the file the research loop edits.
- `harness.py`: the MRF targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
