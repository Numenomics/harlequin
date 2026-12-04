# 43 · Causal DAG-aware interventional proposals

A Gibbs sampler for linear-Gaussian Bayesian DAG models that reads the graph, edge weights and noise scales from the target and draws each node from its exact Markov-blanket conditional.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.87e6 held-in / 1.64e6 held-out, baseline 139 / 75 |
| Score | Min-ESS per 1000 density evaluations $- 0.5 \cdot$ SWD, higher is better. See the note below: the new sampler makes no evaluations, so the number is not a rate. |

## The idea

The baseline is HMC that ignores the graph. The brief proposes structure-aware moves: ancestral or Gibbs blocking, Markov-blanket updates, or graph-shaped preconditioning. The code takes the Markov-blanket route.

In a linear-Gaussian DAG, node $i$ has prior $x_i \sim \mathcal N(\sum_j W_{ij} x_j, \sigma_i^2)$, and the observed nodes add a Gaussian likelihood. The full conditional of $x_i$ given the rest depends only on its Markov blanket (parents, children, children's other parents) and is Gaussian with precision $1/\sigma_i^2 + \sum_{k \in \mathrm{ch}(i)} W_{ki}^2/\sigma_k^2$ plus $1/\sigma_y^2$ when $i$ is observed. `run_dag_sampler` precomputes these precisions from `target.adj`, `weights_mat`, `sigma_node`, `obs_idx`, `y` and `sigma_y`, and then runs systematic-scan Gibbs.

## Tricks

- Sweeps alternate between topological order and reverse topological order. A forward-then-backward pair is a palindromic scan, so each pair is a reversible kernel.
- Each kept draw is separated by 10 sweeps, after 100 burn-in sweeps. Draws are close to independent: min-ESS is about 1,870 of 2,000 draws held-in and 1,640 held-out.
- The conditional precision does not depend on the current state, so it is computed once. Each node update costs a few dot products.

## Guarantees

| | |
| :--- | :--- |
| In theory | Gibbs with exact full conditionals leaves the posterior invariant and is ergodic for a Gaussian with positive definite precision. |
| Where it can break | The conditionals are derived for a linear-Gaussian DAG with known weights and noise scales. On any other model (nonlinear links, unknown weights, non-Gaussian noise) the formulas are wrong and the chain targets the wrong distribution, with no check against $\log p$. |
| What the harness checks | No NaNs, chain shape, at most 50,000 density evaluations per target, SWD $\le 2.0$ and mean error (norm over $\sqrt d$) $\le 2.0$ (`gate_asymptotic_exact`), wall time $\le 10$ s. |
| Measured | SWD 0.030 held-in and 0.032 held-out, against 2048 exact reference draws. 4 chains of 500 draws. Zero density evaluations. |

## Good to know

- The harness divides ESS by `max(eval_count, 1)`. The sampler never calls `log_prob`, so the denominator is 1 and the score is $1000 \times$ min-ESS. The scores of $10^6$ come from this, not from a faster sampler. They are not comparable with the baseline's ESS rate.
- The sampler needs the full generative model as data. It never uses $\log p$ or its gradient, so it is not a black-box method.
- The targets (`causal_dag_8d`, `causal_dag_16d`) have a Gaussian posterior in closed form. The same attributes would also allow exact i.i.d. sampling.
- Nothing in the code performs interventions (do-operations), although the title promises them. It gives no $\log Z$.

## Files

- `dag_sampler.py`: the Markov-blanket Gibbs sampler (`run_dag_sampler`). This is the file the research loop edits.
- `harness.py`: the DAG targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
