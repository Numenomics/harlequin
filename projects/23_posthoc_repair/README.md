# 23 · Post-hoc posterior repair operators

A repair step that takes a broken Gaussian approximation (Laplace or mean-field ADVI with Pareto $\hat k > 0.9$) and returns a Student-t mixture that works better as an importance sampling proposal, using at most 500 target calls.

| | |
| :--- | :--- |
| Output | Normalized proposal with `sample` and `log_prob` (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.412 held-in / 0.776 held-out, baseline 0.091 / 0.565 |
| Score | Fraction of problems with $\hat k < 0.5$, plus $0.5 \times$ mean IS ESS fraction, minus $0.1 \times$ mean $\min(\hat k, 2)$, higher is better |

## The idea

A Gaussian approximation that is too narrow, shifted, or missing correlations gives importance weights $p/q$ with an infinite-variance tail. PSIS diagnoses this with the Pareto shape $\hat k$ of the largest weights. Values above 0.7 make the estimates unreliable. The cheap fix is a defensive mixture proposal: mix the approximation with something wider and heavier-tailed, so that $p/q$ stays bounded in the tails.

`repair_proposal` in `repair.py` builds a set of Student-t candidates from importance-weighted moments. It then picks a two-component defensive mixture by scoring each candidate with the harness's own composite, computed on a pool of draws whose target values it already has.

## Tricks

- An anchor component comes first. The code draws 100 points from a Student-t ($\nu = 5$) with the broken covariance inflated by 2.25. It refits mean and covariance by importance-weighted moments, shrunk toward the inflated covariance with weight $\text{ESS} / (\text{ESS} + 10)$, capped at 0.7.
- A broad diagnostic pool of 140 points comes from a Student-t ($\nu = 5$) with variance inflated by 4. It reaches tails the anchor does not. Every later choice reuses these 140 target values, so the search costs no further calls.
- From that pool, the code fits 72 candidates: three shrinkage caps (0.4, 0.7, 0.95), six covariance scales (1 to 5), and four tail indices ($\nu = 3, 5, 10, \infty$).
- Each candidate is mixed with the anchor at weight $\pi \in \{0.25, 0.5, 0.75, 1\}$. For each mixture the code computes $\hat k$ and ESS on the pool, with importance weights against the mixture density, and keeps the best. If none beats the anchor alone, it returns the anchor.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with any proposal whose support covers $p$ is consistent. A Student-t component with heavier tails than $p$ also gives finite weight variance. |
| Where it can break | Many problems still have $\hat k \ge 0.5$ (61% held-in). There the IS estimates converge slowly or have infinite variance, with no error at all from the code. The selection uses only 140 draws. A $\hat k$ estimate from 140 weights is noisy, so the chosen mixture can be worse than its pool score suggests. |
| What the harness checks | At most 500 target calls during the repair. `sample` and `log_prob` make no target calls, `sample` differs across keys, output finite, a rough normalization check ($\lvert \log E_q[r/q] \rvert \le 4$ for a Gaussian $r$ fitted to proposal draws), wall time $\le 30$ s over 30 problems. |
| Measured | $\hat k < 0.5$ on 39% of held-in and 75% of held-out problems. Mean capped $\hat k$ 0.668 held-in and 0.504 held-out. Mean ESS fraction 0.179 and 0.154 of 512 draws. Mean of 217 target calls per problem. |

## Good to know

- The candidate search maximizes the same composite that the harness scores, on a small pool. The score is therefore partly a measure of how well the pool predicts the harness's 512 fresh draws.
- Held-in problems are hard: Neal's funnel (10-d and 50-d), Rosenbrock, a 4-mode GMM, a 100-d ill-conditioned Gaussian, and eight schools. A unimodal Student-t mixture cannot fit the multimodal or funnel shapes, so $\hat k$ stays high there.
- It uses only `log_prob`. Two tried additions (gradient-guided mode recentering and quadratic warps) did not change the score. They are not in the code.
- The notes of the best run say "finer mixing-weight grid". The current grid is $\{0, 0.25, 0.5, 0.75, 1\}$.
- The normalization gate allows a factor of up to $e^4$, so it catches gross errors only.

## Files

- `repair.py`: the repair method and the Student-t and mixture proposal classes. This is the file the research loop edits.
- `harness.py`: loads the broken approximations, counts target calls, checks the proposal, computes $\hat k$, ESS and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
