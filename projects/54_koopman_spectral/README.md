# 54 · Koopman-operator spectral samplers

A short MALA burst, an EDMD fit of the Koopman operator on its transitions, and a Gaussian plus Student-t mixture proposal built from the spectral output for importance sampling.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.146$ held-in / $-0.196$ held-out, baseline $-0.190$ / $-0.122$ |
| Score | $\overline{\text{ESS}/M} - 0.2\,\overline{\text{SWD}} - 0.1\,\overline{\min(\hat k, 2)}$, higher is better |

## The idea

The Koopman operator of a Markov kernel acts on observables: $(\mathcal{K} f)(x) = \mathbb{E}[f(x_{t+1}) \mid x_t = x]$. Extended dynamic mode decomposition (EDMD) approximates it by a matrix $K$ on a dictionary $\psi(x)$, fitted by least squares on transition pairs. Eigenvalues near 1 belong to the stationary distribution and to slow, metastable modes. The plan is to read off where the posterior mass is, and how it splits into modes, from a short and unconverged run.

`koopman_importance_sample` in `koopman_sampler.py` runs 5 MALA chains of 180 steps (905 gradient calls) and keeps the transitions after step 30. It fits $K$ by ridge regression on a dictionary of constant, linear, Gaussian RBF, random Fourier and score features. It turns the left eigenvector with eigenvalue closest to 1 into per-snapshot weights, blends them 50/50 with weights $\propto p(x_t)$, and clusters the snapshots by k-means on the leading eigenfunctions. Each cluster becomes a Gaussian component. A global Gaussian and Student-t copies with 3 or 4 degrees of freedom widen the tails. The harness computes $w = p/q$ on 1024 draws.

## Tricks

- The 35 RBF centers come from farthest-point sampling of the snapshots, started at the highest-$\log p$ point. This spreads the dictionary over every region the chains visited and gave the best held-in score.
- Score features: the gradient direction $\nabla \log p / (\lVert \nabla \log p \rVert + 1)$ is projected onto 8 random directions and added to the dictionary. The gradients come free with each MALA step.
- The MALA drift clips the gradient norm at 15, which keeps chains started at scale 3.5 from blowing up.
- Student-t tails and a global component with weight 0.25 inside the Gaussian part bound $p/q$ in the tails away from the clusters.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling is consistent as $M \to \infty$ if draws come from $q$ and $q$ covers $p$. The EDMD step only shapes $q$, so its errors cost efficiency, not consistency. |
| Where it can break | `_sample_mixture` draws 65% of samples from the Gaussian part, but `log_q_fn` is built with weight 0.60. The draws come from a slightly different density than the one `log_q` reports, so the weights are off by a factor between 0.875 and 1.083 and the estimates are biased. The eigenvector-to-weight map is a softmax heuristic. |
| What the harness checks | At most 1000 target calls in the fit, `log_q_fn(samples)` equal to the returned `log_q`, a bridge-sampling check of $\int q = 1$, no NaNs, wall time $\le 20$ s. SWD and $\hat k$ are scored but not gated. |
| Measured | Held-in: ESS/M 0.048, standardized SWD 0.46, $\hat k$ 1.01. Held-out: ESS/M 0.027, SWD 0.60, $\hat k$ 1.02. Means over 3 replicates of 1024 draws. |

## Good to know

- $\hat k > 0.7$ on both splits means the importance weights are not reliable at this sample size. ESS/M is under 5%.
- The best run improved held-in but did worse held-out than the baseline ($-0.196$ against $-0.122$).
- The bridge-sampling normalization check cannot see the 0.60 against 0.65 mismatch, because it uses the returned draws as if they came from `log_q_fn`.
- MALA chains started from $\mathcal{N}(0, 1)$ and $\mathcal{N}(0, 3.5^2)$ find only the modes they fall into. Clustering cannot add a mode the chains never visited.
- The method needs $\nabla \log p$. It gives a $\log Z$ estimate through the weights, though the harness does not record one.

## Files

- `koopman_sampler.py`: MALA burst, EDMD fit, spectral clustering and mixture proposal. This is the file the research loop edits.
- `harness.py`: the budgeted fit, the normalization check, importance weights and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
