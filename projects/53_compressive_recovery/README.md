# 53 · Compressive-sensing posterior recovery

A gradient-free fit of a quadratic model to $\log p$ values on a fixed design, which yields a Gaussian importance proposal. Sparse recovery (OMP) is one of three candidate model structures.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.863 held-in / 0.983 held-out, baseline 0.840 / 0.679 |
| Score | $\overline{\text{ESS}/M} - 0.2\,\overline{\text{SWD}}$ over the targets of a split, higher is better |

## The idea

Without gradients, you can still learn the shape of $\log p$ by regression on point values. If $\log p(x) \approx c + b^\top x - \tfrac12 x^\top P x$ on a basis of monomials, the fit gives a Gaussian $\mathcal{N}(P^{-1} b, P^{-1})$ with a known normalizer. Compressive sensing says that if few basis terms are active, orthogonal matching pursuit (OMP) recovers them from fewer evaluations than basis terms.

`fit_compressive_bayes` in `compressive_bayes.py` evaluates $\log p$ at 768 points drawn uniformly from $[-2.5, 2.5]^d$. It fits three structures on 75% of the points: diagonal quadratic, OMP-selected terms, and the full quadratic. It scores each by validation mean squared error after a free constant shift. It keeps the diagonal fit unless a richer one cuts the validation error by more than 25%. Then it refits on all points. The harness uses the resulting Gaussian as an importance proposal with $M = 1024$ draws.

## Tricks

- Fitting $\log p$ values up to a free constant removes the unknown $\log Z$. The normalizer of $q$ comes from the fitted precision.
- The fitted precision is projected to be positive definite: eigenvalues below 0.05 are raised. The covariance eigenvalues are then clipped to $[10^{-3}, 36]$ and the mean is clipped to within 5 of the design center. A bad regression still yields a proper, bounded Gaussian.
- The bias toward the diagonal model is a sparsity prior applied at the model-selection level. It raised the held-in score from 0.83 to 0.86 in the last run.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with any Gaussian $q$ is consistent as $M \to \infty$ when $p$ has lighter tails than $q$. |
| Where it can break | A single Gaussian with clipped covariance can have lighter tails than $p$ in some direction, and then the weights have infinite variance. A separated mode that the design does not resolve gets little proposal mass. |
| What the harness checks | No gradient calls, at most 2000 target evaluations including the 1024 for importance sampling, a Monte Carlo estimate of $\int q$ in $[0.75, 1.25]$, no NaNs, unstandardized SWD $\le 2.5$ and mean error $\le 2.5$, wall time $\le 10$ s. |
| Measured | The log holds only the composite scores: 0.863 held-in and 0.983 held-out. ESS and SWD are not logged separately. |

## Good to know

- Both held-out targets (`coupled_ridge_3d`, `anisotropic_4d`) are exactly Gaussian, so a quadratic fit recovers them exactly. The held-out score of 0.983 reflects that. Only the held-in targets (`sparse_poly_2d` with a quartic term, `bimodal_trig_3d` with a cosine term) test non-Gaussian shape.
- The code contains two branches that would add a second Gaussian for a second mode. Both call `_fit_gaussian_omp(..., max_terms=max_terms)`, and `max_terms` is not defined in that scope. The `NameError` is caught by `except Exception`, so the mixture is never built and $q$ is always one Gaussian.
- The method needs only batched $\log p$ values. The harness forbids gradients.
- The reference draws come from sampling-importance-resampling with a $\mathcal{N}(0, 2^2 I)$ proposal and 16,384 points, so the reference is itself approximate.

## Files

- `compressive_bayes.py`: the design, the quadratic fits and the proposal. This is the file the research loop edits.
- `harness.py`: the four targets, the reference sampler, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
