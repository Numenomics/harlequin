# 94 · Multi-loop Feynman-diagrammatic perturbative Bayes

Estimates of $\log Z$, the posterior mean and the marginal variances from derivatives at the MAP. The code is still the baseline: the plain Laplace approximation, which is the 1-loop term.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | Baseline only. Score -0.323 held-in / -0.588 held-out |
| Score | Minus the mean over targets of $\lvert \log \hat Z \text{ error} \rvert$ + RMS mean error + RMS variance error, higher is better |

## The idea

Write $\log p(\mu + \delta) = \log p(\mu) - \tfrac12 \delta^\top H \delta + V_3(\delta) + V_4(\delta) + \dots$ around the MAP $\mu$. The Laplace approximation keeps only the Gaussian part. The brief asks for the next order of perturbation theory with $G = H^{-1}$ as the propagator. The 2-loop vacuum diagrams (the figure-eight $\sim V_4 G^2$ and the sunset $\sim V_3^2 G^3$) correct $\log Z$. A tadpole shifts the mean from the MAP, and a self-energy corrects the variance. None of those corrections is built yet.

The baseline finds the MAP with at most 100 L-BFGS-B iterations. It builds the full Hessian from central differences of the gradient, with step $10^{-4}$, and returns $\log \hat Z = \log p(\mu) + \tfrac{d}{2} \log 2\pi - \tfrac12 \log \det H$, the mean $\mu$ and the variances $\operatorname{diag}(H^{-1})$.

## Tricks

- The Hessian is symmetrized after the finite differences. A Hessian that is not positive definite raises an error and fails the run.
- Nothing further is built. The cubic and quartic vertices are never computed, so the skew and the quartic terms of the targets enter only through the MAP location and the curvature there.

## Guarantees

| | |
| :--- | :--- |
| In theory | The Laplace approximation is exact for a Gaussian. For a smooth posterior that concentrates, its relative error shrinks as the data grow. Each added loop order removes one more order of that error. At fixed data the gap does not close, which is the `T4` sense. |
| Where it can break | The MAP is not the mean on skewed targets. Away from the MAP the cubic and quartic terms change the shape, so $H^{-1}$ misstates the variance. Perturbation series in $V_3, V_4$ are asymptotic, so adding orders can make things worse when the non-Gaussian terms are large. |
| What the harness checks | Finite $\log Z$, mean and variance of the right shape. All variances $> 0$. Wall $\le 1.0$ s per model. There is no evaluation budget and no bound on the error. |
| Measured | Held-in: $\log Z$ error 0.161, mean error 0.098, variance error 0.064. Held-out: $\log Z$ error 0.398, mean error 0.100, variance error 0.091. Wall 0.01 s. |

## Good to know

- Every target is a product of 1D densities $\exp(-\tfrac12 a_i (x_i - y_i)^2 - c_{3,i} x_i^3 - c_{4,i} x_i^4)$. The Hessian is diagonal and the vertices have no cross terms. Higher-order corrections are easier here than on a general posterior.
- The truth comes from 61-point Gauss-Hermite quadrature per dimension, which is close to exact for these smooth 1D integrands.
- No gate depends on accuracy. Any finite answer with positive variances inside the time limit passes.
- On these product targets the $\log Z$ error is a sum of per-coordinate errors, so it tends to grow with dimension. The held-out targets have 8 and 10 dimensions.
- The method needs gradients. The planned corrections would need third and fourth derivatives, by finite differences or directional derivatives.

## Files

- `feynman_bayes.py`: the Laplace estimator. This is the file the research loop edits.
- `harness.py`: the targets, the quadrature truth, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
