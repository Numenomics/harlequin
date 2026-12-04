# 89 · Sparse-grid spectral Fokker-Planck solver

Deterministic estimates of $\log Z$, the mean, the covariance and a 95% quantile for 2- to 6-dimensional targets. The code is still the baseline: tensor-product Gauss-Hermite quadrature around the MAP.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T3`, tunable bias |
| Status | Baseline only. Score -0.122 held-in / -0.492 held-out |
| Score | Minus the mean over targets of $\lvert \log \hat Z \text{ error} \rvert$ + RMS mean error + RMS covariance error + $\lvert q_{95} \text{ error} \rvert$, higher is better |

## The idea

The brief asks for a spectral solver: expand the stationary density of the Fokker-Planck equation in eigenfunctions or Hermite polynomials (a Hermite-Galerkin method), or integrate with Smolyak sparse grids or a per-mode Gauss-Hermite mixture. The answer should use no random numbers. None of the spectral or sparse-grid parts is built yet.

The baseline finds the MAP with at most 30 L-BFGS-B iterations from the origin and takes forward differences of the gradient for the diagonal Hessian. It places a tensor-product Gauss-Hermite grid on $N(\mu, \operatorname{diag}(s^2))$ and treats each node as an importance-weighted point with weight $w_{GH} \, p(x)/q(x)$. The sum of the weights is $\hat Z$. The normalized weights give the mean, the covariance and the weighted 95% quantile of coordinate 0.

## Tricks

- The grid order falls with dimension to stay cheap: 7 points per axis in 2D, 5 up to 4D, 3 above. That is 49, 625 and 729 nodes.
- Curvatures are floored at 0.2 so the scale stays finite.
- Nothing further is built. The grid sits on one mode and has no sparse or adaptive structure.

## Guarantees

| | |
| :--- | :--- |
| In theory | Gauss-Hermite quadrature converges as the order grows for smooth integrands with Gaussian-type tails. The bias is set by the order, which is the `T3` sense of tunable. |
| Where it can break | On the bimodal targets L-BFGS-B goes to one mode and the grid, with scale about 0.7, covers the other one poorly. The mean, covariance and $\log Z$ are then biased with no warning. The 3-point grid in 6D gives coordinate 0 only three distinct values, so the quantile is coarse. |
| What the harness checks | The solver runs twice and must return identical outputs to within $10^{-12}$. Finite outputs, at most 50,000 evaluations per target, wall $\le 10$ s. A `T4`-style check that held-in and held-out scores are finite and the held-out score is at least $-10^6$. |
| Measured | Mean summed error 0.122 held-in and 0.492 held-out. Wall 0.01 s. |

## Good to know

- No gate bounds the error. Any finite, repeatable output passes.
- The determinism gate checks that two runs agree. A solver that draws from a fixed-seed random generator would pass it.
- The targets are products of 1D densities: a skewed quartic in 2D and 4D, and a two-component Gaussian mixture along coordinate 0 in 4D and 6D. A diagonal Hessian is exact for them. The true values are closed-form or come from fine 1D grids.
- The quantile is only ever measured on coordinate 0.
- The method needs gradients of $\log p$ for the MAP and the curvature.

## Files

- `spectral_fp.py`: the quadrature solver. This is the file the research loop edits.
- `harness.py`: the targets, the reference values, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
