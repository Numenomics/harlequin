# 94 · Multi-loop Feynman-diagrammatic perturbative Bayes

Estimates $\log Z$, the posterior mean, and the marginal variances from higher-order derivatives using a 2-loop 2PI Feynman-diagrammatic expansion.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | Score -0.018 held-in / -0.031 held-out (baseline -0.323 / -0.588) |
| Score | Minus the mean over targets of $\lvert \log \hat Z \text{ error} \rvert$ + RMS mean error + RMS variance error, higher is better |

## The idea

Around an expansion point $\mu$, write $\log p(\mu + \delta) = \log p(\mu) + g^\top \delta - \tfrac12 \delta^\top H \delta + \tfrac16 T[\delta^3] + \tfrac{1}{24} U[\delta^4] + \dots$ with propagator $G$. The 1-loop Laplace approximation stops at the quadratic term at the MAP.

`estimate_feynman_bayes` in `feynman_bayes.py` implements the 2-Particle-Irreducible (2PI) effective action up to 2 loops. Starting from the L-BFGS-B MAP estimate, it runs up to 4 fixed-point iterations of the 1-loop Dyson-Schwinger equations:
$G^{-1} = H(\mu) - \tfrac12 M(\mu, G)$ and $g(\mu) + \tfrac12 T(\mu):G = 0$, where $M_{ij} = U_{ijkl} G_{kl}$. Solving these self-consistent equations resums the figure-eight (daisy) and tadpole (lollipop) diagrams to all orders and shifts $\mu$ from the MAP to the 1-loop tadpole-cancelled mean.

At the converged $(\mu, G)$, the code evaluates the 2PI 1-loop evidence functional $\log Z_{\text{2PI}}$ and adds the remaining 2-loop sunset vacuum diagram $\tfrac{1}{12} \operatorname{Tr}(S_{\text{sunset}} G)$ plus any residual dumbbell $\tfrac12 r^\top G r$, where $r = g(\mu) + \tfrac12 T(\mu):G$. For the posterior variance, it applies Dyson resummation $(H_{\text{eff}} - \Pi_{\text{rem}})^{-1}$ using the 1PI sunset self-energy $\tfrac12 S_{\text{sunset}}$ and the residual 1PI tadpole-on-propagator term $T_{ijk} (G r)_k$.

## Tricks

- `_hessian_logp` computes the full Hessian by central finite differences of `target.value_and_grad` with step `eps = 1e-4`.
- `_third_order_tensor` computes $T_{ijk}$ by central differences of `_hessian_logp` with step `h = 2e-3`, then symmetrizes over all 6 index permutations.
- `_fourth_order_contraction` computes $M_{ij} = U_{ijkl} G_{kl}$ in $O(d)$ Hessian evaluations instead of $O(d^2)$ by taking second directional differences along the eigenvectors of $G$ with step `h = 3e-3`.
- `_stabilize_pd` shifts any non-positive eigenvalues of $H_{\text{eff}}$ above `1e-8` before matrix inversion.
- Per-mode damping in the eigenbasis of $G$ clamps both the Dyson-Schwinger Newton step and the 2-loop sunset contribution `mode_2loop / (1 + 0.25 * |mode_2loop|)`. Because the damping acts per eigenmode rather than on the summed scalar, $\log Z$ stays extensive when independent subsystems are combined and stays invariant under orthogonal rotations.
- If $H_{\text{eff}} - \Pi_{\text{rem}}$ loses positive definiteness, the variance falls back to the linearized correction $\operatorname{diag}(G + G \Pi_{\text{rem}} G)$ with a positivity floor of `1e-10` times the base variance.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact for any Gaussian target. For smooth non-Gaussian targets, the 2PI Dyson-Schwinger equations resum all figure-eight and tadpole diagrams, and the 2-loop sunset removes the leading cubic error. At fixed sample size a residual truncation gap remains (`T4`). |
| Where it can break | Multimodal posteriors or non-smooth densities violate the single-basin Taylor expansion. Strong higher-order couplings beyond quartic can cause the asymptotic loop series to overshoot. Finite-difference steps (`1e-4` to `3e-3`) can lose accuracy on extreme scales. |
| What the harness checks | Finite `log_Z`, `mean`, and `var` with matching shapes. All variances strictly positive. Wall time at most 1.0 s per model. No evaluation count cap and no accuracy threshold. |
| Measured | Held-in: $\log Z$ error 0.0052, mean error 0.0056, variance error 0.0071 (score -0.018). Held-out: $\log Z$ error 0.0165, mean error 0.0058, variance error 0.0086 (score -0.031). Wall 0.21 s total across 4 models. |

## Good to know

- The benchmark targets are products of 1D densities $\exp(-\tfrac12 a_i (x_i - y_i)^2 - c_{3,i} x_i^3 - c_{4,i} x_i^4)$, so their Hessians and vertex tensors are diagonal. `feynman_bayes.py` does not assume diagonality; it operates on full matrices and tensors and matches to `2e-8` under arbitrary orthogonal rotations.
- Ground truth comes from 61-point Gauss-Hermite quadrature per dimension.
- The method requires a first-order oracle (`target.value_and_grad`) and builds second, third, and contracted fourth derivatives via nested finite differences. Cost grows as $O(d^2)$ gradient evaluations per Dyson-Schwinger iteration.
- Scope is strictly local around a single mode.

## Files

- `feynman_bayes.py`: the 2-loop 2PI Feynman estimator.
- `harness.py`: the targets, quadrature truth, gates, and scoring. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
