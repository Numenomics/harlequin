# 66 · Bifurcation-tracking homotopy continuation

Mode finding by continuation from a broad Gaussian to the target, with branch splitting along flat Hessian directions. The modes found become a full-covariance Laplace mixture with an exact $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (after importance sampling) |
| Status | PoC. Score 1.484 held-in / 1.484 held-out, baseline 1.464 / 1.439 |
| Score | Mode recall + 0.5 times IS-ESS / M minus 0.2 times SWD, averaged over targets. Higher is better, at most 1.5 |

## The idea

Homotopy continuation follows the maximizers of $H(x, t) = (1 - t)\,(-\lVert x \rVert^2 / 2 s_0^2) + t \log p(x)$ as $t$ goes from 0 to 1. At $t = 0$ there is one maximizer. As $t$ grows, new maximizers appear at bifurcations, where the Hessian of $H$ loses curvature in some direction. If you split a branch at each such point, the branches at $t = 1$ should cover the modes of $p$ without knowing how many there are.

`fit_homotopy_mixture` in `homotopy_bifurcation.py` tracks a pool of branches over 9 equally spaced values of $t$ with $s_0 = 2.5$. It then polishes the survivors with Newton steps on $\log p$ and fits a Laplace Gaussian at each distinct mode. The baseline was multi-start Adam with a diagonal Laplace mixture.

## Tricks

- The pool starts with $\max(24, 3d)$ points: the origin, $s_0 e_i$ for each axis and random draws from $N(0, s_0^2 I)$. One random start is not enough, because the $t = 0$ problem has a single maximizer and every branch would follow the same path.
- The predictor keeps $x$ fixed. The corrector is 4 to 8 Adam-style ascent steps on $H(\cdot, t)$, clipped to $[-8, 8]^d$.
- At $t \in \{0.25, 0.5, 0.75, 1\}$ the code computes the Hessian of $H$ by central differences of the gradient for up to 12 branches. For the two flattest directions with curvature below 0.5, it starts two new branches at $\pm 0.8 v$ (0.6 at $t = 1$). It also adds 6 random perturbations of existing branches.
- Branches closer than 0.6 merge, keeping the higher one, and the pool is capped at 48. Before polishing, 8 fresh random starts are added as a safety net.
- Each mixture weight is proportional to the Laplace evidence $p(\hat x) \lvert \Sigma \rvert^{1/2}$. On well-separated Gaussian modes this gives the right weights with no sampling.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with weights $p/q$ is consistent if $q$ covers $p$. A Gaussian mixture with a component on every mode does that for these targets. |
| Where it can break | The continuation does not detect bifurcations. It splits wherever curvature is weak and relies on random starts and perturbations. A mode that no branch reaches is missing from $q$, and importance sampling cannot recover it, because $q$ has negligible mass there. Non-Gaussian modes get a Gaussian component and lower ESS. |
| What the harness checks | At most 50,000 calls per target. No NaNs. The importance estimate of $\int q$ from the returned $\log q$ lies in $[0.05, 20]$. SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 exact draws. Wall time $\le 10$ s. |
| Measured | Mode recall 1.000 and IS-ESS / M 1.000 held-in and held-out. The scores imply a mean SWD of about 0.08. Wall time 0.30 s. |

## Good to know

- The targets are isotropic Gaussian mixtures with equal weights, 4 to 8 modes, $\sigma = 0.45$ and centres at least 1.8 apart in $[-2, 2]^d$. A Laplace mixture is exact for such a target up to overlap between components. The baseline already reached recall 1.0, so the gain came from ESS and SWD.
- The recall check counts a mode as found if any sample lies within $2.5 \sigma \sqrt d$ of its centre. That radius is 2.8 to 3.6, larger than the minimum separation of 1.8, so a sample near one mode can also count for a neighbour.
- The harness uses the $\log q$ values that the solver returns with its samples. It does not evaluate $q$ itself, and the normalization check accepts any estimate within a factor of 20 of 1.
- It needs gradients. Hessians come from finite differences of gradients, at $2d$ gradient calls each.
- The mixture weights give $\log Z$ estimates as a by-product, but the code does not return them.

## Files

- `homotopy_bifurcation.py`: the continuation, the splitting, the Newton polish and the mixture. This is the file the research loop edits. `_newton_corrector` and `_grad_hess_homotopy` are defined but not called.
- `harness.py`: the mixture targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
