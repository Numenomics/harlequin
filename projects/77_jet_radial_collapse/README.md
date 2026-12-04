# 77 · Taylor-mode AD radial-ray collapse

An importance-sampling proposal in whitened polar coordinates $\theta = \mu + r L u$. Along each of 128 random rays, `jax.experimental.jet` gives exact first and second derivatives of $\log p$ in $r$, and these set a 1D radial density per ray.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.923 held-in / -1.57 held-out, baseline -1.60 / -2.24 |
| Score | Mean IS-ESS fraction $- 0.1 \times$ mean $\min(\hat k, 2) - 0.2 \times$ mean SWD, higher is better |

## The idea

A Gaussian proposal fitted at the mode puts its mass at the wrong radius on funnels, banana shapes and heavy tails. In polar coordinates the hard part becomes a 1D problem per direction: where along the ray, after the $r^{d-1}$ Jacobian, the mass sits and how wide it is.

`fit_and_sample` in `jet_radial_collapse.py` picks a center $\mu$ (the origin or a 60-step Adam MAP estimate) and a dense whitening $L$ from a finite-difference Hessian at that center. For each ray direction $v = L u_k$ it runs 6 damped Newton steps in $t = \log r$ on $h(t) = \log p(\mu + e^t v) + d\,t$, using the jet derivatives. The peak $t^\ast_k$ and the curvature $h''(t^\ast_k)$ give a per-ray component in $t$: a truncated normal core (weight 0.82) plus one 3.2 times wider (weight 0.18). A Laplace estimate of the ray's mass, $Z_k$, weights the component.

## Tricks

- The jet derivatives along a ray cost one Taylor-mode pass per Newton step, with no nested autodiff.
- Folding the $r^{d-1}$ Jacobian into $h(t)$ puts each component on the radial shell where the mass is. A component at the mode would put it at the wrong radius in high $d$.
- Kernel coupling: a draw first takes a uniform direction $u$, then a component with weight $\propto e^{\kappa\, u \cdot u_k} Z_k$. The density sums the same weights and divides by their sum, so $\log q$ stays exactly normalized for every $\kappa$, while radius follows direction.
- The code tries 2 centers and 3 values of $\kappa$ and keeps the proposal with the highest realized importance-sampling ESS.
- Moment re-whitening: up to 2 rounds rescale $L$ (and $\mu$) per coordinate by the ratio of importance-weighted to raw spread, clipped to $[1/3, 3]$. A round is kept only if ESS rises.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is a normalized density with exact $\log q$. Self-normalized importance sampling with $q$ is consistent as the sample size grows, if $q > 0$ wherever $p > 0$. |
| Where it can break | The support of $q$ is bounded. Each component is truncated to $r \in [0.02, 40]$ in whitened units and to $\pm 6$ of its own scale. Target mass outside that range is never proposed, which biases the estimate silently, most on heavy tails. |
| What the harness checks | No NaNs, the right shapes, finite $\hat k$ and IS-ESS, finite resampled draws within $\pm 10^6$, at most 50,000 target calls per target, wall time $\le 20$ s. It does not check that `log_q` is the true density of the draws, and it has no SWD threshold. |
| Measured | IS-ESS fraction 0.382 held-in and 0.485 held-out. Mean $\hat k$ -0.188 and -0.107. SWD 6.62 and 10.35 (unstandardized, on 1,024 resampled draws). Wall time 17.73 s. |

## Good to know

- The proposal choice uses the same draws the harness scores, and every candidate uses the same random key. The returned ESS is the maximum over up to 12 candidates, so it is optimistic, and the returned draws are not exactly independent draws from the returned $q$.
- A negative $\hat k$ says the largest weights on these draws are light-tailed. It says nothing about target mass outside the support of $q$.
- SWD is in raw target units. The funnel and Rosenbrock targets have large scales, which is why the SWD is large. The score weights it by 0.2.
- The method needs gradients (for the MAP and the finite-difference Hessian) and Taylor-mode derivatives of $\log p$ through `jet`.
- It is a single-center construction. It does not look for separated modes.

## Files

- `jet_radial_collapse.py`: the proposal fit and sampler. This is the file the research loop edits.
- `harness.py`: the importance-sampling evaluation, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
