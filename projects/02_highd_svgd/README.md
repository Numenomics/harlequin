# 02 · High-D SVGD

Stein variational gradient descent (SVGD) with 64 particles using a hybrid matrix-valued and eigen-sliced inverse multi-quadric (IMQ) kernel to reduce variance collapse in 10 to 50 dimensions while keeping the exact Stein identity.

| | |
| :--- | :--- |
| Output | A particle cloud scored as draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -12.68 held-in / -11.54 held-out, baseline -12.94 / -11.78 |
| Score | $-(\text{mean SWD} + \text{mean variance error})$, higher is better |

## The idea

Standard SVGD moves particles along $\phi(x_i) = \frac{1}{n}\sum_k [K(x_k, x_i)\nabla \log p(x_k) + \nabla_{x_k} \cdot K(x_k, x_i)]$. With a scalar RBF kernel and the median heuristic, the bandwidth grows linearly with dimension $d$, so the repulsive force shrinks as $1/d$ and the cloud underestimates the posterior variance.

`interaction.py` replaces the scalar RBF kernel with a matrix-valued positive semi-definite (PSD) kernel built from the regularized empirical covariance $Q = 0.5\,\mathrm{Cov}(X) + 0.5\,\mathrm{diag}(\mathrm{Cov}(X)) + 0.1\,I$ with eigendecomposition $Q = V\Lambda V^\top$. The kernel mixes a preconditioned full-$d$ IMQ term $Q\,(1 + r^2/h_0)^{-1/2}$ (weight $0.65$) with an eigen-sliced 1D projected IMQ term $\sum_{m=1}^d \lambda_m v_m v_m^\top (1 + (v_m^\top(x - y))^2/h_m)^{-1/2}$ (weight $0.35$). Both summands are symmetric PSD matrix-valued kernels and use unit weight on both the score term and the kernel divergence term, so the Stein identity $\mathbb{E}_p[\mathcal{A}_p K] = 0$ holds identically.

## Tricks

- `_hybrid_svgd_velocity` rotates particles and gradients into the eigenbasis of $Q$ once per step (`eigh(Q)`), where $Q$ is diagonal. This computes both the full-$d$ Mahalanobis distances and the 1D eigen-projected kernels without inverting $Q$.
- The inverse multi-quadric kernel $(1 + u)^{-1/2}$ decays algebraically in the tails instead of exponentially, so distant particles keep interacting in 50 dimensions.
- The full-$d$ IMQ bandwidth uses $h_0 = \max(\mathrm{median}(r^2) / (\sqrt{d}\,\log(n + 1)), 0.1)$, while each eigen-sliced 1D kernel uses its own 1D median bandwidth $h_m$, which does not grow with $d$.
- RMSProp (`alpha = 0.9`, `lr = 0.25`) preconditions the particle step sizes over 250 steps (16,000 gradient evaluations per target). Gradients are clipped to $\pm 10^3$.
- `compute_kernel` returns the $(N, N)$ scalar trace Gram matrix $(1 - w_s) K_{\mathrm{mv}} + w_s K_{\mathrm{sl}}$, which is a convex combination of PSD kernels.

## Guarantees

| | |
| :--- | :--- |
| In theory | SVGD with a PSD matrix-valued kernel and unit Stein weights has $p$ as its mean-field stationary distribution in the many-particle, small-step limit. With 64 particles and 250 steps there is no exactness claim. |
| Where it can break | With 64 particles, the empirical covariance $Q$ is noisy in 50 dimensions and must be shrunk toward its diagonal. In Neal's funnels, the wide mouth has variance near 80 while the neck is narrow, so 64 particles over 250 steps still under-disperse and leave SWD near 11 to 12. |
| What the harness checks | `compute_kernel` on the final particles is symmetric with minimum eigenvalue $\ge -10^{-6}$. Exactly 64 finite particles with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s, at most 50,000 gradient evaluations per target (counted accurately under `vmap` via `CountedTarget`). No accuracy gate. |
| Measured | SWD 11.88 held-in and 10.73 held-out, variance error 0.79 and 0.81, wall time 15.24 s. The baseline had SWD 12.11 and 10.89, variance error 0.83 and 0.88. |

## Good to know

- SWD is measured in raw coordinates, not in posterior standard deviations. Neal's funnel coordinates have marginal variance near 80 to 90 and heavy tails, so the three funnel targets dominate the mean SWD.
- The gain over plain RBF SVGD is modest (SWD drops by 0.22 held-in and 0.16 held-out), because 64 particles cannot fully resolve a 50D funnel in 250 deterministic steps without breaking the Stein identity.
- Earlier runs in `results.tsv` that multiplied the repulsion term by 256 are marked `discard` because that hack targeted $p^{1/256}$ instead of $p$.
- Particles start at $\mathcal{N}(0, 2.5^2 I)$. The method needs gradients of $\log p$ only. It returns no $\log Z$ and no failure diagnostic.

## Files

- `interaction.py`: the matrix-valued and eigen-sliced IMQ kernel and SVGD loop. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
