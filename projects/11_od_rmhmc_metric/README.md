# 11 · Metric discovery for Riemannian HMC

NUTS on a learned triangular transport composed with a score-regression dense affine layer, paired with an exact independence Metropolis-Hastings step.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 288.8 held-in / 178.7 held-out, baseline 44.6 / -8.25 |
| Score | Minimum ESS per 1,000 gradient evaluations minus $0.5 \times$ mean SWD, higher is better |

## The idea

Riemannian HMC adapts the mass matrix to local curvature, but dense position-dependent metrics cost $O(d^3)$ per step and need an implicit integrator. Instead of changing the metric at every leapfrog step, this method flattens the geometry globally with an explicit invertible map $x = T(A z' + \mu)$ learned during Stan-style windowed warm-up, then runs plain Euclidean NUTS and an exact independence MH step in the flattened $z'$ space.

The map has two layers:

1. **Triangular nonlinear transport** (`transport.py`): discovers scale-dependent (funnel-like) coordinates from local probe geometry and sequential quadratic chain dependencies (banana/Rosenbrock-like) from warm-up draws, outputting an explicit triangular bijection $T$ with analytical inverse and log-determinant.
2. **Score-regression dense affine layer** (`dense_layer`): regresses the mapped score vectors against the warm-up positions, $g(z) \approx -M(z - \mu)$, at zero extra density evaluations. When the score field is linear ($R^2 \ge 0.995$), $M$ recovers the exact precision matrix from just $> d$ draws and its Cholesky factor whitens the target to $\mathcal{N}(0, I)$; otherwise $M$ is shrunk toward a scaled identity and acts as a dense preconditioner.

Once the map is frozen at the end of warm-up, a Gaussian-mixture independence proposal $q(z')$ is fitted and audited by its real importance-sampling ESS fraction ($\pi / q$ weight quality) on fresh proposal draws. When the weight quality is high, sampling interleaves up to 51 exact independence MH attempts per short NUTS transition (preserving at least a 12% NUTS evaluation floor); when it is low, sampling falls back to pure NUTS.

## Tricks

- **Linear-score fast path**: if the raw target score is already linear to $R^2 \ge 0.995$ (e.g. ill-conditioned Gaussians), `dense_layer` whitens it in 0 extra evaluations and skips the nonlinear probe screen.
- **Exact-fit early warm-up exit**: once a window end achieves an unshrunk linear score ($R^2 \ge 0.995$, $\lambda = 0$) and proposal weight quality $\ge 0.98$, warm-up settles step sizes for 6 iterations and hands over to sampling.
- **Precomputed triangular inverse**: `dense_layer` returns the upper-triangular Cholesky factor $U = A^{-1}$ alongside $A$, avoiding dense `linalg.solve` calls in `inverse` and `grad_x`.
- **Lockstep sampling & wall-clock guard**: all 4 chains advance in lockstep and check the per-target wall guard only at round boundaries so a busy machine yields fewer draws rather than failing the 15 s gate or discarding partial rounds.

## Guarantees

| | |
| :--- | :--- |
| In theory | The map $x = T(A z' + \mu)$ is a smooth bijection with exact analytical Jacobian; its parameters, the independence proposal, step sizes, and diagonal metrics are all frozen before the first kept draw. Composing exact NUTS and exact independence MH kernels for the mapped density $\log p(x(z')) + \log \lvert \det J(z') \rvert$ preserves the exact target posterior in the long-run limit. |
| Where it can break | On strongly non-Gaussian curved valleys that do not flatten to $R^2 \ge 0.995$ (such as 10D Rosenbrock), the independence proposal has low weight quality and the sampler falls back to NUTS-only, where ESS per 1,000 gradients stays low (~1). Very high dimensions ($d \gg 100$) would exceed the $O(d^3)$ one-time Cholesky cost of `dense_layer` during warm-up. |
| What the harness checks | SWD $\le 20$ and scaled mean error $\le 20$. Wall time $\le 15$ s. At most 50,000 evaluations per target. The score counts gradient calls. |
| Measured | Minimum ESS per 1,000 gradients 290.9 held-in and 185.0 held-out. SWD 4.25 held-in and 12.47 held-out (wall 12.16 s). Baseline had 48.1 / 0.57 ESS and 6.93 / 17.65 SWD; the earlier fixed-Hessian split-HMC PoC had 201.1 / 1.85 ESS and 6.77 / 17.79 SWD. |

## Good to know

- Unlike the earlier fixed-Hessian PoC (which only excelled on the 100D Gaussian and failed to improve funnels), the triangular scale layer flattens both 10D and 20D Neal's funnels to $R^2 \approx 1.0$, raising held-out ESS/1k from 1.85 to 185.0 (~100×) and cutting held-out SWD from 17.79 to 12.47.
- The score-regression dense layer is $O(d^3)$ once per window end during warm-up (not per leapfrog step), and $O(d^2)$ per evaluation during sampling.
- Bijection round-trip error is $< 10^{-13}$ and finite-difference gradient error of the mapped density is $< 2 \times 10^{-8}$ across all four targets.

## Files

- `metric.py`: warm-up orchestration, wall/budget guards, independence MH kernel, and the harness entry point (`run_preconditioned_hmc`).
- `transport.py`: triangular scale/chain transport fitter, `Map` bijection with analytical adjoints, `dense_layer`, and independence proposal fitter.
- `nuts.py`: multinomial NUTS with generalized U-turn check, dual averaging, and lockstep windowed warm-up.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
