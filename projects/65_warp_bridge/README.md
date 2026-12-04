# 65 · Optimal warp-bridge evidence estimators

Estimation of the log evidence $\log Z$ within 1,000 target evaluations, from a multi-start Laplace mixture proposal and a Meng-Wong bridge estimate that is checked against plain importance sampling.

| | |
| :--- | :--- |
| Output | A single expectation, $\log Z$ (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.147$ held-in / $-0.306$ held-out, baseline $-0.618$ / $-0.825$ |
| Score | Minus the root mean square error of $\log \hat Z$ over 3 seeds, averaged over targets. Higher is better, 0 is perfect |

## The idea

Bridge sampling (Meng and Wong) estimates $Z$ from draws of the target $p$ and of a normalized reference $q$, joined by a bridge function. The optimal bridge $r^* = 1/(n_1 p + n_2 q)$ depends on $Z$ itself, so the estimate is a fixed-point iteration. Warp bridge sampling first maps the target onto the reference (shift, scale, possibly a nonlinear map) so the two overlap well.

`estimate_log_z` in `warp_bridge.py` fits $q$ first. It runs Adam from the origin and from 3 random starts, merges end points closer than 0.4, polishes each survivor with more Adam steps, and keeps at most 4 modes. At each mode it builds a Gaussian from a full central-difference Hessian. $q$ is an equal-weight mixture of these Gaussians plus a 5% Student-t ($\nu = 5$) component. Every remaining evaluation goes to one batch of draws from $q$. From that batch it computes the importance-sampling estimate $\hat Z_{\mathrm{IS}} = \frac1n \sum_i p(x_i)/q(x_i)$ and a bridge estimate, and it returns the bridge estimate only when the two agree within 0.5 nats.

## Tricks

- The warp in use is affine: the mode plus the Cholesky factor of the inverse Hessian. On a Gaussian target this maps the target onto the reference almost exactly. The code also has a sinh-arcsinh warp with an exact Jacobian, but every component is built with $\epsilon = 0$, $\delta = 1$, so the warp is the identity.
- The "target draws" for the bridge cost no extra evaluations. The code resamples 256 points from the already scored $q$ batch by importance weight (sampling importance resampling, SIR) and runs the fixed point on those.
- Draws from the Gaussian components come in antithetic pairs $\pm z$. With a single component, the base normals come from a Halton sequence with a random Cranley-Patterson shift.
- The Student-t component with 3 times the average component scale keeps $q > 0$ in the tails, so no target region has zero proposal density.
- Before the bridge step the code drops draws with log-weights outside the 1st to 99th percentile.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\hat Z_{\mathrm{IS}}$ is unbiased for $Z$ because $q$ is normalized and positive everywhere. $\log \hat Z_{\mathrm{IS}}$ is consistent and biased downward for finite draws. The bridge identities need independent exact draws from $p$. |
| Where it can break | The bridge path drops the top 1% of weights and uses SIR resamples of the same batch as draws from $p$, so it is not consistent in general. It is returned whenever it sits within 0.5 nats of $\hat Z_{\mathrm{IS}}$, so a bias up to that size passes silently. A mode that Adam does not find gets only the Student-t draws, and $\log \hat Z$ comes out too low. |
| What the harness checks | At most 1,000 calls (evaluations plus gradients) per target and seed. Finite $\log \hat Z$. Over 3 seeds, absolute mean error $\le 2.0$ and RMSE $\le 3.0$ per target. Wall time $\le 10$ s. |
| Measured | Mean RMSE of $\log \hat Z$ is 0.147 held-in and 0.306 held-out. Wall time 0.22 s. The log holds no per-target breakdown and no record of which estimate was returned. |

## Good to know

- The targets are rotated Gaussians (8 D and 12 D) and isotropic Gaussian mixtures with 2 and 4 modes (6 D and 8 D), each with an exact $\log Z$. On the Gaussians a central-difference Hessian of a quadratic is exact, so $q$ is close to the target. The mixtures are the hard part.
- Mixture weights are equal over the modes found. They are not fitted to the mass of each mode. The importance weights correct for that at a cost in variance.
- The bias gate allows a mean error of 2 nats and the RMSE gate 3 nats, both far above the measured errors. With 3 seeds per target, the RMSE is itself a noisy number.
- It needs gradients of $\log p$ for the mode search and the Hessians. The multi-start search can find separated modes, up to 4, if a start lands in their basin.
- Comments in the code call the fallback self-normalized. It is plain importance sampling with a normalized $q$.

## Files

- `warp_bridge.py`: the proposal fit and the estimators. This is the file the research loop edits.
- `harness.py`: the targets with exact $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
