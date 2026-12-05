# 05 · Posterior coordinate rewriter

A white-box coordinate rewriter that inspects the JAX computation graph and local Hessian of `log_prob`, detects centered hierarchical funnels, and builds an unbounded $\mathbb{R}^d \to \mathbb{R}^d$ non-centering and Laplace whitening bijection for a fixed, untuned HMC sampler.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 131.25 held-in / 104.40 held-out, baseline 13.35 / 6.88 |
| Score | Mean of minimum ESS per wall-clock second, higher is better |

## The idea

Fixed-step vanilla HMC (step size 0.05, 5 leapfrog steps, unit mass) mixes poorly on hierarchical funnels and ill-conditioned posteriors. A smooth bijection $\theta = T(z)$ lets HMC sample from $\log p(T(z)) + \log\lvert\det J_T(z)\rvert$ in an easier geometry and map the draws back to $\theta$-space with exact posterior distribution.

`harness.py` passes both `target.log_prob` and `target.dim` to `build_bijection` (Oracle Level 1 graph access). `rewriter.py` first traces `jax.make_jaxpr(log_prob_fn)` to check for `exp` primitives. When `exp` is present, `_detect_centered_funnel` probes the diagonal negative Hessian $P_{ii}(\theta) = -\partial^2 \log p / \partial \theta_i^2$ along each coordinate axis at $t \in \{-2, -1, 0, 1, 2\}$. If $\log P_{ii}(t e_k)$ is affine in $t$ with slope $-2\alpha_i$ (maximum residual $< 10^{-3}$ and $\lvert \text{slope} \rvert \ge 0.2$), coordinate $k$ is identified as a centered funnel parent and coupled children receive the exact triangular non-centering map $\theta_i = \exp(\alpha_i u_k) u_i$. On the resulting non-centered density $\log p_u(u)$, `_fit_laplace_affine` finds the MAP mode $u^*$ by L-BFGS-B, computes the exact Hessian via `jax.hessian`, and builds a lower-triangular Cholesky whitening factor $L$ scaled by $c = 4.5$.

## Tricks

- On `neals_funnel_10d` and `neals_funnel_20d`, `_detect_centered_funnel` finds parent coordinate 0 with $\alpha_i = 0.5$ for all $i \ge 1$ and maps the funnel into an isotropic standard normal before affine scaling.
- On `eight_schools` and `hier_logistic`, which are already non-centered, $\log P_{ii}$ is not affine in the scale coordinate, so `_detect_centered_funnel` leaves them unchanged and `_fit_laplace_affine` applies pure Laplace Cholesky whitening.
- Scaling the Cholesky factor by `_WHITEN_SCALE = 4.5` sets the natural frequency of the whitened $z$-space near 4.5, so 5 leapfrog steps of size 0.05 rotate by roughly 1.1 radians per HMC step instead of 0.25 radians.
- Both `forward_fn` (using `solve_triangular`) and `log_abs_det_jac_inv_fn` ($\sum_j \log(c L_{jj}) + u_k \sum_i \alpha_i$) are exact closed forms and map $\mathbb{R}^d$ surjectively onto $\mathbb{R}^d$ without clipping or truncation.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a Metropolis step on $\log p(T(z)) + \log\lvert\det J_T(z)\rvert$ leaves $p$ invariant for any smooth surjective bijection $T : \mathbb{R}^d \to \mathbb{R}^d$ with exact Jacobian determinant. |
| Where it can break | `_detect_centered_funnel` only detects single-parent exponential precision couplings centered near the origin. Multimodal targets or models where the MAP Hessian poorly approximates global curvature can still mix slowly under the fixed step size. |
| What the harness checks | Exact round-trip invertibility ($\le 10^{-7}$) and exact `jax.jacfwd` log-determinant match ($\le 10^{-6}$) on bulk points $\mathcal{N}(0, 0.8^2 I)$, wide tail points $\mathcal{N}(0, 6^2 I)$, and extreme coordinates at $\pm 20$. Finite draws with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s. |
| Measured | Minimum ESS per second 131.25 held-in and 104.40 held-out (wall time 8.75 s), against 13.35 and 6.88 for the identity baseline. Mean SWD dropped from 9.58 to 8.08 held-in and from 8.96 to 6.92 held-out. |

## Good to know

- The primary score divides by wall-clock time, so CPU load causes run-to-run variation (a test run of the same code scored 186.94 held-in / 130.85 held-out in 6.30 s, while the logged run scored 131.25 / 104.40 in 8.75 s).
- Earlier runs in `results.tsv` used a dim-only interface and a bounded soft-clip onto $(-12, 12)^d$ that truncated funnel tails; those rows are marked `discard`.
- The fixed sampler is 2 chains of 300 iterations, 5 leapfrog steps of size 0.05, unit mass, started at $\mathcal{N}(0, 0.5^2 I)$ in $z$.
- The rewriter requires traceable JAX `log_prob` with second derivatives (`jax.hessian`). It returns no $\log Z$.

## Files

- `rewriter.py`: graph inspection, funnel detection, Laplace whitening, and bijection builders. This is the file the research loop edits.
- `harness.py`: the fixed HMC sampler, surjectivity and `jacfwd` checks, and the score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
