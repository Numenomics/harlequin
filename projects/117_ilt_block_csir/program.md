# 117: Implicit Laplace Transport with Block Conditional SIR (ILT)

You are researching **Implicit Laplace Transport** (ILT) with **block conditional SIR** for hierarchical models with hard walls: a domain-derived wall chart pushes bounded latents to $\mathbb{R}$, a fixed-$K$ SoftAbs Newton anchor defines an exact bijective transport, and a parallel per-block SIR step refreshes conditionally independent latent blocks without paying the $O(N)$ pseudo-marginal product penalty of one-shot importance sampling.

## Setup
- **Track**: F2 proposal (Cascade vNext stage-0 non-conjugate block contraction)
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` | `T2` Asymptotically Exact)
- **Mutable file**: `ilt_block_csir.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets** (all synthetic, exact ground truth):
  - Held-in: `HalfCauchy` wall chart (exact draws), a 2D mixed-sign double-well + banana target (dense grid quadrature), and a $\phi$-dependent frozen-anchor target.
  - Held-out: an analytic hierarchical Gaussian with $N$ conditionally independent blocks and a global hyperparameter $\phi$, plus the interweaved Sampler A on the same model.

## Metric & Gates
- **Primary Metric** (higher is better): fraction of harness checks that pass, reported separately for the held-in (deterministic exactness) and held-out (statistical) suites.
- **Hard Gate**:
  - Wall chart: exact round trip, log-Jacobian matching autodiff, zero wall violations, log-concavity fraction $\ge 0.99$ after the chart.
  - ILT: exact bijection and $\log|\det DT| = -\sum_j \log L_{jj}$ for $K \in \{0,1,5\}$ Newton steps, pushforward mass $1$ by dense grid quadrature, positive definite under mixed Hessian signs, SoftAbs floor respected.
  - Frozen ILT: anchor Jacobian matches finite differences, per-$\phi$ bijection, constant exact log-determinant, zero Hessian evaluations per $\phi$.
  - Block SIR: unbiasedness across $N$, RMSE scaling like $N^{-1/2}$, per-block efficiency independent of $N$ while global IS efficiency decays like $e^{-cN}$, Square-Root Allocation Law near the discrete optimum, and a finite block-evaluation budget.
  - Sampler A: the $\phi$ marginal matches the analytic posterior (mean, scale, SWD).
- **Baseline**: raw (uncharted) coordinates, plain Laplace (Cholesky of $-H$), one-shot global IS, and uniform candidate allocation.

## Research Directions
- **Wall chart first**: map bounded or one-sided latents through an exact monotone bijection with an exact log-Jacobian so hard walls become infinity and the Hessian is taken in chart coordinates.
- **Exact transport for any K**: $T_\phi(\varepsilon) = \hat{x}_K(\phi) + L(\phi)^{-\top}\varepsilon$ with $LL^\top = \mathrm{SoftAbs}(H)$; exactness never depends on Newton convergence or on Hessian sign.
- **SoftAbs floor**: $f(\lambda) = \lambda/\tanh\lambda$ is strictly positive and even, so the transport stays a bijection across saddle points; floor the eigenvalues at the block's prior precision.
- **Frozen linearised variant**: linearise the anchor in $\phi$ and freeze $L$ after warm-up; still an exact per-$\phi$ bijection with zero third derivatives.
- **Parallel block conditional SIR**: per block, compete the incumbent against fresh heavy-tailed Student-$t$ candidates, use Rao-Blackwellised means, and allocate candidates by $K_i^\star = 1 + \lceil\sqrt{2(1+\hat{\chi}_i^2)C}\rceil$.
- **Interweaved pullback Gibbs**: HMC on $\phi$ holding $\varepsilon$ fixed, then block SIR on $x\mid\phi$, then recompute $\varepsilon$.
