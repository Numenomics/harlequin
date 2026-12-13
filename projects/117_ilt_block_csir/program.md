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
  - Newton anchor: one step lands on the analytic mode of a Gaussian block (and the ILT precision equals the exact one); eight steps reach the BFGS mode of a non-Gaussian target with monotone $\log p$.
  - ILT: exact bijection and $\log|\det DT| = -\sum_j \log L_{jj}$ for $K \in \{0,1,5\}$ Newton steps, pushforward mass $1$ by dense grid quadrature, positive definite under mixed Hessian signs, SoftAbs map with $f(0)=$ floor and $f(\lambda)\to|\lambda|$.
  - Frozen ILT: anchor Jacobian matches finite differences of the true Newton anchor, per-$\phi$ bijection, constant exact log-determinant.
  - Block SIR (off-centre proposal): unbiasedness across $N$, RMSE scaling like $N^{-1/2}$, per-block ESS independent of $N$ while measured one-shot global IS ESS at equal evaluations falls to its $1/K$ floor, Square-Root Allocation Law near the discrete optimum.
  - Sampler A: the $\phi$ marginal matches the analytic posterior (mean, scale, SWD).
- **Baselines** (measured inside the checks): raw (uncharted) coordinates, one-shot global IS at equal evaluations, and uniform candidate allocation.

## Research Directions
- **Wall chart first**: map bounded or one-sided latents through an exact monotone bijection with an exact log-Jacobian so hard walls become infinity and the Hessian is taken in chart coordinates.
- **Exact transport for any K**: $T_\phi(\varepsilon) = \hat{x}_K(\phi) + L(\phi)^{-\top}\varepsilon$ with $LL^\top = \mathrm{SoftAbs}(H)$; exactness never depends on Newton convergence or on Hessian sign.
- **SoftAbs floor**: $f(\lambda) = \lambda\coth(\lambda/c)$ is even, at least $\max(|\lambda|, c)$, and equals $c$ at $\lambda=0$, so the transport stays a bijection across saddle points; set the floor $c$ to the block's prior precision.
- **Frozen linearised variant**: linearise the anchor in $\phi$ and freeze $L$ after warm-up; still an exact per-$\phi$ bijection that needs no Hessian (hence no third derivatives) per new $\phi$.
- **Parallel block conditional SIR**: per block, compete the incumbent against fresh heavy-tailed Student-$t$ candidates, use Rao-Blackwellised means, and allocate candidates by $K_i^\star = 1 + \lceil\sqrt{2(1+\hat{\chi}_i^2)C}\rceil$.
- **Interweaved pullback Gibbs**: HMC on $\phi$ holding $\varepsilon$ fixed, then block SIR on $x\mid\phi$, then recompute $\varepsilon$.
