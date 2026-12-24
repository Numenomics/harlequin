# 125: Extended-Space Feynman-Dirichlet t-PoE Score-Matched Proposal & Tempered Bridge (Feynman-PoE-Bridge)

You are implementing a proof of concept of **Feynman-PoE-Bridge** — a learned heavy-tailed/skewed `tractable_density` proposal (a multivariate-Student-t Product of Experts fitted by score matching) lifted into an exactly normalised Feynman–Dirichlet extended space, then polished into an unbiased-`Z` / asymptotically exact weighted-particle sampler by a two-rung tempered bridge.

## Setup

- **Track**: Related to Cascade vNext `TCE` learned rung (Proposal N5, issue #23)
- **Representations**: `tractable_density` (extended-space lift) + `weighted_particles` (target posterior)
- **Exactness tier**: `T0` unbiased $\hat Z$ on the frozen production pass and `T2` asymptotically exact posterior draws
- **Mutable file**: `feynman_poe_bridge.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites** (all synthetic, analytic $\log Z = 0$, exact reference samplers):
  - Held-in: `student_t_10d` (heavy tail), `bimodal_moderate_10d` (unequal mode weights 0.65/0.35)
  - Held-out: `trimodal_moderate_8d` (0.55/0.30/0.15), `correlated_t_8d` (correlated heavy tail)

## Mathematical method

For a weighted t-PoE $\tilde q(\theta)=\prod_k t_\nu(\theta;\mu_k,\Sigma_k)^{w_k}$, $\sum_k w_k=1$, put
$p_k=w_k(\nu+d)/2$. The Feynman parametrisation gives

$$\prod_k A_k^{-p_k}=\mathbb E_{\alpha\sim\mathrm{Dir}(p)}\Big[\big(\sum_k\alpha_k A_k\big)^{-(\nu+d)/2}\Big],\qquad A_k=1+\tfrac1\nu(\theta-\mu_k)^\top\Sigma_k^{-1}(\theta-\mu_k).$$

Setting $\Lambda_\alpha=\sum_k\alpha_k\Sigma_k^{-1}$, $m_\alpha=\Lambda_\alpha^{-1}\sum_k\alpha_k\Sigma_k^{-1}\mu_k$,
$c_\alpha=\sum_k\alpha_k\mu_k^\top\Sigma_k^{-1}\mu_k-m_\alpha^\top\Lambda_\alpha m_\alpha$ and
$\Sigma_\alpha=(1+c_\alpha/\nu)\Lambda_\alpha^{-1}$ yields the exact identity

$$\tilde q(\theta)=\mathbb E_{\alpha\sim\mathrm{Dir}(p)}\big[g(\alpha)\,t_\nu(\theta;m_\alpha,\Sigma_\alpha)\big],\qquad
g(\alpha)=\frac{\prod_k|\Sigma_k|^{w_k/2}}{|\Lambda_\alpha|^{1/2}(1+c_\alpha/\nu)^{\nu/2}}.$$

The base $r(\alpha,\theta)=\mathrm{Dir}(\alpha;p)\,t_\nu(\theta;m_\alpha,\Sigma_\alpha)$ is normalised and exactly
samplable. The lifted joint $j=g\,r$ has $\theta$-marginal exactly $\tilde q$, so the first incremental weight is
the closed-form Feynman weight $j/r=g(\alpha)$; the second rung is $\tilde\pi(\theta)/\tilde q(\theta)$. Their product
gives an unbiased $\hat Z$ with no $Z_{\mathrm{PoE}}$ evaluation, and weighted draws are asymptotically exact.

## Metric & gates

- **Score** (higher is better): $\mathrm{ESS}/N - 0.1\min(\hat k,2) - 0.2\,\mathrm{SWD} - 0.05\,\mathrm{TVD}$.
- **Hard gates**:
  - Feynman identity + lifted marginal vs dense Sobol simplex quadrature ($<2\times10^{-2}$ log error).
  - Exact base sampler mean vs Dirichlet quadrature ($L_2 < 0.08$).
  - `T0`: replicate $\hat Z$ consistent with analytic $Z$ in $Z$-space (`check_unbiased_z`, 3 SE).
  - `T2`: `gate_t2_density_and_logz` at its default tolerances (SWD $\le 1.5$, $\log\hat Z$ error $\le 2.5$, $\hat k\le 0.7$, mode TVD $\le 0.15$).
  - Mode-weight correction: deliberately inverted expert masses must raise direct-PoE mode TVD above 0.08 and the bridge must bring it below 0.15.
  - Evals $\le 60{,}000$ per target; wall $\le 540$ s.
- **Baseline**: frozen finite-simplex mixture control (pilot simplex bank + closed-form mixture of conditional t densities), matched particle count, replicate count, resample size and SWD projections.

## Research directions (full issue, beyond this PoC)

- Convex-QP score matching of diagonal + low-rank $t$-experts on an ensemble rung with zero extra density calls.
- Benchmarks on skewed Student-$t$, Rosenbrock/banana ridges, truncated intersections and heavy-tailed multimodal mixtures ($d=10$–$200$) against Pathfinder, defensive Gaussian/$t$ mixtures and unpolished PoE VI.
- CESS, $\hat k$, time-to-tolerance and break-even fit cost versus Pathfinder.

## Known limits exposed by this PoC

On the shared `rosenbrock_10d` banana ridge the diagonal + rank-1 $t$-PoE proposal degenerates:
importance weights underflow and $\log\hat Z$ collapses far below 0. This is recorded as a negative result, not
gated. Score matching alone is also blind to relative mode masses; the outer bridge corrects this when the
proposal retains support on all modes.
