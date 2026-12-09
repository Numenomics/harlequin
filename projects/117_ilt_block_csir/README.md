# 117 · Implicit Laplace Transport with Block Conditional SIR (ILT)

A domain-derived **wall chart** pushes bounded latents to $\mathbb{R}$; a fixed-$K$ **SoftAbs Implicit Laplace Transport** then gives an exact bijection for any Newton count and any Hessian sign pattern; **parallel block conditional SIR** refreshes conditionally independent latent blocks one pool at a time, so the $O(N)$ pseudo-marginal product penalty of one-shot importance sampling never appears.

| | |
| :--- | :--- |
| Output | MCMC stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Held-in 13/13, held-out 6/6 checks pass (numbers below from the recorded runs) |
| Score | Fraction of harness checks that pass. Higher is better |

## The idea

`ilt_block_csir.py` implements the central mechanism of issue #15:

1. **Wall chart first.** `BoxChart` maps an interval or ray product to $\mathbb{R}$ with an exact monotone bijection and exact log-Jacobian (`x = lo + (hi-lo) sigmoid(h)` on boxes, `x = lo + e^h` on rays). Hard walls become $\pm\infty$, and all Hessians are taken in chart coordinates with the Jacobian term included.
2. **Exact transport for any $K$.** The anchor $\hat{x}_K(\phi)$ is $K$ damped Newton steps. With $LL^\top = \mathrm{SoftAbs}(H)$,
   $$T_\phi(\varepsilon) = \hat{x}_K(\phi) + L(\phi)^{-\top}\varepsilon, \qquad \log|\det DT_\phi| = -\sum_j \log L_{jj}.$$
   Because the anchor does not depend on $\varepsilon$, $DT_\phi = L^{-\top}$ and the identity holds for every $K$, including $K=0$ (no convergence at all) and for indefinite Hessians.
3. **SoftAbs floor.** Eigenvalues pass through the even, strictly positive map $f(\lambda)=\lambda/\tanh\lambda$ ($f\approx 1+\lambda^2/3$ near zero), then are floored at the block's prior precision. The factor is positive definite even at a saddle.
4. **Frozen linearised variant.** After warm-up, $\hat{x}(\phi)\approx \hat{x}(\bar\phi) + J(\phi-\bar\phi)$ and $L(\bar\phi)$ is frozen. It remains an exact per-$\phi$ bijection with a constant log-determinant, and costs zero Hessian evaluations per new $\phi$ instead of $K+1$.
5. **Parallel block conditional SIR.** For each block $i$ the pool is the incumbent plus $K_i-1$ fresh Student-$t_5$ candidates, weighted by $p_i/t_5$. The Rao-Blackwellised mean is $\sum_j w_{ij}x_{ij}$, the diagnostic is $\hat\chi_i^2 = K_i\sum_j w_{ij}^2 - 1$, and the **Square-Root Allocation Law** is $K_i^\star = 1+\lceil\sqrt{2(1+\hat\chi_i^2)C}\rceil$.
6. **Sampler A.** Interweaved Gibbs on the pullback: HMC on $\phi$ holding $\varepsilon$ fixed, then block SIR on $x\mid\phi$, then $\varepsilon \leftarrow L^\top(x-\hat{x})$.

## Guarantees

| | |
| :--- | :--- |
| In theory | $T_\phi$ is a bijection for every $K$ and every Hessian sign pattern; the log-determinant is exact and independent of Newton convergence. Per-block SIR pools are independent, so the variance of a block-averaged estimator is $O(1/N)$, not exponential in $N$. |
| Where it can break | A multimodal $x\mid\phi$ follows one Newton branch (exactness holds, mixing degrades). SIR is asymptotically exact in $K$ but not exactly invariant at finite $K$. The multi-wall `min_j rt_j sigmoid(h)` chart of the Wiener DDM is represented here by its equivalent interval chart. The full DDM/Stan benchmark, SBC, pseudo-marginal head-to-head, and the Motorcycle GP are out of scope. |
| What the harness checks | Wall chart round trip, autodiff log-Jacobian, wall violations, HalfCauchy log-concavity lift; ILT bijection and log-det for $K\in\{0,1,5\}$, grid normalisation, SoftAbs floor, positive definiteness under mixed signs; frozen anchor Jacobian, per-$\phi$ bijection, constant log-det, zero Hessians; SIR unbiasedness, $N^{-1/2}$ RMSE scaling, $N$-independent per-block efficiency versus $e^{-cN}$ global IS, allocation law, block budget; Sampler A $\phi$ marginal. |
| Measured | Wall chart: HalfCauchy log-concave fraction 0.503 raw $\to$ 1.000 charted; round trip and log-Jacobian error $2.2\times10^{-16}$; 0 wall violations. ILT: bijection error $\le 4.4\times10^{-16}$ and log-det error $0$ for $K=0,1,5$; grid pushforward mass 1.000000; SoftAbs min eigenvalue 2.075 with raw Hessian eigenvalues $\{-2.778, 2.000\}$. Frozen: Jacobian error $2.5\times10^{-12}$, per-$\phi$ bijection $9.7\times10^{-16}$, constant log-det error $1.1\times10^{-16}$, 0 vs 3 Hessians per $\phi$. SIR at $K=16$: per-block normalised ESS 0.862 at both $N=10$ and $N=250$ (stability 1.001), while one-shot global IS log-efficiency is $-39.46$ at $N=250$; RMSE ratio $\text{rmse}_{250}/\text{rmse}_{10}=0.198$ (ideal 0.200); allocation variance 6.275 vs 9.883 uniform and 6.200 discrete optimum. Sampler A $\phi$ marginal: mean error 0.162, scale ratio 1.070, SWD 0.159. Wall time 29.23 s on a Colab T4. |

## Files

- `ilt_block_csir.py`: wall charts, SoftAbs/ILT and frozen ILT, block conditional SIR (ragged and batched), Square-Root Allocation Law, and Sampler A. Mutable.
- `harness.py`: analytic hierarchical Gaussian, HalfCauchy wall target, mixed-sign 2D target, dense-grid normalisation, baseline variants, and PASS/FAIL checks. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

## Scope of this PoC

- Implemented and measured: wall chart exactness and log-concavity lift, ILT exactness/log-det/normalisation for several $K$, frozen-anchor exactness and Hessian cost, block SIR scaling, allocation law, and a short end-to-end Sampler A run.
- Simplified: the defensive incumbent is one recycled candidate from the same fixed $t_5$ proposal; the general multi-wall `min_j` chart is represented by an interval chart; the HMC-on-$\phi$ kernel uses a fixed step size and a short chain.
- Not attempted: the full hierarchical Wiener DDM benchmark, simulation-based calibration, comparison with correlated pseudo-marginal/nested Laplace, and the Motorcycle heteroscedastic GP.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
