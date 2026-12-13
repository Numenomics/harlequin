# 117 · Implicit Laplace Transport with Block Conditional SIR (ILT)

An MCMC sampler for bounded hierarchical latents that maps box and ray domains to $\mathbb{R}$, preconditions blocks with a saddle-free SoftAbs Newton transport, and refreshes conditionally independent blocks via parallel conditional SIR.

A domain-derived wall chart pushes bounded latents to $\mathbb{R}$; a fixed-$K$ SoftAbs Implicit Laplace Transport gives an exact bijection for any Newton step count and Hessian sign pattern; parallel block conditional SIR updates each latent block independently so one-shot global importance weight collapse across $N$ blocks does not occur.

| | |
| :--- | :--- |
| Output | MCMC stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Held-in 14/14, held-out 5/5 checks pass (Colab CPU run after the Newton fix) |
| Score | Fraction of harness checks that pass. Higher is better |

## The idea

`ilt_block_csir.py` implements the central mechanism of issue #15:

1. **Wall chart first.** `BoxChart` maps an interval or ray product to $\mathbb{R}$ with an exact monotone bijection and exact log-Jacobian (`x = lo + (hi-lo) sigmoid(h)` on boxes, `x = lo + e^h` on rays). Hard walls become $\pm\infty$, and all Hessians are taken in chart coordinates with the Jacobian term included.
2. **Exact transport for any $K$.** The anchor $\hat{x}_K(\phi)$ is $K$ Newton ascent steps $x \leftarrow x - H^{-1}g$ on $\log p$, with $H$'s eigenvalues replaced by $-\max(|\lambda|, \epsilon)$ so the step still ascends at a saddle, and a trust-region cap. With $LL^\top = \mathrm{SoftAbs}(H)$,
   $$T_\phi(\varepsilon) = \hat{x}_K(\phi) + L(\phi)^{-\top}\varepsilon, \qquad \log|\det DT_\phi| = -\sum_j \log L_{jj}.$$
   Because the anchor does not depend on $\varepsilon$, $DT_\phi = L^{-\top}$ and the identity holds for every $K$, including $K=0$ (no convergence at all) and for indefinite Hessians.
3. **SoftAbs floor.** Eigenvalues pass through the even map $f(\lambda)=\lambda\coth(\lambda/c)$, with $f(0)=c$, $f\ge\max(|\lambda|,c)$ and $f\to|\lambda|$ for $|\lambda|\gg c$. The floor $c$ is meant to be the block's prior precision. The factor is positive definite even at a saddle, and on a Gaussian block ILT is the exact conditional.
4. **Frozen linearised variant.** After warm-up, $\hat{x}(\phi)\approx \hat{x}(\bar\phi) + J(\phi-\bar\phi)$ and $L(\bar\phi)$ is frozen. It remains an exact per-$\phi$ bijection with a constant log-determinant. By construction a new $\phi$ needs no Hessian, where the full ILT needs $K+1$.
5. **Parallel block conditional SIR.** For each block $i$ the pool is the incumbent plus $K_i-1$ fresh Student-$t_5$ candidates, weighted by $p_i/t_5$; the selection uses randomness independent of the candidates. The Rao-Blackwellised mean is $\sum_j w_{ij}x_{ij}$, the diagnostic is $\hat\chi_i^2 = K_i\sum_j w_{ij}^2 - 1$, and the **Square-Root Allocation Law** is $K_i^\star = 1+\lceil\sqrt{2(1+\hat\chi_i^2)C}\rceil$.
6. **Sampler A.** Interweaved Gibbs on the pullback: leapfrog HMC on $\phi$ holding $\varepsilon$ fixed, then block SIR on $x\mid\phi$, then $\varepsilon \leftarrow L^\top(x-\hat{x})$.

## Guarantees

| | |
| :--- | :--- |
| In theory | $T_\phi$ is a bijection for every $K$ and every Hessian sign pattern; the log-determinant is exact and independent of Newton convergence. Per-block SIR pools are independent, so the variance of a block-averaged estimator is $O(1/N)$, not exponential in $N$. |
| Where it can break | A multimodal $x\mid\phi$ follows one Newton branch (exactness holds, mixing degrades). Conditional SIR with the incumbent in the pool (i-SIR) leaves $x\mid\phi$ exactly invariant for every $K\ge2$, but it mixes poorly when $\chi^2$ is large. The multi-wall `min_j rt_j sigmoid(h)` chart of the Wiener DDM is represented here by its equivalent interval chart. The full DDM/Stan benchmark, SBC, pseudo-marginal head-to-head, and the Motorcycle GP are out of scope. |
| What the harness checks | Wall chart round trip, autodiff log-Jacobian, wall violations, HalfCauchy log-concavity lift (raw coordinates as the baseline); Newton anchor against the analytic Gaussian conditional and a BFGS optimum; ILT bijection and log-det for $K\in\{0,1,5\}$, grid normalisation, SoftAbs map properties, positive definiteness at a saddle; frozen anchor Jacobian against finite differences of the true Newton anchor, per-$\phi$ bijection, constant log-det; SIR unbiasedness with an off-centre proposal, $N^{-1/2}$ RMSE scaling, block ESS against measured one-shot global IS at equal evaluations, allocation law against uniform and greedy-optimal allocation; Sampler A $\phi$ marginal (mean with an ESS-based $z$, scale, SWD). |
| Measured | Wall chart: HalfCauchy log-concave fraction 0.503 raw $\to$ 1.000 charted; round trip and log-Jacobian error $2.2\times10^{-16}$; 0 wall violations. Newton: one step hits the Gaussian conditional mode to $1.1\times10^{-16}$ with precision error $1.8\times10^{-15}$; eight steps reach the BFGS mode to $3.7\times10^{-12}$ ($\log p$: $-3.673\to-0.827\to-0.256$). ILT: bijection error $\le 2.2\times10^{-16}$ and log-det error $\le 1.1\times10^{-16}$ for $K=0,1,5$; grid pushforward mass 1.000000; SoftAbs eigenvalues $\{2.000, 2.778\}$ from raw $\{-2.778, 2.000\}$. Frozen: Jacobian error $3.5\times10^{-9}$, per-$\phi$ bijection $8.9\times10^{-16}$, log-det error $1.1\times10^{-16}$. SIR at $K=16$: block ESS/$K$ 0.787 at $N=10$ and 0.785 at $N=250$, while one-shot global IS ESS/$K$ falls from 0.195 to 0.069 (floor $1/K=0.0625$); RMSE ratio $\text{rmse}_{250}/\text{rmse}_{10}=0.188$ (ideal 0.200); allocation variance 6.275 vs 9.883 uniform and 6.200 greedy optimum. Sampler A, 900 post-warm-up sweeps: $\phi$ mean error 0.052 ($z=1.64$, ESS 245), scale ratio 1.030, SWD 0.071. Wall time 37.8 s on a Colab CPU. |

## Fixes after review

- The Newton step was $x + H^{-1}g$, which on a concave target moves *away* from the mode; it is now $x - H^{-1}g$ (saddle-free). No check caught it, because bijection and log-det exactness hold for any anchor. N1 and N2 now test the anchor against ground truth.
- SoftAbs used $\lambda\coth\lambda$, whose implicit floor of 1 overrode the `floor` argument and inflated precisions below 1 (precision 1 became 1.31). It now uses $\lambda\coth(\lambda/c)$.
- `hmc_on_phi` shifted the momentum by a random vector before and after the leapfrog run, which broke reversibility; it is now plain leapfrog HMC.
- Block SIR reused one PRNG key for the candidates and for the selection.
- Checks that could not fail were removed or replaced: F4 read a dataclass default (`n_hessian_per_eval = 0`); the block-evaluation budget was a product of constants; F1 differentiated the linear map it was meant to validate; S1 centred the proposal on the truth, so symmetry made any weights unbiased; S3 compared measured block ESS with a formula for global IS. The `--baseline` mode, whose four "checks" were built to fail, is gone. The baselines are now measured inside the checks (W4, S3, S4).

## Files

- `ilt_block_csir.py`: wall charts, SoftAbs/ILT and frozen ILT, block conditional SIR (ragged and batched), Square-Root Allocation Law, and Sampler A. Mutable.
- `harness.py`: analytic hierarchical Gaussian, HalfCauchy wall target, mixed-sign 2D target, dense-grid normalisation, BFGS reference, and PASS/FAIL checks.
- `program.md`: research brief.
- `results.tsv`: all runs. The first two rows predate the fixes above.

## Scope of this PoC

- Implemented and measured: wall chart exactness and log-concavity lift, ILT exactness/log-det/normalisation for several $K$, frozen-anchor exactness and Hessian cost, block SIR scaling, allocation law, and a short end-to-end Sampler A run.
- Simplified: the defensive incumbent is one recycled candidate from the same fixed $t_5$ proposal; the general multi-wall `min_j` chart is represented by an interval chart; the HMC-on-$\phi$ kernel uses a fixed step size; the Square-Root Allocation Law is checked on predicted variances $\sum_i(1+\chi_i^2)/K_i$ with exact $\chi_i^2$, not on measured SIR runs or the fallback to joint HMC.
- Not measured: the frozen-versus-full ILT mixing and cost comparison (the Hessian saving is structural only), and Sampler B.
- Not attempted: the full hierarchical Wiener DDM benchmark, simulation-based calibration, comparison with correlated pseudo-marginal/nested Laplace, and the Motorcycle heteroscedastic GP.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
