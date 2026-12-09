# 122 · Symplectically Split Continuous–Discrete–Ordinal Kinetic Flow (CDO-Kinetic Flow)

A non-reversible Markov kernel for mixed-measure posteriors on $\mathbb{R}^{d_c}\times\mathbb{Z}^{d_o}\times\prod_m\{1,\dots,K_m\}$. A **persistent ordinal momentum** lets count coordinates glide across wide lattices instead of diffusing by ±1 random walk. One step is the symmetric Strang split: continuous half-step → ordinal glide → categorical Gibbs → continuous half-step.

| | |
| :--- | :--- |
| Output | Correlated mixed-state chains (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact w.r.t. $\mathrm{Leb}^{d_c}\otimes\mathrm{Count}^{d_o+d_{\mathrm{cat}}}$ |
| Status | PoC. 11/11 checks pass on Colab. On bounded $K=64$ lattices, ordinal MinESS/eval is 23.4× (nearly flat target) and 9.9× (peaked target) that of the reversible ±1 kernel |
| Score | Held-in $-\mathrm{TVD}_{kc}-\max_c|\hat p(c)-p(c)|-0.02\,\mathrm{wall}$. Held-out (flat $K=64$) $\mathrm{MinESS}/1\mathrm{k\,evals}-0.5\,\mathrm{rel.var.err}-0.02\,\mathrm{wall}$. Higher is better |

## The idea

Augment $(x,k,c)$ with continuous momentum $p$ and ordinal momentum $m\in\{-1,+1\}^{d_o}$:

1. **Continuous half-step.** Fixed-$L$ leapfrog on $x$ with an MH correction. A rejection flips $p$ (generalised HMC), and $p$ is fully refreshed with probability 0.1.
2. **Ordinal glide.** For each $j$, propose $k_j+m_j$ and accept with $\min(1,\pi'/\pi)$. A proposal outside $\{0,\dots,K_j-1\}$ is rejected. Accept keeps $m_j$; reject bounces $m_j\to-m_j$. Then $m_j$ flips with probability $\eta_{\rm ord}=0.01$. This is the lifted ±1 Metropolis kernel, with skew detailed balance under $S(k,m)=(k,-m)$. With $\eta_{\rm ord}=1/2$ it is the reversible ±1 kernel, which serves as the baseline.
3. **Categorical update.** Exact conditional Gibbs.
4. **Optional conditional centering.** Move $x$ by $\hat\mu(k',c)-\hat\mu(k,c)$ together with $k$. This is a unit-Jacobian involution, used for strongly coupled $(x,k)$.

Every factor preserves $\pi(x,k,c)\,N(p)\,2^{-d_o}$. One jitted `lax.scan` sampler serves both the runs and the metered audit.

## Guarantees

| | |
| :--- | :--- |
| In theory | The glide with bounce satisfies skew detailed balance for $\eta=0$, and the $m$ refresh preserves stationarity. HMC and Gibbs preserve the conditionals, so the $(x,k,c)$ marginal is exact. |
| Where it can break | Strong $(x,k)$ coupling without centering (acceptance drops to 0). High-epistasis categorical blocks. Persistence helps least when the target in $k$ is narrow relative to the lattice. Exact Gibbs costs $K_m$ evaluations per block. |
| What the harness checks | • $\phi\circ\phi=\mathrm{id}$<br>• the transition matrix of `ordinal_glide_step` itself (read off by probing its accept boundary) is stationary and skew-balanced to $10^{-10}$, with every accept boundary exactly at $\alpha$<br>• on `mixed_enum_4x2`: TVD and category error $<0.02$ against the analytic marginal; exact $x$ mean and sd within 0.08; SWD $<0.08$ and moment error $<0.05$ against exact draws<br>• MinESS/eval ratio $>1.5$ against $\eta=1/2$ on two bounded $K=64$ lattices (nearly flat, $\tau=20$; peaked, sd 6), plus ordinal mean error<br>• centering raises acceptance on `coupled_8`<br>• the analytic evaluation count equals a metered `CountedTarget` run under `jit` |
| Measured | Colab CPU, 11/11, wall 93.0 s:<br>• glide stationarity residual $2.8\times10^{-17}$, skew 0<br>• TVD 0.0057 (baseline 0.0045), category error 0.0028 (baseline 0.0009); $x$ mean error 0.0007, sd relative error 0.035, SWD 0.040<br>• flat $K=64$: MinESS/1k evals 0.981 vs 0.042 (23.4×); peaked: 4.310 vs 0.435 (9.9×); acceptance 0.97/0.93 in both kernels<br>• mean $k$ error 1.11 (flat), 0.04 (peaked)<br>• coupled acceptance 0.000 → 0.785 with centering<br>Scores: kinetic −0.160 / 0.737, baseline −0.138 / −0.306. On the small mixed target the reversible baseline is slightly more accurate. |

**What changed after review.** The wide-lattice benchmark was a periodic ring with an almost flat tilt, so the persistent walker could circle forever without meeting a wall. That favoured the method. All lattices are now bounded, and moves past an end are rejected and bounce. A second, peaked target was added. Persistence still wins clearly (23× and 10×), but the old ring numbers (8.9×) do not compare. Other fixes:
- The glide check built its own matrix; it now reads the matrix off the method.
- The T2 gate thresholds of 1.0 could not fail; they are now 0.08/0.05, and there is an exact $x$-moment check.
- The exact reference sampler reused one PRNG key for both the discrete draw and the Gaussian noise.
- A duplicate non-jitted sampler and unused helpers were removed.

## Scope of this PoC

- **Categorical update:** exact conditional Gibbs; the $g(t)=\sqrt t$ Suwa–Todo update is not implemented.
- **Targets:** synthetic analytic only. The issue's benchmarks (multi-changepoint Poisson regression, zero-inflated hierarchical counts, mixed factor models), GPU vectorisation and the `TCE` mutation kernel are not implemented.
- **Baselines:** only the identical kernel with $\eta_{\rm ord}=1/2$ (reversible ±1 Metropolis-within-HMC). There is no Gibbs+RWMH and no Barker baseline.
- **Ordinal lattices:** bounded $\{0,\dots,K-1\}$. Unbounded $\mathbb{Z}$ is not tested.

## Files

- `cdo_kinetic_flow.py`: involution, HMC half-step, ordinal glide, categorical Gibbs, `cdo_step`, jitted `sample_chain`, `evals_per_step`. Mutable.
- `harness.py`: analytic targets, method-level glide matrix, accuracy/ESS/centering checks, metered audit, `results.tsv` logging (baseline + kinetic rows). Fixed.
- `program.md`: research brief.
- `results.tsv`: runs. The rows before 09:10 are from the old ring benchmark.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
