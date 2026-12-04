# 80 · Matrix-controlled stochastic localization

Tempered sequential Monte Carlo (SMC) from a Laplace-mixture proposal to the posterior, with a matrix preconditioner that changes along the temperature path. The code uses the name stochastic localization, but what it runs is annealed SMC with MH-corrected Langevin moves. It builds no Girsanov path weights.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.807 held-in / 0.594 held-out, baseline -0.842 / -0.952 |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD $- 0.5 \times$ mean mode-weight TVD, higher is better |

## The idea

`program.md` proposes stochastic localization with a matrix-valued observation schedule $dY_t = C_t^{1/2} X\,dt + dW_t$ and exact Girsanov weights. The code does not simulate that process. It runs SMC on the geometric bridge $\gamma_\beta \propto q_0^{1-\beta} \pi^\beta$, with incremental weights $(\beta_k - \beta_{k-1})(\log \pi - \log q_0)$, resampling when the ESS falls below half the particle count, and the standard SMC estimate of $\log Z$.

`sample_and_weight` in `matrix_sl.py` first runs 16 normalized-gradient ascents from scrambled Sobol starts, removes duplicate end points, and fits a Laplace Gaussian with a central finite-difference Hessian at each. Components get Laplace mass $\pi(m) \sqrt{\det 2\pi\Sigma}$. The proposal $q_0$ is this mixture (weight 0.8) plus four centered Student-t components with 3 degrees of freedom and widths from 1.2 to 8.5 (weight 0.2). The SMC then uses 10 temperatures spaced as $1 - (1 - s)^2$ and 4 more sweeps at $\beta = 1$.

## Tricks

- The "matrix control" is the move covariance $C_\beta = ((1-\beta) P_0 + \beta P_1)^{-1}$. $P_0$ is the inverse covariance of the whole proposal mixture (wide, spans the modes) and $P_1$ is the mass-weighted mean of its component precisions (local). Early moves are long, late moves are local.
- Moves alternate between MALA and a random walk, both with the $C_\beta$ preconditioner and an MH correction for $\gamma_\beta$. The MALA drift is capped at 1.5 in whitened units. The cap is a deterministic function of the state, so the MH ratio stays exact.
- The heavy-tailed defensive components give $q_0$ full support. They keep the weights bounded on modes the pilot missed and on tails no heavier than a $t_3$.
- Laplace masses give the mixture the right relative mode weights from the start when the modes are close to Gaussian.
- At the end the code folds the remaining weights into $\log Z$ and resamples to equal weights.

## Guarantees

| | |
| :--- | :--- |
| In theory | With MH kernels invariant for each $\gamma_\beta$, the SMC estimate of $Z$ is unbiased for any fixed $q_0$, and the particles are consistent as their number grows. |
| Where it can break | 256 particles and 14 steps are few. If $q_0$ puts too little mass on a mode, few particles reach it and its weight is wrong, though the estimate stays consistent. |
| What the harness checks | On an analytic 8D Gaussian: 6 replicate $\log Z$ estimates with 128 particles must pass `check_unbiased_z` at 3.5 standard errors in $Z$-space. Per target: finite values, normalized weights, SWD $\le 8.0$ and scaled mean error $\le 6.0$. At most 120,000 target calls and wall time $\le 25$ s. |
| Measured | Unbiasedness z-statistic 0.79. Mode-weight TVD 0.049 held-in and 0.068 held-out. SWD 0.845 and 1.86, unstandardized. IS-ESS fraction 1.000 on both splits. |

## Good to know

- The IS-ESS fraction is 1.000 because the code returns equal weights after its final resample. That term of the score is saturated and measures nothing about the sampler.
- The $\log Z$ gate uses a Gaussian target that the Laplace pilot fits exactly, so $q_0$ is already close to the target. The harness does not check $\log Z$ on the real targets.
- The code evaluates the target through `jax.vmap` over all particles. The `CountedTarget` counter records one call per batched call (checked directly: a `jax.vmap` over 256 points adds 1). On the first run of a compiled kernel the budget counter therefore sees a small fraction of the real evaluations. When a cached kernel is reused, the code charges the full expected count by hand. The 120,000-call budget gate is weaker than it looks.
- The pilot can find several separated modes, which helps keep the mode TVD low on the Gaussian mixtures. A mode that no pilot start reaches gets only the defensive Student-t mass.
- The method needs gradients of $\log p$.

## Files

- `matrix_sl.py`: the pilot, the proposal and the SMC. This is the file the research loop edits.
- `harness.py`: the analytic $\log Z$ check, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
