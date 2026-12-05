# 06 · Non-linear annealing paths

Sequential Monte Carlo (SMC) along a nonlinear $q$-path power-mean bridge from a heavy-tailed Student-$t$ reference to the posterior, paired with cross-fitted escorted Jarzynski affine transport and red-black differential-evolution rejuvenation.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.534 held-in / 0.467 held-out, baseline 0.236 / 0.175 |
| Score | Mean ESS ratio, minus $0.5 \times$ the spread of $\log \hat Z$ over 3 seeds, minus $0.2 \times$ mean SWD. Higher is better |

## The idea

Standard annealed SMC interpolates log-densities linearly along the geometric path $\pi_t \propto \pi_0^{1-t} p^t$. When $\pi_0$ is Gaussian and $p$ is multimodal or heavy-tailed, the linear path can hit sharp phase transitions and high weight variance.

`bridge.py` replaces both the reference and the bridge. It starts from a normalized heavy-tailed Student-$t$ reference $\pi_0 = t_8(0, 2.2^2 I)$ ($Z_0 = 1$) and moves along a nonlinear $q$-path power-mean bridge $\log \pi_\beta(x) = \frac{1}{1-q}\log((1-\beta)\exp((1-q)\log \pi_0(x)) + \beta\exp((1-q)\log p(x)))$ with $q = 1.01$. Between consecutive stages $\beta_{k-1}$ and $\beta_k$, `_fit_diag_transport` fits a damped invertible diagonal affine map $T_k(x)$ that shifts and rescales particles toward the next stage, adding the exact Jacobian term $\log\lvert\det J_{T_k}\rvert$ to the incremental Jarzynski log-weight $\log \pi_{\beta_k}(T_k(x)) - \log \pi_{\beta_{k-1}}(x) + \log\lvert\det J_{T_k}\rvert$.

## Tricks

- To avoid in-sample adaptive bias in $\log \hat Z$, the 256 particles are split into two disjoint halves of 128. Each half's affine transport map $T_k$ is fitted from the opposite half's pilot weights before applying the Jarzynski update.
- `_log_q_path` evaluates the $q$-path stably via `np.logaddexp` from cached $(\log \pi_0, \log p)$ values, so ESS bisection (targeting 88% conditional ESS, capped at 32 stages) uses no extra target calls.
- Each stage runs 6 rejuvenation moves at $\pi_\beta$: 2 red-black differential-evolution (DE-MC) sweeps (step 0 uses mode-hopping $\gamma = 1.0$, step 2 uses $\gamma \approx 2.38 / \sqrt{2d}$) and 4 covariance-preconditioned random-walk Metropolis sweeps with adaptive step scaling.
- Red-black DE-MC updates each 128-particle half using partner differences from the other fixed half, preserving exact detailed balance.

## Guarantees

| | |
| :--- | :--- |
| In theory | With cross-fitted invertible transport maps $T_k$ and $\pi_{\beta_k}$-invariant rejuvenation kernels, the Jarzynski-SMC normalizing constant estimator $\hat Z$ is unbiased and weighted expectations converge to $p$ as $N \to \infty$. |
| Where it can break | The temperature schedule $\beta_k$ and the RWM proposal covariance still depend on the particle cloud, which introduces small finite-$N$ adaptive bias. On 20D separated mixtures (`gmm_8mode_20d`), 256 particles can still suffer mode-weight imbalance. |
| What the harness checks | Normalized finite weights and finite $\log \hat Z$. $\hat Z$ over 3 seeds within 5 standard errors of the true $Z = 1$ (`check_unbiased_z`). Wall time $\le 20$ s. At most 50,000 target evaluations per run. |
| Measured | ESS ratio 1.000 on both splits. Spread of $\log \hat Z$ 0.462 held-in and 0.140 held-out. SWD 1.18 held-in and 2.31 held-out, wall time 4.19 s. The baseline had 0.993 and 0.678 for the spread and 1.34 and 2.43 for SWD. |

## Good to know

- Resampling runs after every stage including the final stage, so returned weights are uniform and the ESS ratio term is always 1.0 (same as the baseline).
- An earlier row in `results.tsv` that kept the baseline linear geometric path without a nonlinear bridge is marked `discard`.
- The method needs only $\log p$, no gradients, and returns $\log Z$.
- SWD is computed in raw coordinates on resampled particles. The harness does not gate on mode-weight TVD on the mixture targets.

## Files

- `bridge.py`: the $q$-path escorted Jarzynski-SMC sampler. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
