# 80 · Matrix-controlled stochastic localization

Finite-horizon Matrix-Controlled Stochastic Localization (SL) with exact discrete-time Girsanov path-space Radon-Nikodym weights. The sampler adapts a covariance control matrix $C_k$ online from the particle ensemble to mix across multimodal directions early and local curvature late, then returns genuine un-resampled path-space weights and an unbiased $\log Z$ estimate.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.301469 held-in / -0.015615 held-out, baseline -0.841942 / -0.951762 |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD $- 0.5 \times$ mean mode-weight TVD, higher is better |

## The idea

`sample_and_weight` in `matrix_sl.py` starts $N$ particles from an isotropic heavy-tailed Student-t prior $p_0(x) = t_5(0, 3.0^2 I_d)$ and steers them over $K = 56$ fixed steps along the localization path $\gamma_k(x) = p_0(x)^{1 - \beta_k} \pi(x)^{\beta_k}$ with $\beta_k = (k / K)^{1.8}$.

At each step, `_propose_sl_step` adapts a symmetric positive definite control matrix $C_k$ from the weighted particle ensemble covariance. Early in the schedule, $C_k$ tracks the global weighted covariance (aligned with multimodal separation axes). As $\beta_k$ approaches 1, $C_k$ blends toward a local nearest-neighbor difference covariance (aligned with intra-mode and valley curvature). Each particle advances via a preconditioned Langevin SDE step $X_{k+1} = X_k + b_k(X_k) + \sqrt{\eta_k}\, L_k \xi_k$ with $L_k L_k^\top = C_k$, and `_girsanov_weights_halves` accumulates the exact discrete-time path-space Radon-Nikodym increment $\Delta \log w_k = \log \gamma_{k+1}(X_{k+1}) - \log \gamma_k(X_k) + \frac{1}{2}(\|\xi_k\|^2 - \|\epsilon_k^{\text{rev}}\|^2)$.

## Tricks

- Cross-ensemble matrix adaptation splits the $N$ particles into two independent halves (A and B). Half A adapts its control matrix $C_k^{(A)}$ purely from Half B's weighted ensemble (and vice versa), which removes self-conditioning bias from the reverse kernel $L_k(X_k \mid X_{k+1}; C_k)$ and keeps $\log Z$ unbiased.
- Both the forward SL drift and the reverse kernel apply a deterministic whitened trust-region cap (`_capped_drift`, max whitened norm $2.0 \sqrt{\eta_k}$) so stiff Rosenbrock and funnel gradients stay stable without breaking the Radon-Nikodym ratio.
- Adaptive systematic resampling (`_systematic_resample`) runs independently within each half only on intermediate steps ($k < K - 1$) when a half's ESS drops below 45% of its size. After an intermediate resample, `_propose_mh_halves` and `_accept_mh_halves` apply one MH-corrected matrix-preconditioned MALA sweep with the exact proposal ratio $+\frac{1}{2}(\|\xi\|^2 - \|\epsilon^{\text{rev}}\|^2)$.
- No final resampling is performed at $k = K - 1$. The returned `log_w` are the genuine combined path-space log-weights of both halves (shifted by their accumulated $\log Z_A, \log Z_B$ offsets), so IS-ESS reflects true weight quality rather than a forced 1.0.
- All target evaluations go through `jax.vmap(counted_target.value_and_grad)` with `CountedTarget` metering every particle evaluation accurately (roughly 15,000 to 25,000 calls per target, well below the 120,000 cap).

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact discrete-time Girsanov / Radon-Nikodym path weighting with cross-ensemble control matrices gives an unbiased estimator of $Z$ and asymptotically exact weighted particles as $N \to \infty$ for any fixed schedule length $K$. |
| Where it can break | With $N = 256$ (128 particles per half) in 20 dimensions, finite-sample Monte Carlo drift between the two halves and early resampling can cause mode-weight imbalance (`gmm_8mode_20d` TVD) or lower combined ESS when $\log \hat{Z}_A$ and $\log \hat{Z}_B$ diverge. |
| What the harness checks | On an analytic shifted 8-D Gaussian: 6 replicate $\log Z$ estimates with 128 particles must pass `check_unbiased_z` at 3.5 standard errors in $Z$-space. Per target: finite particles and weights, normalized weights, SWD $\le 8.0$, scaled mean error $\le 6.0$, at most 120,000 counted calls per target, and total wall time $\le 25$ s. |
| Measured | Unbiasedness z-statistic 0.74. IS-ESS fraction 0.635 held-in and 0.594 held-out. Mean SWD 1.0624 held-in and 2.0792 held-out. Mode-weight TVD 0.242 held-in and 0.387 held-out. Wall time 18.39 s. All gates pass. |

## Good to know

- Requires a first-order oracle (`value_and_grad`).
- Exploration scope is annealed global from the heavy-tailed Student-t prior $p_0$, with no mode-finding pilot.
- The $\log Z$ unbiasedness gate tests an 8-D shifted Gaussian; the harness does not check $\log Z$ accuracy on the five benchmark targets.
- Pure-array helpers (`_propose_sl_step`, `_girsanov_weights_halves`, `_propose_mh_halves`, `_accept_mh_halves`) use `@jax.jit` with no target-identity cache and no private counter manipulation.

## Files

- `matrix_sl.py`: Student-t prior, cross-ensemble matrix control, discrete-time Girsanov weights, MH rejuvenation, and `sample_and_weight`.
- `harness.py`: analytic $\log Z$ check, benchmark targets, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs, with earlier tempered-SMC / buggy runs marked `discard`.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
