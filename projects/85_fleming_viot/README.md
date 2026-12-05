# 85 · Fleming-Viot interacting particle systems

This project samples separated multimodal targets under a matched gradient budget using an annealed Fleming-Viot interacting particle system. `run_fleming_viot` evolves 512 particles along an adaptive geometric tempering path from a broad Gaussian reference to the target, killing low-weight particles onto surviving colony members via systematic resampling and rejuvenating with acceptance-adapted MALA.

| | |
| :--- | :--- |
| Output | Weighted particles `(particles, log_w, log_z_hat)` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact via Feynman-Kac / SMC importance weights |
| Status | Implemented. Score -0.236530 held-in / -0.230745 held-out (baseline -0.468863 / -0.310199) |
| Score | `-mean(mode_tvd + 0.5 * swd)`, higher is better |

## The idea

On targets whose modes are separated by deep low-density troughs, independent local MCMC chains stay trapped in whichever basin they start in and recover biased mode weights. An annealed Fleming-Viot (Feynman-Kac) particle system bridges a broad unimodal reference `pi_0 = N(0, s0^2 I)` to the target `pi_T` along `pi_t(x) propto pi_0(x)^{1 - beta_t} pi_T(x)^{beta_t}`.

`run_fleming_viot` in `fleming_viot.py` starts `n_particles = 512` particles from `pi_0` with `s0 = 3.0` and tracks cumulative Feynman-Kac log-weights `log_w_acc`. At each tempering step, `choose_beta` bisects on the cumulative weights `log_w_acc + d_beta * (log pi_T - log pi_0)` so the effective sample size stays near `0.65 * N`. Before updating `log_w_acc`, `log_z_hat` accumulates the exact unbiased SMC increment `logsumexp(log_w_norm + log_incr)`. Whenever cumulative ESS drops below `0.68 * N`, `kill_and_branch` kills low-weight particles and clones survivors using `_systematic_resample` on `_normalized_weights(log_w_acc)`, then resets `log_w_acc` to zero. `_rejuvenate_pt` then runs Metropolis-adjusted Langevin steps invariant to `pi_t`, adapting step size `h` strictly from acceptance rate. At `beta = 1`, the function returns the particles, the normalized remaining `log_w_acc`, and `log_z_hat`.

## Tricks

- `choose_beta` bisects on the cumulative log-weights `log_w_acc + mid * base` rather than the single-step increment, keeping cumulative ESS controlled even when a step does not resample.
- `kill_and_branch` triggers on `_ess_from_logw(log_w_acc) < 0.68 * N` and resamples from `_normalized_weights(log_w_acc)`, never dropping accumulated weights.
- `log_z_hat` updates by `logsumexp(log_w_norm + log_incr)` using the normalized weights before each increment, keeping the normalizing-constant estimate unbiased whether or not the previous step resampled.
- `_rejuvenate_pt` adapts the MALA step size `h` after each step toward a 0.57 acceptance rate (`h = clip(h * exp(0.25 * (rate - 0.57)), 0.05, 3.0)`) without reading any private target attributes.
- Budget checks reserve evaluations for final rejuvenation at `beta = 1` so the 512-particle colony always stays within `max_evals = 40,000`.

## Guarantees

| | |
| :--- | :--- |
| In theory | The Feynman-Kac particle system with exact incremental weighting, systematic resampling, and `pi_t`-invariant MALA kernels yields an unbiased normalizing-constant estimator `exp(log_z_hat)` and converges to `pi_T` as `N -> inf`. |
| Where it can break | Modes outside the support of the `s0 = 3.0` Gaussian reference or modes narrower than what 4 MALA rejuvenation steps per temperature can mix into. |
| What the harness checks | Finite particles, finite normalized weights, `|log_z_hat| < 0.75` against true `log Z = 0`, mode-weight TVD `< 0.35`, SWD `< 5.0`, evaluation budget `<= 40,000` per target, and wall time `<= 10s`. |
| Measured | Mode TVD 0.063 held-in and 0.075 held-out. SWD 0.347 held-in and 0.312 held-out. `|log_z_hat| <= 0.08` across all four targets. Wall time 0.73 s. |

## Good to know

- The sampler calls only `target.value_and_grad_batch` and reads no target metadata such as `sigma`, `centers`, or `weights`.
- Each target uses about 17,000 to 23,000 of the 40,000 gradient evaluation budget.
- The harness targets are separated 4D and 6D Gaussian mixtures with 2, 3, and 4 modes (`sigma` between 0.45 and 0.50, mode centers at distance 2.2 to 3.0 from the origin).

## Files

- `fleming_viot.py`: annealed Fleming-Viot SMC sampler (`run_fleming_viot`).
- `harness.py`: separated multimodal targets, unbiasedness and accuracy gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
