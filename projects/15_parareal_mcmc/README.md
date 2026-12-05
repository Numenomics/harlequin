# 15 · Parallel-in-time single-chain MCMC

Sliding-window Parareal fixed-point MALA that evaluates blocks of 32 time slices in parallel via `jax.vmap` and reproduces the exact serial MALA trajectory under identical pre-drawn noise.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Pass. Score 5.32x held-in / 6.96x held-out (sequential-round speedup), baseline 1.16x / 1.14x |
| Score | Sequential-round speedup $(T + 1) / \text{parallel\_rounds}$ for $T = 500$ steps, higher is better |

## The idea

A MALA chain driven by fixed noise $(z_{1:T}, u_{1:T})$ satisfies the recurrence $x_{t+1} = a_t (x_t + \frac{1}{2}\epsilon^2 g(x_t) + \epsilon z_t) + (1 - a_t) x_t$. At step size $\epsilon = 0.05$, the drift prefactor $\frac{1}{2}\epsilon^2 = 0.00125$ is small, so a Picard/Parareal fixed-point iteration over a block of $B$ time slices contracts rapidly and converges in a few parallel gradient evaluations.

`run_parareal_mala` in `parareal_mcmc.py` maintains a sliding window of $B = 32$ steps $[t_0, t_0 + B)$. A cheap coarse rollout (zero fine target calls) predicts speculative proposals across the window using the latest cached gradient. One `jax.jit(jax.vmap(val_and_grad_fn))` call evaluates all $B$ proposals in parallel. A sequential verification pass walks the block from $t_0$ using the exact MALA acceptance rule: every leading step whose exact proposal matches the evaluated proposal within $10^{-8}$ is committed to `chain`, while the unconverged suffix is updated with the newly computed fine gradients to form the refined proposals for the next parallel round.

## Tricks

- Setting `props[0]` to the exact proposal from the current frontier `(x_cur, g_cur)` guarantees at least one step commits on every round, preventing stalls even on stiff gradients.
- Sliding the window forward by the exact committed prefix length avoids re-evaluating converged steps and reuses the refined suffix proposals across rounds.
- `RoundTrackedTarget` in `harness.py` wraps `MeteredTarget` with a `custom_vmap` counter so each `vmap` batch of size $B$ counts as $B$ evaluations toward the 100,000 budget and 1 sequential parallel round.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every committed state uses a fine gradient evaluated within $10^{-8}$ of the exact serial proposal and applies the exact Metropolis-Hastings test, so the output reproduces the serial MALA chain and inherits its Tier 2 asymptotic exactness. |
| Where it can break | At much larger step sizes or higher curvature where $\frac{1}{2}\epsilon^2 L \ge 1$, the block fixed-point iteration contracts slowly and falls back toward 1 committed step per round, increasing total target evaluations by up to a factor of $B$. |
| What the harness checks | Maximum absolute difference to an unmetered JIT serial MALA reference $< 10^{-4}$, genuine sequential-round reduction (`cand_rounds < 500`), zero NaNs, at most 100,000 metered evaluations per target, and total wall time $\le 15$ s. |
| Measured | Held-in speedup 5.323x (124.5 parallel rounds vs 501 serial steps, max diff $1.78 \times 10^{-7}$). Held-out speedup 6.958x (72.0 parallel rounds vs 501 serial steps, max diff $5.93 \times 10^{-8}$). Wall time 2.29 s. |

## Good to know

- `harness.py` was updated to remove the asymmetric `io_callback` penalty from `_serial_mala_reference` and to enforce `cand_rounds < T_STEPS` via `RoundTrackedTarget`. Earlier serial Python-loop runs in `results.tsv` are marked `discard`.
- On tiny 10D CPU targets, wall-clock time is dominated by Python dispatch and XLA overhead; the sequential-round metric measures the hardware-independent parallel depth reduction that translates to wall-clock speedup on expensive or GPU-batched likelihoods.
- Held-in targets are `rosenbrock_10d` and `gmm_4mode_10d`; held-out is `student_t_10d`. The method requires first-order gradients and does not return $\log Z$.

## Files

- `parareal_mcmc.py`: `run_parareal_mala` sliding-window Parareal solver.
- `harness.py`: `RoundTrackedTarget`, unmetered JIT serial reference, exactness and round-reduction gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
