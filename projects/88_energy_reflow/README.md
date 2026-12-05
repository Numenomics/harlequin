# 88 · Energy-weighted 1-step reflow

A single-step invertible transport map from $N(0, I)$ to the posterior with an exact Jacobian log-determinant and normalized $\log q$, fitted from target energy and gradients alone.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.897 held-in / 0.905 held-out, baseline -0.242 / -0.051 |
| Score | Mean importance-sampling ESS fraction minus 0.2 times mean SWD of the raw draws, higher is better |

## The idea

A one-step pushforward $x = T(z)$ with $z \sim N(0, I)$ gives exact importance weights $\log w = \log p(x) - \log q(x)$ whenever $T$ is a diffeomorphism and $\log q(x) = \log N(z; 0, I) - \log \lvert \det J_T(z) \rvert$ is known in closed form.

`fit_and_sample_energy_reflow` in `energy_reflow.py` composes four invertible layers inside `_forward`: a monotone radial warp $u = s(\lVert z \rVert) z$, a lower-triangular Cholesky affine map $y = \mu + L u$, a conditional-scale coupling $y_i \leftarrow y_i \exp(b_i y_0)$ for $i \ge 1$, and a monotone cubic warp $x_i = y_i + a_i y_i^3$. Inference applies `_forward` once to 512 base normal draws.

## Tricks

- Stage 1 (`_population_mc`) fits the affine layer $(\mu_a, L_a)$ with 10 iterations of adaptive importance moment matching on pools of 1024 draws, calling only `target.log_prob_batch`. `_tempered_weights` tempers the log-weights until pool ESS is at least half the pool size.
- Stage 2 runs 64 preconditioned MALA chains (`_mala`, `eps=0.05`, `burn=40`, `thin=3`) using `target.value_and_grad` and `target.log_prob_batch`, capping the step count from `target.max_evals` to leave budget for later stages. `_rectify` then fits $(\mu_r, L_r, b_r)$ by iterating weighted linear regression (`_wls`) of $\log(z_{1:}^2 + 10^{-3})$ on $y_0$.
- Stage 3 (`_is_rewire`) draws 1024 points from the rectified map, resamples them systematically with tempered importance weights, and runs 8 more rectification iterations.
- If $\max_i \lvert b_{r,i} \rvert > 0.15$ (heteroscedastic targets such as `funnel_6d`), the solver keeps the rectified coupling map. Otherwise it keeps the Stage 1 affine map and searches radial exponent $g_1 \in \{0.0, 0.1, 0.2, 0.3\}$ with $g_0 = -g_1 \log(1 + d)$ on a fixed pool of 1024 draws (`_ess_on_pool`) to pick the highest-ESS heavy-tail warp.
- Every layer has an analytic log-determinant in `_forward`, with $g_1 > -0.5$ enforced through a sigmoid in `_unpack` and positive diagonal entries on $L$ enforced by exponentiation.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every layer in `_forward` is a global diffeomorphism with an exact $\log \lvert \det J_T \rvert$, so $q$ is normalized with full support. Self-normalized importance sampling with $\log w = \log p - \log q$ is consistent as the number of draws grows. |
| Where it can break | The conditional-scale coupling conditions only on coordinate 0, and the radial grid searches $g_1$ only up to 0.3. Multimodal targets, funnels ordered on another coordinate, or targets with heavier tails than $g_1 = 0.3$ can produce low ESS and high Pareto $\hat k$. |
| What the harness checks | No NaNs in samples or `log_q`, raw unweighted SWD $\le 6.0$ and mean error $\le 6.0$ per $\sqrt d$ against 2000 exact reference draws, at most 50,000 evaluations per target, and wall time $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.952, mean Pareto $\hat k$ 0.11, mean SWD 0.278. Held-out: ESS fraction 0.945, mean Pareto $\hat k$ 0.20, mean SWD 0.204. Wall time 1.02 s. |

## Good to know

- The monotone cubic parameter `a` is initialized near identity ($\exp(-8) \approx 3.35 \times 10^{-4}$) in `_pack` and is never optimized during fitting.
- `_inverse` is defined in `energy_reflow.py` for bijectivity verification and is not called by `fit_and_sample_energy_reflow` or `harness.py`.
- SWD is measured on the raw draws before importance reweighting, so the score rewards a map that matches the target directly while ESS measures weight quality.
- `harness.py` does not independently check that `T` is one step or that `log_q` integrates to 1. Pareto $\hat k$ is logged for diagnostics and is not a gate.
- The targets are `corr_gaussian_8d` and `funnel_6d` held-in, and `corr_gaussian_12d` and `student_t_8d` (5 degrees of freedom) held-out.
- The method needs first-order gradients of $\log p$ for the MALA stage.

## Files

- `energy_reflow.py`: the one-step transport map and energy-only fitting pipeline. This is the file the research loop edits.
- `harness.py`: the targets, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
