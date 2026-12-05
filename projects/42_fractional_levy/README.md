# 42 · Fractional Langevin and Levy-flight samplers

An exact independence Metropolis-Hastings sampler using a pilot-fitted elliptical multivariate Student-$t$ mixture with heavy power-law tails, replacing Gaussian-proposal MALA on heavy-tailed and multimodal targets.

| | |
| :--- | :--- |
| Output | Correlated sample stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 210.96 held-in / 228.17 held-out, baseline 5.84 / 1.18 |
| Score | $\text{min\_ess\_per\_1k} - 0.5 \cdot \text{SWD}$, higher is better |

## The idea

Gaussian-proposal MALA struggles on heavy-tailed targets because light-tailed increments rarely propose tail excursions, causing the chain to collapse into the bulk. `run_levy_sampler` runs a discarded MALA pilot (`_pilot`) to estimate the target's location, covariance, and modes, freezes a heavy-tailed elliptical multivariate Student-$t$ mixture `_StudentTMixture`, and runs four exact independence MH chains (`_independence_chains`) using `target.log_prob`.

For unimodal targets, `_unimodal_proposal` builds a two-component elliptical Student-$t$ mixture: 65% weight on a bulk component whose degrees of freedom $\hat{\nu} \in [2.5, 12.0]$ is estimated from pilot Mardia kurtosis (`_estimate_tail_nu`), and 35% weight on a defensive heavy-tailed component with $\nu = 2.0$ (infinite variance) at $1.5\times$ larger scale. When pilot endpoints spread beyond $4\times$ the within-chain standard deviation, `_discover_modes` polishes modes by normalized gradient ascent, merges duplicates within distance 2.0, and `_multimodal_proposal` constructs a uniform-weight elliptical $t_{16}$ mixture across modes plus a 5% defensive heavy-tailed component.

## Tricks

- `_StudentTMixture.sample` draws a Gaussian vector $g \sim \mathcal{N}(0, I)$ and a shared $\chi^2_\nu$ scale $u$ to return $\mu_k + L_k g / \sqrt{u / \nu}$, matching the exact elliptical multivariate Student-$t$ density evaluated by `_StudentTMixture.log_prob`.
- The 35% defensive $\nu = 2.0$ component keeps the importance ratio $p(x) / q(x)$ bounded on heavy-tailed targets (including targets with $\nu \ge 2$) even when the Gaussian MALA pilot underestimates tail kurtosis.
- `_independence_chains` calls `target.log_prob` instead of `target.log_prob_and_grad` since independence MH does not need gradients.
- `_mala_step` includes the exact `1 / (step * step)` variance factor in the forward and reverse Gaussian proposal log-densities.
- Uniform mixture weights across discovered modes maximize cross-mode jump acceptance while the MH ratio restores exact target mode weights.

## Guarantees

| | |
| :--- | :--- |
| In theory | The proposal `_StudentTMixture` is frozen before the main chains start, and `sample` matches `log_prob` identically. Independence MH satisfies exact detailed balance for the target, and a bounded $p / q$ ratio gives uniform geometric ergodicity. |
| Where it can break | In high dimensions, a poorly conditioned empirical pilot covariance can lower independence MH acceptance. If `_pilot` misses a separated mode, the multimodal proposal will not jump to it except through the 5% defensive component. |
| What the harness checks | No NaNs, chain shape $(4, 500, d)$, evaluation count $\le 50{,}000$ per target, `gate_asymptotic_exact` with SWD $\le 2.5$ and normalized mean error $\le 2.5$ against 2048 reference draws, wall time $\le 10$ s. |
| Measured | Held-in (`student_t_10d`): 211.19 min-ESS per 1000 evals, SWD 0.463. Held-out (`gmm_4mode_10d`): 228.25 min-ESS per 1000 evals, SWD 0.154. Wall time 2.12 s. |

## Good to know

- This code implements heavy-tailed elliptical Student-$t$ independence MH rather than a fractional Langevin SDE discretization.
- Earlier runs in `results.tsv` had a bug where `_StudentTMixture.sample` drew independent 1D Student-$t$ coordinates while `log_prob` evaluated an elliptical multivariate $t$, breaking detailed balance. Those rows are marked `discard`.
- The pilot needs gradients (`log_prob_and_grad`); the main chains use only `log_prob`. It does not estimate $\log Z$.

## Files

- `levy_sampler.py`: MALA pilot, mode discovery, elliptical Student-$t$ mixture, and independence MH (`run_levy_sampler`).
- `harness.py`: the `student_t_10d` and `gmm_4mode_10d` targets, gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
