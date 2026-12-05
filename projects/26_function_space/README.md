# 26 · Dimension-independent function-space samplers

A preconditioned Crank-Nicolson (pCN) sampler for Gaussian-prior inverse problems that picks its step size from a short probe before running frozen-kernel chains, and on these targets selects prior independence sampling.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 900.15 held-in / 966.06 held-out, baseline 15.81 / 24.06 |
| Score | Minimum ESS per 1000 likelihood evaluations at $d = 256$, minus $0.5 \times$ SWD, higher is better |

## The idea

The posterior is $\pi(u) \propto N(u; 0, C_0)\, e^{-\Phi(u)}$ for a field $u$ on $(0, 1)$, discretised at $d = 32$ and $d = 256$ sine modes. pCN proposes $u' = \sqrt{1 - \beta^2}\, u + \beta \xi$ with $\xi \sim N(0, C_0)$ and accepts with $\min(1, e^{\Phi(u) - \Phi(u')})$. The proposal is reversible with respect to the prior, so the acceptance rate does not decay with $d$. The baseline fixes $\beta = 0.35$.

`run_pcn` in `func_sampler.py` keeps the pCN kernel and tunes $\beta$ once via `_select_beta` before sampling. It runs short probe chains on the ladder $\beta \in \{1.0, 0.85, 0.70, 0.55, 0.40, 0.25\}$ and keeps the step with the best predicted efficiency. All probe draws are discarded so every returned chain runs under a fixed, frozen $\beta$. At $\beta = 1.0$, pCN is an independence Metropolis sampler with the prior as proposal. The likelihood here reads 8 sensor values with noise standard deviation 0.25 or 0.30, so the posterior is close to the prior, and $\beta = 1.0$ reaches near one independent draw per evaluation.

## Tricks

- `_efficiency` ranks candidate step sizes from acceptance alone. A pCN step has lag-one autocorrelation $\rho_1 = (1 - a) + a\sqrt{1 - \beta^2}$ for acceptance rate $a$, and the code maximizes $(1 - \rho_1)/(1 + \rho_1)$, a proxy for $1/\tau$. Each probe runs 96 transitions.
- `_select_beta` starts at $\beta = 1.0$ and stops there if acceptance is at least 0.60, since no diffusive step can beat that efficiency. On more informative targets it continues down the ladder and stops early only once acceptance exceeds 0.65 while efficiency declines.
- Every chain starts fresh from a prior draw after `_select_beta` freezes $\beta$, avoiding post-selection adaptive bias from reusing the probe chain.
- Burn-in is 8 steps per chain over 6 chains of 3600 steps each. Chains start from a prior draw, which is already close to the posterior on these targets.

## Guarantees

| | |
| :--- | :--- |
| In theory | pCN with a fixed $\beta$ is reversible with respect to the posterior and well defined on function space. Because `_select_beta` discards all probe draws and freezes $\beta$ before any chain starts, the sampling kernel is exact and converges to $\pi$ as chain length grows. |
| Where it can break | An independence sampler mixes badly when the likelihood is strongly informative and the prior covers the posterior poorly. The probe should then pick a smaller $\beta$, though the choice rests on 96-step acceptance estimates. |
| What the harness checks | No NaNs. Resolution independence $\mathrm{ESS}(256) \ge 0.5\, \mathrm{ESS}(32)$ per target. SWD $\le 1.5$ at $d = 256$ against 1000 reference draws. At most 40,000 likelihood evaluations per target and resolution, and wall time $\le 15$ s. |
| Measured | Minimum ESS per 1000 evaluations 900.15 held-in and 966.07 held-out, close to the ceiling of 1000 for independent draws. SWD 0.0020 held-in and 0.0019 held-out. Wall time 5.00 s. |

## Good to know

- The SWD is in raw field units, and the prior mode standard deviations are $(4 + \pi^2 k^2)^{-3/4}$, at most about 0.14. A gate of 1.5 in these units cannot fail in practice. The baseline SWD was already 0.0022.
- The reference draws come from a fixed-step pCN chain ($\beta = 0.30$, 1000 burn-in, thinned by 3). They are approximate MCMC draws rather than exact draws.
- All three targets are weakly informative. The gain over the baseline comes from $\beta = 1.0$ suiting them. No target in the harness tests the ladder on a strongly informative likelihood.
- The held-out target observes $u^2$ at the sensors, so the posterior is symmetric under sign flip. The prior proposal jumps between the two signs freely.
- The method needs only $\Phi(u)$ and exact prior draws. It uses no gradients and gives no estimate of $\log Z$.

## Files

- `func_sampler.py`: the sampler (`run_pcn`). This is the file the research loop edits.
- `harness.py`: the targets, the reference chain, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
