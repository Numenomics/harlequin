# 90 · Contact-geometry / Nosé-Hoover thermostatted samplers

An MCMC sampler for ill-conditioned and hierarchical targets. The code is still the baseline: leapfrog Hamiltonian Monte Carlo (HMC) with a diagonal preconditioner from warmup.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 23.0 held-in / 14.6 held-out |
| Score | Mean minimum ESS per 1000 target evaluations minus 0.5 × mean SWD, higher is better |

## The idea

The brief asks for contact or thermostatted HMC. Phase space gets an extra contact variable $s$ or a Nosé-Hoover friction $\xi$ that moves energy between slow and fast directions. The Metropolis-Hastings acceptance then has to include the phase-space compression factor $\exp(-\int \xi \, dt)$, because the dynamics no longer preserve volume. None of that is built yet.

The baseline is plain HMC. Each iteration draws a fresh $N(0, I)$ momentum, runs 6 leapfrog steps, negates the momentum and accepts with the usual energy-error test.

## Tricks

- The leapfrog step is a vector $\epsilon \, s$, with $s$ the per-coordinate standard deviation of the warmup draws. That is equivalent to HMC with the diagonal mass matrix $\operatorname{diag}(s^{-2})$. $s$ is set once, at 75% of warmup, from the second half of the warmup draws so far, clipped to $[0.05, 10]$.
- During warmup the scalar $\epsilon$ follows the multiplicative update $\epsilon \leftarrow \epsilon \, e^{0.05(a - 0.65)}$, with $a$ the 0 or 1 acceptance, which aims at 65% acceptance. It is frozen after warmup, so the sampling phase is a fixed Markov kernel.
- A non-finite density or gradient inside the trajectory counts as a rejection.
- Nothing further is built. There is no thermostat, contact variable or partial momentum refreshment.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a fixed step size and mass matrix leaves the posterior invariant. Draws are exact in the limit of long run time. |
| Where it can break | Warmup is short: 120 iterations, with the preconditioner taken from about 45 draws. A diagonal preconditioner cannot fix the rotated condition number of $10^4$ in `ill_cond_gaussian_100d`. The slow directions then mix poorly, and 200 draws per chain may not cover them. |
| What the harness checks | No NaNs, all draws within $\pm 10^6$. SWD $\le 8.0$ on `ill_cond_gaussian_100d` and $\le 5.0$ elsewhere, mean error $\le 3.5$ per $\sqrt d$, against cached reference draws. At most 150,000 evaluations per target, wall $\le 15$ s. |
| Measured | Held-in: 23.5 ESS per 1000 evaluations, mean SWD 1.00. Held-out: 14.6 ESS per 1000 evaluations, SWD 0.064. 4 chains of 200 draws. Wall 7.4 s. |

## Good to know

- The held-in score is a mean over `ill_cond_gaussian_100d` and the 10-dimensional non-centered `eight_schools`. Per-target numbers are not logged, so it is not known which target carries the ESS.
- SWD is in the target's own units. On a Gaussian with variances from $10^{-2}$ to $10^2$ the gates are loose, and the SWD term in the score is small next to the ESS term.
- Each iteration costs 6 gradient evaluations, about 7700 per target in all. That is about 5% of the budget.
- The sampler is local and gives no estimate of $\log Z$. It needs gradients of $\log p$.
- The harness cannot check detailed balance or volume compression. It checks only the draws against the reference.

## Files

- `contact_sampler.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the run settings, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
