# 07 · Surrogate delayed-acceptance MCMC

Gradient-free MCMC on a budget of 5,000 log-density calls per target. A local linear surrogate fit to past evaluations screens MALA-type proposals before the true density is called.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.69 held-in / 3.26 held-out, baseline 0.751 / 0.164 |
| Score | Minimum ESS per 1,000 oracle calls minus $0.5 \times$ mean SWD, higher is better |

## The idea

When each call to $\log p$ is expensive and no gradient exists, most calls in random-walk Metropolis go to proposals that are rejected. Delayed acceptance (Christen and Fox) puts a cheap surrogate $s$ in front of the true density. Stage 1 accepts with $\min(1, \frac{s(y)\,q(x \mid y)}{s(x)\,q(y \mid x)})$ and costs no oracle call. Only the proposals that pass stage 1 reach stage 2, which accepts with $\min(1, \frac{p(y)\,s(x)}{p(x)\,s(y)})$. The two stages together satisfy detailed balance for $p$.

`surrogate_mcmc.py` runs 4 chains of 1,100 steps, with 200 burn-in steps. At each step each chain picks one of three moves. With probability 0.25 it makes a surrogate-gradient MALA proposal with delayed acceptance. With probability 0.57 it makes an adaptive random-walk proposal. With probability 0.18 it makes a differential-evolution (DE) proposal along the difference of two other chains. The last two go straight to the oracle.

## Tricks

- The surrogate is a weighted local linear regression on the $\max(3d + 6, 20)$ nearest cached points, kept in a ring buffer of 800 evaluations. Its slope serves as the gradient in the MALA drift. Its intercept serves as $s(x)$ in the screen.
- The MALA drift is preconditioned by the chain's adapted covariance and capped at length 2, so a bad local fit cannot throw the proposal far away.
- The proposal covariance of each chain is a blend of its own sample covariance and the pooled covariance of all chains (Haario-style adaptive Metropolis), updated every 50 steps.
- Step sizes for the random-walk and MALA moves are tuned toward acceptance 0.25 and 0.20 during burn-in and then frozen.
- DE proposals use the spread of the other chains, which gives scale and direction information without any extra oracle call.

## Guarantees

| | |
| :--- | :--- |
| In theory | Delayed acceptance with a fixed surrogate and fixed proposals leaves $p$ invariant. Random-walk and DE moves with a Metropolis step do the same. |
| Where it can break | The surrogate cache keeps changing until the end of the run, so the kernel stays adaptive and the invariance holds only approximately. All 4 chains propose DE moves from the same current states and accept in parallel. Exact DE-MC updates the chains one at a time. If the budget runs out, the remaining draws are copies of the last state. |
| What the harness checks | No gradient calls at all (the oracle raises on any autodiff call). At most 5,000 oracle calls per target. SWD $\le 8$ and scaled mean error $\le 8$. Wall time $\le 20$ s. |
| Measured | Minimum ESS per 1,000 calls 2.10 held-in and 4.23 held-out. SWD 0.80 held-in and 1.95 held-out. The adaptive random-walk baseline had 1.12 and 1.19 for ESS, 0.73 and 2.05 for SWD. |

## Good to know

- SWD is in raw coordinates. The held-in SWD got slightly worse than the baseline (0.80 against 0.73). The score gain comes from ESS.
- The SWD and mean-error gates at 8 are very loose for these targets.
- The method needs only $\log p$. It gives no $\log Z$. It is local: DE moves help across a stretched posterior, but nothing targets separated modes.
- The final run took 18.1 s of the 20 s wall budget, against 7.8 s for the baseline. Each MALA proposal needs two local regressions, and the loop runs in plain NumPy.

## Files

- `surrogate_mcmc.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the zero-gradient oracle, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
