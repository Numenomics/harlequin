# 07 · Surrogate delayed-acceptance MCMC

Gradient-free MCMC on a budget of 5,000 log-density calls per target. A local linear surrogate fitted during burn-in screens MALA-type proposals before the true density is called, and all adaptation freezes before sampling begins.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.69 held-in / 1.09 held-out, baseline 0.751 / 0.164 |
| Score | Minimum ESS per 1,000 oracle calls minus $0.5 \times$ mean SWD, higher is better |

## The idea

When each call to $\log p$ is expensive and no gradient exists, standard random-walk Metropolis spends most calls on rejected proposals. Delayed acceptance (Christen and Fox) places a cheap surrogate $s$ in front of the true density. Stage 1 accepts with $\min(1, \frac{s(y)\,q(x \mid y)}{s(x)\,q(y \mid x)})$ at zero oracle cost. Proposals that pass stage 1 go to stage 2, which accepts with $\min(1, \frac{p(y)\,s(x)}{p(x)\,s(y)})$. Together the two stages satisfy exact detailed balance for $p$ whenever $s$ and $q$ are fixed.

`surrogate_mcmc.py` runs 4 chains of 1,100 steps with 240 burn-in steps. During burn-in it populates a 600-point ring buffer of evaluated points, adapts per-chain and pooled covariances (`_update_covariance`), and tunes step sizes. At `t == burn_in`, the surrogate cache, proposal covariances, Cholesky factors, and step sizes freeze completely. Every sampling step uses a time-homogeneous mixture of three exact moves: with probability 0.22 a red-black differential-evolution (DE-MC) sweep, and otherwise per-chain surrogate delayed-acceptance MALA (probability 0.30) or preconditioned symmetric random-walk Metropolis (probability 0.70).

## Tricks

- `_fit_local_linear` fits a Gaussian-weighted local linear regression on the $\max(3d + 6, 20)$ nearest points in the frozen surrogate cache. Its slope supplies the surrogate MALA drift and its intercept supplies $s(x)$ for the stage-1 screen.
- The surrogate MALA drift is preconditioned by the frozen chain covariance and capped at norm 2.0 so a noisy local regression cannot launch extreme proposals.
- Red-black DE-MC splits the 4 chains into two blocks (`{0, 1}` and `{2, 3}`). Each block proposes along the difference of the two fixed chains in the opposite block, preserving exact detailed balance.
- Per-chain covariances blend 55% chain covariance with 45% pooled covariance across chains, updated every 40 burn-in steps and once at `burn_in - 1` before freezing.

## Guarantees

| | |
| :--- | :--- |
| In theory | Because the surrogate cache, covariances, and step sizes freeze at `t == burn_in`, every post-burn-in transition (delayed-acceptance MALA, symmetric preconditioned RW, and red-black DE-MC) is time-homogeneous and satisfies exact detailed balance for $p$. |
| Where it can break | The frozen surrogate only covers points visited during the 240 burn-in steps, so proposals far outside that region rely on extrapolated local fits (which still remain exact via stage 2, though stage-1 efficiency drops). If the 5,000-call budget runs out before 1,100 steps, remaining draws repeat the final state. |
| What the harness checks | Zero gradient calls (`ZeroGradOracle` raises on any autodiff call). At most 5,000 oracle calls per target. SWD $\le 8$ and scaled mean error $\le 8$. Wall time $\le 20$ s. |
| Measured | Minimum ESS per 1,000 calls 2.09 held-in and 2.07 held-out. SWD 0.80 held-in and 1.96 held-out, wall time 10.60 s. The adaptive random-walk baseline had 1.12 and 1.19 for ESS, 0.73 and 2.05 for SWD. |

## Good to know

- An earlier row in `results.tsv` that continued mutating the surrogate cache and covariance past burn-in and updated DE chains simultaneously is marked `discard`.
- Freezing the surrogate cache also cut wall time from 18.12 s to 10.60 s (well below the 20 s gate).
- SWD is measured in raw coordinates. Held-in SWD is slightly higher than the baseline (0.80 against 0.73), while held-out SWD improved (1.96 against 2.05); most of the score gain comes from ESS per 1,000 calls.
- The method needs only $\log p$ and returns no $\log Z$. It is a local sampler and does not target separated modes.

## Files

- `surrogate_mcmc.py`: the frozen-surrogate delayed-acceptance and red-black DE sampler. This is the file the research loop edits.
- `harness.py`: the zero-gradient oracle, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
