# 32 · Speculative draft-and-verify MCMC

A Metropolis-Hastings sampler that drafts a block of $K = 512$ states with a cheap surrogate MALA kernel, scores all of them with the exact target in one parallel batch, and keeps the longest accepted prefix.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1340 held-in / 1130 held-out, baseline 3.74 / 3.58 |
| Score | Accepted transitions per exact-target batch, summed over 4 chains, minus $0.5 \times$ SWD, higher is better |

## The idea

Speculative decoding in language models drafts tokens with a small model and verifies them with the large one in parallel. The same pattern applies to MCMC when the exact density is cheap to evaluate in a batch but each call has fixed latency. A serial MH chain needs one call per step. A drafted block of $K$ states needs one call for $K$ candidate steps.

`run_speculative_mcmc` in `speculative_mcmc.py` rolls out $K$ MALA steps on a diagonal-precision surrogate from the current state, with step size $s = 0.003$. It evaluates the exact log-density at all $4 \times 512$ draft states in one batch. It then walks through each chain's drafts in order and applies the MH test for the surrogate MALA proposal, with the exact target in the ratio. At the first rejection that chain stops and the next batch drafts again from the last accepted state.

## Tricks

- Conditional on all earlier drafts being accepted, draft $i$ was drawn from the MALA kernel centred on the current state. So the prefix decisions match those of a serial MH chain with the surrogate MALA proposal.
- The surrogate gradients at every draft are recomputed in one call and are free under the harness budget, so the reverse proposal density $q(x \mid y)$ costs nothing.
- The start is scaled by the surrogate marginal standard deviations, read from the surrogate gradient at the identity basis.
- The tiny step $s = 0.003$ makes almost every draft acceptable, so a batch yields close to 512 accepted steps per chain.

## Guarantees

| | |
| :--- | :--- |
| In theory | MH with any proposal and the exact target in the ratio leaves the target invariant. Draws are exact in the limit of long chains, provided rejected steps are recorded as repeats. |
| Where it can break | The code records a state only on acceptance. A rejection does not repeat the current state in the output. The recorded sequence is the jump chain, whose stationary law is $\pi(x)\, \alpha(x)$ normalized, with $\alpha(x)$ the acceptance probability. The bias is small only because acceptance is near 1. The step $s = 0.003$ means each chain moves about $0.003 \sqrt{950} \approx 0.1$ in total, against target scales of order 1. The 3200 output states are close to the 4 starting points. |
| What the harness checks | No NaNs. At most 2000 exact batches per target. SWD $\le 1.5$ and moment error (mean and standard deviation) $\le 1.5$ against 1024 exact reference draws. Wall time $\le 10$ s. |
| Measured | 1342 accepted transitions per batch held-in and 1128 held-out. SWD 0.818 held-in and 0.974 held-out, against 0.270 and 0.480 for the serial MALA baseline. |

## Good to know

- The score counts accepted transitions per batch. It does not measure mixing. The results log shows the score rising and the SWD getting worse as $s$ shrinks from 0.25 to 0.003.
- A full run uses only a handful of batches: one for the start and about two for the 950 accepted steps per chain.
- The surrogate is the diagonal of the true precision matrix, supplied by the harness. A real application has to find its own cheap draft model.
- The gates are loose. SWD and moment error are in raw units, and the target scales lie between $\sqrt{0.4}$ and $\sqrt{3.5}$.
- The method is local and gives no estimate of $\log Z$.

## Files

- `speculative_mcmc.py`: the draft-and-verify sampler (`run_speculative_mcmc`). This is the file the research loop edits.
- `harness.py`: the targets with their exact batch evaluator and diagonal surrogate, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
