# 69 · Continuous-space Suwa-Todo lifting

A rejection-minimizing transition among several candidate points in continuous space. The project is named after the Suwa-Todo algorithm, but the code so far is only the baseline: reversible Multiple-Try Metropolis (MTM) with 8 candidates.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.155 held-in / 0.002 held-out |
| Score | Minimum split-ESS per 1000 target calls minus 0.5 times SWD minus 0.5 times the rejection rate, averaged over targets. Higher is better |

## The idea

The Suwa-Todo algorithm builds a transition among a finite set of states that satisfies global balance with no detailed balance. It allocates probability mass between states geometrically and minimizes the rejection rate, often to zero. The plan is to apply such a rule to the $K$ candidates of a multiple-try step in continuous space. `program.md` lists a continuous Suwa-Todo or Birkhoff-polytope transition, preconditioned directional MTM, and persistent-momentum lifted MTM. None of them is built.

`sample_suwa_todo_cont` in `suwa_todo_cont.py` runs 4 chains of 400 MTM steps from $N(0, 0.5^2 I)$. Each step draws 8 candidates from $N(x, 0.65^2 I)$ and picks one with probability proportional to $p$. It then draws 7 reference points around the pick, adds $x$ as the eighth, and accepts with probability $\min(1, \sum_i p(y_i) / \sum_i p(x^*_i))$.

## Tricks

- With a symmetric proposal the MTM weights reduce to $p(y)$ (Liu, Liang and Wong's MTM with $\lambda = 1/q$), so the proposal density cancels in the acceptance ratio. Sums are taken in log space with a max shift.
- Nothing further is built. The step size is fixed and isotropic, with no warmup or adaptation.

## Guarantees

| | |
| :--- | :--- |
| In theory | MTM satisfies detailed balance with respect to $p$. The chains are exact in the limit of long run time. |
| Where it can break | All 400 steps are returned, with no burn-in removed, so the start at $N(0, 0.5^2 I)$ biases short runs. An isotropic step of 0.65 is poorly matched to targets with condition numbers 25 to 45, so the chains move slowly along the long axes. |
| What the harness checks | At most 100,000 calls per target. No NaNs. A reported rejection rate in $[0, 1]$. SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 exact draws. Wall time $\le 10$ s. |
| Measured | ESS per 1000 target calls is 0.44 held-in and 0.43 held-out. The rejection rate is 0.34 held-in and 0.47 held-out. The scores imply SWD of about 0.23 held-in and 0.38 held-out. Wall time 1.16 s. |

## Good to know

- It needs only $\log p$ values. Each step costs 15 evaluations, about 24,000 per target.
- The sampler reports its own rejection rate, and the harness only checks that it lies in $[0, 1]$. The rejection term of the score therefore rests on a number the harness does not verify.
- The brief's "exact continuous global balance" gate is in practice the SWD and mean-error bounds above. Nothing tests balance directly.
- All targets are rotated Gaussians in 8 to 16 D.
- It is a local sampler and gives no $\log Z$.

## Files

- `suwa_todo_cont.py`: the MTM baseline. This is the file the research loop edits.
- `harness.py`: the Gaussian targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
