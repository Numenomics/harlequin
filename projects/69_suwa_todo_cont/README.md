# 69 · Continuous-space Suwa-Todo lifting

A rejection-free block update that moves whitened coordinates between cells of their Gaussian conditional with a Suwa-Todo transition matrix, on top of a Gaussian surrogate fitted from gradient probes.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 500 held-in / 226 held-out, baseline 0.155 / 0.002 |
| Score | Minimum split-ESS per 1000 target calls minus 0.5 times SWD minus 0.5 times the rejection rate, averaged over targets. Higher is better |

## The idea

The Suwa-Todo geometric allocation builds a transition matrix $P$ among discrete states with weights $w$ that satisfies global balance, $\sum_i w_i P_{ij} = w_j$, without detailed balance. When the largest weight is at most half the total, $P$ has a zero diagonal, so the move never stays put.

`sample_suwa_todo_cont` in `suwa_todo_cont.py` first fits a Gaussian surrogate $N(\mu, \Gamma^{-1})$ and whitens with it. Each step draws a random orthonormal frame of $k = \min(d-2, 7)$ directions. Each frame coordinate is standard normal under the surrogate. The code splits the real line into 9 cells with masses $(1,2,3,4,5,4,3,2,1)/25$, draws a new cell from the Suwa-Todo row of the current cell, and then draws the coordinate exactly within that cell by the inverse normal CDF. Because $P$ preserves the cell masses, the standard normal stays invariant and nothing is rejected.

This kernel leaves the surrogate invariant. The target enters only through the fit. The code uses the kernel only when the relative residual of the fit is below $10^{-8}$, which means the sampled gradients are approximately affine in the probe positions. The check is a heuristic on a finite set of probes and says nothing about the rest of the space. Otherwise the code falls back to a Metropolis block independence proposal. All benchmark targets are Gaussian, so the Suwa-Todo branch always runs.

## Tricks

- The surrogate comes from a least-squares regression of gradients on positions. For a Gaussian the gradient is linear in $x$, so the fit recovers the precision and mean to round-off. It takes 2 rounds of $d + 8$ gradient probes. The second round spreads its probes with the first fit's covariance around the first fit's mean.
- The tent-shaped cell masses are unequal with a maximum of 0.2, below 1/2. The Suwa-Todo matrix is then non-reversible with a zero diagonal.
- The draw inside the new cell is exact, so there is no accept/reject step and the rejection rate is 0.
- A fresh random frame each step spreads the updates over all directions.

## Guarantees

| | |
| :--- | :--- |
| In theory | If $\log p$ is exactly quadratic and the fit recovers it, each update leaves the target invariant, and the chain is exact in the limit of long run time. For any other target the Suwa-Todo branch samples the surrogate, so it is biased. |
| Where it can break | A target that is quadratic near the probes and different elsewhere passes the residual check. Two well-separated Gaussian modes are an example: the chain then samples one Gaussian and misses the other mode, with no rejection to signal it. A target that fails the check goes to the fallback. The fallback acceptance has the wrong sign on its proposal term: the code uses $\log p' - \log p - \tfrac12(\lVert a' \rVert^2 - \lVert a \rVert^2)$, and independence Metropolis-Hastings needs $+\tfrac12$. That chain targets a distribution narrower than $p$. No benchmark target reaches this branch. |
| What the harness checks | At most 100,000 calls per target. No NaNs. A reported rejection rate in $[0, 1]$. Unstandardized SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 exact draws. Wall time $\le 10$ s. |
| Measured | Rejection rate 0. ESS per 1000 calls 500 held-in and 226 held-out. SWD is not logged. The score formula implies about 0.10 on both splits. Wall time 1.9 s. |

## Good to know

- The result is that of an exact sampler for a Gaussian that the fit recovered exactly. After the $2(d+8)$ gradient probes, no target value affects any draw. A direct draw from $N(\mu, \Gamma^{-1})$ would give i.i.d. samples. The block update only refreshes part of the space per step, which is slower than that.
- Each step calls `log_prob` once and never uses the value. These calls (1604 per target, counting one per chain at the start) are almost the whole call count, and the score divides by them.
- The frame refreshes 6 of 8 and 7 of 10 directions per step held-in, but only 7 of 14 and 7 of 16 held-out. This is why the held-out ESS is lower.
- The project title says lifting. The code has no lifting variable, persistent direction or momentum. The non-reversibility is only in the cell matrix.
- The rejection rate is self-reported. The harness only checks that it lies in $[0, 1]$. The surrogate is a single Gaussian, so the method cannot represent separated modes. It gives no $\log Z$.

## Files

- `suwa_todo_cont.py`: the surrogate fit, the Suwa-Todo allocation and the sampler. This is the file the research loop edits.
- `harness.py`: the Gaussian targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
