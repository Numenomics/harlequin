# 67 · Space-filling-curve 1D collapse

Gradient-free importance sampling from a Gaussian proposal fitted by least squares to $\log p$ values on a Sobol design, with an optional correction on 16 cells along a Hilbert curve.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (after importance sampling) |
| Status | PoC. Score 0.981 held-in / 0.981 held-out, baseline 0.195 / 0.012 |
| Score | IS-ESS / M minus 0.2 times SWD, averaged over targets. Higher is better, and 1 is the ceiling |

## The idea

A space-filling curve such as the Hilbert curve maps $[0, 1]$ onto $[0, 1]^d$ and keeps nearby points nearby. Ordering points along it turns a $d$-dimensional density into a one-dimensional one that 1D tools can fit. `program.md` names this, an adaptive QMC-fitted Gaussian proposal, and randomized QMC with control variates as directions.

`fit_hilbert_qmc` in `hilbert_collapse.py` mostly does the second. It evaluates $\log p$ on 1024 scrambled Sobol points in the box $[-4, 4]^d$ and fits a full quadratic $c + b^\top x + \sum_{i \le j} a_{ij} x_i x_j$ by least squares. The quadratic gives a precision matrix $P$ and a mean $P^{-1} b$, and the proposal is $q = N(\mu, P^{-1})$. On a second batch of 2048 points it estimates the ratio $p/q$ in each of 16 Hilbert-curve cells. If any cell is more than 5% off, it reweights $q$ by cell. It returns 4096 Sobol points pushed through $q$ with their exact $\log q$.

## Tricks

- The quadratic fit is a gradient-free Laplace fit. It needs $1 + d + d(d+1)/2$ values (66 at $d = 10$) and gets 1024, so the system is well determined. For a Gaussian target it recovers $\mu$ and $P$ exactly.
- The Hilbert cells keep $\log q$ normalized. Under $q$, $\Phi(z)$ is uniform on the cube, so each of the $2^4$ cells given by the leading bits of the Hilbert index has mass exactly $1/16$. Multiplying $q$ by $16 \lambda_k$ in cell $k$, with $\sum_k \lambda_k = 1$, keeps the total mass at 1.
- The cell masses are shrunk halfway toward uniform. When the correction is active, the output Sobol points are resampled (with replacement if a cell is short) within each cell to match $\lambda_k$. The shape inside a cell is unchanged, so $\log q$ stays valid up to the duplicates.
- A precision that fails the Cholesky factorization gets a small diagonal jitter. A strongly indefinite one still fails and raises.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with weights $p/q$ is consistent because $q > 0$ everywhere. If $p$ is Gaussian the quadratic fit makes $q = p$ and all weights are equal. |
| Where it can break | The fit is a global least-squares quadratic over a fixed box. For a skewed, heavy-tailed or multimodal target the fitted Gaussian can have lighter tails than $p$, and the weights then have infinite variance. The precision can also come out indefinite. The 16-cell correction is coarse. |
| What the harness checks | No gradient calls (they raise). At most 10,000 evaluations per target. No NaNs. After resampling 1024 points by IS weights, SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 exact draws. Wall time $\le 10$ s. |
| Measured | IS-ESS / M is 1.000 on both splits. SWD is 0.096 held-in and 0.093 held-out, in raw units. Wall time 0.05 s. |

## Good to know

- All four targets are rotated Gaussians with condition numbers 8 to 15 in 4 to 10 D. The target named `student_like_6d` is also Gaussian. Their $\log p$ is an exact quadratic, so the fit recovers each target exactly and ESS / M = 1 follows. The result says nothing about non-Gaussian targets.
- On these targets $p/q$ is constant, so the cell correction stays off. The Hilbert curve then has no effect on the output. The Hilbert sort of the first design does not change a least-squares fit either. No one-dimensional collapse of the density is built beyond the 16-cell reweighting.
- The score is close to its ceiling. With ESS / M = 1, the remaining gap is 0.2 times the SWD between 1024 resampled points and 1024 reference draws, which is mostly sampling noise.
- The harness computes the weights from the returned $\log q$. Self-normalized ESS does not depend on the normalizing constant of $q$, so the brief's "exact normalized $\log q$" gate is not checked. The ESS formula treats the QMC points as independent.
- It uses 3072 of the 10,000 evaluations and only $\log p$ values. It finds one Gaussian bump and has no way to represent separated modes.

## Files

- `hilbert_collapse.py`: the quadratic fit, the Hilbert-cell correction and the sampler. This is the file the research loop edits.
- `harness.py`: the Gaussian targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
