# 25 · Functional tensor-train cross-approximation

A gradient-free density fit on the box $[-4, 4]^d$ where TT-cross builds a functional tensor train for $f = \sqrt{\tilde p}$, giving a proposal $q = f^2 / Z_q$ that normalizes and samples exactly within the 20,000-call zeroth-order budget.

| | |
| :--- | :--- |
| Output | Normalized density with i.i.d. samples and a $\log Z$ estimate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.9998 held-in / 0.9991 held-out, baseline 0.8285 / 0.7345 |
| Score | IS ESS fraction minus $0.5 \times \lvert \widehat{\log Z} - \log Z \rvert$, higher is better |

## The idea

A tensor train writes a $d$-variate function as a product of small matrices, one per coordinate: $f(x) = G_1(x_1) G_2(x_2) \cdots G_d(x_d)$. TT-cross builds it from scalar function evaluations at pivot points only, with no gradients. Once $f$ is a tensor train, its integrals and conditional distributions contract one coordinate at a time, giving exact normalization and exact ancestral sampling.

`fit_ftt_cross` in `ftt_cross.py` approximates the square root of the unnormalized density rather than the density itself. Then $q = f^2 / Z_q$ is non-negative everywhere, even where the interpolant of $f$ crosses zero. Each core holds values on a Chebyshev-Lobatto grid (48 nodes for $d = 4, 6$, and 32 for $d = 8$), with TT ranks 6, 5, and 5.

## Tricks

- One-site cross with maxvol pivots in `_FTTCross`. Each half-sweep evaluates a superblock $f(I_{k-1}, x_k, J_k)$ at every grid node of coordinate $k$, runs QR factorization, picks new pivot rows via `_pivot_rows`, and folds $R$ into the neighbor core. Up to 4 half-sweeps run (LR, RL, LR, RL) while budget remains, with `_Meter` caching repeated points.
- `_find_modes` runs 96 random probes and coordinate ascent from 4 spread-out starts. Their grid-snapped coordinates seed the initial pivot sets so the first sweep visits every discovered mode.
- `finalize` computes $Z_q = \int f^2$ exactly. Each core converts to Chebyshev coefficients, squares into a degree-$2(n-1)$ polynomial core via `_doubled_coef`, and integrates by Gauss-Legendre quadrature with $n + 10$ nodes while tracking core norms (`log_core_norm`) and junction scales in log space.
- `sample` draws 4,608 exact ancestral samples by integrating each conditional Chebyshev density in closed form (`_cheb_int_batch`) and inverting the CDF with 44 bisection steps.
- Every target evaluation goes strictly through the counted `_Meter.logp` wrapper (`no_grad_target.log_prob`). Up to 1,024 counted evaluations are reserved from the 20,000-call cap to compute the unbiased IS evidence estimate $\widehat{\log Z} = \log \text{mean}(\tilde p / q)$, falling back to the zero-eval TT integral `log_Zq + 2 * log_core_norm + ref_lp` if budget is exhausted.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is a normalized density with exact i.i.d. samples and exact $\log q$. Self-normalized IS with $q$ is consistent whenever $q$ covers $\tilde p$ on the box, and the counted IS estimator of $Z$ is unbiased. |
| Where it can break | A mode missed by both `_find_modes` and the cross sweeps gets negligible mass in $q$, biasing IS weights without warning. Higher dimensions or sharper ridges need larger ranks and grids than a 20,000-call budget can fund. |
| What the harness checks | Zero gradient calls, at most 20,000 counted `log_prob` calls, samples inside $[-4, 4]^d$, finite $\log q$ and $\widehat{\log Z}$, IS ESS $\ge 5$, wall time $\le 15$ s. |
| Measured | ESS fraction 1.000 held-in and 1.000 held-out. $\lvert \widehat{\log Z} - \log Z \rvert$ is 0.0002 held-in and 0.0008 held-out. Wall time 3.72 s. |

## Good to know

- All 20,000 evaluations are strictly counted through `no_grad_target.log_prob`, with zero calls to `log_prob_raw`.
- The benchmark targets are favorable to low-rank tensor trains: `banana_4d_exact_z` splits into two independent 2-D blocks, and the 6-D and 8-D targets are two-component mixtures of isotropic Gaussians.
- The harness does not explicitly check normalization of $\log q$; normalization here holds by construction from exact Gauss-Legendre integration of $f^2$.
- The method requires only scalar `log_prob` evaluations on a known bounded box $[-4, 4]^d$ and zero gradients.

## Files

- `ftt_cross.py`: the TT-cross fit (`fit_ftt_cross`), exact normalization, ancestral sampler, and fallback. This is the file the research loop edits.
- `harness.py`: the three box-bounded targets with exact $\log Z$, call counter, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
