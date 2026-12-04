# 25 · Functional tensor-train cross-approximation

A gradient-free density fit on the box $[-4, 4]^d$: TT-cross builds a functional tensor train for $f = \sqrt{\tilde p}$, and the proposal $q = f^2 / Z_q$ can be normalized exactly and sampled exactly.

| | |
| :--- | :--- |
| Output | Normalized density with i.i.d. samples and a $\log Z$ estimate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.00 held-in / 0.999 held-out, baseline 0.829 / 0.735 |
| Score | IS ESS fraction minus $0.5 \times \lvert \widehat{\log Z} - \log Z \rvert$, higher is better |

## The idea

A tensor train writes a $d$-variate function as a product of small matrices, one per coordinate: $f(x) = G_1(x_1) G_2(x_2) \cdots G_d(x_d)$. TT-cross builds it from function values at chosen pivot points only, with no gradients. Once $f$ is a TT, its integrals and its conditional distributions can be computed one coordinate at a time. That gives exact normalization and exact ancestral sampling.

`fit_ftt_cross` in `ftt_cross.py` approximates the square root of the unnormalized density, not the density. Then $q = f^2 / Z_q$ is non-negative by construction, even where the TT interpolant of $f$ oscillates below zero. Each core holds values on a Chebyshev-Lobatto grid (48 nodes for $d = 4, 6$, 32 for $d = 8$), with TT rank 6, 5 and 5.

## Tricks

- One-site cross with maxvol pivots. Each half-sweep evaluates a superblock $f(I_{k-1}, x_k, J_k)$ at every grid node of coordinate $k$, takes a QR factorization, picks new pivot rows by rank-revealing elimination, and folds the $R$ factor into the neighbour core. Up to 4 half-sweeps run (LR, RL, LR, RL), as long as the budget allows. A cache avoids paying twice for the same point.
- Initial pivots come from mode finding. 96 random probes plus a coordinate search from 4 spread-out starts locate high-density points. Their grid-snapped coordinates seed the pivot sets, so the first sweep already sees every mode it found.
- $Z_q = \int f^2$ is exact. Each core is converted to Chebyshev coefficients, squared into a degree-$2(n-1)$ polynomial core, and integrated by Gauss-Legendre quadrature with $n + 10$ nodes. Scale factors at each junction are tracked in log space to avoid underflow.
- Sampling is exact ancestral inverse-CDF. For each coordinate, the conditional density given the prefix is a Chebyshev polynomial. The code integrates it in closed form and inverts the CDF by 44 bisection steps.
- $\widehat{\log Z}$ is the log of the mean importance weight $\tilde p / q$ over 4608 i.i.d. draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is a normalized density with exact samples and exact $\log q$. Self-normalized IS with $q$ is consistent for any $q$ that covers $\tilde p$ on the box. The $Z$ estimate is unbiased, and its log is consistent. |
| Where it can break | A mode that neither the mode search nor the sweeps touch gets almost no mass in $q$. The weights then miss it, with no warning. Higher dimensions or rougher targets need ranks and grids that the 20 000-call budget cannot pay for. The fallback (a rank-4 histogram mixture) is much weaker. |
| What the harness checks | No gradient calls, at most 20 000 counted `log_prob` calls, samples inside the box, finite $\log q$ and $\widehat{\log Z}$, IS ESS $\ge 5$, wall time $\le 15$ s. |
| Measured | ESS fraction 1.000 held-in and 0.999 held-out. $\lvert \widehat{\log Z} - \log Z \rvert$ = 0.0001 held-in and 0.0002 held-out. |

## Good to know

- The IS step for $\widehat{\log Z}$ calls `log_prob_raw`, which the harness does not count. That adds 4608 uncounted target evaluations to the counted ones. The counted budget is therefore not the true cost.
- The targets are easy for a TT. The banana target is two independent 2-d blocks. The other two are 2-component mixtures of isotropic Gaussians in 6 and 8 dimensions. Near-perfect ESS on them says little about harder targets.
- The harness does not check that $\log q$ is normalized. Here the normalization is exact by construction.
- The solver chooses the number of returned samples (4608). The ESS fraction does not depend on it much, but the $\log Z$ error does.
- It needs only `log_prob` values on a bounded box. The box bound of 4 is given by the harness.

## Files

- `ftt_cross.py`: the TT-cross fit, the exact normalization, the sampler and a fallback. This is the file the research loop edits.
- `harness.py`: the three box-bounded targets with exact $\log Z$, the call counter, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
