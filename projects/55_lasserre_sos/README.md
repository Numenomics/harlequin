# 55 · Lasserre moment-SOS hierarchy posteriors

Interval bounds on the first and second moments of densities on $[-1, 1]^D$, computed from Gauss-Legendre quadrature with an error radius from order-to-order discrepancy and integration-by-parts residuals. No SOS or SDP problem is solved.

| | |
| :--- | :--- |
| Output | Certified bounds (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score $-0.0$ held-in / $-0.0$ held-out (width below $5 \times 10^{-7}$), baseline $-0.30$ / $-0.30$ |
| Score | Minus the mean interval width over $\mathbb{E}[x_i]$ and $\mathbb{E}[x_i^2]$, higher is better |

## The idea

The Lasserre hierarchy bounds a moment $\mathbb{E}_p[f]$ over a compact set by a sequence of semidefinite programs. The unknowns are the moments $m_\alpha$, the constraints are PSD moment and localizing matrices plus linear identities that $p$ imposes, and the bounds tighten with the degree. The program brief asks for that.

`solve_moment_bounds` in `lasserre_bayes.py` does something simpler. It evaluates $\log p$ on tensor Gauss-Legendre grids of three increasing orders (for $D = 2$: 12, 24 and 32 points per axis) and takes the moments from the finest grid. The radius of each interval is $8\times$ the change in that moment between the last two orders, plus $4\times$ the residual of an integration-by-parts identity, plus twice the residual of a polynomial fit to $\log p$, plus $3 \times 10^{-12}$. A degree-2 moment matrix $M_2[\beta, \gamma] = m_{\beta + \gamma}$ is assembled from the quadrature moments, projected to the PSD cone and rescaled to $M[0,0] = 1$.

## Tricks

- For analytic integrands, Gauss-Legendre error falls geometrically with the order. The change between the last two orders then overestimates the error in the finer one. The factor 8 adds margin.
- The integration-by-parts (Stein) identity on the box, $k\,m_{(k-1)e_i} + \mathbb{E}[x_i^k \partial_i V] = (F_i^+ - (-1)^k F_i^-)/Z$ with face masses $F_i^\pm$, is checked for $k = 1, 2$. $\partial_i V$ comes from a Legendre least-squares fit of $\log p$ of per-axis degree 4 or higher. The residual is a second, independent check on the quadrature moments.
- Intervals are clipped to the trivial bounds $[-1, 1]$ for means and $[0, 1]$ for second moments.

## Guarantees

| | |
| :--- | :--- |
| In theory | A true Lasserre relaxation gives valid bounds at every degree. This code gives a posteriori error estimates. They hold when the quadrature error at the finest order is below $8\times$ the last order-to-order change, which is likely for these smooth targets but not proven. |
| Where it can break | A density that is not analytic, or one whose features the coarse grids miss, can show a small discrepancy and a large error. The intervals would then be too narrow with no warning. |
| What the harness checks | Every interval contains the true moment, the moment matrix is at least $(D+1) \times (D+1)$ with minimum eigenvalue $\ge -10^{-8}$ and $M[0,0] = 1$, no NaNs, wall time $\le 10$ s, at most 20,000 evaluations per target. |
| Measured | Widths round to zero at six decimals on both splits, with full containment. The log records no other numbers. |

## Good to know

- The true moments in the harness also come from Gauss-Legendre quadrature, with 24 points per axis on 1D or 2D blocks. For the 2D targets the solver uses 32 points per axis, a finer rule than the reference. Containment then depends on the reference being accurate to within the radius, which can be as small as $3 \times 10^{-12}$.
- The score cannot improve further, since the widths are already near machine precision.
- The PSD and $M[0,0]$ gate is met by construction, since the code projects $M_2$ to the PSD cone and normalizes it.
- All four targets factor into independent blocks of one or two coordinates, and `coupled_poly_3d` is fully independent. The solver does not use this: it builds the full tensor grid, which costs $n^D$ evaluations.
- The method needs only batched $\log p$ values on a bounded box.

## Files

- `lasserre_bayes.py`: quadrature, error radii and moment matrix. This is the file the research loop edits.
- `harness.py`: the four targets, the quadrature ground truth, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
