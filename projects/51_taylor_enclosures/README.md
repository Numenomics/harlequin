# 51 · Taylor-model certified enclosures

Branch-and-bound over boxes with first-order Taylor models, which returns intervals that must contain $\log Z$ and every posterior mean and variance of a low-dimensional target on a compact box.

| | |
| :--- | :--- |
| Output | Certified bounds (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | Baseline only. Score $-4.48$ held-in / $-1501$ held-out |
| Score | Minus the mean interval width over $\log Z$, $\mathbb{E}[\theta_i]$ and $\operatorname{Var}[\theta_i]$, higher is better |

## The idea

Interval arithmetic gives a box $B$ an enclosure of $\log p$ over $B$. Summing $\mathrm{vol}(B)\,e^{\log p}$ bounds over a partition then bounds $Z$ and the raw moments with certainty. A zeroth-order interval loses $O(h)$ in the exponent per box, so the bounds converge slowly as boxes shrink.

`enclose_posterior` in `taylor_enclosure.py` uses the mean-value theorem instead. With the box center $c$, the point value $\log p(c)$ and an interval gradient $[g_{\text{lo}}, g_{\text{hi}}]$ over the box, $\log p(x)$ lies between two separable piecewise-linear functions of $x - c$. Their exponentials integrate in closed form over the box, coordinate by coordinate. That gives per-box lower and upper bounds on $Z$, $\int x_i p$ and $\int x_i^2 p$. Interval division and subtraction turn the sums into bounds on $\log Z$, the means and the variances.

## Tricks

- The one-dimensional integrals $\int_0^h t^m e^{st}\,dt$ for $m = 0, 1, 2$ are computed in log space. Taylor series near $s = 0$ and asymptotic forms for large $s$ avoid cancellation.
- The domain is first cut at every hyperplane $x_d = 0$. Each box then has one sign per coordinate, so the bounds on $\int x_i p$ and $\int x_i^2 p$ follow from the bounds on the surrogate integrals without extra case splits.
- Boxes are split worst-first by their certified error contribution, up to 6000 per round. Each split halves the coordinate with the largest certified relative width. Boxes with error below $10^{-13}$ retire, and each box is evaluated once.
- A pinch-probe test looks for an additive split $\log p = f_A(x_{1:k}) + f_B(x_{k+1:d})$. If one passes, the blocks are enclosed separately, combined, and intersected with the full enclosure.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the interval gradient encloses $\nabla \log p$ on each box, the returned intervals contain the true values at any stopping point. Width shrinks as $O(h^2)$ per box. |
| Where it can break | The arithmetic is plain floating point with a $3 \times 10^{-12}$ relative widening, not outward rounding. The separability test is a necessary condition only. If it passes wrongly, the intersection keeps a wrong block enclosure unless the two are disjoint. |
| What the harness checks | Every interval contains the true value within $10^{-11}$, no NaNs, no inverted intervals, at most 60,000 charged box evaluations per target, wall time $\le 20$ s. |
| Measured | The one logged run: mean width 4.48 held-in and 1501 held-out, $\log Z$ width 1.20 and 5.94, 845 evaluations on average. |

## Good to know

- The logged baseline row used 845 evaluations on average (`wave3 baseline`). The current `taylor_enclosure.py` refines until its width falls below $10^{-11}$, 2.5 s pass, or it reaches 27,500 boxes at two charged evaluations each, so that row almost certainly comes from an earlier version. No run of the current code is in `results.tsv`, and its widths are unmeasured.
- The targets are posteriors truncated to a fixed box. The ground truth comes from tensor Gauss-Legendre quadrature (72 nodes per axis in 2D, 24 in 3D, and a 3D block squared for `coupled_6d`). The code stops once the mean width falls below $10^{-11}$, about the size of the containment tolerance, so quadrature error in the reference could then fail a correct enclosure.
- The method needs a hand-written interval extension of $\nabla \log p$. The harness supplies one per target. The cost grows exponentially in dimension unless the separable split applies.
- The method covers all modes in the box. It gives $\log Z$ directly.

## Files

- `taylor_enclosure.py`: the enclosure code. This is the file the research loop edits.
- `harness.py`: the four targets with their interval extensions, the quadrature ground truth, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
