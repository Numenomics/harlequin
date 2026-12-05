# 51 · Taylor-model certified enclosures

Branch-and-bound over boxes with first-order mean-value Taylor models returns intervals that contain $\log Z$ and every posterior mean and variance of a low-dimensional target on a compact box.

| | |
| :--- | :--- |
| Output | Certified bounds (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | Score $-0.049230$ held-in / $-0.071586$ held-out (baseline $-4.483013$ / $-1501.117584$) |
| Score | Minus the mean interval width over $\log Z$, $\mathbb{E}[\theta_i]$ and $\operatorname{Var}[\theta_i]$, higher is better |

## The idea

Interval arithmetic gives a box $B$ a constant enclosure of $\log p$ over $B$. Summing $\mathrm{vol}(B)\,e^{\log p}$ bounds over a partition then bounds $Z$ and the raw moments with certainty. A zeroth-order interval loses $O(h)$ in the exponent per box, so widths shrink slowly as boxes get smaller.

`enclose_posterior` in `taylor_enclosure.py` uses the mean-value theorem instead. Given the box center $c$, the point value $\log p(c)$ and an interval gradient $[g_{\text{lo}}, g_{\text{hi}}]$ over the box, $\log p(x)$ lies between two separable piecewise-linear functions of $x - c$. Their exponentials integrate in closed form over each box, coordinate by coordinate, in `_surrogate_moments` and `_seg_int`. That gives per-box lower and upper bounds on $Z$, $\int (x_i - m)\,p$ and $\int (x_i - m)^2 p$. Interval division and subtraction in `_enclose_from_boxes` turn the sums into bounds on $\log Z$, the means and the variances.

## Tricks

- `_seg_int` evaluates the one-dimensional integrals $\int_{t_1}^{t_2} (t + w)^k e^{g t}\,dt$ for $k = 0, 1, 2$ in closed form, switching to a Taylor branch when $|g(t_2 - t_1)| < 10^{-5}$ to avoid cancellation.
- `_initial_pool` cuts the domain at every coordinate hyperplane $x_d = 0$, and `_surrogate_moments` splits each coordinate at $x_d = m$ when computing centered moments so the first-moment weight keeps one sign per segment.
- `_enclose_from_boxes` computes both raw ($m = 0$) and centered ($m = m^*$) enclosures for the mean and variance, then intersects the two certified intervals to reduce cancellation in $\mathbb{E}[x^2] - \mathbb{E}[x]^2$. `_widen` applies outward relative widening $x \pm 3 \times 10^{-12}|x|$ so negative endpoints always widen outward.
- `_adaptive_enclose` splits boxes worst-first by certified error contribution (up to 6,000 per round) along the coordinate with the largest certified log-integral width, retiring boxes below $10^{-13}$ and evaluating each box once within `_ROW_BUDGET = 59200`.
- `_sep_ok` runs a pinch-probe test for an additive split $\log p(x) = f_A(x_{1:k}) + f_B(x_{k+1:d})$. When a split passes, `enclose_posterior` encloses both blocks separately, combines them in `_combine_blocks` (subtracting $f(\text{mid})$ from the summed $\log Z$ bounds), and intersects the result with the general enclosure.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the interval gradient encloses $\nabla \log p$ on each box, the returned intervals contain the true values at any stopping point. Per-box error shrinks as $O(h^2)$. |
| Where it can break | The code uses plain float64 arithmetic with a $3 \times 10^{-12}$ outward relative widening instead of directed hardware rounding. The separability probe `_sep_ok` is a necessary condition only; if a non-separable target passed it and overlapped the general enclosure, the intersection could be too tight. |
| What the harness checks | Every interval contains the true value within $10^{-11}$, no NaNs, no inverted intervals, at most 60,000 charged box evaluations per target, and wall time at most 20 s. |
| Measured | Held-in mean width 0.0492 ($\log Z$ width 0.0384), held-out mean width 0.0716 ($\log Z$ width 0.1202), 59,198 evaluations on average, 1.74 s wall time, 100% containment across all four targets. |

## Good to know

- The targets are posteriors truncated to a fixed box. Ground truth comes from tensor Gauss-Legendre quadrature (72 nodes per axis in 2D, 24 in 3D, and a 3D block squared for `coupled_6d`).
- The method requires hand-written interval extensions for $\log p$ and $\nabla \log p$ (`eval_point`, `eval_interval`, `eval_grad_interval`), which `harness.py` supplies per target.
- Cost grows exponentially in dimension unless an additive block split applies.
- The enclosure covers all modes inside the box and returns $\log Z$ directly.

## Files

- `taylor_enclosure.py`: the adaptive Taylor-model enclosure code.
- `harness.py`: the four targets with their interval extensions, quadrature ground truth, containment gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
