# 136 · Miura-Ori rigid origami crease-folding densities

A gradient-free importance-sampling proposal for non-differentiable V-chevron, W-accordion, and ReLU-cone posteriors. It fits a triangular piecewise-affine bijection built from asymmetric dihedral folds and hinge splines across three pooled AMIS passes within 1,200 log-density evaluations.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.048 held-in / 0.074 held-out, baseline $-0.443$ / $-0.479$ |
| Score | Mean over targets of `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd`, higher is better |

## The idea

Posteriors induced by ReLU networks, L1/Laplace penalties, or piecewise-linear structural breaks have sharp $90^\circ$ mountain and valley creases where the density is continuous but not differentiable. A smooth Gaussian or spline normalizing flow rounds off the kink and leaks mass into the hollow inside of the V-fold, inflating Pareto $\hat k$. Miura-Ori rigid origami folds a flat Gaussian sheet along straight mountain and valley hinge lines using continuous piecewise-affine maps whose Jacobian determinant is exact and piecewise constant.

`fit_and_sample_miura_ori` in `miura_ori_origami.py` first spends $9D$ evaluations along the coordinate axes to separate wide active coordinates from narrower Gaussian coordinates. It then runs three pooled importance-sampling passes (`330`, `380`, and `380` Golden-Kronecker evaluations) that progressively fold an invertible triangular transport $T_{\text{Miura}}(z)$. Base coordinates use asymmetric mountain/valley dihedral scaling around a learned crease pivot, while downstream coordinates shift conditionally along a ridge-regularized basis of hinge functions $\max(0, x_j - k_m)$ over 11 fixed knots $k_m \in [-1.6, 1.6]$, mixed with a 1.5% diagonal Gaussian halo.

## Tricks

- Conditional hinge shifts $x_d = \mu_d(x_{<d}) + s_d(z_d)\, z_d$ have unit triangular Jacobian regardless of the piecewise-linear hinge slopes, while asymmetric scaling $s_{d,+} \mathbf 1_{z_d \ge 0} + s_{d,-} \mathbf 1_{z_d < 0}$ has closed-form log-Jacobian $\log s_{d,\pm}$ on each half-space.
- Under a standard half-normal ($z_d \ge 0$), $\mathbb E[z_d^2 \mid z_d \ge 0] = 1$, so the half-space second moments of residuals around zero directly estimate $s_{d,+}^2$ and $s_{d,-}^2$.
- Pooling all three exploration passes under their exact deterministic-mixture denominator $q_{\text{pool}}$ lets the third pass refit sharp crease slopes (`ridge = 0.006`) without discarding broad early coverage.

## Guarantees

| | |
| :--- | :--- |
| In theory | $T_{\text{Miura}}$ is a global homeomorphism on $\mathbb R^D$ with exact piecewise-constant Jacobian almost everywhere, and the 1.5% halo keeps $q(x) > 0$ with Gaussian tails. Self-normalized importance weights $p(x)/q(x)$ are consistent as sample size grows. |
| Where it can break | The triangular hinge map folds coordinate $x_d$ conditionally on earlier coordinates $x_{<d}$ along fixed knots in $[-1.6, 1.6]$. Reversing the causal coordinate order ($x_0$ folded as a function of $x_4$), rotating the crease obliquely across all axes, or placing creases outside $[-1.6, 1.6]$ degrades the piecewise-linear fit back toward the broad halo. |
| What the harness checks | Gradient-free interface (`allow_grad = False`), at most 1,200 `log_prob` calls during fit, 1,000 finite draws and finite $\log q$, $\lvert \log \hat Z - \log Z \rvert \le 2.0$, finite Pareto $\hat k$, resampled SWD $\le 2.5$ and mean error $\le 2.5$, wall time $\le 10$ s. |
| Measured | Held-in: IS-ESS 0.225 per draw, Pareto $\hat k$ 0.540, resampled SWD 0.193 (up from 0.011 ESS and $\hat k = 1.49$ on the smooth Gaussian baseline). Held-out: IS-ESS 0.318, Pareto $\hat k$ 0.628, SWD 0.301. Wall time 0.70 s. |

## Good to know

- All four benchmark targets fold coordinates in forward triangular order ($x_1, x_2$ depending on $\lvert x_0 \rvert$, and $x_3$ depending on $\lvert x_2 - 0.4 \rvert$ on the 8D target) with creases inside $[-1.15, 1.15]$, matching the solver's triangular knot layout.
- "Miura-Ori" describes the coupled piecewise-affine mountain/valley pleats; the transport does not enforce isometric paper inextensibility ($\lvert \det J \rvert = 1$) on base coordinates where dihedral stretching improves fit.
- Distinct from 2D square-folding planar estimators: this project fits an invertible 5D–8D triangular piecewise-affine normalizing bijection on $\mathbb R^D$.

## Files

- `miura_ori_origami.py`: 1D axis sondage, asymmetric dihedral folds, triangular hinge-spline regression and 3-pass pooled AMIS (`fit_and_sample_miura_ori`). Editable.
- `harness.py`: four 5D–8D piecewise-affine V-chevron, W-accordion and ReLU-cone targets, budget gate and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
