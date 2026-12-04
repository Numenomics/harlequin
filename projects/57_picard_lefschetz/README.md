# 57 · Picard-Lefschetz thimbles

Monte Carlo estimation of oscillatory integrals $Z = \int e^{-S(x)}\,dx$ with complex action $S$, after the real contour is moved onto the steepest-descent thimble through the complex saddle.

| | |
| :--- | :--- |
| Output | Weighted particles with complex phases and a $Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.00 held-in / 1.00 held-out, baseline 0.391 / 0.011 |
| Score | Phase ESS fraction minus $2\times$ the relative error of $\hat Z$, averaged over targets. 1 is the maximum. Higher is better. |

## The idea

When $S$ has an imaginary part, $e^{-S}$ oscillates on the real axis. Importance weights then carry phases that cancel, and the relative variance of $\hat Z$ grows exponentially with the size of $\operatorname{Im} S$: the sign problem. If $S$ is holomorphic and $\operatorname{Re} S$ grows at infinity, Cauchy's theorem lets you integrate over any deformed contour with the same endpoints. On a Lefschetz thimble, the steepest-descent manifold of $\operatorname{Re} S$ from a saddle, $\operatorname{Im} S$ is constant. The only phase left comes from the Jacobian of the deformation.

`sample_thimble` in `thimble_sampler.py` finds the saddle with one Newton step from the origin, using a central-difference Hessian of the gradient oracle. It builds a frame $J$ with $J^\top H J = \operatorname{diag}(s)$, so that $x = x_s + J t$ makes $S = S(x_s) + \tfrac12 \sum_d s_d t_d^2$. It draws $t \sim \mathcal{N}(0, \operatorname{diag}(1/s))$ and weights each point by $\det J\, e^{-S(x)} / q(t)$.

## Tricks

- For a diagonal Hessian, each axis is rotated by $-\arg(H_{dd})/2$. This picks the branch connected to the real contour (where $\operatorname{Re} H_{dd} > 0$), so the sign of the Jacobian is right.
- For a general complex symmetric Hessian, a Takagi factorization $H = T \operatorname{diag}(s) T^\top$ gives the frame. The columns are re-ordered and sign-fixed to match the coordinate axes when possible. Several earlier runs failed the gate on a wrong orientation before this was fixed.
- The Gaussian proposal on the thimble matches the action exactly, so every weight has the same modulus and phase. The estimator has zero variance on a quadratic action.
- Antithetic pairs $\pm t$ halve the number of fresh draws, at no cost to accuracy here.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the deformation is a valid contour shift and the Jacobian is right, the weighted mean is an unbiased estimate of $Z$. For a quadratic action it is exact for any sample size. |
| Where it can break | For a non-quadratic action, one Newton step does not reach the saddle, the linear frame is only the tangent of the thimble, and $\operatorname{Im} S$ varies again on the contour. Several saddles may contribute, and the code uses one. A wrong branch choice gives a wrong sign or phase with no warning. |
| What the harness checks | Relative error of $\hat Z \le 0.5$ against the closed-form $Z$, phase ESS in $[0, 1]$, no NaNs, at most 20,000 action and gradient evaluations per target, wall time $\le 10$ s. |
| Measured | Phase ESS 1 and relative error 0 to six decimals on all four targets. |

## Good to know

- All four targets are separable Gaussian integrals: $S(x) = \sum_d \tfrac12 (a_d + i c_d) x_d^2 + i b_d x_d$. For these the saddle, the thimble and $Z$ are all available in closed form, and the method recovers them exactly. The perfect score shows the construction is right. It does not test the hard case of a non-Gaussian action.
- Only the diagonal-Hessian branch runs on these targets. The Takagi branch is untested by the current harness.
- The method needs the holomorphic gradient of $S$ and evaluates $S$ at complex points.
- The cost is $1 + 2d$ gradient calls for the Hessian and 2048 action evaluations.

## Files

- `thimble_sampler.py`: saddle search, thimble frame and the weighted estimator. This is the file the research loop edits.
- `harness.py`: the four complex Gaussian actions, their exact $Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
