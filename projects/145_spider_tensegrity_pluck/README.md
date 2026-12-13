# 145 · Spider-web pre-stressed tensegrity simplicial enclosures

Rigorous interval bounds `(lo, hi)` on $\log Z$ and $\mathbb E_p[\theta_0]$ for globally convex, obliquely tilted ($30^\circ$–$56^\circ$), high-stiffness ($28:1$ to $55:1$) ridge potentials on $[-3.5, 3.5]^2$ under 600 jet queries, using principal-axis simplicial meshing, exact convex secant-vs-tangent bounds, and closed-form triangle exponential divided differences.

| | |
| :--- | :--- |
| Output | Certified intervals `(lo, hi)` (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score $-0.074$ held-in / $-0.070$ held-out, baseline $-0.587$ / $-0.569$ |
| Score | Minus the mean certified interval width `hi - lo` across $\log Z$ and $\mathbb E_p[\theta_0]$, higher (closer to 0) is better |

## The idea

When a 2D potential has a $45^\circ$ tilted ridge with stiffness ratio $45:1$, its axis-aligned Hessian has large off-diagonal coupling $\lvert H_{01} \rvert \approx 22$. Any axis-aligned rectangle $[c_0 - h_0, c_0 + h_0] \times [c_1 - h_1, c_1 + h_1]$ pays quadratic remainder $\tfrac12(H_{00} h_0^2 + 2\lvert H_{01}\rvert h_0 h_1 + H_{11} h_1^2)$, forcing both $h_0$ and $h_1$ to be tiny and wasting queries stair-stepping along the diagonal. An orb-weaving spider senses principal tension axes at the web hub and stretches long triangles along the compliant axis and tight spacing across the stiff axis.

`certify_tensegrity_enclosures` in `spider_tensegrity_audit.py` first runs up to 5 damped Newton jet queries from $(0, 0)$ to locate the equilibrium hub $x_*$ and diagonalize $\nabla^2 U(x_*) = Q \operatorname{diag}(\lambda_{\text{soft}}, \lambda_{\text{stiff}}) Q^\top$. It builds a non-uniform rotated grid aligned with $Q$ (coarse along $\mathbf e_{\text{soft}}$, tightly concentrated within $\pm 6/\sqrt{\lambda_{\text{stiff}}}$ along $\mathbf e_{\text{stiff}}$), clips every rotated cell against $[-R, R]^2$ by Sutherland-Hodgman half-plane intersection, and fan-triangulates the clipped polygons (`~160` unique shared vertices covering $[-R, R]^2$ without gap or overlap). Remaining budget up to 600 queries adaptively bisects highest-slack triangles along the edge with largest directional curvature drop $(\nabla U(v_i) - \nabla U(v_j))^\top (v_i - v_j)$, caching shared midpoint vertices across adjacent triangles.

## Tricks

- Global convexity of $U$ eliminates external Lipschitz or Hessian-supremum constants altogether on triangles: on $\Delta = \mathrm{conv}(v_0, v_1, v_2)$, Jensen's inequality gives $U(\sum_j \lambda_j v_j) \le \sum_j \lambda_j U(v_j)$ (secant upper bound on $U \implies$ rigorous lower bound on $e^{-U}$), while partitioning $\Delta$ into 6 barycentric sub-triangles and bounding $U(x) \ge U(v_i) + \nabla U(v_i)^\top (x - v_i)$ on the two sub-triangles touching $v_i$ gives a rigorous upper bound on $e^{-U}$ using zero centroid evaluations.
- Shifting $\psi(x) = x_0 + R \ge 0$ on $[-R, R]^2$ preserves pointwise inequalities when multiplying $e^{-U(x)}$, and both $\int_{\hat\Delta} e^{s a_0 + t a_1 + (1-s-t)a_2}$ and $\int_{\hat\Delta} (s, t, 1-s-t) e^{\dots}$ integrate in closed form via cancellation-free divided differences of $\varphi_1(z) = (e^z - 1)/z$ (switching to a power series when $\lvert u - v \rvert \le 2\times 10^{-3}$).

## Guarantees

| | |
| :--- | :--- |
| In theory | For any globally convex $C^1$ potential $U$ on $[-R, R]^2$ (`target.is_convex = True`), the secant and tangent inequalities hold pointwise on every triangle with no user-supplied smoothness constants, and $(1 \mp 10^{-11})$ safety multipliers cushion IEEE-754 float64 roundoff. |
| Where it can break | Global convexity is essential: if $U$ has non-convex saddle regions or double wells (as in `134_hawking_horizon_audit`), secant interpolation no longer upper-bounds $U$ and tangent planes no longer lower-bounds $U$, which would violate `T1` containment unless supplemented by a certified negative-curvature Hessian bound. Simplicial clipping and $d$-simplex divided differences are also implemented specifically for $D = 2$. |
| What the harness checks | `gate_certified_containment` across all 6 held-in and 6 held-out intervals (`lo <= true <= hi` against $160 \times 160$ Gauss-Legendre reference truth), at most 600 jet queries per target, no NaNs, wall time $\le 10$ s. |
| Measured | Zero containment violations (12/12 intervals contain truth). Mean certified interval width 0.0743 held-in and 0.0704 held-out ($8.0\times$ tighter than 0.5875 and 0.5688 on the axis-aligned box baseline). Wall time 0.89 s. |

## Good to know

- Because longest-tension bisection splits a single popped triangle from the priority queue without splitting its neighbor across the shared edge, the adaptive mesh is non-conforming (hanging midpoint nodes). That is valid for integration because the two children partition the parent triangle's exact area with zero overlap or gap.

## Files

- `spider_tensegrity_audit.py`: hub Newton pluck, rotated Sutherland-Hodgman polygon clipping, cancellation-free simplex exponential divided differences and vertex-cached edge bisection (`certify_tensegrity_enclosures`). Editable.
- `harness.py`: six 2D oblique convex quartic-ridge targets ($32^\circ$–$54^\circ$ tilt, $28:1$–$55:1$ stiffness), $160\times 160$ Gauss-Legendre truth, containment gate and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
