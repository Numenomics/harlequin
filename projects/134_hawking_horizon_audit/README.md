# 134 · Black-hole event-horizon and Hawking-flux certified enclosures

Rigorous interval bounds `(lo, hi)` on $\log Z$ and the posterior second moment $\mathbb E_p[\theta_0^2]$ over all of unbounded $\mathbb R^D$ ($D \in \{2, 3\}$), combining an anharmonic outer event-horizon tail bound with priority-queue 2nd-order diagonal-`erf` Taylor enclosures inside the horizon.

| | |
| :--- | :--- |
| Output | Certified intervals `(lo, hi)` (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score $-0.043$ held-in / $-0.116$ held-out, baseline $-826$ / $-239{,}399$ |
| Score | Minus the mean certified interval width `hi - lo` across $\log Z$ and $\mathbb E_p[\theta_0^2]$, higher (closer to 0) is better |

## The idea

Box-subdivision enclosures normally require a bounded box $[-1, 1]^D$ and discard or guess unbounded tails on $\mathbb R^D$, while 1st-order Lipschitz bounds on wide boxes blow up exponentially when quartic potentials steepen near the box corners. Splitting $\mathbb R^D$ at an explicit "event horizon" $[-R^*, R^*]^D$ lets an analytic outer curvature cone bound all exterior mass $[0, Z_{\text{ext}}(R^*)]$ in closed form while adaptive 2nd-order subdivisions focus oracle queries only where interior posterior mass actually lives.

`certify_hawking_enclosures` in `hawking_horizon_audit.py` first selects the smallest horizon radius $R^* \in [1.8, 5.5]$ whose certified exterior tail integrals for both $Z$ and $\theta_0^2$ fall below $10^{-6}$, at zero oracle calls. Inside $[-R^*, R^*]^D$, it initializes a coarse $6^2$ (2D) or $4^3$ (3D) partition and refines boxes in batches of up to 24 from a max-heap until the 1,000-query jet budget is spent. On each sub-box $[c - h, c + h]$, it integrates the separable positive-curvature quadratic model $U(c) + \sum_d (g_d \delta_d + \tfrac12 \kappa_d \delta_d^2)$ and $(c_0 + \delta_0)^2$ analytically via truncated-Gaussian `log_ndtr` moments, multiplying by $e^{\pm \Delta(B)}$ where $\Delta(B)$ bounds off-diagonal Hessian coupling, negative saddle curvature (on bistable double-well targets), and exact cubic/quartic Taylor remainders.

## Tricks

- Outside $[-R, R]^D$ every point has $\lVert x \rVert_2 > R$, and convexity of $t \mapsto t^2$ gives $\lVert x \rVert_2^4 \ge 2 R^2 \lVert x \rVert_2^2 - R^4$. On quartic potentials ($\sum_d x_d^4 \ge \lVert x \rVert_2^4 / D$), this produces an $O(R^2)$-accelerating outer "surface gravity" $m_{\text{eff}}(R) = \lambda_{\min}(A) - \varepsilon_b + (4 c_{4,\min} / D) R^2$, which makes exterior tail bounds positive even when $A$ has a negative double-well eigenvalue ($\lambda_{\min}(A) < 0$) and keeps $R^*$ compact ($\approx 2.5$ to $3.0$).
- Integrating $(c_0 + \delta_0)^2 e^{-g_0 \delta_0 - \frac12 \kappa_0 \delta_0^2}$ in closed form via truncated normal moments eliminates the $4 \lvert c_0 \rvert h_0$ interval slack of bounding $x_0^2$ separately from $e^{-U(x)}$ on each box.
- Splitting each popped box along the axis with the largest marginal contribution to $\Delta(B)$ shrinks anisotropic quartic and off-diagonal errors evenly.

## Guarantees

| | |
| :--- | :--- |
| In theory | Given the public structural constants $(\lambda_{\min}(A), \lVert b \rVert_2, c_{4,\min}, c_{4,\max})$ of the polynomial potential class $U(x) = \tfrac12 x^\top A x + b^\top x + \sum_d c_{4,d} x_d^4$, every exterior and interior inequality is mathematically rigorous (up to IEEE-754 float64 rounding, cushioned by $+10^{-13}$ in $\Delta$). |
| Where it can break | The exact remainder formula $\Delta_{\text{high}} = c_{4,\max} \sum_d (4 \lvert c_d \rvert h_d^3 + h_d^4)$ is specific to degree-4 separable anharmonic terms (where 3rd and 4th derivatives have no cross terms and 5th derivatives vanish). On a general non-polynomial black-box potential, the auditor would need a user-supplied global bound on $\lVert D^3 U \rVert$ over $[-R^*, R^*]^D$. Sub-box scaling also grows exponentially with dimension beyond $D \approx 4$–$5$. |
| What the harness checks | `gate_certified_containment` across all 6 held-in and 6 held-out intervals (`lo <= true <= hi` against 120-point 2D / 64-point 3D Gauss-Legendre reference truth), at most 1,000 jet queries per target, no NaNs, wall time $\le 10$ s. |
| Measured | Zero containment violations (12/12 intervals contain truth). Mean certified interval width 0.0430 held-in and 0.1157 held-out (down from 826 and 239,399 on the uniform 1st-order baseline). Wall time 0.57 s. |

## Good to know

- "Event horizon" and "Hawking surface gravity" are physical names for the hypercube domain split $[-R^*, R^*]^D$ and the exterior Gaussian comparison exponent $m_{\text{eff}}(R)$.
- Three of the six benchmark targets (`double_well_horizon_2d`, `tilted_bistable_2d`, `asymmetric_well_3d`) have an indefinite quadratic matrix $A$ ($\lambda_{\min} \in [-1.3, -0.85]$), exercising both the negative-curvature $\nu_d$ saddle enclosure and the quartic exterior stabilization.

## Files

- `hawking_horizon_audit.py`: optimal horizon radius, closed-form 1D truncated-Gaussian moments and priority-queue branch-and-bound (`certify_hawking_enclosures`). Editable.
- `harness.py`: six 2D/3D unbounded coupled quartic and double-well targets, tensor Gauss-Legendre truth, containment gate and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
