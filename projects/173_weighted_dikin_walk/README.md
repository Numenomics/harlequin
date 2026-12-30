# 173 · Weighted Dikin / Lee–Sidford Interior-Point Walk

- **Exactness tier:** `T2` (exact determinant-canceling Metropolis–Hastings targeting $\pi$ on open polytope $K = \{x \in \mathbb{R}^d : Ax < b\}$ with strictly zero boundary violations)
- **Wild DNA gene:** Self-concordant Lee–Sidford $\ell_p$-Lewis-weight Dikin ellipsoid metric with QR-factored (zero $\kappa^2$-squaring) affine-covariant proposals
- **Reference:** `arXiv:2608.25273` (*Weighted Dikin / Lee–Sidford Interior-Point Walk*)

## Mathematical Derivation

### $\ell_p$-Lewis Weights & Redundant-Constraint Invariance
For an open convex polytope $K = \{x \in \mathbb{R}^d : A x < b\}$ ($A \in \mathbb{R}^{m \times d}$), define interior slacks $s(x) = b - A x > 0$ and the normalized constraint matrix $A_x = \operatorname{diag}(s(x))^{-1} A$. The $\ell_p$-Lewis weights $w(x) \in \mathbb{R}_{>0}^m$ ($p \ge 2$, $\sum_{i=1}^m w_i = d$) solve the fixed-point equation
$$w_i = \sigma_i\!\left(W^{\frac{1}{2} - \frac{1}{p}} A_x\right) = w_i^{1 - 2/p} \, a_{x,i}^\top \!\left(A_x^\top W^{1 - 2/p} A_x\right)^{-1} a_{x,i},$$
where $\sigma_i(M) = \|Q_{i,:}\|^2$ is the $i$-th leverage score computed via thin QR factorization $M = Q R$ (never squaring the condition number $\kappa(A_x)$!). The fixed-point iteration $w \leftarrow \sigma(W^{1/2-1/p} A_x)$ contracts globally at rate $\le 1 - 2/p$ in the Thompson metric.

The Lee–Sidford barrier metric is
$$H_B(x) = A_x^\top \operatorname{diag}(w(x)) A_x = R_B(x)^\top R_B(x).$$
Unlike the classical log-barrier $A_x^\top A_x$ — which explodes when faces are duplicated or nearly redundant — Lewis weights automatically share leverage mass across duplicated constraints.

### Affine-Covariant Target + Barrier Metric & Exact `T2` MH Filter
For a general (possibly non-convex!) target $\pi(x) \propto \exp(-f(x))$ on $K$, we whiten $\nabla^2 f(x)$ in the barrier metric ($S = R_B^{-\top} \nabla^2 f(x) R_B^{-1}$), clip its generalized eigenvalues at $0$, and re-factor via canonical QR to obtain $H(x) = R(x)^\top R(x) \succ 0$. Because generalized eigenvalues of $(\nabla^2 f, H_B)$ are exact affine invariants, under **any** invertible affine map $\tilde{x} = T x + c$ we have $\tilde{H}(\tilde{x}) = T^{-\top} H(x) T^{-1}$ identically.

Proposals draw $z \sim \mathcal{N}(0, \frac{r^2}{d} I)$ (Gaussian Dikin) or $z \sim \operatorname{Unif}(B_d(0, r))$ (Uniform Dikin ellipsoid), solve $R(x) \delta = z$, and set $y = x + \delta$. Out-of-polytope proposals ($y \notin K$) reject immediately (zero boundary violations), and interior proposals accept with exact determinant-canceling MH ratio
$$\alpha(x \to y) = \min\!\left(1,\; \frac{\pi(y)\sqrt{\det H(y)}}{\pi(x)\sqrt{\det H(x)}} \cdot \frac{q_{\text{ker}}(x \mid y)}{q_{\text{ker}}(y \mid x)}\right),$$
where $\frac{1}{2}\log\det H(x) = \sum_i \log R_{ii}(x)$ and $(x-y)^\top H(y)(x-y) = \|R(y)\delta\|^2$.

## Inference Atlas Visual Notes
- **2D view (signature geometric overlay!):** At every move, render the local Lee–Sidford Dikin ellipsoid $E_r(x) = \{y : \|R(x)(y - x)\| \le r\}$ cleanly inscribed inside the polytope walls (stretching razor-thin parallel to nearby faces and inflating in the open interior!), with dashed proposal arrows and wall-slack color bars showing zero boundary crossings.
- **3D view:** Ellipsoids sit tangent to the constrained valley floor, automatically rotating and narrowing as the chain enters the bounded Neal's Funnel neck ($v \to -4$).

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/173_weighted_dikin_walk/test_weighted_dikin.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Duplicate face $\times 50$ (`4D` box) | Center & off-center rel. metric distortion | Center: Lewis `3.33e-16` vs Log `12.50`; off-center: Lewis `0.073` vs Log `1.41` | Lewis $\ll$ Log |
| Exact affine invariance (`2D 1000:1`, `1e6:1`, `10D cond=1e3`) | 100-step traj err / 1500-step acc / metric rel err | Gaussian: `2.22e-13` (`acc=0.579 vs 0.578`); Uniform: `4.33e-15` (`acc=0.532 vs 0.538`); `1e6:1` quad `2.28e-10`; `10D` metric `1.14e-13` | `< 1e-10` |
| Skinny Simplex 2D (`1000:1` stretch) | Normalized $u$ mean / var / violations | `acc=0.500`, `u_mean=[0.3332, 0.3328]`, `u_var=[0.0569, 0.0563]`, `violations=0` | `0.3333`, `0.0556`, `0` |
| Skinny Simplex 10D (`cond=1000`) | Max $u$ mean / var error / violations | `acc=0.368`, `max_mean_err=0.0155`, `max_var_err=0.00156`, `violations=0` | `0.0909`, `0.00689`, `0` |
| Truncated Gaussian in 10D skinny box (`100:1`) | RMS & max $u$ mean error / var error / violations | `acc=0.501`, `max_u_mean_err=0.0399`, `max_u_var_err=0.0068`, `violations=0` | `0.3872`, `0.0444`, `0` |
| Bounded 2D Neal's Funnel slice (`v in [-4, 4]`) | $E[v]$, $\operatorname{Var}(v)$, $E[z]$, $\min v$, violations | `acc=0.444`, `E[v]=-0.041`, `Var(v)=1.990`, `E[z]=0.055`, `min_v=-3.96`, `violations=0` | `-0.006`, `2.096`, `0.0`, `0` |
