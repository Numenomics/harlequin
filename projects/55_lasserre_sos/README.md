# 55 · Lasserre moment-SOS hierarchy posteriors

Certified Tier-1 interval bounds on first and second moments of polynomial exponential-family densities on $[-1, 1]^D$, solved via a primal-dual Lasserre Moment-SOS semidefinite program with vanishing-boundary Stein constraints and verified dual SOS certificates.

| | |
| :--- | :--- |
| Output | Certified bounds (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score -0.002450 held-in / -0.000636 held-out, baseline -0.300 / -0.300 |
| Score | Minus the mean interval width over $\mathbb{E}[x_i]$ and $\mathbb{E}[x_i^2]$. Higher is better, 0 is exact |

## The idea

For a density $p(x) \propto \exp(V(x))$ on $[-1, 1]^D$ with polynomial log-density $V(x)$, any test polynomial of the form $(1 - x_i^2) x^\beta$ vanishes on the faces $x_i = \pm 1$. Integration by parts (Stokes' theorem) therefore eliminates all boundary integrals and yields exact linear equations on the moments $m_\alpha = \mathbb{E}_p[x^\alpha]$:
$$\mathbb{E}_p\big[\partial_i((1 - x_i^2) x^\beta) + (1 - x_i^2) x^\beta \partial_i V(x)\big] = 0.$$
Combining these linear identities with the Lasserre positive semidefinite (PSD) moment matrix $M_r(m) \succeq 0$ and box-support localizing matrices $M_{r-1}((1 - x_i^2) m) \succeq 0$ defines a semidefinite program (SDP) whose minimum and maximum over $m_{e_i}$ and $m_{2e_i}$ enclose the true moments.

`solve_moment_bounds` in `lasserre_bayes.py` fits $V(x)$ up to total degree 4 on a $5^D$ Chebyshev-Lobatto grid (plus $20 + 8D$ random validation points), decomposes $V(x)$ into independent variable blocks via its correlative sparsity graph (`_connected_components`), and solves the resulting Lasserre Moment-SOS SDP on each block (`_solve_component_lasserre_sdp`) using a primal-dual log-det barrier Newton solver. Every lower and upper bound is certified from an explicit dual SOS decomposition $c - \gamma e_0 - A^\top \lambda = \sum_\ell \mathcal{M}_\ell^*(Q_\ell) + r$ with verified PSD matrices $Q_\ell \succeq 0$.

## Tricks

- `_fit_polynomial_log_density` fits $V(x)$ in the multivariate Legendre basis on $5^D$ Chebyshev-Lobatto nodes and converts the coefficients to the monomial basis. It checks the fit residual $\delta_V$ on all grid and validation points, using 61 evaluations in 2D, 169 in 3D, and 677 in 4D.
- `_connected_components` applies Lasserre's correlative sparsity theorem: variables that share no monomial in $V(x)$ belong to independent additive blocks, so the joint density factors and each block solves its own smaller exact SDP (relaxation order $r = 6$ for 1D blocks, $r = 4$ for 2D blocks, $r = 3$ for 3D, $r = 2$ for 4D).
- An SVD reduces the equality constraints $m_0 = 1$ and $A m = 0$ to the nullspace $m = m_{\text{part}} + Z y$. A Phase-I barrier Newton step finds a strictly feasible interior center $y_{\text{center}}$ with all moment and localizing matrices strictly positive definite.
- At the end of the primal log-det barrier path ($\mu = 10^{-1}$ down to $10^{-8}$), the dual SOS matrices $Q_\ell = \mu X_\ell^{-1}$ are eigendecomposed and clipped to the PSD cone, and $(\gamma, \lambda)$ are recovered by least squares. Because $|x^\alpha| \le 1$ on $[-1, 1]^D$, the bound $\gamma - \|r\|_1 - 2\delta_V$ is a valid lower bound on $\mathbb{E}_p[c^\top \mathbf{v}(x)]$ regardless of solver tolerance.
- The returned $(D+1) \times (D+1)$ degree-1 moment matrix $M_1$ is assembled directly from the strictly SDP-feasible interior center $m_{\text{center}}$ of each block (with $M_1[i+1, j+1] = m_{e_i} m_{e_j}$ across independent blocks), so $M_1 \succ 0$ without post-hoc projection and every diagonal and first-row moment lies inside `[lower, upper]`.

## Guarantees

| | |
| :--- | :--- |
| In theory | When $V(x)$ is a polynomial of degree $\le 4$ on $[-1, 1]^D$, the vanishing-boundary Stein identities are exact and every verified dual SOS certificate $(\gamma, \lambda, Q_\ell \succeq 0)$ proves $\gamma - \|r\|_1 \le \mathbb{E}_p[c^\top \mathbf{v}(x)]$. |
| Where it can break | If $V(x)$ is non-polynomial or has degree $> 4$, the empirical residual $\delta_V$ on finitely many validation points is not a proven global sup-norm bound on $|V - \hat{V}|$. High-dimensional fully coupled polynomials ($d \ge 4$ in one block) have larger nullspaces and looser bounds at low relaxation order $r = 2$. |
| What the harness checks | Every interval contains the true moment (`gate_t1_certified_bounds`), the moment matrix is at least $(D+1) \times (D+1)$ with minimum eigenvalue $\ge -10^{-8}$ and $M[0, 0] = 1$, zero NaNs, at most 20,000 target evaluations per target, and wall time $\le 10$ s. |
| Measured | Held-in score is -0.002450 (mean widths `8.08e-4` on `tilted_poly_2d`, `4.09e-3` on `exp_quartic_2d`) and held-out score is -0.000636 (`4.03e-6` on `coupled_poly_3d`, `1.27e-3` on `exp_family_4d`), with 100% containment, `M_eig >= 0.216`, and 1.14 s wall time. |

## Good to know

- Earlier runs in `results.tsv` used tensor Gauss-Legendre quadrature with heuristic error bars and solved no SDP; those rows are marked `discard`.
- The solver uses only batched `log_prob_batch` evaluations (61 to 677 per target, under 4% of the 20,000 budget) and requires no gradients.
- Bounds are certified for first and second marginal moments on $[-1, 1]^D$; the method does not output posterior samples or $\log Z$.
- Reference moments in `harness.py` are computed via 24-point Gauss-Legendre quadrature on 1D or 2D blocks.

## Files

- `lasserre_bayes.py`: polynomial identification, correlative sparsity decomposition, and primal-dual Lasserre Moment-SOS SDP solver.
- `harness.py`: the four targets, reference moments, gates, and scoring.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
