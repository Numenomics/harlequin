# 132 · Cut-and-project quasicrystal phason integrators

Estimates $\log Z$, the posterior mean, marginal variances, and a cubic-quadratic expectation within 512 target evaluations, using a two-stage $2D$-superspace cut-and-project quasicrystal point set paired with Hermite and Stein control variates.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.091$ held-in / $-0.107$ held-out, baseline $-0.148$ / $-0.290$ |
| Score | Minus the mean over targets of $\lvert \log \hat Z \text{ error} \rvert$ + mean RMSE + variance RMSE + $0.2 \times \lvert \text{cubic-quad error} \rvert$, higher is better |

## The idea

Under a 512-evaluation budget in 5 to 8 dimensions, plain Monte Carlo importance sampling suffers $O(N^{-1/2})$ Poisson clumping, while centered Laplace proposals sit on one side of tilted or double-shoulder posteriors. De Bruijn's cut-and-project construction generates aperiodic quasicrystals by slicing a $2D$ integer lattice along an irrational-slope subspace and keeping points whose perpendicular "phason" projection falls inside an acceptance window.

`estimate_quasicrystal_functionals` in `quasicrystal_integrator.py` first runs bounded L-BFGS ($\le 18$ calls) plus $2D$ central-difference gradient probes to build an eigenvalue-floored full Hessian chart, then evaluates a 120-node coarse quasicrystal burst to recenter and widen the Gaussian chart around the global posterior moments (covering skewed tails and secondary shoulders). Stage 2 fills the remaining ~356-call budget with antipodal cut-and-project quasicrystal pairs $(\pm z_k)$ generated from harmonious generalized-golden slopes in physical space and $\sqrt{p_d}/\phi$ slopes in perp-space. Finally, it applies an even-Hermite control variate ($z_d^2 - 1$) to $\hat Z$ and first- and second-order Stein score/virial control variates to all posterior moments.

## Tricks

- Independent uniform phason shifts $\delta_\perp, \delta_\parallel \sim \mathrm{Unif}([0, 1)^D)$ decouple window selection in $E_\perp$ from marginal uniformity in $E_\parallel$: filtering integer lattice steps through $\|y_\perp\|_\infty \le w$ induces aperiodic Fibonacci/Penrose spacing, while every accepted physical coordinate retains an exact $\mathrm{Unif}(0, 1)$ marginal before `ndtri` mapping.
- Antipodal pairing $(+z_k, -z_k)$ cancels all odd Hermite terms in $\hat Z$ identically, and regressing importance ratios against $z_d^2 - 1$ ($\mathbb E_q[z_d^2 - 1] = 0$) cancels the leading radial quadratic variance at zero extra calls.
- Because `log_prob_and_grad_batch` returns exact scores $s(\theta) = \nabla \log p(\theta)$ alongside $\log p(\theta)$, the $2D$ zero-mean Stein functions $s_d(\theta)$ and $(\theta_d - \mu_d)s_d(\theta) + 1$ come for free and are pooled across both stages via deterministic-mixture AMIS weights.

## Guarantees

| | |
| :--- | :--- |
| In theory | Conditioned on the Stage-1 chart, each Stage-2 phason-shifted quasicrystal node has exact marginal density $q_g$, so the raw Stage-2 importance average is unbiased for $Z$ and self-normalized moment estimators are consistent as node count grows. |
| Where it can break | Least-squares Hermite and Stein control-variate coefficients are fitted on the same finite sample (~356 to 476 nodes), which reduces variance sharply on smooth posteriors but introduces small finite-sample regression bias (hence `T2`, not `T0`; guarded by `[0.5x, 1.8x]` and `[0.25x, 3.0x]` sanity clamps). If fewer than `n_pairs` steps fall in the initial phason box, the fallback ranks scanned steps by $\|y_\perp\|_\infty$, which slightly perturbs exact window independence. |
| What the harness checks | At most 512 target calls, finite `log_z`, `mean`, `var` and `quad_expect`, strictly positive variances, total functional error $\le 5.0$, wall time $\le 10$ s. |
| Measured | Held-in: total error 0.0914 ($\log Z$ error 0.0569). Held-out: total error 0.1069 ($\log Z$ error 0.0446). Wall time 0.37 s. |

## Good to know

- Ground truth in `harness.py` combines 101-point Gauss-Hermite quadrature for exact 1D latent $\log Z$ (preserved identically by the unit-Jacobian shear and $\det = +1$ orthogonal rotation) with 80,000 stratified inverse-CDF pushforward draws for coupled moments.
- Each `log_prob_and_grad_batch` query counts as 1 evaluation toward the 512-call cap in `harness.py`.

## Files

- `quasicrystal_integrator.py`: two-stage Hessian/moment chart, superspace cut-and-project generator and Hermite/Stein control variates (`estimate_quasicrystal_functionals`). Editable.
- `harness.py`: rotated and sheared anharmonic/double-shoulder targets, quadrature ground truth, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
