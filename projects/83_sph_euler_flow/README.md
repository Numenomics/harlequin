# 83 · Compressible Euler-Poisson / SPH fluid samplers

A project to move 128 particles to the posterior as a compressible fluid, with a smoothed particle hydrodynamics (SPH) pressure term in place of a kernel repulsion. The code so far is a baseline: plain Stein variational gradient descent (SVGD). No SPH or Euler flow is built.

| | |
| :--- | :--- |
| Output | A set of 128 interacting particles, scored as draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | Baseline only. Score -0.678 held-in / -1.51 held-out |
| Score | Minus the mean over targets of SWD + RMSE of the marginal variances, higher is better |

## The idea

A deterministic particle flow toward the posterior needs a force that pulls particles to high density and a force that keeps them apart. SVGD gets both from one kernel. `program.md` proposes to treat the particles as a compressible fluid instead: an SPH density estimate gives a pressure gradient that spreads particles where they are too dense. It also lists matrix-valued SVGD kernels and underdamped Langevin with SPH repulsion. None of these is built.

`run_sph_euler_flow` in `sph_euler_flow.py` starts 128 particles from $\mathcal N(0, I)$ and runs 120 SVGD steps. Each step evaluates the gradient at all particles, builds an RBF kernel $k = \exp(-\lVert x - y \rVert^2 / h)$ with the median heuristic $h = \operatorname{median}_{ij} \lVert x_i - x_j \rVert^2 / \log(N + 1)$, and forms the SVGD direction $\phi$ from the kernel-weighted gradients plus the kernel-gradient repulsion.

## Tricks

- The step is $0.08\, \phi / \sqrt{v}$, where $v$ is an exponential moving average of $\phi^2$ per coordinate (an RMSprop-style rescaling). A positive per-coordinate scale does not change where $\phi = 0$, so the fixed points stay those of SVGD.
- The bandwidth is recomputed every step from the current particles.
- Nothing further is built.

## Guarantees

| | |
| :--- | :--- |
| In theory | SVGD converges to the posterior only in the limit of many particles, small steps and long time. With 128 particles and 120 steps the result has a bias that depends on the particle count, the kernel and the step count. |
| Where it can break | Ill-conditioned targets: one isotropic bandwidth cannot fit directions whose scales differ by a factor of up to 200 in variance. The spread along the narrow and wide axes can then be wrong, which shows up as variance error. |
| What the harness checks | Exactly 128 particles, at most $128 \times 300 = 38{,}400$ gradient evaluations per target, no NaNs, every coordinate within $\pm 10^3$, wall time $\le 10$ s. There is no accuracy gate. |
| Measured | SWD 0.252 held-in and 0.558 held-out. Variance RMSE 0.426 and 0.948. Wall time 1.52 s. |

## Good to know

- The only hard gates check shape, budget and blowup. A flow that ends anywhere finite passes.
- SWD and the variance error are in raw target units. Targets with larger eigenvalues give larger errors for the same relative miss.
- The targets are rotated Gaussians with eigenvalues from 0.03 to 6.0 and a rotated Student-t with 5 degrees of freedom. Their references are exact.
- The method needs gradients of $\log p$ at all particles each step. It gives no $\log Z$ and no weights, and it has no built-in error signal.
- The pairwise kernel costs $O(N^2 D)$ per step.

## Files

- `sph_euler_flow.py`: the particle flow. This is the file the research loop edits.
- `harness.py`: the ill-conditioned targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
