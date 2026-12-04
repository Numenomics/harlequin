# 79 · Čech-nerve / sheaf-glued local atlas posteriors

A tractable density for curved posteriors (rings, bananas). The code probes the target for radial symmetry or for additive blocks, then builds a normalized density from 1-D Gaussian mixture charts joined by a polar or shear change of variables.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.986 held-in / 0.984 held-out, baseline -0.130 / -0.135 |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD, higher is better |

## The idea

One Gaussian cannot follow a ring or a Rosenbrock banana. A change of variables can straighten them: polar coordinates for a ring, a shear $z = v - g(u)$ for a banana. In the new coordinates the density factorizes into 1-D pieces that a small mixture fits well.

`fit_and_sample_sheaf_atlas` in `sheaf_atlas.py` chooses one of three branches from target queries alone. If $\log p$ agrees within a small tolerance at 8 random directions at one radius and rises by more than 3 along a radial line, it builds a radial atlas. Otherwise it finds a mode (L-BFGS-B, 3 starts), takes a finite-difference Hessian, groups coordinates whose Hessian coupling exceeds a threshold, and checks on 10 random perturbations that $\log p$ is a sum over the groups. If that holds, it builds a product atlas over the blocks. If not, it falls back to a Gaussian mixture fitted to Laplace draws. On the harness targets the rings take the radial branch and the Rosenbrock targets the product branch, which matches the run notes.

## Tricks

- Radial atlas: the code evaluates $\log p$ along one axis, adds the polar Jacobian $(d-1)\log r$, and fits a 16-component 1-D mixture to the radius by weighted EM on a 192-point grid. Draws are $r \cdot u$ with $u$ uniform on the sphere. $\log q$ subtracts $(d-1)\log r$ and the log surface area of the sphere, and the mixture is truncated to $r > 0$ with the exact Gaussian CDF.
- Shear warp: on a 2-D block the code traces the ridge $v^*(u) = \arg\max_v \log p$ by Newton steps, fits a quadratic $g(u)$ to it, and tests on a $41 \times 21$ grid whether $\log p(u, g(u) + z) = A(u) + B(z)$. If so, $u$ and $z$ get separate 1-D charts. The shear has unit Jacobian, so $\log q = \log q_u(u) + \log q_z(z)$.
- A 1-D chart whose log weights fit a quadratic (residual standard deviation below 0.02) becomes a single Gaussian with parameters read off the quadratic. For the Rosenbrock blocks $A$ and $B$ are exactly quadratic, so $q$ reproduces the target up to fitting error.
- Every branch returns i.i.d. draws, and $\log q$ is the exact normalized log density of the fitted mixture after the change of variables.

## Guarantees

| | |
| :--- | :--- |
| In theory | With exact $\log q$ and $q > 0$ wherever $p > 0$, self-normalized importance sampling with $q$ is consistent as the number of draws grows. |
| Where it can break | The structure tests use finite probes: 8 directions for radial symmetry, 10 perturbations for additivity, one grid for the shear. A target that passes them without having the structure gets a $q$ that can miss mass, and the importance weights then degrade. A radial atlas also reads the radial profile along one axis only. |
| What the harness checks | No NaNs, wall time $\le 10$ s, at most 50,000 target calls. `gate_asymptotic_exact` with SWD $\le 6.0$ and scaled mean error $\le 6.0$, both computed on the unweighted draws from $q$ in raw coordinates. |
| Measured | IS-ESS fraction 1.000 on both splits (rounded). Mean Pareto $\hat k$ 0.46 held-in and 0.24 held-out. Mean SWD 0.070 and 0.078. Wall time 0.25 s. |

## Good to know

- The result is near perfect because each harness target has exactly the structure the code tests for. The rings are exactly radial. Each Rosenbrock pair is exactly $-b(v - u^2)^2 - (a - u)^2$, which the quadratic shear turns into two independent Gaussians. On a target without such structure the code falls back to full-covariance mixture charts, with no warp.
- The ring reference draws omit the $r^{d-1}$ factor of the target density: the harness draws the radius from $\mathcal N(R, \sigma^2)$ with a uniform direction, so its radii are slightly too small. The radial atlas includes the factor, so part of the ring SWD is reference error. The Rosenbrock reference is exact.
- SWD and mean error use the unweighted draws from $q$. Here $q \approx p$, so this matters little. $\hat k$ is logged but not gated, and the harness does not check that `log_q` is the density of the draws.
- Nothing in the code is a sheaf or Čech-nerve construction. There are no overlapping charts and no partition of unity. "Charts" are mixture components, and the gluing is a product or polar change of variables.
- The method needs gradients. The product branch accepts blocks of up to 3 coordinates, but `_block_atlas` writes two values into the block indices and fails on a 3-coordinate block.

## Files

- `sheaf_atlas.py`: the structure probes, the chart fits and the sampler. This is the file the research loop edits.
- `harness.py`: the ring and Rosenbrock targets, the reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
