# 59 · Mirror-descent and Bregman-geometry samplers

HMC on positive-orthant and simplex posteriors, run in the dual coordinates of the entropic mirror map: $\log\theta$ on the orthant and a centered softmax on the simplex.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 999.974 held-in / 999.969 held-out, baseline 999.971 / 621.7 |
| Score | Minimum split-ESS per 1000 draws, minus $0.5\times$ mean SWD. The ceiling is about 1000. Higher is better. |

## The idea

Euclidean HMC on a constrained domain either steps across the boundary or crawls near it. A mirror map $\eta = \nabla\psi(\theta)$ with a Legendre function $\psi$ sends the domain to all of $\mathbb{R}^d$. For the negative entropy, the map is $\eta = \log\theta$ on the orthant and a softmax parametrization on the simplex. HMC then runs on the dual potential $V(\eta) = -\log\pi(\theta(\eta)) - \log\lvert\det \partial\theta/\partial\eta\rvert$, and every draw maps back inside the domain.

`sample_mirror` in `mirror_sampler.py` does this. On the orthant, $\theta = e^\eta$ and $\log\lvert\det J\rvert = \sum_i \eta_i$. On the simplex, $\theta = \operatorname{softmax}(B u)$, where $B$ is an orthonormal basis of the sum-zero subspace, so $u$ has $D-1$ free coordinates, and $\log\lvert\det J\rvert = \sum_i \log\theta_i$ up to a constant. It runs 4 chains of leapfrog HMC with identity mass, step size 0.20 and a trajectory length drawn uniformly from 5 to 11 steps, with Metropolis on the dual Hamiltonian. 150 burn-in iterations are dropped and 500 draws per chain are kept.

## Tricks

- On the simplex, the softmax in an orthonormal sum-zero basis treats all $D$ components the same way, unlike stick-breaking. The output is renormalized and the last coordinate is set to $1 - \sum_{i<D}\theta_i$, so draws sum to 1 within $10^{-6}$ and stay above $10^{-12}$.
- The leapfrog count is jittered around 8. A random trajectory length avoids periodic orbits that a fixed length can hit on near-Gaussian targets.
- On the log-normal target the dual potential is exactly Gaussian. On the Gamma target it is close to Gaussian. One fixed step size suits both.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC on $V(\eta)$ with a fixed kernel leaves the dual target invariant, so the mapped draws follow $\pi$ in the limit of long runs. The Jacobian terms are exact. |
| Where it can break | $\eta$ is clipped to $[-30, 30]$ inside the leapfrog, which breaks reversibility if a trajectory reaches the clip. With one fixed step size and no mass matrix, targets whose dual is far from isotropic would mix poorly. |
| What the harness checks | All draws strictly positive, simplex sums within $10^{-6}$ of 1, no NaNs. Chains 0 and 1 against chains 2 and 3: SWD $\le 1.0$, mean difference $\le 1.0$. Against exact reference draws: unstandardized SWD $\le 1.5$, mean error $\le 1.5$. At most 30,000 target calls per target, wall time $\le 10$ s. |
| Measured | The log holds only the composite scores. Since split-ESS cannot exceed the number of draws, a score of 999.97 means ESS above 99.99% of the draw count and SWD at most about 0.06. |

## Good to know

- The score has saturated. The held-in baseline already scored 999.971. ESS is per draw, so it does not count gradient cost: about 8 gradients per draw here.
- Nothing in the code adapts during the run, despite the "adaptive" in the file docstring. The geometry is fixed by the choice of mirror map. The step size and trajectory length were tuned by hand on the held-in split.
- The mirror map here is a reparametrization. The program brief also lists dual-space symplectic integrators and Hessian-preconditioned mirror dynamics. Neither is built.
- The method needs $\nabla \log\pi$ and a mirror map for the domain. It is local and gives no $\log Z$ estimate.

## Files

- `mirror_sampler.py`: the mirror maps and the dual-space HMC. This is the file the research loop edits.
- `harness.py`: the four constrained targets, exact reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
