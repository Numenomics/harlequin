# 71 · Continuous-variable tensor-network contraction

Inference for the global parameters of a hierarchical model with the continuous nuisance variables integrated out. The project is named after tensor-network (einsum) contraction, but the code so far is only the baseline: joint Hamiltonian Monte Carlo (HMC) over globals and nuisances, keeping only the global coordinates.

| | |
| :--- | :--- |
| Output | Draws of the global parameters, scored as expectations (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 2035 held-in / 3153 held-out |
| Score | Minimum split-ESS per second of wall time minus 2 times the mean error. Higher is better |

## The idea

In a hierarchical model with many local latents $z$, sampling $(\theta, z)$ jointly wastes effort on $z$ and suffers from the coupling between levels. If $z$ can be integrated out, by quadrature, a Laplace step or exact Gaussian algebra, the sampler only has to explore $p(\theta \mid y)$. Contraction over a tensor network of local factors is one way to do this integral. `program.md` lists tensor-network or Laplace-Schur marginalization of $z$, Rao-Blackwellized conditional Gaussian updates, and Gauss-Hermite einsum contraction. None of them is built.

The model is $\theta \sim N(0, 1.5^2 I)$, $z \mid \theta \sim N(A\theta, 0.5^2 I)$, $y \mid z \sim N(z, 0.6^2 I)$, with 4 globals and 20 nuisances held-in, 6 and 40 held-out. `infer_global_marginal` in `cont_einsum.py` runs 4 chains of HMC on the joint $(\theta, z)$ with unit mass and 4 leapfrog steps. Each chain has 60 warmup and 300 kept iterations and returns only $\theta$.

## Tricks

- During warmup the step size moves multiplicatively toward a 0.65 acceptance rate, clipped to $[10^{-3}, 0.4]$.
- Nothing further is built. There is no mass-matrix adaptation and no marginalization.

## Guarantees

| | |
| :--- | :--- |
| In theory | Joint HMC with a Metropolis correction leaves $p(\theta, z \mid y)$ invariant, so the $\theta$ coordinates are exact draws from $p(\theta \mid y)$ in the limit of long run time. |
| Where it can break | The joint posterior is Gaussian but not isotropic. With unit mass and a step size set by the stiffest direction, the chains move slowly along the widest one. The run is short (300 draws per chain), so this shows up as low ESS. |
| What the harness checks | At most 50,000 calls per target. No NaNs. SWD $\le 3.0$ and mean error per $\sqrt{d_g}$ $\le 3.0$ against 1024 draws from the exact marginal. Wall time $\le 10$ s. |
| Measured | ESS per second is 2035 held-in and 3153 held-out. Mean error per $\sqrt{d_g}$ is 0.024 held-in and 0.017 held-out. Wall time 0.38 s. |

## Good to know

- It needs gradients of the joint log density. A run uses about 7,200 of the 50,000 allowed calls.
- The score is ESS per second of wall time, so it depends on the machine and on Python overhead. The error term, at about 0.05, barely moves it. A faster program with worse mixing can score higher.
- The joint posterior is Gaussian with a closed-form marginal. The harness computes that marginal for the reference. A method that does the same Schur-complement algebra and draws exact i.i.d. samples would be exact and very fast.
- The model object passed to the solver also holds `A`, `y`, the noise scales and the exact answer (`true_global_mean`, `true_global_cov`). Nothing stops a solver from reading them.
- The brief names a "quadrature / marginalization error check". The harness has no such check beyond the SWD and mean-error bounds.

## Files

- `cont_einsum.py`: the joint HMC baseline. This is the file the research loop edits.
- `harness.py`: the hierarchical linear-Gaussian models, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
