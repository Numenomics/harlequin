# 35 · Renormalization-group posterior flows

An importance sampler whose proposal is a Laplace approximation, factored through block-spin pairing and a triangular Schur-complement map, with a Gaussian or Student-t base and an exactly normalized $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (through importance weights) |
| Status | PoC. Score 0.380 held-in / $-0.302$ held-out, baseline $-0.342$ / $-0.313$ |
| Score | Mean IS ESS/M minus $0.1 \times \min(\hat k, 2)$ minus $0.2 \times$ standardized SWD, higher is better |

## The idea

The program brief asks for a renormalization-group (RG) flow: pair strongly coupled variables into block spins, coarse-grain level by level until the top is trivial, sample the top exactly, and invert the hierarchy with a known Jacobian. The result is a normalized proposal $q$ for importance sampling, with weights $p/q$.

`rg_importance_sample` in `rg_flow.py` finds the mode with 80 steps of Adam, takes the Hessian there with `jax.hessian`, and floors its eigenvalues to get a precision $P$. It pairs variables by greedy maximum-weight matching on the normalized coupling $\lvert P_{ij} \rvert / \sqrt{P_{ii} P_{jj}}$, applies the Haar rotation $((a + b)/\sqrt 2, (a - b)/\sqrt 2)$ to each pair, and takes a Cholesky factor $L$ of the rotated precision, built by recursive Schur complements. The proposal is $x = \mu + Q^\top L^{-\top} y$ with $y$ from the base. The map is linear, so $\log q(x) = \log \mathrm{base}(y) + \log \lvert \det T \rvert$ exactly.

## Tricks

- A Gaussianity test picks the base. Two symmetric second differences of $\log p$ at the mode are compared with $-\delta^\top P \delta$. If they agree to $10^{-4}$, the base is a standard Gaussian and the proposal is the exact posterior. Otherwise the base is a product of Student-t(5) marginals, which gives the importance weights a bounded tail.
- For non-Gaussian targets the precision eigenvalues are capped at 2.0. This keeps the proposal wide when the Hessian at the mode is much sharper than the bulk of the posterior.
- Base draws come in antithetic pairs $(y, -y)$. The base is symmetric, so $\log q$ is unchanged.
- The Haar pairing and the Cholesky factor both have closed-form Jacobians, so `log_q_fn` can evaluate $q$ at any point, which the harness uses for its normalization check.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is exactly normalized and has full support, so self-normalized importance sampling is consistent and the mean weight $\hat Z$ is unbiased. Its variance is finite only if the weights have a finite second moment. |
| Where it can break | The proposal is linear in $x$. Any curvature away from the mode (Rosenbrock ridge, funnel, the tanh coupling of the lattice chain) shows up as weight degeneracy. On the held-out targets ESS/M is below 0.01, so a few particles carry most of the weight. |
| What the harness checks | No NaNs. `log_q_fn(samples)` must match the returned `log_q`. A bridge-sampling check against a fitted Gaussian must find $q$ normalized, within $\max(5\,\mathrm{SE}, 0.05)$. Weights must normalize. At most 20,000 target evaluations per replicate, and wall time $\le 25$ s. |
| Measured | Best run (iter1): ESS/M 0.502 held-in and 0.0046 held-out. $\hat k$ 0.039 and 0.428. SWD 0.59 and 1.32 in standardized units. About 600 evaluations per replicate. |

## Good to know

- Held-in ESS/M of 0.50 averages two targets, and the log does not record them separately. On the 100-dimensional Gaussian a passed Gaussianity test makes the proposal exact, with ESS/M 1. If that happened, Rosenbrock contributed almost nothing.
- The coarser RG levels are computed in `_build_rg_levels` and never used. Only the finest pairing enters the transform. Together, the pair rotation and the Cholesky factor form a Laplace proposal in a permuted and rotated basis. With the Gaussian base the pairing does not change $q$ at all.
- `program.md` names an unbiased-$\log Z$ gate over 4 replicates. The harness does not run it. It checks normalization of $q$ by bridge sampling.
- The current code (iter1 plus antithetic sampling) logged 0.371 held-in and $-0.264$ held-out in its final verification, at 24.6 s against the 25 s limit.
- The method needs gradients and a full Hessian of $\log p$. It gives $\log Z$ through the importance weights.

## Files

- `rg_flow.py`: the proposal and its density (`rg_importance_sample`). This is the file the research loop edits.
- `harness.py`: the targets, the normalization check, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
