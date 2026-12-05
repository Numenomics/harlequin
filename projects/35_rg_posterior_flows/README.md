# 35 · Renormalization-group posterior flows

An importance sampler built from a multi-scale nonlinear renormalization-group (RG) flow: greedy block-spin pairing and exact Schur-complement coarse-graining across $L = \lceil \log_2 d \rceil$ scales, augmented at every level with invertible nonlinear wavelet-lifting couplings trained by reverse-KL, with an exactly normalized $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (through importance weights) |
| Status | PoC. Score $0.445$ held-in / $-0.172$ held-out, baseline $-0.342$ / $-0.313$ |
| Score | Mean IS ESS/M minus $0.1 \times \min(\hat k, 2)$ minus $0.2 \times$ standardized SWD, higher is better |

## The idea

A renormalization-group posterior flow groups strongly coupled variables into coarse block-spins and fine fluctuations level by level until the coarsest level has at most two variables. Sampling draws from a simple base at the whitened RG coordinates and inverts the hierarchy from coarse to fine with a known Jacobian, yielding an exact proposal density $q$ for importance sampling with weights $p / q$.

`rg_importance_sample` in `rg_flow.py` finds a bulk center $\mu$ with 25 steps of damped Adam (`_find_center`) and estimates the local precision $P = -\nabla^2 \log p(\mu)$ via $d$ counted directional gradient differences (`_estimate_precision_and_quad_fd`). `_build_rg_schur_hierarchy` then runs greedy maximum-weight matching on the normalized coupling $\lvert P_{ij} \rvert / \sqrt{P_{ii} P_{jj}}$ at each scale $\ell$, records the exact linear conditional $A_\ell = -P_{ff}^{-1} P_{fc}$ and precision factor $L_{ff} = \mathrm{chol}(P_{ff})$, and passes the exact Schur complement $P^{(\ell+1)} = P_{cc} - P_{cf} P_{ff}^{-1} P_{fc}$ to the next coarser level. For non-Gaussian targets, `MultiscaleRGFlow` adds two-stage invertible nonlinear couplings at every level (fine given coarse, then coarse lifting given fine) and trains all parameters jointly for 96 Adam steps on the reverse-KL objective with exact analytical backpropagation in NumPy.

## Tricks

- `_estimate_precision_and_quad_fd` packs the finite-difference precision stencil and two symmetric second-difference quadraticity checks into one batched `jax.vmap(target.value_and_grad)` call, counting all $d + 5$ evaluations accurately through `CountedTarget`.
- Every RG level combines the exact linear Schur conditional with two residual SiLU networks (`fine` conditioned on coarse block-spins, `coarse` conditioned on fine fluctuations), initialized to exact identity so training starts at the Schur-complement proposal.
- Log-scales are bounded by `3.5 * tanh(raw / 3.5)` at every level, keeping forward passes, exact inverses, and log-determinants finite across steep funnels and ridges.
- For non-Gaussian targets, the initial local precision eigenvalues are capped at 2.5 before building the Schur hierarchy so training begins from a broad proposal, and final importance draws use an antithetic multivariate Student-t($\nu = 14$) base for bounded tail weights.
- For targets that pass the quadraticity check to $10^{-4}$, the exact Schur-complement RG hierarchy with a Gaussian base skips reverse-KL training and matches the target exactly.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every RG level is triangular and invertible in closed form with exact Jacobian $\sum \log s_\ell - \log \det L_{ff,\ell}$, so $q$ is strictly normalized with full support. Self-normalized importance sampling is consistent and $\hat Z$ is unbiased when weight variance is finite. |
| Where it can break | Reverse-KL training is mode-seeking and can miss distant modes on multimodal targets. Ninety-six Adam steps of batch size 32 may underfit strong high-dimensional curvature, leaving Pareto $\hat k > 0.7$ on steep funnels or long nonlinear chains. |
| What the harness checks | Zero NaNs. `log_q_fn(samples)` matches returned `log_q`. Bridge sampling against a fitted Gaussian verifies normalization within $\max(5\,\mathrm{SE}, 0.05)$. Normalized importance weights. At most 20,000 counted evaluations per replicate and wall time $\le 25$ s. |
| Measured | Held-in ESS/M 0.537, $\hat k$ 0.287, SWD 0.319. Held-out ESS/M 0.066, $\hat k$ 0.887, SWD 0.750. Mean 2,133 counted evaluations per held-in replicate. Wall time 22.38 s. |

## Good to know

- Held-in ESS/M of 0.537 averages `ill_cond_gaussian_100d` (ESS/M near 1.0 from the exact Schur hierarchy) and `rosenbrock_10d` (non-Gaussian curved ridge).
- Compared to the old linear Laplace proposal (now marked `discard` in `results.tsv`), the multi-scale nonlinear RG flow lifts held-out ESS/M from 0.0050 to 0.0663 and cuts held-in SWD from 0.633 to 0.319 while counting every evaluation honestly through `CountedTarget`.
- `program.md` mentions an unbiased-$\log Z$ check across 4 replicates, while `harness.py` checks proposal normalization via bridge sampling instead.
- Wall time (22.38 s) sits close to the 25 s limit because `harness.py` overhead (reference sampling, SWD, and per-replicate JAX compilation) takes over half the budget.
- The method requires gradients of $\log p$ (`value_and_grad`) and produces $\hat Z$ through importance weights.

## Files

- `rg_flow.py`: the multi-scale Schur-complement and nonlinear wavelet-lifting RG flow (`rg_importance_sample`). This is the file the research loop edits.
- `harness.py`: the targets, the bridge normalization check, the gates, and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
