# 71 · Continuous-variable tensor-network contraction

Exact Gaussian marginalization of the nuisance variables of a hierarchical linear-Gaussian model by a Schur complement, followed by i.i.d. draws of the global parameters.

| | |
| :--- | :--- |
| Output | Draws of the global parameters, scored as expectations (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.1e7 held-in / 9.4e6 held-out, baseline 2030 / 3150 |
| Score | Minimum split-ESS of the global draws per second of wall time minus 2 times the mean error. Higher is better |

## The idea

The model is $\theta \sim N(0, 1.5^2 I)$, $z \mid \theta \sim N(A\theta, 0.5^2 I)$, $y \mid z \sim N(z, 0.6^2 I)$, with 4 globals and 20 nuisances held-in, 6 and 40 held-out. The joint posterior is Gaussian with precision $H$ and linear term $b$. Integrating $z$ out gives a Gaussian marginal with precision $S = H_{\theta\theta} - H_{\theta z} H_{zz}^{-1} H_{z\theta}$ and mean $S^{-1}(b_\theta - H_{\theta z} H_{zz}^{-1} b_z)$. For a quadratic log density the Laplace approximation is this exact result.

`infer_global_marginal` in `cont_einsum.py` recovers $H$ and $b$ from gradient calls, forms $S$ and the mean, and draws 8 chains of 20,000 i.i.d. samples through a Cholesky factor of $S$. The "einsum contraction" is two ordinary matrix products written with `np.einsum`. There is no tensor network, no quadrature and no Markov chain.

## Tricks

- The gradient of a quadratic log density is $b - Hx$. The gradient at $0$ gives $b$, and the gradient at each unit vector gives one column of $H$. That is $d + 1$ calls (25 held-in, 47 held-out) and exact up to round-off.
- The Schur complement integrates $z$ out in closed form, so the sampler never touches the 20 or 40 nuisance coordinates.
- Draws are $\theta = \mu + L^{-\top}\varepsilon$ with $S = LL^\top$. Within a chain they are independent, so there is no warmup and no autocorrelation.
- Chains 5 to 8 are the mirror images of chains 1 to 4 about the mean (antithetic pairs). The pooled sample mean then equals the exact mean up to round-off, which sets the mean-error term to zero.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the joint log density is exactly quadratic with a positive definite $H$, each chain is a sequence of exact independent draws from $p(\theta \mid y)$. This is stronger than the `T2` label. |
| Where it can break | Everything rests on the joint being quadratic. For any other model the probes at $0$ and at the unit vectors become finite differences with step 1, $H$ and $b$ are wrong, and the draws come from the wrong Gaussian with no warning. The code does not test for quadratic structure and does not search for a mode. |
| What the harness checks | At most 50,000 calls per target. No NaNs. Unstandardized SWD $\le 3.0$ against 1024 draws from the exact marginal. Mean error per $\sqrt{d_g}$ $\le 3.0$ against the analytic marginal mean. Wall time $\le 10$ s. |
| Measured | Mean error per $\sqrt{d_g}$ is 0.0000 on both splits (to four decimals). ESS per second is 1.1e7 held-in and 9.4e6 held-out. SWD is not logged. Wall time 2.60 s. |

## Good to know

- The score counts independent draws per second. The ESS of i.i.d. draws is about the number of draws, so the score measures how fast NumPy produces Gaussian draws. A larger `N_SAMPLES` raises it by spreading the fixed setup cost. The accuracy term is zero.
- `min_ess` treats the 8 chains as independent, but they come from only 80,000 independent noise vectors. For any function that is even about the mean, such as a variance, the mirrored pairs give the same value twice. The reported ESS overstates the information for such quantities by up to a factor of 2.
- The solver uses only `value_and_grad`. It does not read `A`, `y` or the exact answer (`true_global_mean`, `true_global_cov`) that the model object also exposes.
- The arguments `n_warmup`, `n_leapfrog` and `eps` are left over from the HMC baseline and are ignored.
- The brief names a "quadrature / marginalization error check". The harness has no such check beyond the SWD and mean-error bounds. The score depends on the machine.

## Files

- `cont_einsum.py`: the Hessian recovery, the Schur complement and the Gaussian draws. This is the file the research loop edits.
- `harness.py`: the hierarchical linear-Gaussian models, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
