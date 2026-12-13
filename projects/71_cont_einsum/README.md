# 71 · Continuous-variable tensor-network contraction

Exact Gaussian marginalization of the nuisance variables of a hierarchical linear-Gaussian model by a Schur complement, followed by independent i.i.d. draws of the global parameters.

| | |
| :--- | :--- |
| Output | Draws of the global parameters, scored as expectations (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.38e7 held-in / 1.09e7 held-out, baseline 2,035 / 3,153 |
| Score | Minimum split-ESS of the global draws per second of wall time minus 2 times the mean error. Higher is better |

## The idea

The model is $\theta \sim N(0, 1.5^2 I)$, $z \mid \theta \sim N(A\theta, 0.5^2 I)$, $y \mid z \sim N(z, 0.6^2 I)$, with 4 globals and 20 nuisances held-in, 6 and 40 held-out. The joint posterior is Gaussian with precision $H$ and linear term $b$. Integrating $z$ out gives a Gaussian marginal with precision $S = H_{\theta\theta} - H_{\theta z} H_{zz}^{-1} H_{z\theta}$ and mean $\mu = S^{-1}(b_\theta - H_{\theta z} H_{zz}^{-1} b_z)$. For a quadratic log density, the Laplace approximation equals this exact result.

`infer_global_marginal` in `cont_einsum.py` calls `_joint_quadratic` to recover $H$ and $b$ from `model.value_and_grad`, contracts out $z$ via the Schur complement using `np.einsum`, and draws 8 independent chains of 20,000 i.i.d. samples through the Cholesky factor $L$ of $S$. The "einsum contraction" is two matrix products written with `np.einsum`. There is no tensor network, no quadrature, and no Markov chain.

## Tricks

- The gradient of a quadratic log density is $b - Hx$. Evaluating `model.value_and_grad` at $0$ gives $b$, and evaluating at each standard basis vector gives one column of $H$. That takes $d + 1$ calls (25 held-in, 47 held-out) and is exact up to floating-point round-off.
- The Schur complement integrates $z$ out in closed form, so the sampler never draws the 20 or 40 nuisance coordinates.
- Draws are $\theta = \mu + \varepsilon L^{-1}$ with $S = L L^T$, where $\varepsilon \sim N(0, I)$ is drawn independently across all `(n_chains, n_samples, d_global)` entries. Chains are independent with no warmup and no autocorrelation.

## Guarantees

| | |
| :--- | :--- |
| In theory | If the joint log density is exactly quadratic with positive-definite $H$, every chain is a sequence of exact independent draws from $p(\theta \mid y)$. This is stronger than the `T2` label. |
| Where it can break | Everything rests on the joint being quadratic. For any non-Gaussian model, the probes at $0$ and the unit basis vectors become step-1 finite differences, $H$ and $b$ are wrong, and the draws come from the wrong Gaussian with no warning. The code does not test for quadratic structure and does not search for a mode. |
| What the harness checks | At most 50,000 calls per target, zero NaNs, SWD at most 3.0 against 1,024 draws from the exact marginal, mean error per $\sqrt{d_g}$ at most 3.0 against `true_global_mean`, and wall time at most 10.0 s. |
| Measured | Held-in: score 13,768,571.6, ESS/s 13,768,571.6, mean error 0.0012 (25 calls). Held-out: score 10,864,448.0, ESS/s 10,864,448.0, mean error 0.0006 (47 calls). Wall time 2.33 s. |

## Good to know

- Requires first-order derivatives (`model.value_and_grad`). It does not read `A`, `y`, `true_global_mean`, or `true_global_cov`.
- The score counts independent draws per second. Because the ESS of i.i.d. draws is roughly the sample count, the score reflects how fast NumPy generates Gaussian draws and varies with CPU load. Larger `N_SAMPLES` increases throughput by amortizing the fixed $O(d)$ setup cost.
- The parameters `n_warmup`, `n_leapfrog`, and `eps` remain in the function signature for compatibility with the HMC baseline and are unused.
- The brief mentions a "quadrature / marginalization error check", which the harness enforces only through the SWD and mean-error gates.

## Files

- `cont_einsum.py`: Hessian recovery (`_joint_quadratic`), Schur-complement contraction, and independent Gaussian sampling (`infer_global_marginal`).
- `harness.py`: hierarchical linear-Gaussian models, budget metering, gates, and scoring.
- `program.md`: research brief and metric definition.
- `results.tsv`: recorded benchmark runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
