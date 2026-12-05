# 14 · Non-Gaussian subposterior fusion

A non-Gaussian product combiner that fits a factorized Azzalini Skew-Normal density to each shard in symmetrically whitened coordinates and samples the product via Laplace importance sampling.

| | |
| :--- | :--- |
| Output | Fused draws (`mcmc_stream`) |
| Exactness tier | `T4`, parametric projection |
| Status | Pass. Score -0.143 held-in / -0.0836 held-out, baseline -0.153 / -0.0866 |
| Score | $-(\text{SWD} + 0.5 \cdot \text{tail error})$ against full-data NUTS draws, higher is better |

## The idea

In divide-and-conquer MCMC, each shard samples $p_k(\theta) \propto p(D_k \mid \theta) p(\theta)^{1/K}$, and the full posterior is proportional to the product $\prod_{k=1}^K p_k(\theta)$. Gaussian Consensus Monte Carlo treats every shard as Gaussian, which misses skewness and shifts the product mode when shards are asymmetric.

`fuse_subposteriors` in `fusion.py` models each shard $k$ in symmetrically whitened coordinates $z = S_k^{-1/2}(\theta - \mu_k)$ as a product of $D$ exact 1D Azzalini Skew-Normal densities (`_fit_whitened_sn_shards`). For each whitened coordinate $j$, exact method-of-moments inversion matches mean 0, variance 1, and the noise-thresholded skewness $\gamma_{k,j}$. Because $\log \Phi$ is strictly concave, the product log-density $\log \hat{p}_{\text{prod}}(\theta) = \sum_{k=1}^K \log \hat{p}_k(\theta)$ is strictly log-concave with a unique mode. Damped Newton (`_log_prod_grad_hess`) finds the mode and exact local Hessian, and 6,000 scrambled Sobol proposals from a 1.15x-inflated Laplace Gaussian are reweighted against `_log_prod_sn` and reduced to 2,000 draws by `_systematic_resample`.

## Tricks

- Symmetric whitening $S_k^{-1/2} = V \Lambda^{-1/2} V^\top$ is invariant to coordinate ordering and avoids Cholesky order artifacts.
- Fitting one 1D Azzalini Skew-Normal per whitened coordinate preserves full marginal skewness up to $\lvert\gamma_{k,j}\rvert \le 0.90$, avoiding the $O(1/\sqrt{D})$ norm cap of a rank-1 multivariate skew vector.
- Sample skewness is soft-thresholded at $1.5 \sqrt{6 / N_s}$ so symmetric shards set $\alpha_{k,j} = 0$ and reduce identically to Gaussian Consensus Monte Carlo.
- `_log_phi_and_derivs` computes the Mills ratio $\phi(u)/\Phi(u)$ with an asymptotic tail formula for $u \le -30$, keeping Newton steps finite even far into the left tail.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact when every shard factorizes into independent Azzalini Skew-Normals in its whitened basis (including the Gaussian case as $\alpha = 0$). Otherwise a log-concave parametric projection of the true product. |
| Where it can break | Multimodal shards, strong non-Gaussian dependence between whitened coordinates, or heavy symmetric Student-t tails (whose kurtosis is not modeled by Gaussian tails). |
| What the harness checks | Output shape `(2000, D)`, no NaN or Inf, non-collapsed coordinate standard deviations ($\ge 10^{-6}$), `gate_t4_projection_generalization` floor (held-out score $\ge -0.50$), and total wall time $\le 10$ s across all 6 problems. |
| Measured | Held-in SWD 0.0230 and tail error 0.2393. Held-out SWD 0.0094 and tail error 0.1484. Wall time 2.44 s. The Gaussian Consensus MC baseline had held-in SWD 0.0249 and tail error 0.2558, held-out SWD 0.0097 and tail error 0.1539. |

## Good to know

- The solver uses only the shard draw arrays; it never calls a likelihood or gradient oracle.
- Output is deterministic with fixed RNG and Sobol seed 0.
- SWD is measured in raw parameter units while the 5% and 95% tail error is normalized by reference standard deviations.

## Files

- `fusion.py`: `_fit_whitened_sn_shards`, `_log_prod_sn`, `_log_prod_grad_hess`, `_systematic_resample`, and `fuse_subposteriors`.
- `harness.py`: cached shard loading, T4 accuracy floor and covariance-collapse checks, wall-time gate, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
