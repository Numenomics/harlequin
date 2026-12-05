# 18 · Fixed-point variational inference without autodiff

Diagonal Gaussian variational inference fitted by balance-heuristic multiple importance sampling (MIS) moment matching using only zeroth-order log-density calls.

| | |
| :--- | :--- |
| Output | A diagonal Gaussian density and draws (`tractable_density`) |
| Exactness tier | `T4`, parametric projection |
| Status | Pass. Score -1.58 held-in / -3.69 held-out, baseline -1.95 / -3.88 |
| Score | Negative mean of $\text{SWD} + 0.5 \times \text{scaled mean error}$, higher is better |

## The idea

Minimizing forward KL divergence $\text{KL}(p \| q)$ over diagonal Gaussians $q(x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ reduces to matching the first two moments of $p$. Without gradients, those moments can be estimated by self-normalized importance sampling from adaptive proposals.

`fit_bbvi` in `fixed_point_vi.py` spends its 2,000 `log_prob` evaluations across eight rounds of size `[350, 300, 250, 250, 250, 200, 200, 200]`, starting from $\mu = 0$ and $\sigma = 3.2$. Rounds 0 and 1 draw from defensive diagonal Student-t proposals ($\nu = 5$ and $\nu = 6$); rounds 2 through 7 draw from diagonal Gaussians. After each round, `_log_q_mix` computes the exact balance-heuristic mixture density $\log q_{\text{mix}}(x) = \operatorname{logsumexp}_r (\log(n_r / N_{\text{tot}}) + \log q_r(x))$ over all pooled draws, and `_mis_moments` performs one damped forward-KL moment update using $\log w(x) = \beta_r (\log p(x) - \log q_{\text{mix}}(x))$ with $\beta_r$ rising from 0.5 to 1.0 by round 2. At the end, `fit_bbvi` emits 512 antithetic draws from the fitted diagonal Gaussian and their exact log-densities.

## Tricks

- Recording every round's proposal parameters $(\mu_r, \sigma_r, \nu_r, n_r)$ in `proposals` makes the pooled MIS denominator `q_mix` exact for all 2,000 evaluations, with no extra target calls.
- `_antithetic_draws` pairs each standard normal or Student-t draw $z$ with $-z$, preserving the exact marginal proposal density $q_r$ while reducing Monte Carlo variance on the mean estimate.
- `_mis_moments` caps extreme log-weights from above at the 98th percentile plus 3.0 (Ionides-style upper truncation) so a single outlier weight does not collapse ESS.
- Early rounds temper the weights ($\beta \in \{0.5, 0.8\}$) and floor $\sigma \ge 0.6$ before switching to untempered $\beta = 1.0$ MIS updates for the last six rounds.

## Guarantees

| | |
| :--- | :--- |
| In theory | With untempered balance-heuristic MIS weights $p / q_{\text{mix}}$ and proposals covering the support of $p$, the moment estimator converges to the true mean and marginal variances of $p$ (the forward-KL projection onto diagonal Gaussians). |
| Where it can break | A diagonal Gaussian cannot represent correlations, curvature (10D Rosenbrock), or multiple modes (4-mode GMM). With only 2,000 evaluations in 10D, upper weight truncation introduces a small finite-sample bias in exchange for lower variance. |
| What the harness checks | `NoGradTarget` enforces `grad_count == 0` and at most 2,000 `log_prob` calls. `sigma > 0` and returned `log_q` matches the exact diagonal Gaussian log-density to $10^{-5}$. `gate_t4_projection_generalization` requires held-out score $\ge -50$. Zero NaNs and wall time $\le 15$ s. |
| Measured | Held-in SWD 1.212 and mean error 0.741. Held-out SWD 3.684 and mean error 0.0090. Wall time 2.19 s. The baseline had held-in SWD 1.480 and mean error 0.943, held-out SWD 3.831 and mean error 0.101. |

## Good to know

- The solver is strictly zeroth-order: it calls only `no_grad_target.log_prob` and never touches autodiff.
- Because the output is a normalized diagonal Gaussian, it can be upgraded to Tier 2 exactness by downstream importance sampling if its tails cover $p$.
- Exploration is global only within the initial $\sigma = 3.2$ Student-t coverage; distant modes outside that radius can be missed.

## Files

- `fixed_point_vi.py`: `_log_q_mix`, `_mis_moments`, `_antithetic_draws`, and `fit_bbvi`.
- `harness.py`: `NoGradTarget`, normalization check, T4 gate, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
