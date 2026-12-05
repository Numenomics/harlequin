# 49 · Sample-free dual Schrödinger-bridge VI

Fits a tractable full-rank Gaussian mixture using only score queries by transporting a reference cloud through an annealed Schrödinger-bridge SDE and refining the mixture with exact mixture-score dual gradients.

| | |
| :--- | :--- |
| Output | Tractable density (`tractable_density`) |
| Exactness tier | `T4`, structural projection |
| Status | PoC. Score -0.123 held-in / -0.114 held-out, baseline -0.510 / -0.118 |
| Score | $-\text{mean}(\text{SWD} + 0.5\,\text{var\_err})$, higher is better |

## The idea

`fit_dual_sbvi` in `dual_sbvi.py` accesses only the score $\nabla \log p(x)$ via `target.grad_log_prob_batch`, never $\log p(x)$. It runs in two stages. First, `_sb_bridge_warmup` transports 64 particles from the standard normal reference $\mathcal{N}(0, I_d)$ over 24 annealed Schrödinger-bridge steps with drift $\beta(t)\nabla \log p(x) - (1 - \beta(t))x$ and Brownian noise $\sqrt{2\,\Delta t}\,\xi$. This global transport splits mass across separated modes and finds the target scale.

Second, `_kmeans_init` clusters the terminal bridge cloud into $K = 4$ full-rank Cholesky Gaussian components with weights set by the empirical cluster fractions. `_mixture_log_and_score` computes the exact normalized log-density $\log q_\theta(x)$ and exact mixture score $\nabla \log q_\theta(x)$. For each component $k$ with $x = \mu_k + L_k z$, the pathwise reverse-KL gradients $\nabla_{\mu_k} \mathrm{KL}(q_\theta \| p) = \pi_k \mathbb{E}_z[\nabla \log q_\theta(x) - \nabla \log p(x)]$ and $\nabla_{L_k} \mathrm{KL}(q_\theta \| p) = \pi_k \mathbb{E}_z[(\nabla \log q_\theta(x) - \nabla \log p(x)) z^\top]$ depend only on the dual score difference $\nabla \log q_\theta - \nabla \log p$. Adam with cosine learning-rate decay optimizes all four means and Cholesky factors for 120 steps (9,216 total score evaluations).

## Tricks

- Annealing $\beta(t)$ from 0 to 1 in `_sb_bridge_warmup` guides particles from $\mathcal{N}(0, I_d)$ into both basins of `gmm_2mode_8d` without collapsing onto a single mode.
- Using the full mixture score $\nabla \log q_\theta(x)$ instead of per-component scores adds entropic repulsion between components while letting overlapping components match a single correlated Gaussian on `correlated_gauss_8d`.
- Stratified sampling (`batch_per_comp = 16` per component) keeps gradient variance low across all $K = 4$ components within the 10,000-query cap.
- Score norms during bridge warmup are clipped at 20.0 to prevent numerical blow-up in stiff directions.
- `log_q_fn` evaluates the exact closed-form normalized Gaussian mixture log-density, so $\int q_\theta(x)\,dx = 1$ holds analytically.

## Guarantees

| | |
| :--- | :--- |
| In theory | `log_q_fn` is an exact normalized density and draws are i.i.d. Because this is a Tier 4 parametric projection onto a 4-component Gaussian mixture, a structural approximation gap remains for non-Gaussian shapes even with infinite score queries. |
| Where it can break | Mixture weights $\pi_k$ are fixed from the 64-particle bridge cloud rather than updated during optimization, so strongly unequal or distant modes can have biased relative weights. Targets with more than 4 modes or sharp non-Gaussian ridges will not be captured exactly. |
| What the harness checks | Exact shapes, zero NaNs, `log_q_fn` self-consistency within `1e-5`, bridge-sampling unit integral check (`0.85 <= Z_q <= 1.15`), minimum covariance eigenvalue `> 1e-4`, SWD strictly better than $\mathcal{N}(0, I_d)$, mode-balance check `0.25 <= P(x_0 > 0) <= 0.75` on `gmm_2mode_8d`, `gate_t4_projection_generalization`, at most 10,000 gradient evaluations, wall time $\le 10$ s. |
| Measured | Held-in (`correlated_gauss_8d`): SWD 0.096, var_err 0.054, score -0.1229. Held-out (`gmm_2mode_8d`): SWD 0.079, var_err 0.071, score -0.1141. 9,216 score evaluations per target, 0.66 s. |

## Good to know

- The method requires only a score oracle (`target.grad_log_prob_batch`), with zero $\log p$ calls.
- Across 10 random seeds on `gmm_2mode_8d`, the positive-mode fraction $P(x_0 > 0)$ stays in $[0.441, 0.529]$ (true 0.50), with mean score $-0.1047 \pm 0.0080$.
- The 512-sample Monte Carlo floor for exact i.i.d. draws from the reference targets is about $-0.149$ on `correlated_gauss_8d` and $-0.098$ on `gmm_2mode_8d`.

## Files

- `dual_sbvi.py`: annealed Schrödinger-bridge warmup and dual mixture-score VI optimizer.
- `harness.py`: score-only targets, normalization and mode-balance gates, and evaluation loop.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
