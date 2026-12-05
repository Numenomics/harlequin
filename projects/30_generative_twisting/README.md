# 30 · Optimal twisting for pretrained generative priors

A 32-particle Twisted Diffusion Sampler (TDS) that conditions a pretrained reverse VP-SDE prior on linear Gaussian observations using score-only Tweedie twisting potentials and exact Feynman-Kac Radon-Nikodym importance weights.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.511 held-in / 0.552 held-out, baseline 0.390 / 0.048 |
| Score | Mean ESS/32 of the final weights minus $0.5 \times$ SWD, higher is better |

## The idea

The target pairs a Gaussian-mixture diffusion prior (accessed strictly through `prior_score_and_tweedie`) with a linear Gaussian observation $y = A x_0 + \varepsilon$, $\varepsilon \sim N(0, 0.35^2 I)$. Plain guided reverse diffusion (DPS) adds a likelihood gradient to the score but introduces bias that does not vanish as the number of particles grows. TDS wraps the guided reverse SDE in sequential Monte Carlo with twisting potentials $\psi_t(x_t) \approx p(y \mid x_t)$ and exact Feynman-Kac path weights so the guidance drift is corrected.

`run_twisted_smc` in `twister.py` integrates 96 reverse VP-SDE steps ($\beta = 3$) from $t = 1$ to $t = 0$. At each time $t$, it queries `target.prior_score_and_tweedie` for the score $s_t(x_t)$ and Tweedie denoiser $m_t(x_t) = \mathbb{E}[x_0 \mid x_t]$, sets the PiGDM variance proxy $v_t = \sigma_t^2$, and defines $\log \psi_t(x_t) = \log N(y; A m_t, \sigma_y^2 I + v_t A A^\top)$ via `_log_psi_and_grad_m`. Particles start at $t = 1$ with $\log w_0 = \log \psi_0(x_0)$. Each step draws $x'$ from the guided Gaussian kernel $\tilde q(x' \mid x)$ with non-zero noise $\sqrt{\beta \Delta t}\,\xi$, computes the exact transition ratio $\log p_{\mathrm{rev}}(x' \mid x) - \log \tilde q(x' \mid x)$, and adds $(\log p_{\mathrm{rev}} - \log \tilde q) + (\log \psi_{\mathrm{next}} - \log \psi_t)$ to $\log w$. At $t = 0$, $\log \psi_{\mathrm{next}}$ equals the exact normalized observation log-likelihood. Systematic resampling runs whenever ESS drops below 16.

## Tricks

- Because $m_t(x) = (x + \sigma_t^2 \nabla \log p_t(x)) / \alpha_t$, its Jacobian $\partial m_t / \partial x$ is symmetric. `_grad_log_psi_wrt_x` computes $(\partial m_t / \partial x)^\top \nabla_m \log \psi_t$ as a central finite-difference directional derivative along $\nabla_m \log \psi_t$ using only `prior_score_and_tweedie`, without reading any prior mixture parameters.
- Caching the eigendecomposition of $A A^\top$ in `_get_aat_eig` evaluates $\log \psi_t$ and $\nabla_m \log \psi_t$ for all 32 particles in one vectorized pass per step.
- Keeping Gaussian noise $\sqrt{\beta \Delta t}\,\xi$ on every step, including the final transition to $t = 0$, keeps $\log p_{\mathrm{rev}}(x' \mid x) - \log \tilde q(x' \mid x)$ finite and exact across the full trajectory.
- Clipping the proposal guidance norm at 15.0 prevents unstable jumps without biasing the target because the exact Radon-Nikodym ratio corrects the proposal drift.

## Guarantees

| | |
| :--- | :--- |
| In theory | With initial weight $\log \psi_0(x_0)$ and step weight $(\log p_{\mathrm{rev}} - \log \tilde q) + (\log \psi_{\mathrm{next}} - \log \psi_t)$, the SMC weights converge as $N \to \infty$ to the exact posterior of the discretized reverse diffusion model $p_{\mathrm{rev}}(x_0)\, p(y \mid x_0) / Z_{\mathrm{rev}}$. |
| Where it can break | The 96-step Euler-Maruyama discretization of the reverse VP-SDE leaves small time-discretization error relative to the continuous-time prior, and with only 32 particles a sharp likelihood can still cause resampling impoverishment. |
| What the harness checks | Exactly 32 particles. Finite, normalized weights. Per seed (3 seeds), SWD $\le 2.0$ and mean error $\le 2.0$ on 512 weighted resamples against 1024 exact posterior draws. Wall time $\le 10$ s. |
| Measured | ESS/32 0.626 held-in and 0.699 held-out (baseline 0.534 and 0.296). SWD 0.229 held-in and 0.294 held-out (baseline 0.288 and 0.497). |

## Good to know

- The code uses only `target.prior_score_and_tweedie`, `target.log_likelihood`, `target.A`, `target.y`, and `target.sigma_y`. It never reads `prior_means`, `prior_stds`, or `prior_weights`.
- `harness.py` does not meter calls to `prior_score_and_tweedie` and does not check marginal likelihood unbiasedness, though the Feynman-Kac weights now include both $\log \psi_0$ and the per-step proposal ratio.
- This is a global diffusion-prior conditioning method that requires a pretrained score/denoiser oracle and a tractable observation likelihood.

## Files

- `twister.py`: the score-only TDS sampler (`run_twisted_smc`, `_log_psi_and_grad_m`, `_grad_log_psi_wrt_x`). This is the file the research loop edits.
- `harness.py`: the mixture prior, the linear observation model, the exact posterior, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
