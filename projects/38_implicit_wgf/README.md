# 38 · One-step implicit WGF samplers

A one-step linear pushforward $G(z) = \mu + Lz$ whose parameters are fitted from target score evaluations alone, by the Wasserstein-2 gradient flow of $\mathrm{KL}(q \,\Vert\, p)$ projected onto Gaussians.

| | |
| :--- | :--- |
| Output | A sampler with no density (`implicit_generator`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.086 held-in / -0.103 held-out, baseline -0.51 / -0.62 |
| Score | $-(\mathrm{SWD} + 0.5 \cdot \text{relative variance error})$, higher is better, 0 is perfect |

## The idea

The generator may only call `grad_log_prob_batch`. It never sees target samples or $\log p$. The baseline fits a diagonal pushforward $\mu + \sigma \odot z$ by reverse KL, so it cannot represent correlations.

`fit_and_sample_wgf` keeps $q = \mathcal N(\mu, \Sigma)$ and integrates the Bures-Wasserstein (projected JKO) flow of $\mathrm{KL}(q \,\Vert\, p)$ with explicit Euler steps: $\dot\mu = \mathbb E_q[\nabla \log p]$ and $\dot\Sigma = \mathbb E_q[(x-\mu)\nabla \log p^\top + \nabla \log p\,(x-\mu)^\top] + 2I$. The $+2I$ term is the entropy part, the $\nabla \log q$ contribution. For a Gaussian target its fixed point is the target mean and covariance. The fitted $\Sigma$ is factored by Cholesky and the output is $\mu + Lz$.

## Tricks

- The flow uses one fixed batch of $z$ (64 or $4d$ points, whichever is larger) for all steps. The batch is whitened to empirical mean 0 and covariance exactly $I$. Because the map is linear, the moment estimates carry no Monte Carlo noise from step to step, and the flow is a deterministic iteration.
- The covariance step is halved, up to 20 times, until the trial $\Sigma$ has minimum eigenvalue above $10^{-6}$. This keeps $\Sigma$ positive definite on unknown targets without touching the mean step.
- The number of steps is set to spend the 10,000 gradient budget: $\lfloor 10000 / B \rfloor$ steps of batch size $B$.
- The emitted draws use an antithetic input set ($z$ and $-z$), whitened three times so the output has empirical mean exactly $\mu$ and covariance exactly $\Sigma$. This removes finite-sample moment noise from the 512 output draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | The flow descends $\mathrm{KL}(q \,\Vert\, p)$ within the Gaussian family, and its fixed points are stationary points of that KL. For a Gaussian target the fixed point is the target itself. For a non-Gaussian target a gap remains. |
| Where it can break | Non-Gaussian structure (skew, heavy tails, several modes) is lost without any signal. The explicit Euler steps have fixed sizes, so a stiff target can need more steps than the budget allows. |
| What the harness checks | No NaNs, output shape $(512, d)$, sample covariance minimum eigenvalue $> 10^{-4}$, SWD below that of $\mathcal N(0, I)$ draws, held-out score $\ge -10$ (`gate_t4_projection_generalization`), at most 10,000 gradient evaluations per target, wall time $\le 10$ s. |
| Measured | SWD 0.076 and variance error 0.021 held-in, SWD 0.083 and variance error 0.039 held-out, against 1024 exact reference draws. Wall time 0.43 s. |

## Good to know

- Both targets are Gaussians (`correlated_gauss_10d`, `ill_cond_gauss_20d`). The Gaussian family contains them, so the projection gap is zero here. The remaining error is mostly the Monte Carlo noise of the 1024 reference draws and of the SWD projections.
- SWD is in raw target units, not standardized. The targets have covariance eigenvalues between 0.2 and 4.
- The held-out gate ($\ge -10$) is far from any score seen. The gate that bites in practice is beating $\mathcal N(0, I)$.
- It needs gradients of $\log p$ only. It gives no density for the output and no $\log Z$. It is local and fits one mode.

## Files

- `implicit_wgf.py`: the generator and its fitting loop (`fit_and_sample_wgf`). This is the file the research loop edits.
- `harness.py`: the score-only targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
