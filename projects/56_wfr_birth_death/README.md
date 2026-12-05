# 56 · Wasserstein-Fisher-Rao birth-death flows

64 SVGD particles paired with probabilistic Fisher-Rao birth-death updates driven by the centered log-density discrepancy $\alpha_i = (\log p(x_i) - \log \hat{q}(x_i)) - \bar{\alpha}$, so particle mass teleports between modes and stops moving when $\hat{q} = p$.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`), here a final set of 64 particles |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.601 held-in / -2.648 held-out, baseline -0.871 / -2.785 |
| Score | $-(\overline{\text{SWD}} + \overline{\text{aux}})$, where aux is the mode-weight TVD on mixtures and the mean relative variance error otherwise. Higher is better |

## The idea

Stein variational gradient descent (SVGD) is a Wasserstein gradient flow of KL divergence in a kernel geometry. Particles move continuously, while mass cannot jump across low-density regions. A cloud that lands with the wrong share of particles in each mode fixes those shares only by slow transport. The Wasserstein-Fisher-Rao (WFR) flow adds a Fisher-Rao reaction term $\partial_t \rho = \rho (\alpha - \bar{\alpha})$ with $\alpha(x) = \log p(x) - \log \rho(x)$, killing mass where $\hat{q} > p$ and creating mass where $\hat{q} < p$.

`run_particle_flow` in `wfr_flow.py` initializes 64 particles from $\mathcal{N}(0, 2.5^2 I)$ and runs 500 SVGD steps with an RBF kernel (median heuristic bandwidth $h$) and Adam (`lr = 0.08`). Every 10 steps from step 20 to step 470, it estimates $\log \hat{q}(x_i)$ with a leave-one-out diagonal-scaled Gaussian KDE (`loo_diag_kde_log_density`), computes the centered rate $\alpha_i$, kills each particle independently with probability $1 - \exp(-\Delta t_{\text{FR}} \max(-\alpha_i, 0))$ (`dt_fr = 0.05`), and replaces killed particles with jittered copies drawn proportionally to $\max(\alpha_j, 0)$.

## Tricks

- `loo_diag_kde_log_density` whitens coordinates by per-dimension standard deviations (floored at `1e-3`), uses the whitened median heuristic bandwidth $b^2 = \text{median}(d^2) / (2 \log(N + 1))$, masks the diagonal, and normalizes by $N - 1$. Leave-one-out prevents an isolated particle from seeing its own kernel peak.
- The death probability $1 - \exp(-\Delta t_{\text{FR}} \max(-\alpha_i, 0))$ and birth distribution $q_j \propto \max(\alpha_j, 0)$ match the continuous-time WFR reaction rate $\alpha_j = \lambda_j^+ - \lambda_j^-$ to first order in $\Delta t_{\text{FR}}$. When $\hat{q}(x_i) = p(x_i)$ up to a constant, $\alpha_i = 0$ and the kill probability is zero.
- Centered rates $\alpha_i$ are clipped to $[-20, 20]$ before computing kill probabilities and birth weights.
- Replaced particles receive Gaussian jitter with scale `0.05 * sqrt(bw_sq) * coord_std` and zeroed Adam moments `(m, v)`, so old momentum does not pull a cloned particle back toward its old location.
- Birth-death runs from step 20 to step 470. The first 20 steps let SVGD separate the initial cloud, and the final 20 steps let cloned particles relax. Gradients are clipped elementwise to $[-50, 50]$.

## Guarantees

| | |
| :--- | :--- |
| In theory | The continuous WFR gradient flow of KL converges to $p$, and its Fisher-Rao reaction term vanishes at equilibrium $\rho = p$. With 64 particles, finite step size, and a KDE estimate of $\rho$, the discrete particle system approximates that flow. |
| Where it can break | Birth-death can only clone modes that already contain at least one particle. With 64 particles in 20 dimensions, the diagonal KDE is coarse and noisy, which leaves residual discrepancy even near equilibrium. |
| What the harness checks | Output shape $(64, d)$, finite draws with $\lvert x \rvert \le 10^6$, at least two mixture modes occupied on the GMM targets, at most $64 \times 500 + 64 = 32{,}064$ gradient calls per target via `CountedTarget`, and wall time $\le 20$ s. SWD is scored without a hard threshold. |
| Measured | Held-in score is -0.601464 (SWD 0.4371, aux 0.1644) and held-out score is -2.648295 (SWD 2.1207, aux 0.5276), in 8.11 s wall time. Baseline SVGD scores -0.871340 held-in (SWD 0.6024, aux 0.2690) and -2.785422 held-out (SWD 2.2149, aux 0.5705). |

## Good to know

- The held-out SWD of 2.12 is above the 2.0 threshold used in `T2` gates elsewhere in this repository; here SWD is scored and not gated.
- The output is 64 final particles from a single run. They are unweighted and do not form a Markov chain, and the score has no ESS term.
- The method requires $\log p(x)$ and $\nabla \log p(x)$ via `CountedTarget.value_and_grad` (32,000 calls per target). It produces no $\log Z$ estimate.
- On the 20-dimensional 8-mode mixture, 64 particles average 8 particles per mode, so finite-sample mode-weight TVD stays noisy.

## Files

- `wfr_flow.py`: the SVGD plus probabilistic Fisher-Rao birth-death particle flow.
- `harness.py`: the budgeted evaluation loop, gates, and scoring.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
