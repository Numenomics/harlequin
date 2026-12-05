# 47 · Meta-learned dimension-agnostic transition kernels

A single coordinate-equivariant L2HMC kernel with O(1) shared meta-parameters that adapts step size and covariance during warmup, freezes them, and samples across Gaussian and non-Gaussian targets of varying dimensions with exact detailed balance.

| | |
| :--- | :--- |
| Output | Correlated sample stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 97.04 held-in / 89.32 held-out, baseline 3.69 / 6.14 |
| Score | $\text{mean}(\text{min\_ESS}/1000\text{ evals}) - 0.5\,\text{mean}(\text{SWD})$, higher is better |

## The idea

`MetaKernel` in `meta_kernel.py` uses a fixed 9-parameter vector `DEFAULT_META_PARAMS` shared across all coordinates and dimensions. Every target starts from dispersed $\mathcal{N}(0, 0.5^2 I)$ draws with no finite-difference Hessian or Newton jump. During warmup (`n_warmup = 120` steps), Hoffman-Gelman dual averaging tunes the step size toward the meta-learned target acceptance rate (`0.72`). Mid-warmup draws across all chains estimate a shrinkage covariance in `_estimate_preconditioner`, which defines a fixed whitening map $q = \mu_{\text{ref}} + L_{\text{ref}} u$. Dual averaging then resets in whitened coordinates and freezes `eps_frozen` before sampling begins.

In the frozen sampling phase, `_l2hmc_step` applies a coordinate-equivariant velocity-modulation network $a_i(u, g) = w_{\text{amp}}\tanh(w_g \log(1 + |g_i|) + w_u \log(1 + u_i^2) + b_0)$ symmetrically around each drift step: $v_{1/2} = v_0 e^{a(u_0)} + \frac{\epsilon}{2} g(u_0)$, $u_1 = u_0 + \epsilon v_{1/2}$, $v_1 = (v_{1/2} + \frac{\epsilon}{2} g(u_1)) e^{-a(u_1)}$. Because this map is an exact involution under momentum reversal $(u, v) \mapsto (u, -v)$ for any $a(u, g)$, its $L$-step Jacobian telescopes to $\log |J| = \sum_i (a_i(u_0) - a_i(u_L))$, preserving exact Metropolis-Hastings detailed balance.

## Tricks

- The symmetric scaling map in `_l2hmc_step` satisfies involution reversibility to machine precision ($1.4 \times 10^{-16}$ on `rosenbrock_6d`), so arbitrary coordinate-equivariant velocity damping keeps exact MH invariance.
- Negative `w_amp = -0.08` damps momentum in high-gradient regions (such as funnel necks and Rosenbrock walls) and restores it when leaving stiff regions.
- Trajectory length scales across dimension via $L(d) = \operatorname{clip}(\operatorname{round}(c_0 + c_1 \sqrt{d}), 2, 10)$, giving $L = 4$ at $d = 4, 6, 10$ and $L = 5$ at $d = 20$.
- Symmetric step-size jitter (`jitter = 0.20`, drawing $\epsilon_t \sim \epsilon_{\text{frozen}}\,\mathrm{Uniform}(0.8, 1.2)$) breaks periodic HMC orbits while preserving reversibility.
- `_estimate_preconditioner` shrinks the empirical warmup covariance toward its diagonal by $\min(0.85, \text{shrink} + 0.5\,d / n)$ so the whitening factor stays well-conditioned across dimensions.
- `MetaKernel.meta_train` optimizes the 9 shared parameters offline on synthetic tasks (`d = 3, 5, 8`) disjoint from `harness.py`.

## Guarantees

| | |
| :--- | :--- |
| In theory | All adaptation stops before sampling begins, and every post-warmup transition is a reversible MH step with exact log-Jacobian $\sum_i (a_i(u_0) - a_i(u_L))$, so the stationary distribution is exact $\pi$ under standard ergodicity conditions. |
| Where it can break | Strongly multimodal targets with wide low-density barriers can trap chains in one basin. Severely curved funnels ($\sigma_v \ge 3$) or high-curvature Rosenbrock valleys still need small step sizes and achieve lower ESS/1k than Gaussians. |
| What the harness checks | Exact `(C, N, D)` shape, zero NaNs, at most 50,000 evaluations per target, `gate_asymptotic_exact` (`swd <= 1.0`, `mom_err <= 1.0`) on all 6 targets, `check_randomized_invariance` (`swd <= 0.45`, `mom_err <= 0.45`) on a fresh randomized 6D Student-t target, wall time $\le 15$ s. |
| Measured | Held-in (`ill_cond_gauss_4d`, `student_t_10d`, `rosenbrock_6d`): mean ESS/1k 97.18, mean SWD 0.281, score 97.04. Held-out (`ill_cond_gauss_20d`, `student_t_20d`, `funnel_10d`): mean ESS/1k 89.38, mean SWD 0.133, score 89.32. 9,928 to 12,408 evaluations per target, 6.99 s. |

## Good to know

- The kernel requires a first-order oracle (`log_prob_and_grad`) and uses local gradient trajectories, so exploration is strictly local.
- The harness was hardened from the original Gaussian-only suite to include correlated Student-t, Rosenbrock, Neal's funnel, and a randomized 6D Student-t exactness check. Old Gaussian-only rows in `results.tsv` are marked `discard`, and a fixed-step HMC baseline (`eps = 0.12`, `L = 8`, `n_burnin = 100`) was recorded on the hardened harness (`3.69` held-in / `6.14` held-out).
- Per-target ESS/1k varies by geometry: high on ill-conditioned Gaussians and 20D Student-t, lower on `rosenbrock_6d` and `funnel_10d` where local curvature varies across space.

## Files

- `meta_kernel.py`: dimension-agnostic `MetaKernel` implementation and `meta_train`.
- `harness.py`: multi-dimensional Gaussian and non-Gaussian targets, randomized invariance check, and evaluation loop.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
