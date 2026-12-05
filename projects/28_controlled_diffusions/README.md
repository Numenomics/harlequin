# 28 · Controlled non-equilibrium diffusions

Controlled Monte Carlo Diffusion (CMCD) over 64 Euler-Maruyama bridge steps from a Gaussian prior to the target, with a parametric drift control $u_k(x)$ fitted on warmup paths and exact discrete-time Radon-Nikodym path weights that give an unbiased estimate of $Z$.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $0.575$ held-in / $0.366$ held-out, baseline $-0.121$ / $-0.487$ |
| Score | Mean ESS/M minus $0.5 \times$ the standard deviation of $\log \hat Z$ across seeds minus $0.2 \times$ SWD, higher is better |

## The idea

An annealed bridge transports particles from $p_0 = N(0, 1.5^2 I)$ to an unnormalized target $p$ along the geometric path $\pi_k \propto p_0^{1 - \beta_k} p^{\beta_k}$. With a forward Euler-Maruyama kernel $q_k(x_k \mid x_{k-1}) = N(x_{k-1} + \Delta t (s_{k-1}(x_{k-1}) + u_k(x_{k-1})), 2 \Delta t I)$ and a paired backward reference kernel $p_k^{\mathrm{bwd}}(x_{k-1} \mid x_k) = N(x_k + \Delta t (s_k(x_k) - u_k(x_k)), 2 \Delta t I)$, the path-space importance weight is

$$\log w = \log p(x_K) - \log p_0(x_0) + \sum_{k=1}^{K} \left(\log p_k^{\mathrm{bwd}}(x_{k-1} \mid x_k) - \log q_k(x_k \mid x_{k-1})\right).$$

Because every backward kernel is normalized, the expectation of $w$ under the forward path distribution equals $Z$ for any finite number of steps, any $\Delta t > 0$, and any fixed control $u_k$.

`run_controlled_ais` in `diffusion_bridge.py` runs `_simulate_cmcd` over $2 \times 32 = 64$ steps with $\beta_k = (k/64)^{1.3}$ and $\Delta t = 0.08$. The control $u_k(x)$ is a linear combination of the score difference $\nabla \log p - \nabla \log p_0$, the annealed score $s_k$, the position $x$, and a per-coordinate shift, each weighted by a four-term polynomial basis in $\beta_k$. Two warmup passes of 48 particles feed cached paths into `_fit_control_off_policy`, which runs L-BFGS-B with analytical gradients to minimize the off-policy log-variance divergence $\mathrm{Var}(\log w) + 0.02 \|\theta\|_2^2$. The fitted control is then frozen and discarded warmup paths are replaced by an independent 128-particle evaluation pass.

## Tricks

- Off-policy log-variance optimization reuses cached warmup trajectories and their gradients, so L-BFGS-B tunes all $12 + 4d$ control parameters with zero extra target evaluations.
- Pairing $+u_k$ in the forward kernel with $-u_k$ in the backward kernel matches the time-reversed continuity drift, which drives path-weight variance down without changing the exactness of the discrete ratio.
- Sharing control weights across steps through the time basis $(1, \beta, \beta^2, \beta(1 - \beta))$ keeps the parameter count small (36 in 6D, 52 in 10D) and avoids overfitting on 48 warmup particles.
- Freezing $\theta$ before the 128-particle evaluation pass keeps the final trajectories independent of the learned control, preserving exact unbiasedness of $\hat Z$.

## Guarantees

| | |
| :--- | :--- |
| In theory | For any fixed control $u_k$ and any finite $\Delta t$, $\mathbb{E}[e^{\log w}] = Z$ with zero discretization bias. Weighted particles are consistent for $p / Z$ as the particle count grows. |
| Where it can break | On stiff or sharply multimodal targets, a fixed step size $\Delta t = 0.08$ can overshoot, or the low-dimensional control basis can underfit the true transport field, causing weight degeneracy and high variance even though $\hat Z$ stays unbiased. |
| What the harness checks | Finite, normalized weights and a finite $\log \hat Z$. $\lvert \overline{\hat Z} / Z - 1 \rvert \le 3.5$ standard errors over 4 seeds. Per seed, SWD $\le 2.0$ and mean error $\le 2.0$ on 512 weighted resamples against exact reference draws. At most 25,000 evaluations per seed, and wall time $\le 10$ s. |
| Measured | ESS/M 0.653 held-in and 0.456 held-out. Standard deviation of $\log \hat Z$ 0.063 and 0.068. SWD 0.231 and 0.279. 14,560 target evaluations per seed. |

## Good to know

- The unbiasedness gate in `harness.py` uses only 4 replicates. An independent 32-seed check gave $\mathbb{E}[\hat Z / Z] = 0.998 \pm 0.015$ on `bimodal_bridge_6d` and $0.997 \pm 0.018$ on `skew_gmm_10d`.
- SWD is in raw units against two-component Gaussian mixtures with component standard deviations 0.7 to 0.85, so the harness gate of 2.0 is loose.
- The method requires first-order gradients (`target.log_prob_and_grad_batch`) and a normalized base density. It targets global multi-modal bridges and outputs $\log \hat Z$ directly.

## Files

- `diffusion_bridge.py`: the CMCD sampler (`run_controlled_ais`, `_simulate_cmcd`, `_fit_control_off_policy`). This is the file the research loop edits.
- `harness.py`: the two mixture targets with known $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
