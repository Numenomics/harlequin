# 58 · Shadow-Hamiltonian compensated HMC

Fourth-order symplectic HMC using the Velocity Extended Forest-Ruth Like (VEFRL) splitting with warmup diagonal mass matrix and step-size adaptation, plus exact Metropolis-Hastings correction on the true Hamiltonian.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 9.65 held-in / 7.79 held-out, baseline 0.60 / 4.36 |
| Score | Mean of minimum ESS per 1000 gradient evaluations, minus $0.5 \times$ mean SWD. Higher is better |

## The idea

A second-order leapfrog integrator conserves a shadow Hamiltonian $\tilde{H} = H + h^2 H_2 + O(h^4)$, so the $O(h^2)$ energy discrepancy limits the step size $h$. Higher-order symplectic splittings cancel the leading $O(h^2)$ shadow-Hamiltonian error, yielding $\tilde{H} = H + h^4 H_4 + O(h^6)$ and allowing larger macro-steps with high Metropolis-Hastings acceptance.

`run_chains` in `shadow_hmc.py` runs 4 parallel chains via `jax.vmap` and `jax.lax.scan`, using the 4th-order palindromic VEFRL integrator (Omelyan, Mryglod, and Folk 2002) with `N_MACRO_STEPS = 2` macro-steps per iteration (8 gradient evaluations per proposal). During the 200-step warmup, each chain adapts a diagonal inverse mass matrix from Welford online variance and tunes its step size via Hoffman-Gelman dual averaging toward `TARGET_ACCEPT = 0.72`. Both are frozen before the 400-step sampling phase, where exact Metropolis-Hastings acceptance on $H(q, p) = -\log p(q) + \frac{1}{2} p^\top M^{-1} p$ preserves the target distribution.

## Tricks

- VEFRL uses 5 palindromic kicks $(\xi, \chi, 1 - 2(\chi + \xi), \chi, \xi)$ and 4 palindromic drifts $(w_1, w_2, w_2, w_1)$ with $\xi = 0.1786178958448091$, $\lambda = -0.2123418310626054$, $\chi = -0.06626458266981849$, $w_1 = (1 - 2\lambda)/2$, and $w_2 = \lambda$. Because the first kick reuses the carried gradient and the final `value_and_grad` lands on the proposed position, each macro-step costs 4 counted gradient calls with zero extra endpoint evaluations.
- Warmup runs three phases: initial dual averaging (`step < 30`), Welford online variance accumulation (`30 <= step < 150`), and final dual averaging (`150 <= step < 200`) after freezing the diagonal inverse mass matrix.
- The estimated diagonal variance is shrunk toward 1 with weight $n / (n + 5)$ and clipped to $[10^{-4}, 10^4]$ before freezing, which prevents noisy warmup estimates from destabilizing stiff coordinates.
- Step sizes are clipped to $[10^{-4}, 3.0]$, and any proposal with non-finite energy, position, or gradient is rejected.

## Guarantees

| | |
| :--- | :--- |
| In theory | VEFRL is symmetric (time-reversible) and volume-preserving (symplectic). With momentum refreshment from $\mathcal{N}(0, M)$, frozen $(h, M)$ after warmup, and exact Metropolis-Hastings on $H$, each post-warmup chain leaves $p$ invariant. |
| Where it can break | Diagonal mass adaptation does not capture strong off-diagonal correlations or varying local curvature in funnels like `eight_schools`. If a chain mixes poorly during the 120-step variance window, its frozen mass matrix can be poorly scaled. Chains start near the origin ($\mathcal{N}(0, 0.25^2 I)$), so distant modes could be missed. |
| What the harness checks | Unstandardized SWD $\le 5.0$ and mean error $\le 3.5$ (Euclidean norm divided by $\sqrt{d}$) against cached reference draws, zero NaNs, at most 150,000 counted target calls per target via `CountedTarget`, and wall time $\le 20$ s. |
| Measured | Held-in score is 9.645181 (ESS per 1000 gradients 10.146, SWD 1.0016) and held-out score is 7.785404 (ESS per 1000 gradients 8.676, SWD 1.7818), in 10.19 s wall time. Baseline scores 0.603118 held-in and 4.356717 held-out. |

## Good to know

- Total gradient evaluations per target are $4 \times (200 + 400) \times 8 + 4 = 19{,}204$, well below the 150,000 budget cap, with `CountedTarget` accounting for all 4 `vmap` chains accurately.
- Earlier runs in `results.tsv` used plain 2nd-order leapfrog under an older `CountedTarget` that undercounted `vmap` by 4x; those rows are marked `discard`.
- Gradient evaluations include warmup, so the score charges all 200 burn-in iterations.
- The method requires $\log p(x)$ and $\nabla \log p(x)$. It is local and gives no $\log Z$ estimate.

## Files

- `shadow_hmc.py`: the 4th-order VEFRL HMC sampler with warmup adaptation.
- `harness.py`: runs the chains under a counted budget and computes gates and scores.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
