# 85 · Fleming-Viot "immortal-colony" flux samplers

A project to recover mode weights on well-separated multimodal targets with a Fleming-Viot particle system, where killed particles branch onto survivors. The code so far is a baseline: 16 independent MALA chains with equal weights. No killing, branching or quasi-stationary resampling is built.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.469 held-in / -0.310 held-out |
| Score | Minus the mean over targets of mode-weight TVD $+ 0.5 \times$ SWD, higher is better |

## The idea

Local samplers on separated modes never cross between them, so the fraction of chains in each mode is set by where the chains start. A Fleming-Viot system runs many particles, kills a particle when it leaves a region, and restarts it at the position of a randomly chosen survivor. The population then converges to a quasi-stationary distribution (QSD). `program.md` proposes Fleming-Viot branching across soft-constrained regions, QSD resampling, and annealed Fleming-Viot with exact importance weights. None of this is built.

`run_fleming_viot` in `fleming_viot.py` starts 16 chains from $\mathcal N(0, 2.2^2 I)$ and runs 120 Metropolis-adjusted Langevin (MALA) steps with step $0.35/\sqrt d$. It drops 30 burn-in steps and returns the 1,440 remaining states with equal log-weights.

## Tricks

- The broad starting cloud puts chains in several basins at once. That is the only mechanism that spreads particles across modes.
- All chains advance as one batched `value_and_grad_batch` call. The run uses about 1,900 of the 40,000 allowed calls.
- Nothing further is built. `log_z_hat` is the constant 0.0.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each MALA chain leaves the target invariant and is ergodic, so the pooled draws converge to the target as the run grows. On these well-separated targets a chain is unlikely to cross between modes within 120 steps. |
| Where it can break | Mode weights. Each chain stays in the basin it falls into, so the estimated mode weights reflect the starting draw and the basin sizes, not the true weights. With 16 chains a mode can also be missed. |
| What the harness checks | No NaNs, finite `log_z_hat`, normalized weights, mode-weight TVD $< 0.85$ and SWD $< 5.0$ per target, at most 40,000 target calls, wall time $\le 10$ s. |
| Measured | Mode-weight TVD 0.156 held-in and 0.124 held-out. SWD 0.626 and 0.371, unstandardized. Wall time 0.60 s. |

## Good to know

- TVD is computed by assigning each draw to its nearest mode center and comparing the counts with the true weights. It depends on how the 16 chains happened to split between basins, so it can change with the seed.
- The TVD gate at 0.85 lets a sampler that misses most of the mass pass.
- The harness does not check `log_z_hat` beyond finiteness, and the baseline does not estimate it.
- The targets are Gaussian mixtures with 2 to 4 modes, centers 4.4 to 6 apart and component widths near 0.5. The references are exact.
- The method needs gradients of $\log p$.

## Files

- `fleming_viot.py`: the multi-chain sampler. This is the file the research loop edits.
- `harness.py`: the separated-mode targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
