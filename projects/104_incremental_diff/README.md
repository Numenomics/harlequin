# 104 · Incremental hot-reload inference

Inference across a session of model edits that reuses the previous posterior's particles: importance reweighting when the edit is small, a short HMC bridge when it is not, and a conditional start for new parameters.

| | |
| :--- | :--- |
| Output | Weighted particles per edit (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -1.54 held-in / -1.66 held-out, baseline -14.8 / -10.1 |
| Score | Minus the session cost, wall seconds plus $0.5 \times$ target calls$/1000$ over all edits, higher is better |

## The idea

An incremental compiler such as Bazel or rustc's Salsa rebuilds only what an edit invalidated. In a modelling session the analogue is that the posterior after a prior swap, a noise change or the removal of outliers is often close to the previous one, so restarting a sampler from scratch wastes the work already done.

`run_session` in `incremental_diff.py` keeps 240 particles and their log densities. On the first model it runs 28 HMC transitions from $\mathcal N(0, 0.5^2 I)$. On a same-dimension edit it computes the log weight $\log p_t - \log p_{t-1}$ for every cached particle. If Pareto $\hat k < 0.7$ and the IS ESS is at least 20% of the particles, it returns the old particles with these weights. Otherwise it resamples by the weights and runs 8 HMC transitions on $p_t$, which is a one-step SMC bridge. On a dimension lift it keeps the old coordinates, draws the new ones from $\mathcal N(0, 1.5^2)$ and runs 12 HMC transitions with a larger inverse mass on the new coordinates.

## Tricks

- One compiled kernel serves the whole session. `lax.switch` selects the edit's target and `lax.cond` inside a fixed-length `lax.scan` selects the number of active transitions. The reweighting sweep is the same kernel with zero transitions. This cut the session wall time from 11.6 s in iter5 to 5.1 s in iter6.
- The kernel pads every target to the largest dimension in the session, with zero gradients on unused coordinates, so all edits share one shape.
- Each HMC transition uses 4 leapfrog steps with a fixed step size of 0.08 and a Metropolis correction, vectorized over the 240 particles.

## Guarantees

| | |
| :--- | :--- |
| In theory | Importance reweighting from the exact $p_{t-1}$ to $p_t$ is consistent when $p_t \ll p_{t-1}$ and the weights have finite variance. Resample-and-move with an MH kernel that leaves $p_t$ invariant converges to $p_t$ as the number of transitions grows. |
| Where it can break | Each particle is the last state of a short chain (8 to 28 transitions), so the output carries the bias of a chain that has not converged. A reweighting step keeps the particles and stores $\log p_t$ as their cached density, but the code drops their weights. A second same-dimension edit then weights against $p_{t-1}$ although the particles still follow $p_{t-2}$, which is a stale-posterior bias. New coordinates after a lift are never reweighted. |
| What the harness checks | For every edit, SWD $\le 1.0$ and $\lVert \bar\theta - \bar\theta_{\mathrm{ref}} \rVert / \sqrt d \le 0.6$ against 2,000 reference draws. Normalized finite weights, no NaNs, at least 100 draws, at most 50,000 target calls per edit, total wall time $\le 25$ s. |
| Measured | Worst-edit SWD 0.266 held-in and 0.279 held-out. 265 and 197 counted target calls over the two sessions. Session wall time 5.1 s. |

## Good to know

- `CountedTarget` records one call per vectorized batch, so one HMC leapfrog step over all 240 particles counts as one call. The 265 counted calls stand for about 240 times as many density evaluations.
- With so few counted calls, wall time is most of the score. Compile time is part of it.
- The log does not record which strategy each edit used, so it does not show whether the chained-reweighting case occurred in the best run.
- The held-in session is a Bayesian linear regression with 6 edits, including a Student-t prior swap and a lift from 6 to 8 coefficients. The held-out session is a hierarchical regression with 4 edits: a switch to a Student-t likelihood, the removal of two outliers and a lift from 8 to 10 parameters.
- The method needs gradients of $\log p$ and sees the edit only through the new target. It does not use the edit type or a graph diff.

## Files

- `incremental_diff.py`: the session solver, `run_session`. This is the file the research loop edits.
- `sessions.py`: the two edit sessions and their targets. Fixed.
- `ref_sessions.npz`: 2,000 reference draws for each of the 10 edits, keyed by edit name. Fixed.
- `harness.py`: the per-edit gates and the session score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
