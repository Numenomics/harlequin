# 21 · Implicit manifold and hard-boundary billiards

Constrained HMC on an implicit surface $c(\theta) = 0$ that also has a hard wall $g(\theta) \ge 0$. It uses RATTLE steps with elastic reflections at the wall.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 85.9 held-in / 71.2 held-out, baseline 11.9 / 8.24 |
| Score | Minimum ESS per 1000 density and gradient calls, minus $0.5 \times$ SWD, higher is better |

## The idea

HMC on a manifold defined by an equation needs a constrained integrator. RATTLE (with its position half, SHAKE) adds a Lagrange multiplier force along $\nabla c$ so positions stay on $c = 0$ and momenta stay in the tangent space. It is symplectic and reversible on the manifold when the nonlinear solve finds the right root. A hard inequality $g \ge 0$ on top of that turns HMC into a billiard: the trajectory must bounce off the wall, and the bounce has to be reversible too.

`run_manifold_hmc` in `manifold_sampler.py` runs RATTLE with event-driven position updates. When a position update would leave $g \ge 0$, it finds the time of impact, reflects the momentum about the wall normal within the tangent space ($p \to p - 2(p \cdot n)n$), and integrates the rest of the step. A Metropolis test on $H = -\log p + \lvert p \rvert^2 / 2$ corrects the integration error. The three targets are a 5-sphere with a cap cut off, a torus cut by a plane, and a 4-d ellipsoid cut by a plane, each with a simple tilt in the log density.

## Tricks

- The SHAKE solve uses a fixed correction direction $d = \nabla c(q_{\text{start}})$ and Newton iteration on one scalar multiplier, to a tolerance of $10^{-13}$. The fixed direction is what makes the RATTLE position map reversible.
- The time of impact comes from 45 bisection steps on the constrained trajectory. The hit point is snapped onto the rim $\{c = 0, g = 0\}$ by alternating projections. Up to 8 impacts per step are handled. More than that, or a solve that fails, rejects the whole proposal.
- A state that sits on the wall with momentum pointing out is reflected at zero time. This handles corners and starts on the boundary.
- The gradient at the end of each step is reused for the next half kick and is kept on acceptance. Each RATTLE step costs one gradient call, and each proposal costs one extra `log_prob` call. Constraint calls are free in the harness.
- The number of RATTLE steps per proposal is drawn uniformly from 3 to 7 (step size 0.22). This breaks periodic orbits on these compact surfaces and keeps stationarity.

## Guarantees

| | |
| :--- | :--- |
| In theory | RATTLE with exact solves and exact elastic reflections is reversible and volume preserving on the manifold. With the Metropolis test, the chain leaves $p$ restricted to $\{c = 0, g \ge 0\}$ invariant. |
| Where it can break | The code has no reversibility check on the Newton solve, so a solve that converges to another root breaks detailed balance without notice. The snap to the rim and the inward nudge in `_ensure_inside` move states by up to $10^{-6}$. They are not part of a reversible map. Both effects are expected to be small here. |
| What the harness checks | $\lvert c \rvert < 10^{-6}$ and $g \ge -10^{-6}$ for every draw, no NaN, SWD $\le 1.5$ per target, at most 120 000 counted calls per target, wall time $\le 15$ s. |
| Measured | SWD 0.047 held-in and 0.030 held-out against 2000 importance-resampled reference draws. 4 chains of 580 kept draws per target. |

## Good to know

- The targets are low dimensional (3 to 5) and compact, with mild densities. The SWD gate of 1.5 in raw units is loose on surfaces of radius 1 to 2.
- The SWD rose from 0.033 to 0.047 held-in when trajectory lengths were randomized, while the ESS rate improved. The score weights SWD by only 0.5, so the change counted as a gain.
- It needs $\nabla \log p$, $c$, $\nabla c$, $g$ and $\nabla g$. Only $\log p$ and $\nabla \log p$ count against the budget.
- The sampler is local. One scalar equality and one scalar inequality are supported. The projection helpers assume a single constraint.

## Files

- `manifold_sampler.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the three constrained targets, their reference draws, the call counter, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
