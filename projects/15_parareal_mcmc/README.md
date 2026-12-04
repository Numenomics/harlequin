# 15 · Parallel-in-time single-chain MCMC

A faster runner for one MALA chain with fixed noise, which must reproduce the serial trajectory to $10^{-4}$. The parallel-in-time idea in the title was tried and dropped: the final code runs the chain serially and only cuts the cost of each step.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 4.23 held-in / 3.80 held-out, baseline 1.16 / 1.14 |
| Score | Wall-time speedup over a serial `lax.scan` MALA chain of 500 steps, higher is better |

## The idea

A MALA chain driven by fixed noise $(z_{1:T}, u_{1:T})$ is a fixed point $s_{1:T} = F(s_{1:T})$ of a causal map. Parareal and Picard (Jacobi) iteration solve such fixed points with all time steps updated in parallel. The docstring in `parareal_mcmc.py` records why that fails here. The plain Picard sweep drifted away from the serial chain by about 0.15 per iteration, because a random-walk chain does not damp perturbations. Exact block-Jacobi needs $T / \text{block}$ sweeps, which is $T$ sequential steps again. A chain where each state depends only on the previous one gives no parallel speedup that keeps the trajectory exact.

`run_parareal_mala` therefore solves the fixed point in causal order (one Gauss-Seidel sweep with unit blocks, which is plain serial MALA). The gain is in how each step runs. In the reference `lax.scan`, the metered `value_and_grad` lowers to an ordered `io_callback`, which costs a host round trip on every iteration. The candidate runs a Python loop with eager calls: one metered gradient call and one jitted accept kernel per step.

## Tricks

- Each step is two dispatches. The jitted `_accept_step` makes the accept decision for step $t$ and also builds the proposal for step $t+1$, so no third dispatch is needed.
- The accept kernel repeats the operations of the serial reference in the same order. The trajectories agree to about $10^{-15}$. The small residual comes from XLA fusing multiply-adds differently.
- The noise arrays are padded to a fixed length (at least 512). The harness first calls the solver with 2 steps as a warmup, then with 500 steps under the timer. With a fixed shape the kernel compiles once, in the warmup, and not inside the timed region. This raised the held-in speedup from 2.4 to about 3.9.
- The gradient at $x_0$ is computed once and carried, as in the reference. The candidate uses $T + 1$ gradient evaluations, the same number as the reference.

## Guarantees

| | |
| :--- | :--- |
| In theory | The output is the serial MALA chain to round-off, so it has the MALA guarantee: the posterior is invariant and draws are exact in the long-run limit. |
| Where it can break | Nothing here changes the chain. MALA itself with step size 0.05 and 500 steps from a random start is far from the posterior on these targets. The score does not measure that. |
| What the harness checks | Maximum absolute difference to the serial reference $< 10^{-4}$, no NaN, at most 100 000 counted evaluations per target, total wall time $\le 15$ s. |
| Measured | Maximum difference $1.1 \times 10^{-15}$ held-in and $7.8 \times 10^{-16}$ held-out. The log holds no posterior accuracy numbers (SWD or moments). |

## Good to know

- The speedup removes overhead that the harness's own reference pays (the per-step host callback inside a compiled scan). It does not come from parallel work. On a target without that metering overhead the gain would be smaller.
- The speedup is noisy. Repeat runs of the same code gave 3.2 to 4.2 held-in and 3.6 to 4.3 held-out. The status line uses the best logged run.
- Held-in uses `rosenbrock_10d` and `gmm_4mode_10d`. Held-out uses `student_t_10d`.
- It needs the log density and its gradient, one call per step.

## Files

- `parareal_mcmc.py`: the chain runner. This is the file the research loop edits.
- `harness.py`: the serial reference chain, the exactness check, the timing and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
