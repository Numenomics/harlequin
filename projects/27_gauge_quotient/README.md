# 27 · Gauge-fixed / quotient-space sampling

An HMC sampler for targets with continuous gauge symmetries that finds the gauge directions from the Jacobian of the invariant observable, then either samples the quotient directly or damps motion along the orbit with a mass matrix.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 267 held-in / 111 held-out, baseline 39.3 / 81.4 |
| Score | Minimum ESS of the invariant observable per 1000 gradient evaluations, minus $0.5 \times$ SWD, higher is better |

## The idea

In a bilinear model $y \approx u \odot v$ or a factorization $Y \approx W W^\top$ the likelihood is flat along gauge orbits ($u_i \to c u_i$, $v_i \to v_i / c$, or $W \to W R$ with $R$ orthogonal). Ambient HMC wastes moves along those orbits, and only the invariant observable ($u \odot v$ or the upper triangle of $W W^\top$) is identified.

`run_gauge_sampler` in `gauge_fixer.py` takes a finite-difference Jacobian of the invariant observable at one random probe point and reads the gauge directions off its null space. If the null space has more than $\max(1, d/4)$ dimensions it treats the gauge as a set of scalings and runs HMC on the quotient coordinates $z_i = u_i v_i$. Otherwise it treats it as a single rotation and runs ambient HMC with a mass matrix $M = I + 0.1\, g g^\top$, where $g$ is the detected null direction. In the harness the bilinear target ($d = 10$, 5 null directions) takes the first branch and the $4 \times 2$ matrix target ($d = 8$, 1 null direction) takes the second.

## Tricks

- Exact quotient density for the scaling gauge. With $u_i, v_i \sim N(0, s_0^2)$ the prior pushforward of $z_i = u_i v_i$ is proportional to $K_0(\lvert z_i \rvert / s_0^2)$. The code evaluates the target on a slice point ($u_i = \mathrm{sign}(z_i)\sqrt{\lvert z_i \rvert}$, $v_i = \sqrt{\lvert z_i \rvert}$), adds back $\lvert z_i \rvert / s_0^2$ to cancel the prior on the slice, and adds $\log K_0$. This is the Faddeev-Popov volume of the orbit. The gradient is the chain rule through the slice plus the Bessel term $-K_1/K_0$.
- Gradients on the quotient reuse the target's own `log_prob_and_grad` at the slice point, so the quotient chain needs no extra model code.
- A fixed positive-definite mass matrix keeps the HMC target unchanged, so stiffening the gauge direction does not bias the rotation branch.
- Step size and leapfrog count are drawn at random each iteration ($\epsilon \in [0.22, 0.28]$, $L \in \{2, 3\}$ on the quotient, $\epsilon \in [0.07, 0.095]$, $L \in \{3, 4\}$ in the rotation branch). This avoids resonant trajectory lengths.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both branches are HMC with a Metropolis correction on a fixed target and fixed mass, so the invariant observable is exact in the limit of long chains. The quotient branch targets the exact marginal of $u \odot v$. |
| Where it can break | The branch choice and the gauge direction come from one probe point. In the rotation branch $g$ is the orbit direction at that point only, and the orbit direction changes with $W$, so the gain may vanish elsewhere (the chain stays exact). The quotient branch assumes each invariant is a product of two coordinates with an isotropic Gaussian prior of width `sigma_0`. A different model would get a wrong Faddeev-Popov term and a biased chain. |
| What the harness checks | No NaNs. At most 40,000 evaluations per target. SWD $\le 1.5$ and moment error (mean and standard deviation) $\le 1.5$ on the invariant observable against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | Invariant ESS per 1000 evaluations 267 held-in and 111 held-out. SWD 0.022 held-in and 0.017 held-out. |

## Good to know

- On the quotient branch the ambient output is a fixed slice representative, not a draw of $(u, v)$. Only the invariant observable is a posterior sample. The harness scores only the invariant.
- SWD and moment error are in raw units of the observable. Gates of 1.5 are loose, and the baseline already passed them with SWD 0.024 and 0.019.
- The reference draws are approximate: per-coordinate sampling-importance-resampling from 8000 prior draws for the bilinear target, and a short HMC run (8 chains, 250 kept steps) for the matrix target.
- The held-out gain (111 against 81) is much smaller than the held-in gain, because the rotation branch keeps ambient HMC.
- The method needs gradients of $\log p$ and a callable invariant observable. The Jacobian probe calls only the observable and does not count against the budget.

## Files

- `gauge_fixer.py`: the gauge detection and both samplers (`run_gauge_sampler`). This is the file the research loop edits.
- `harness.py`: the two targets, the reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
