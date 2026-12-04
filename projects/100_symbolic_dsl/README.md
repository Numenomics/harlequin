# 100 · Conjecture-and-proof MCMC synthesis

MCMC kernels written as programs in a small DSL of measure-preserving primitives, with an automatic Jacobian check and a Metropolis-Hastings correction. The current program is one leapfrog step, which makes it MALA.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 1.96 held-in / 8.88 held-out, baseline -2.37 / -2.46 |
| Score | Worst-target min-ESS per 1000 gradient evaluations minus $0.5\times$ the mean SWD to reference draws, higher is better |

## The idea

A deterministic map $F$ on $(q, p)$ that is volume-preserving, or has a known log-Jacobian, and that is reversible under a momentum flip gives an exact MH proposal once you add $\log\lvert\det J_F\rvert$ to the acceptance ratio. This is the involutive MCMC framework. `dsl_runtime.py` offers such maps as primitives: `LeapfrogKick`, `LeapfrogDrift`, `Shear`, `Scale`, `Reflect`, `CurvatureWarp`, plus `MomentumRefresh` for partial momentum refresh as in generalized HMC. A program is a list of primitives. The runtime repeats the deterministic block $L$ times, then accepts or rejects. On rejection it flips the momentum.

The "conjecture" is the program the research loop writes in `dsl_program.py`. The "proof" is `verify_program_jacobians`, which compares each primitive's declared log-determinant with one computed by `jax.jacobian` at a random point. No search runs inside the code. The loop edits the program by hand. The current program is `Drift(1/2), Kick(1), Drift(1/2)` with $L = 1$ and full momentum refresh, which is MALA written as one-step HMC.

## Tricks

- Short trajectories score best. The program docstring reports that ESS barely changed for $L$ from 1 to 8 while gradient cost grew linearly, so $L = 1$ maximizes ESS per gradient.
- The runtime adapts the step size during 120 warmup iterations toward 65% acceptance, starting from $0.12/\sqrt d$.
- Kicks clip the gradient to $[-500, 500]$. The kick still depends on $q$ only, so the map stays reversible and volume-preserving, and the MH step corrects for the clipped force.
- The docstring says that partial refresh, `Shear`, amplified drifts and `CurvatureWarp` were tried and removed. `CurvatureWarp` is not an involution, so the runtime's acceptance rule would be wrong for it.

## Guarantees

| | |
| :--- | :--- |
| In theory | MH with a reversible, volume-preserving proposal and full momentum refresh leaves the target invariant. The chains converge to the posterior as their length grows. |
| Where it can break | The Jacobian check tests the volume term only. It does not test reversibility, so a program built from non-involutive primitives passes it and samples the wrong distribution. MALA is local. It mixes slowly in a funnel neck and does not cross between separated modes. |
| What the harness checks | Declared and autodiff log-determinants agree within $10^{-4}$. Chains 0 and 1 against chains 2 and 3: SWD $\le 8$ on funnels and the ill-conditioned Gaussian, $\le 4$ elsewhere, and mean difference $\le 4.5\sqrt d$. No NaNs, at most 120,000 target calls per target, total wall time $\le 25$ s. |
| Measured | Held-in: worst-target min-ESS 5.51 per 1000 gradients, mean SWD 7.11. Held-out: 14.2 per 1000 gradients, mean SWD 10.7. From 4 chains of 250 draws. |

## Good to know

- The program docstring reports 741 gradient evaluations per target. That equals $1 + 370 \times 2$, one count per batched call over all 4 chains, so per-chain cost is 4 times what the score divides by.
- The SWD is in raw units. It is not standardized by the posterior scale, so the funnel targets dominate it. The docstring states that two exact draw sets of `neals_funnel_10d` already differ by an SWD of about 7 to 15.
- For this program the Jacobian gate cannot fail, since kicks and drifts have log-determinant 0 by construction.
- All chains start from $\mathcal N(0, I)$. The start-invariance gate compares chain pairs from the same initial distribution with loose thresholds.
- The method needs gradients of $\log p$ and gives no estimate of $\log Z$.

## Files

- `dsl_program.py`: the synthesized program, `build_program` and `run_chains`. This is the file the research loop edits.
- `dsl_runtime.py`: the DSL primitives, the Jacobian verifier and the MH executor. Fixed.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
