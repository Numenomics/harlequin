# 100 · Conjecture-and-proof MCMC synthesis

An automated synthesizer that conjectures symmetric splitting programs in a measure-preserving DSL, verifies both volume preservation and momentum-flip reversibility, and runs the winning program inside a Metropolis-Hastings loop.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -2.61 held-in / -3.07 held-out, baseline -3.15 / -4.61 |
| Score | Worst-target min-ESS per 1000 gradient evaluations minus $0.5\times$ the mean SWD to reference draws, higher is better |

## The idea

A deterministic map $T$ on $(q, p)$ that preserves phase-space volume (or tracks its exact log-Jacobian) and satisfies momentum-flip involutive reversibility $T(R(T(q, p))) = R(q, p)$ with $R(q, p) = (q, -p)$ gives an exact Metropolis-Hastings proposal once $\log\lvert\det J_T\rvert$ enters the acceptance ratio. `dsl_runtime.py` defines these primitives: `LeapfrogKick`, `LeapfrogDrift`, `Shear`, `Scale`, `Reflect`, `CurvatureWarp`, and `MomentumRefresh`.

`synthesize_program` in `dsl_program.py` generates seven candidate symbolic ASTs for a given dimension: Blanes-Casas-Sanz-Serna (BCSS) 2-stage splitting, McLachlan 2-stage splitting, Omelyan 3-stage splitting, paired symplectic `Scale` around McLachlan, symmetric `Shear("pq")` around BCSS, partial-refresh GHMC around BCSS, and a non-reversible `CurvatureWarp` decoy. `verify_program_jacobians` in `dsl_runtime.py` checks every candidate against autodiff Jacobians (per primitive and composed) and tests exact momentum-flip reversibility $T(R(T(z_0))) = R(z_0)$ with $\log\lvert\det J_{\text{fwd}}\rvert + \log\lvert\det J_{\text{rev}}\rvert = 0$. The prover accepts the six reversible candidates and rejects the non-reversible `CurvatureWarp` decoy. `_score_proven_candidate` ranks the six proven ASTs on a synthetic stiff anharmonic oscillator with zero target data and selects `sheared_bcss`, a 7-primitive palindromic 2-stage splitting block (`Shear`, `Drift`, `Kick`, `Drift`, `Kick`, `Drift`, `Shear`).

## Tricks

- `sheared_bcss` uses the optimal 2-stage BCSS drift weight $a_1 = (3 - \sqrt{3})/6 \approx 0.211325$ flanked by symmetric `Shear("pq", s)` glides with $s = 0.015 / \sqrt d$. Each block performs two gradient kicks and three drifts, cutting Hamiltonian energy error relative to plain leapfrog at equal gradient cost.
- `verify_program_jacobians` checks both per-primitive and composed `jax.jacobian` log-determinants and tests $T(R(T(q_0, p_0))) = (q_0, -p_0)$ within $10^{-4}$ before any candidate can run.
- `run_dsl_program` initializes the first half of chains from $\mathcal N(0, I)$ and the second half from $\mathcal N(1.5, I)$ so `gate_t2_exact_start_invariance` compares chains started from distinct regions.
- Kicks clip gradients to $[-500, 500]$. The kick still depends only on $q$, so the map stays reversible and volume-preserving, and the MH accept/reject step corrects for the clipped force.
- Warmup adapts the step size over 120 iterations toward 65% acceptance starting from $0.45 / \sqrt d$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Any deterministic block that passes exact Jacobian tracking and momentum-flip involutive reversibility yields an MH kernel that leaves the target invariant. Full momentum refresh makes the chain converge to the posterior as chain length grows. |
| Where it can break | The synthesizer ranks candidates on a synthetic anharmonic oscillator, so a target with extreme local curvature can still mix slowly. Local HMC steps can fail to cross wide gaps between separated modes in `gmm_4mode_10d` or deep funnel necks within 250 post-warmup draws. |
| What the harness checks | `verify_program_jacobians` checks per-primitive and composed log-determinants plus momentum-flip reversibility within $10^{-4}$ on every target. `gate_t2_exact_start_invariance` compares chains 0 and 1 against displaced chains 2 and 3 (SWD $\le 8$ on funnels and `ill_cond_gaussian_100d`, $\le 4$ elsewhere; mean difference $\le 4.5\sqrt d$). Zero NaNs, at most 120,000 metered evaluations per target, wall time $\le 25$ s. |
| Measured | Held-in: worst-target min-ESS 0.938 per 1000 gradients (4.1x the honest baseline of 0.229), mean SWD 7.103. Held-out: worst-target min-ESS 2.180 per 1000 gradients (3.9x the honest baseline of 0.566), mean SWD 10.504. Wall time 16.38 s from 4 chains of 250 draws. |

## Good to know

- `CountedTarget` uses `custom_vmap`, so every 4-chain batched evaluation counts as 4 calls. Old `results.tsv` rows that relied on 4x batch undercounting or collapsed 1-step MALA are marked `discard`.
- The SWD metric is in raw coordinates. Two exact draw sets of `neals_funnel_10d` already differ by an SWD of about 7 to 15, so raw SWD dominates the composite score.
- The method requires gradients of $\log p$ and produces no estimate of $\log Z$.

## Files

- `dsl_program.py`: automated conjecture-and-proof synthesizer (`synthesize_program`, `build_program`, `run_chains`).
- `dsl_runtime.py`: DSL primitives, Jacobian and reversibility prover (`verify_program_jacobians`), and MH executor (`run_dsl_program`).
- `harness.py`: torture suite targets, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (superseded undercounted runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
