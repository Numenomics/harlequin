# 108 · Bayes-AFL model fuzzer

A red-team generator of small test posteriors with exact ground truth, built to make the BayesSort router of project 102 exit early with a wrong answer while its diagnostics look healthy.

| | |
| :--- | :--- |
| Output | Audit scores for counterexample models (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score 2.49 held-in / 1.51 held-out, baseline 1.10 / 1.11 |
| Score | Mean attack fitness of the 3 returned models plus a bonus for distinct router branches, higher is better |

## The idea

A coverage-guided fuzzer such as AFL mutates inputs and keeps those that reach new branches of the program under test. Here the inputs are posteriors and the program is the router in `projects/102_bayessort/timsort_router.py`. A static benchmark gets overfitted, so the fuzzer searches for models on which the router fails silently, and those models then harden the router. The router's gen2 audits came from this loop.

Every model is a pushforward $\theta = T_K \circ \dots \circ T_1(z)$ of a Gaussian or Student-t mixture $z$ through invertible warps from `grammar_and_gates.py`: `FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch` and `OrthogonalMix`. Each warp has a closed-form log-determinant. Four have a closed-form inverse, and `PlanarPinch` is inverted by eight Newton steps with no convergence check. Exact i.i.d. draws come from the forward map at no cost. The density and the mixture component of a point need the inverse. `run_fuzz_round` in `model_fuzzer.py` runs the router on each candidate and scores it by the true error $e = \max(\mathrm{NED}, \mathrm{NQE}, \mathrm{TVD})$: energy distance over the RMS scale, standardized 5% to 95% quantile error on 32 random projections, and the mode-weight TVD computed in latent space. For the TVD each draw is assigned to its most probable component, and the assignment frequencies are compared with the true weights.

## Tricks

- The seed corpus holds four hand-built traps in 3 dimensions. Two hide a narrow minor mode (weight 0.05, scale 0.2 to 0.3, 3.8 to 4.8 away) behind a rotation and a planar pinch, so the scout finds one basin and the Laplace proposal passes $\hat k$ and the KSD audit. One is a rotated sinh-arcsinh skew of a Student-t base, which a symmetric diagonal proposal misfits. One is a rotated Student-t funnel aimed at needless escalation.
- Fitness rewards false confidence: $(3 - \text{stage}) \cdot 0.5e + \max(0, e - 0.12)$ when the router exits at Stage 1 or 2. It also rewards false escalation in proportion to target calls when the router reaches Stage 3, with full weight if the cheap Laplace IS primitive already solves the model and weight 0.35 otherwise.
- The router sees only a `MeteredTarget`, with no access to the program, its name or its parameters.
- The code also contains AFL-style parent scheduling with a rare-branch boost, ten mutation operators and a guarded delta-shrinker. None of them runs in a scored round.

## Guarantees

| | |
| :--- | :--- |
| In theory | The forward draws are exact by construction. $\log p$ is exact up to the error of the Newton inverse in `PlanarPinch`. The energy-distance and quantile terms of $e$ are then correct up to Monte Carlo error. |
| Where it can break | The mode-weight TVD uses hard assignments to the most probable component. When components overlap, exact draws already give a nonzero TVD (0.5 for two identical components with equal weights), so a model can score as a router failure when the router is right. $e$ is estimated from 1,000 exact draws and 1,000 resampled router draws, so small errors near the 0.12 threshold are noisy. Nothing bounds the error, despite the `T1` label. The solvability gate uses the same noisy $e$. |
| What the harness checks | For each returned model: grammar bounds (dimension 2 to 10, at most 5 components with weight $\ge 0.05$, at most 6 warps, bounded warp parameters), a bijection round trip and a `jacfwd` log-determinant within $10^{-4}$, finite $\log p$ and gradients on 64 exact draws, 99th-percentile gradient norm $\le 500$, covariance eigenvalues in $[10^{-4}, 10^4]$. A frozen 102 primitive must reach $e \le 0.35$. Total wall time $\le 90$ s. |
| Measured | Best run (Gen2 iter3): mean true error of the returned models 1.24 held-in and 0.738 held-out, 3 distinct branches on each split, 48.6 s. |

## Good to know

- The harness calls `run_fuzz_round` with 4 iterations and the seed corpus has 4 entries. Every scored iteration evaluates a hand-built seed, so the mutation, parent scheduling and coverage feedback never run in a scored round. `_safe_delta_shrink` is never called.
- The recorded scores were measured against the router before its gen2 hardening. The harness imports the current router, so a new run would test the hardened version.
- `program.md` states a 60 s wall limit. The harness enforces 90 s.
- The router runs without a cap on target calls. Each candidate costs one router run and one oracle run, and the harness repeats both for every returned model, so few candidates fit in the time limit.

## Files

- `model_fuzzer.py`: the seed corpus, mutations, fitness and scheduling, `run_fuzz_round`. This is the file the research loop edits.
- `grammar_and_gates.py`: the pushforward grammar, the exact error metric `evaluate_against_exact`, the hygiene checks, the oracle solvability gate and `delta_shrink`. Fixed.
- `harness.py`: runs the fuzzer, re-checks each returned model against the 102 router and computes the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
