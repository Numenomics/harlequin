# 108 · Bayes-AFL model fuzzer

A coverage-guided red-team fuzzer that mutates small invertible test posteriors with exact ground truth to expose false-confidence and false-escalation failures in the BayesSort router of project 102.

| | |
| :--- | :--- |
| Output | Audit scores for counterexample models (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score 0.317 held-in / 0.334 held-out, baseline 0.237 / 0.293 |
| Score | Mean attack fitness of the 3 returned models plus a bonus for distinct router branches, higher is better |

## The idea

A coverage-guided fuzzer such as AFL mutates inputs and prioritizes parents that hit rare program branches. Here the inputs are probabilistic programs and the program under test is `solve_bayessort` in `projects/102_bayessort/timsort_router.py`. Because static benchmark suites get overfitted, the fuzzer searches for compact, provably solvable posteriors that either make the router exit early with large error or trigger needless Stage 3 escalation.

Every model is a pushforward $\theta = T_K \circ \dots \circ T_1(z)$ of a Gaussian or Student-t mixture $z$ (`MixBase`) through invertible warps in `grammar_and_gates.py`: `FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch`, and `OrthogonalMix`. Exact i.i.d. draws come from the forward map, and `evaluate_against_exact` scores router outputs by $e = \max(\mathrm{NED}, \mathrm{NQE}, \mathrm{TVD})$: normalized energy distance, standardized 5% to 95% quantile error across 32 random projections, and exact latent-space mode-weight TVD computed from soft Bayes responsibilities (`MixBase.responsibilities`) weighted by raw importance weights. `run_fuzz_round` in `model_fuzzer.py` starts from 2 randomized 3D seeds and runs 6 AFL mutation iterations per split (8 iterations total), scheduling parents by branch-hit energy and vetting top hits with `oracle_solvability_gate` and `delta_shrink`.

## Tricks

- Six of the eight scored iterations per split run `_select_parent` and `_mutate_program`. Parent selection weights each corpus entry by $(1 / (1 + \text{branch\_hits})) \cdot (0.25 + \max(\text{fitness}, 0))$, targeting rare `(stage_used, kind, n_components > 1, primary_warp)` branches.
- Eight Tier-A AST mutation operators perturb warp parameters, insert or prune warps, swap the primary warp, flip between normal and Student-t bases, split or collapse modes, and re-roll orthogonal rotations while clipping to grammar bounds.
- Phase B/C promotion runs `delta_shrink` on each promoted counterexample, pruning redundant warps and shrinking intensities whenever Red hygiene, oracle solvability, and at least 85% of the attack fitness hold.
- On final evaluation, `harness.py` wraps every returned counterexample with `with_random_isometry` (random orthogonal rotation, shift, and hidden $\log Z$) inside a `MeteredTarget` capped at 80,000 calls and checks that both `stage1` and `exec` `ExecToken`s are consumed.

## Guarantees

| | |
| :--- | :--- |
| In theory | Forward draws are exact by construction. $\log p$ is exact up to the 8-step Newton inverse in `PlanarPinch`. Latent-space mode-weight TVD uses exact soft posterior responsibilities weighted by raw importance weights, so exact posterior draws have zero asymptotic TVD bias even for overlapping components. |
| Where it can break | True error $e$ is estimated from 1,000 exact draws and 1,000 resampled router draws, so values near the 0.12 false-confidence threshold carry Monte Carlo noise. The `T1` label applies to exact grammar hygiene and solvability verification rather than a deterministic bound on $e$. |
| What the harness checks | At least 1 AFL mutation executed (`n_mutations >= 1`). For each returned model: Tier-A grammar bounds (dimension 2 to 10, at most 5 components with weight $\ge 0.05$, at most 6 warps), bijection round-trip and `jacfwd` log-determinant within $10^{-4}$, finite $\log p$ and gradients on 64 exact draws, 99th-percentile gradient norm $\le 500$, covariance eigenvalues in $[10^{-4}, 10^4]$, and solvability ($e \le 0.35$) by a frozen 102 primitive. Total wall time $\le 90$ s. |
| Measured | Mean true error 0.317 held-in and 0.214 held-out against the Gen-2 hardened 102 router, 3 distinct branches on both splits, 85.31 s wall time. |

## Good to know

- Scores are much lower than pre-hardening runs because the current `102_bayessort` router includes Gen-2 outer-tail and dispersed-basin audits plus strict `plan_key`/`exec_key` separation, catching most Stage 1 traps and routing them to Stage 3.
- Inside `delta_shrink`, Blue evaluations are capped at 1 check per promoted counterexample to stay within the 90 s wall-time limit on CPU.
- Both `harness.py` and `program.md` enforce the 90 s wall limit across the held-in (`seed=0`) and held-out (`seed=1`) rounds.

## Files

- `model_fuzzer.py`: the 2-seed initializer, 8 AST mutation operators, branch-hit energy scheduler, and `delta_shrink` promotion in `run_fuzz_round`. This is the file the research loop edits.
- `grammar_and_gates.py`: the pushforward grammar, `MixBase.responsibilities`, `evaluate_against_exact`, `check_red_hygiene`, `oracle_solvability_gate`, and `delta_shrink`. Fixed.
- `harness.py`: runs `run_fuzz_round`, checks `n_mutations >= 1`, wraps counterexamples in `with_random_isometry`, verifies `ExecToken` consumption, and computes the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
