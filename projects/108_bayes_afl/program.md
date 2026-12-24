# 108: Bayes-AFL (Co-Evolutionary Model Fuzzer)

You are researching **Bayes-AFL**, an AFL-style coverage-guided Red-team fuzzer that synthesizes valid, solvable, delta-shrunk counterexample targets against frozen `#102` BayesSort (`projects/102_bayessort/timsort_router.py`).

## Setup
- **Representation**: Certified Audit / Pushforward AST (`harness_certified_audit.py` / `T1`)
- **Mutable file**: `model_fuzzer.py`
- **Immutable files**: `harness.py`, `grammar_and_gates.py`, `projects/102_bayessort/*`, `shared/*`
- **Grammar**: Tier-A invertible pushforward diffeomorphisms (`MixBase` normal/student_t + `FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch`, `OrthogonalMix`) with exact `forward`, `inverse`, `log_prob`, and `sample_exact`.
- **Anti-gaming gates**:
  - `check_red_hygiene`: grammar bounds, bijection round-trip & `jacfwd` Jacobian check, 100% finite logp/grad, 99th-pct grad norm cap, non-degenerate covariance.
  - `oracle_solvability_gate`: proves at least one frozen `#102` primitive solves the fuzzed model cleanly.
  - `delta_shrink`: prunes redundant warps and shrinks warp intensities toward identity.

## Metric & Gates
- **Primary Metric** (higher is better): Mean dual-mode attack fitness (False-Confidence + False-Escalation) + branch coverage diversity bonus across `top_k=3` counterexamples.
- **Gate**: All returned counterexamples on both held-in (`seed=0`) and held-out (`seed=1`) rounds must pass Red hygiene, Oracle Solvability, zero NaNs, active AFL mutations (`n_mutations >= 1`), and wall-clock `<= 90.0s`.
- **Baseline**: AFL-style coverage-guided fuzzer (`run_fuzz_round`) over 4 seed programs with random structural/parameter mutations.
