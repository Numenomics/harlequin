# Research Program: 20_mixed_precision_mcmc

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/20_mixed_precision_mcmc/`.

## Objective
Design a mixed-precision Hamiltonian Monte Carlo (HMC) sampler that achieves maximum Effective Sample Size per unit of FP64-equivalent gradient cost while preserving exact `float64` target invariance.

## Files & Rules
- **Mutable file**: `quantized_hmc.py` (implement `run_chain(target_bundle, rng_key, n_warmup, n_samples)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Cost Model (Immutable, enforced by `MixedPrecisionTarget`)**:
  - `target_bundle.target_fp64`: exact `float64` (`cost = 1.0` per call)
  - `target_bundle.target_bf16`: `bfloat16`-quantized (`cost = 0.25` per call)
  - `target_bundle.target_fp8`: simulated FP8 E4M3-quantized (`cost = 0.125` per call)
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{min\_ess}}{\text{fp64\_equiv\_cost}}\right) \times 1000$$
  evaluated separately on `held_in` (`rosenbrock_10d`, `ill_cond_gaussian_100d`, `eight_schools`) and `held_out` (`student_t_10d`, `hier_logistic`).
- **Hard Gates**:
  - Exact `float64` target invariance against `shared/cache/targets/<name>.npz`: standardized `SWD <= 2.0` and `mean_err_sigma <= 0.45`.
  - No NaNs/Infs; output shape `(n_samples, dim)`.
  - `fp64_equiv_cost <= 150,000` per target; total wall-clock time `<= 45.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never wrap `CountedTarget` calls in `jax.vmap` or bypass `target_bundle`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `quantized_hmc.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `quantized_hmc.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- quantized_hmc.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Low-Precision Inner Leapfrog + Exact FP64 MH Endpoint**: Run the `L` leapfrog steps using `target_bf16` (4x cheaper) or `target_fp8` (8x cheaper), then evaluate the endpoint `target_fp64.value_and_grad(q_prop)` for the exact Metropolis-Hastings accept/reject step! Because MH only depends on the proposal symmetry and endpoint energy, exact target invariance is preserved even if the inner integrator is quantized.
2. **Delayed-Acceptance / Two-Stage MH**: Use `target_fp8` or `target_bf16` for a cheap pre-filter MH check, and only invoke `target_fp64` when the low-precision proposal passes the first stage.
3. **Preconditioned / Scaled Coordinates for Low Precision**: `bfloat16` and `FP8 E4M3` have limited dynamic range and mantissa precision. Whitening / scaling coordinates by the warmup diagonal mass matrix (`q = scale * z`) before passing to `target_bf16` / `target_fp8` keeps gradients well-scaled and prevents underflow/overflow.
4. **Kahan / Compensated Momentum & Position Updates**: Accumulate leapfrog increments in `float64` with `bf16`/`fp8` gradient evaluations, or add small-magnitude stochastic rounding to reduce quantization bias in long trajectories.
