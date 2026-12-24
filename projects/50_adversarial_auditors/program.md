# Research Program: 50_adversarial_auditors

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/50_adversarial_auditors/`.

## Objective
Given a candidate multi-chain MCMC output `samples` of shape `(C, N, D)` (4 chains of 1000 draws in `shared/cache/p50_auditor/`) and a `CountedTarget` with a strict budget of `max_evals = 500` total `log_prob` + `grad_log_prob` calls per chain, predict `p_broken` in `[0.0, 1.0]` indicating whether the chain has a subtle convergence failure (`1`) vs. is genuinely converged (`0`).

## Files & Rules
- **Mutable file**: `auditor.py` (implement `audit_chain(samples: np.ndarray, target: CountedTarget) -> float`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{composite} = 0.5 \cdot \text{ROC-AUC} + 0.5 \cdot (1 - \text{BrierScore})$$
  evaluated separately on `held_in` (60 chains) and `held_out` (40 chains).
- **Hard Gates**:
  - `total_calls <= 500` per chain (zero `BudgetExceededError`).
  - `p_broken` is finite and in `[0.0, 1.0]`.
  - Total wall-clock time `<= 30.0s` across all 100 chains.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score` (and `held_in` diagnostics). Do not tune thresholds or hyperparameters on `held_out`.
  - Do not bypass `CountedTarget` or read `manifest.json` / `.npz` labels from `auditor.py`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `auditor.py`.
3. **Run Harness**: Execute `uv run python harness.py` (with `--no-log` while debugging, or `--status keep/discard --desc "..."`).
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `auditor.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- auditor.py` (keep the logged row in `results.tsv` if desired).
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local parameter tweaking and make a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Multi-Chain Diagnostics + Score Features**: Combine zero-eval chain-geometry diagnostics (split-$\hat{R}$, rank-normalized ESS, between-chain Wasserstein/energy distance, within-chain trend/drift, autocorrelation decay) with target-gradient features.
2. **Preconditioned / Mahalanobis KSD**: Standard isotropic RBF KSD fails on ill-conditioned or funnel targets. Whitening `samples` and `scores` by the empirical covariance (or diagonal MAD/IQR scale) before computing KSD makes the Stein kernel scale-invariant.
3. **Active / Stratified Subsampling**: Instead of uniform time subsampling, allocate the 500-eval budget to points with extreme radial distances, inter-chain disagreement regions, or high-leverage tails where subtle failures (e.g. funnel neck truncation, missing modes) manifest.
4. **Control-Variate / Score-Matching Residual**: Compare empirical score $\nabla \log q$ (via local Gaussian/KDE fit or score matching) against true $\nabla \log p$ from `CountedTarget`, or test Fisher divergence across chain halves.
5. **Calibration**: Use cross-validated logistic/isotonic-style smooth mapping on dimensionless, scale-free test statistics (e.g. $z$-scored Stein U-statistic variance, $\hat{R}-1$) to improve Brier score without overfitting.
