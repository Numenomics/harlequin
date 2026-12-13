# Project 144: Enzymatic Induced-Fit & Allosteric Transition-State Catalysis (`enzyme_catalysis_sampler.py`)

## Objective
Maximize `ess_per_1k_evals - 2.0 * swd - 3.0 * mode_tvd` on shape-mismatched multimodal posteriors (orthogonal $9:1$ cigars paired with non-Gaussian curved banana wells separated by $>22$-nat energy barriers) under `<= 40,000` evaluations (`T2`, MCMC Stream).

## Files
- **Mutable**: `enzyme_catalysis_sampler.py` (`run_enzyme_catalysis_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_per_1k_evals - 2.0 * swd - 3.0 * mode_tvd`
- **Hard Gate**: `(C >= 6, N, D)` chains, zero NaNs, `<= 40,000` evaluations, `gate_asymptotic_exact` (`max_swd = 4.5`, `max_moment_err = 4.5`), `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-chain standard HMC (chains trap permanently inside whichever well they fall into, yielding high between-chain $\hat{R}$, collapsed split-ESS, and skewed mode allocations; naive translation mode-jumps reject $>95\%$ due to orthogonal $9:1$ shape mismatch).
- **Ideas**: Mimic biological enzymes: discover ground-state conformations $\{\mu_k, L_k\}$ and inter-well transition-state saddles during frozen warmup; run coupled **Apo** (free solution, exact $\log p(\theta)$) and **Holo** (enzyme-bound transition-state bridge lowering $\Delta G^\ddagger$) chains with reversible allosteric binding/unbinding swaps plus Jacobian-corrected **Induced-Fit Conformational Isomerization** ($\theta' = \mu_k + L_k H_u L_j^{-1}(\theta - \mu_j)$), emitting strictly the exact Apo ensemble.
