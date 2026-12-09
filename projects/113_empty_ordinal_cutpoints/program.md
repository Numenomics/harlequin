# 113: Integrate and Reconstruct Ordered Cutpoints Across Empty Ordinal Categories (Proposal A3)

You are researching **exact prefix-integral marginalization of an entire ordered cutpoint block** in an Albert–Chib cumulative ordinal model, and **exact backward conditional restoration** of the cutpoints, with emphasis on consecutive empty categories that share a common feasible gap.

## Setup

- **Issue**: Numenomics/harlequin #11 (A3, Astra–Fable–Neon Council).
- **Track**: Cumulative-link / ordinal latent-variable inference.
- **Representation**: `functional` (exact block integral + conditional CDFs) composing into `mcmc_stream` (i.i.d. block draws).
- **Exactness tier**: `T0` for the conditional integral and backward draws; `T2` for the block sweep as an exact Gibbs update conditional on utilities.
- **Mutable file**: `empty_ordinal_cutpoints.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites (synthetic)**:
  - Empty-gap: 5 cutpoints, two occupied windows `[0.05,0.12]`, `[0.18,0.25]` followed by three empty categories sharing `[0.30,0.85]`.
  - All-occupied: 5 disjoint windows, included so that the case where scalar draws can win is reported honestly.

## Method

1. **Feasible windows**: $L_j=\max\{v_i:y_i\le j\}$, $U_j=\min\{v_i:y_i>j\}$; intersect with an anchored support $[0,1]$ for identifiability.
2. **Prefix recursion**: $H_0(t)=1$, $H_j(t)=\int_{-\infty}^t w_j(s)H_{j-1}(s)\,ds$, with $w_j=b_j\mathbf{1}_{[L_j,U_j]}$ represented as a Bernstein polynomial on the shared breakpoint grid. $H_m(+\infty)$ is the exact block mass.
3. **Conditional CDF**: $P(c_j\le s\mid c_j<c_{j+1})=H_j(s)/H_j(c_{j+1})$ — the same $H_j$ gives CDFs for free.
4. **Backward restoration**: sample $c_m,\dots,c_1$ by inverting $H_j$ on the polynomial piece containing the quantile, capped by the realised successor. No MH step, no burn-in.
5. **Baseline**: independent-window product mass $\prod_j(U_j-L_j)$ (ignores ordering) plus scalar truncated-Gibbs sweeps of one cutpoint at a time.

## Metric & Gates

- **Score** (higher is better): $-\text{rel.err}_{\text{block mass}} - \text{KS}_{\text{sampler}}$; reported in the catalog's `held_in_score` / `held_out_score` columns.
- **Checks**:
  - Analytic ordered volume $1/m!$ for equal windows ($m=2,3,4,6$).
  - Exact-arithmetic `Fraction` prefix recursion on rational windows.
  - Independent dense midpoint quadrature on a breakpoint-aligned grid for block mass (including degree 0–3 Bernstein sweep) and threshold CDFs.
  - Rare-gap marginal probability $P(c_3\in[0.40,0.45])$ by the reverse tail recursion vs 4,000 backward draws.
  - Sampler ordering/support, KS against exact conditional CDFs, `shared.gates` T0/T2/T3 gates.
  - Baseline comparison: product-estimator error and min-ess of backward draws vs scalar Gibbs, in both empty-gap and all-occupied regimes.
  - Negative control: dependent gap prior $\exp(-\lambda(c_2-c_1))$ breaks the product recursion.
  - Budget $\le 4{,}000{,}000$ work units, wall $\le 240$ s, timeout 600 s.
- **Compute**: run the harness on a fresh Google Colab VM via `colab_harness.py`; this workstation is under load.

## Research Directions

- Replace the uniform-window product baseline inside a collapsed MH step on utilities, turning the exact block sweep into a full ordinal posterior update.
- Extend the local basis beyond Bernstein degree 3 (Legendre / validated quadrature) and test cancellation at large $m$ in higher precision.
- Derive a dependent-gap integrator (e.g. a 2D Markov recursion over consecutive gaps) and compare it with the product-prior operator on the same empty-category sweep.
