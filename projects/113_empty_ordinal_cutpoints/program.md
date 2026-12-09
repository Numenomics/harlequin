# 113: Integrate and Reconstruct Ordered Cutpoints Across Empty Ordinal Categories

You are researching **exact prefix-integral marginalization of an ordered cutpoint block** (GitHub issue #11, proposal A3) in an Albert–Chib cumulative ordinal model, and exact backward restoration of the cutpoints, with emphasis on runs of empty categories whose cutpoints share one feasible window.

## Setup

- **Representation**: `functional` (block mass + conditional CDFs) composing into i.i.d. block draws.
- **Exactness**: `T0` for the block integral and backward draws given the utilities; `T2` for the block update inside a Gibbs sweep.
- **Mutable file**: `empty_ordinal_cutpoints.py`. **Fixed**: `harness.py`, `shared/*`.
- **Data**: windows from synthetic utilities (`windows_from_utilities`), configs (cutpoints, consecutive empty categories) = (5,0), (5,2), (8,5), (12,9).
- **Prior**: ordered product prior on the anchored support [0, 1]; each $b_j$ a fixed Bernstein polynomial on [0, 1] (degree 0 = uniform, degree 3 tested). The prior does not depend on the data.

## Method

1. $L_j=\max\{v_i:y_i\le j\}$, $U_j=\min\{v_i:y_i>j\}$, $w_j=b_j\mathbf 1_{[L_j,U_j]}$.
2. $H_0=1$, $H_j(t)=\int_0^t w_j H_{j-1}$, piecewise polynomial on the breakpoints; block mass $H_m(1)$.
3. $P(c_j\le s\mid c_{j+1})=H_j(s)/H_j(c_{j+1})$; sample $c_m,\dots,c_1$ by inversion.

## Metric & gates

- Checks: ordered volume $1/m!$; mass vs exact rational arithmetic on every config and degree; mass, CDFs and a rare event vs independent quadrature; backward sampler vs exact CDFs and quadrature; importance-sampling mass unbiased around the exact value; Gibbs baseline targets the same law.
- Scores: held-in $-$relative mass error on (8,5), degree 3 (baseline: importance sampling at equal wall time); held-out $\log_{10}$ ESS/s on (12,9) (baseline: scalar truncated Gibbs, one chain; the block sampler rebuilds the operator for every draw).

## Directions

- Embed the block update in a full ordinal sampler with utility updates and a collapsed MH step.
- A compiled sampler (the per-draw cost here is Python/numpy overhead).
- A dependent-gap prior via a two-dimensional recursion over consecutive gaps.
