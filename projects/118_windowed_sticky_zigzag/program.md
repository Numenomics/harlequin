# 118: Windowed Sticky Zig-Zag with Certified Lookahead (Parallel PDMP for Local Sparse Models)

You are researching **windowed conservative discrete-event scheduling for sticky Zig-Zag** — reproducing, bit-for-bit, the event trajectory of sequential sticky Zig-Zag (Bierkens–Grazzi–van der Meulen–Schauer 2023) on local sparse potentials by (1) per-coordinate certified dominating rates over a conservative time window Δ from a box bound on ∂_i Ψ over all reachable neighbourhoods, using unit-speed confinement, plus deterministic sticking / exponential unsticking per coordinate, per-coordinate counter-keyed Philox substreams; (2) causal conflict resolution in time order (independent-set / coloring rounds for parallel batching); (3) Poisson thinning against the exact rate; (4) Δ tuning initialised at Δ₀ = 1/(ν λ̄) maximising simulated PDMP time per wall-clock second.

## Setup
- **Representation**: `mcmc_stream` on a mixed Lebesgue + Dirac atomic measure (atoms at coordinate zeros; velocities v_i ∈ {−1,+1})
- **Exactness tier**: `T2` asymptotically exact; claimed output identity is *bit-identical event sequence* vs sequential conservative sticky Zig-Zag on identical per-coordinate Philox streams
- **Mutable file**: `windowed_sticky_zigzag.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets** (synthetic, local, sparse):
  - `SeparableGaussianTarget`: independent per-coordinate Gaussian slab + sticky atom; matching κ_i = p/(1−p) · 1/(σ√2π); analytic inclusion probability p; conditional slab N(0, σ²)
  - `LatticeTarget`: Bierkens §4.2 n×n image denoising lattice; Ψ = Σ (x_p − y_p)²/(2σ²) + (c₁ L + c₂ I)-smoothing; 4-neighbourhood; d_p Ψ linear in x; exact certified box bounds; two-color checkerboard structure
  - `SparseLogisticTarget`: sparse logistic regression + spike-and-slab; certified per-datum interval bounds on each sigmoid contribution over the window box
  - `256 × 256` lattice acceptance run (d = 65 536); `256 × 256` bit-identical event check on synthetic observed image

## Metric & Gates
- **Per-check PASS/FAIL**; results.tsv columns match Harlequin harnesses (`held_in_score`, `held_out_score` = checks passed fractions; `gate_pass` = all *required* checks + wall cap)
- **Hard checks (held-in)**:
  - Canonical Philox4x32-10 test vector; counter-keyed per-coordinate reproducibility; uniform + exponential moments
  - Conservative Poisson thinning exactness (Poisson(λT) counts; uniform event times) vs analytic
  - Pathwise unit-speed confinement in [t, t+Δ]; λ_i(s) ≤ λ̄_i over every possible event history; bound reads only N(i); zero violations
  - Certified box-bound soundness on lattice; *exact* supremum for linear d_i Ψ; zero violations
  - Certified per-datum bounds for sparse logistic regression; zero violations
  - Sticking when xi hits 0; exponential unsticking rate κ_i; original velocity restored; no reflections while stuck; exponential + KS checks
  - Separable spike-and-slab analytic checks: inclusion probability; atom/slab balance; conditional slab mean 0; conditional slab variance σ²; KS vs N(0,σ²); matching κ
  - **Bit-identical event sequence verification against sequential conservative sticky Zig-Zag on a 256×256 lattice with identical per-coordinate Philox substream keys** (event times, coordinate, kind, velocity, sticky, x; final state; float64 byte equality); zero certified-bound violations
  - Synthetic causal conflict resolution; per-coordinate stream independence; reproducibility
  - Evaluation budgets (`shared.gates.BudgetExceededError`, `CountedTarget`, scheduler-level budgets); no NaNs
  - Named baseline `sequential_sticky_zigzag` (classic event-at-a-time sequential sticky Zig-Zag) vs analytic
- **Held-out**:
  - Independent-set / coloring rounds; checkerboard 4-neighbourhood lattice = 2-round schedule
  - Conditional per-coordinate spike + Gaussian quadrature (dense quadrature vs analytic atom + slab; mass, mean, variance, atom probability)
  - Two-color chromatic checkerboard Gibbs baseline (exact spike+Gaussian conditional update); analytic checks; error-per-second comparison vs windowed sticky Zig-Zag on separable checkerboard lattice
  - Δ tuning: Δ₀ = 1/(ν λ̄); online multiplicative tuner response
- **Informational (non-required)**:
  - `windowed_vs_classic_sequential_bit_identity`: bit-identity vs *classic per-coordinate rescheduling* sequential scheduling (reports result; conservative per-window scheduling consumes randomness differently from classic rescheduling; distributional + analytic equality checked separately)

## Baselines
- `sequential_sticky_zigzag`: classic event-at-a-time sequential sticky Zig-Zag, conservative per-coordinate thinning rescheduled at events in N(i); identical per-coordinate Philox keys
- `sequential_conservative_sticky_zigzag`: conservative per-window scheduler processed in strictly causal order; bit-identical reference for `windowed_sticky_zigzag`
- `chromatic_gibbs_lattice`: two-color checkerboard Gibbs; exact per-coordinate spike-at-0 + Gaussian conditional update (strongest simple parallel baseline on checkerboard lattices); two rounds per sweep

## Scope of this PoC
See README. Skipped / simplified relative to issue F3: d=10⁶ image denoising run; inclusion-parity vs long sequential reference; GPU / multi-core SIMD scaling; Bierkens §4.3 *subsampled* sparse logistic regression (full-data per-datum bounds implemented); Bierkens §4.1 interacting SDEs (no locality); bit-identity vs *classic* per-coordinate rescheduling sequential scheduling (informational check reports divergence; conservative per-window + classic both verified against analytic); actual parallel execution (scheduler verified + independent-set rounds verified; event processing itself is sequential in causal order in this PoC); log-barrier analytic rate components verified only via conservative bounds; image denoising §4.2 reproduced as synthetic 256×256 lattice test, not real photographic data at d=10⁶.
