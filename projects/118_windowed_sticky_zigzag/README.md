# 118 · Windowed Sticky Zig-Zag with Certified Lookahead

Sticky Zig-Zag is a piecewise-deterministic Markov process.  Each coordinate
moves at speed 1 or rests at 0.  Coordinate i reflects with rate
[v_i · ∂_i Ψ(x)]⁺.  When x_i hits 0, the coordinate sticks at 0.  It
unsticks after an exponential time at rate κ_i, then restores its previous
velocity.  The invariant measure mixes Lebesgue measure with atoms at
x_i = 0.  This targets the spike-and-slab form
μ(dx) ∝ exp(−Ψ(x)) ∏_i (dx_i + κ_i⁻¹ δ_0(dx_i)).

This PoC implements conservative per-window discrete-event scheduling.  In
each window [t, t+Δ]:

1. **Phase 1.**  Each coordinate gets a certified rate
   λ̄_i = sup_{x ∈ B_i(Δ)} |∂_i Ψ(x)|.  Because |x_k(s) − x_k(t)| ≤ s−t ≤ Δ,
   λ_i(s) ≤ λ̄_i for every event history in the window.  B_i(Δ) expands only
   coordinates in N(i); all other coordinates stay fixed.  The coordinate
   draws reflection *candidates* at Poisson rate λ̄_i from its private
   counter-keyed Philox stream.  Sticking times at x_i = 0 and exponential
   unsticking times are added per coordinate.  Coordinates are independent in
   Phase 1.
2. **Phase 2.**  Candidates enter causal time order.  Tie-break key is
   (time, coordinate, kind).  Replay earlier events.  Keep a reflection
   candidate only when u · λ̄_i ≤ [v_i(s) · ∂_i Ψ(x(s⁻))]⁺, where u is a
   uniform draw.  Rejected candidates still consumed randomness.  Conflicts
   need no rollback.  ``independent_set_rounds`` builds independent-set /
   coloring rounds for parallel batching; the event trajectory does not depend
   on whether those rounds are used.

Conservative Poisson thinning preserves the original event trajectory.  Output
is bit-identical to `sequential_conservative_sticky_zigzag`, which runs the
same windows in strictly causal order, when per-coordinate Philox keys, Δ,
initial state, conservative bounds, and scheduling tie-breaks match.  A
classic event-at-a-time sampler, `sequential_sticky_zigzag`, restarts
per-coordinate thinning after events in N(i).  It matches analytic sticky
Zig-Zag targets; it does *not* consume randomness in the conservative per-window
scheme, so bit-identity vs it is not expected.  We checked that honestly.

**Δ tuning.**  `delta0(ν, λ̄) = 1 / (ν · λ̄)`; `DeltaTuner` adjusts Δ
multiplicatively from measured simulated PDMP time per wall-clock second.  In
this PoC the sampler takes fixed Δ; no online tuning is run inside sampler
runs.  The tuner itself is verified on synthetic throughput data.

| | |
| :--- | :--- |
| Output | `mcmc_stream`; event trajectory on mixed Lebesgue + Dirac measure at coordinate zeros |
| Exactness tier | `T2`, asymptotically exact; claimed stream identity is bit-identical vs conservative sequential scheduling, not every sequential implementation |
| Status | PoC.  Required checks 15/16, plus one informational check reports a negative result; `gate_pass=True`.  Held-in 12/13; held-out 4/4 |
| Measured | Real Colab T4 runs.  `results.tsv` has baseline + PoC rows.  Latest PoC: 15 checks passed of 16 printed, 1 informational failed; 8427 events; 0 certified-bound violations; 226.6 events/s; separable inclusion 0.2957 (target 0.3); conditional slab variance 1.017 (target 1); wall 134.34 s total checks |

## The idea

Sequential sticky Zig-Zag has O(1) local work per event but a single global
event queue.  Conservative lookahead trades rejected candidate work for
independence inside Δ.  Sound per-coordinate bounds certified over the whole
window make extra checks inside the window unnecessary.  Causal replay checks
which independently generated candidates are real.  Because randomness is
per-coordinate and counter-keyed, parallel Phase 1 does not require shared
random state.  Because the same causal output is preserved, distributional
correctness is inherited from sequential sticky Zig-Zag rather than weakened.

Implemented targets:

- `SeparableGaussianTarget`.  Independent Gaussian slabs + sticky atoms.
  Slab N(0, σ²); matching κ_i = p / [(1−p) σ √(2π)] gives inclusion
  probability p.  Analytic inclusion, atom/slab balance, conditional mean,
  conditional variance, KS test, unsticking, reflection-stopped checks.
- `LatticeTarget`.  Bierkens §4.2 n×n image-denoising lattice.  Ψ = Σ_p
  (x_p−y_p)²/(2σ²) + ½xᵀ(c₁L + c₂I)x.  Four-neighbourhood N(p).  ∂_p Ψ is
  linear in x; certified box supremum is exact.  Synthetic observed image;
  n=256, d=65 536.  Checkerboard two-color schedule needs two rounds.
- `SparseLogisticTarget`.  Sparse logistic regression + spike-and-slab.
  Ψ = Σ_j [log(1+e^{a_j·x}) − y_j a_j·x] + ||x||²/(2σ₀²).  Certified bounds
  propagate per datum over a_j·x range; monotonicity of σ(·); per-datum
  intervals are summed.  Full data, not subsampled.  Zero violations checked.
- `chromatic_gibbs_lattice`.  Named baseline.  Two-color checkerboard Gibbs;
  exact per-coordinate spike-at-0 + Gaussian conditional update on separable
  lattice.  Conditional precision a_i = (c₁ deg_i + c₂) + σ⁻²; conditional
  mean μ_i = [y_i σ⁻² + c₁ Σ_{k∼i} x_k] / a_i; atom probability
  p0_i = κ_i⁻¹ / [κ_i⁻¹ + √(2π/a_i)]; slab N(μ_i, 1/a_i).  Verified vs
  analytic + dense quadrature on separable checkerboard.  Conditional formula
  for slab + atom checked; no claim that chromatic Gibbs reproduces sticky
  Zig-Zag trajectories.

The JAX core evaluates local float64 scalar potentials; `import shared` enables
x64.  PDMP event scheduling itself is ordinary Python in this PoC.

## Guarantees

| | |
| :--- | :--- |
| In theory | Unit speed + local factorisation + sound `grad_bound_i` + λ̄_i dominating λ_i + conservative Poisson thinning + causal conflict order reproduce conservative sequential sticky Zig-Zag bit-for-bit.  Conservative scheduling preserves sticky Zig-Zag's invariant mixed measure; ergodicity needs sticky Zig-Zag assumptions.  Certified bound checks are numerical checks, not a universal interval-arithmetic proof. |
| What `grad_bound_i` must prove | `bound ≥ sup_{lo ≤ x ≤ hi} |∂_i Ψ(x)|`, restricted to N(i); output entries outside N(i) are irrelevant.  Unsound bounds can lose events. |
| Where it can break | Unsound or loose bounds; hidden non-local factors; numerical event ties; different random keys, Δ, initial state, scheduling tie-breaks, or conservative schedule; exact-tie ordering; boundary events; classic randomness consumption differs; no rollback because conservative ordering relies on causality. |
| What the harness checks | Canonical Philox vector; per-coordinate reproducibility; exponential + uniform moments; conservative Poisson thinning vs analytic Poisson + uniform event times; unit-speed confinement; rate domination; non-neighbour irrelevance; lattice bound soundness + exactness; per-datum logistic bounds; sticking + unsticking; exponential sticky duration + KS; no reflections while stuck; original velocity restored; separable inclusion + atom/slab + slab marginal + KS + matching κ; classic baseline analytic; 256×256 bit-identical event sequence + final state; zero bound violations; causal conflicts; budgets (`shared.gates.BudgetExceededError`, `CountedTarget`, scheduler budget); no NaNs; independent-set 2-round checkerboard; conditional dense quadrature; chromatic Gibbs analytic + error-per-second; Δ tuning. |
| Measured | **256×256 lattice bit-identity.**  d=65 536; Δ=0.05; t_end=0.1; key=2026; κ=0.15; lattice σ²=0.5, c₁=2, c₂=0.1; synthetic observed image; checkerboard velocities.  Bit-identical event time, coordinate, kind, velocity, sticky state, x; final x/v/stuck/stuck-time bytes; 8427 events: 1481 stick + 6943 reflect + 3 unstick; rejected candidates 7864; generated candidates 14807; bound violations 0; scheduler evals 145 879.  Windowed wall 37.20 s vs conservative-sequential wall 36.75 s; 226.6 vs 229.3 events/s.  *No wall-clock speedup claimed; no actual multi-core/GPU parallelism measured.* |
| Measured (stationary) | Separable p=0.3, σ=1: inclusion mean 0.2957; per-coordinate max inclusion error 0.0101; atom 0.6971 vs 0.7; conditional mean −0.0228; conditional variance 1.0171 vs 1; KS stat 0.0101; matching κ=0.17098.  Scalar sticking duration mean 1.2468 vs κ⁻¹=1.25; KS p=0.827; 797 stick + 797 unstick; classic baseline inclusion 0.3023, conditional variance 1.037. |
| Measured (baseline) | Two-color Gibbs + PoC error-per-second on separable checkerboard (n=16, p=0.3, σ²=1); Gibbs inclusion error 0.00046; Gibbs conditional variance error 0.0017; PoC inclusion error 0.0185 in shorter run; **no superiority claim**.  Full-lattice head-to-head vs chromatic Gibbs against a long reference was not run. |

## Scope of this PoC

Skipped or simplified relative to issue F3; nothing below was measured unless
stated above.

- **d = 10⁶.**  Bit-identity is verified on a full 256×256 lattice
  (d = 65 536), not d = 10⁶.  No d=10⁶ image-denoising run; no inclusion
  parity vs a long sequential reference; no events/second at d=10⁶; no
  Bierkens Fig. 4 reproduction on a real photographic image.
- **Bierkens §4.2.**  Synthetic spatially structured lattice + synthetic
  image; matching parameters in spirit (c₁, c₂, κ, σ², 4-neighbourhood); not
  the paper's heart image, physical pixel size, clock=500, or reported
  Figures.  §4.1 interacting SDEs skipped: no locality.  §4.4 skipped.
- **Bierkens §4.3.**  Sparse logistic regression implemented with certified
  *per-datum* interval bounds over the window box; full-data only.  No
  subsampling, no per-datum Poisson subsampled bounding rates (Appendix E.1
  classic subsampler not ported); no recovery experiment on the paper's
  categorical + continuous design; no subsampled clock=100 run.
- **Bit-identity scope.**  Verified bit-identical vs *conservative* sequential
  scheduling sharing per-coordinate Philox substreams + identical Δ + identical
  certified bounds + identical conservative thinning + identical scheduling
  tie-breaks + identical initial state.  **Not** verified bit-identical vs
  *classic* per-coordinate rescheduling sequential sticky Zig-Zag: an
  informational check `windowed_vs_classic_sequential_bit_identity` runs it
  and reports divergence (event count 82 vs 83 in a short n=32 check); the
  classic baseline and conservative + windowed samplers are each verified
  against analytic targets.  Because conservative per-window scheduling
  consumes randomness per coordinate per window, output equality vs classic
  requires classic scheduling to use the same conservative per-window rule.
- **Actual parallelism.**  Phase 1 independence, per-coordinate streams,
  causal conflict analysis, independent-set / coloring rounds (2-round
  checkerboard verified) are implemented and checked; **event processing runs
  single-threaded in causal order** in this PoC.  No JAX `vmap`/`pmap`, no
  multi-core SIMD, no GPU, no distributed scheduling.  No wall-clock speedup
  is claimed; measured windowed throughput slightly trails conservative
  sequential in the checked run.
- **Certified bounding.**  Sound box bounds implemented for separable
  Gaussian, linear lattice (exact), sparse logistic (per-datum interval);
  no universal interval-arithmetic compiler over arbitrary JAX; no
  automatic Lipschitz discovery.  Proposal's *log-barrier rate components*
  (e.g. n·|v|/x) are not separately implemented; conservative scheduling
  accepts any sound `grad_bound_i`, but no built-in analytic log-barrier
  event generator.  No pole-horizon or Taylor-model bounding.
- **Acceptance test 4.**  `chromatic_gibbs_lattice` implemented (two-color
  checkerboard, exact spike + Gaussian conditional; verified); simplified
  error-per-second check on separable inclusion accuracy; no head-to-head
  error-per-second vs chromatic Gibbs on the full lattice against a
  long-reference inclusion estimate; no runtime comparison at matched wall
  clock on multi-core CPU/GPU.
- **Extras in issue not implemented.**  Nothing beyond conservative scheduling
  + certified bounds + per-coordinate Philox + sticky mechanics + Δ tuning
  helper; no claim that bounded conflict rounds lower wall time; no online
  Δ adaptation inside runs; no atoms off coordinate zeros; no non-unit
  velocities; no velocity refresh; no subsampling; no integer/categorical
  coordinates.

## Files

- `windowed_sticky_zigzag.py`: Philox-4x32-10 counter-keyed per-coordinate
  streams; certified local-target protocol; `windowed_sticky_zigzag`;
  `sequential_conservative_sticky_zigzag`; `sequential_sticky_zigzag`;
  synthetic targets; `chromatic_gibbs_lattice`; `independent_set_rounds`;
  `delta0`; `DeltaTuner`; `event_stream_bitwise_equal`.  JAX float64
  (`import shared`).  Mutable.
- `harness.py`: executable verification harness; per-check PASS/FAIL; CLI
  `--status`, `--desc`/`--notes`, `--no-log`; `results.tsv` columns match
  Harlequin; evaluation budgets; timeouts; `check_no_nans`.  Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline row + PoC row from real Colab T4 runs.

Run verification with
`(cd projects/118_windowed_sticky_zigzag && uv run python harness.py --no-log)`.
Recommended harness verification runs on Colab, not on a loaded local machine.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
