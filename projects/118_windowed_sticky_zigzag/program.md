# 118: Windowed Sticky Zig-Zag with Certified Lookahead

You are researching **conservative windowed scheduling for sticky Zig-Zag** (GitHub issue #16, proposal F3): per-window certified dominating rates make each coordinate's reflection candidates independent of every other coordinate, and causal rounds resolve them so the event trajectory is bit-identical to a sequential sampler that uses the same randomness.

## Setup

- **Representation**: `mcmc_stream` on a mixed Lebesgue + Dirac measure (atoms at coordinate zeros).
- **Exactness**: `T2`; the windowed and sequential schedulers realise the same process bit for bit.
- **Mutable file**: `windowed_sticky_zigzag.py`. **Fixed**: `harness.py`, `shared/*`.
- **Targets**: separable Gaussian spike-and-slab (analytic truth), Bierkens et al. §4.2 image-denoising lattice (synthetic image, up to 256 × 256), full-data sparse logistic regression.

## Method

1. Windows $[k\Delta,(k+1)\Delta)$. Coordinate $i$ uses $\bar\lambda_i=\sup|\partial_i\Psi|$ over the box $x_j(t_0)\pm w$, $j\in N(i)$; unit speed keeps every path in the box.
2. Randomness is addressed by counter: reflection candidate $j$ of coordinate $i$ in window $k$ uses Philox block $(k, j, i, \text{REFLECT})$; the $s$-th unsticking delay uses $(s, 0, i, \text{UNSTICK})$. Draws do not depend on processing order.
3. Phase 1: bounds and candidates for every coordinate. Phase 2: rounds; a coordinate whose earliest pending event precedes that of all neighbours is safe; safe coordinates form an independent set.
4. Reference: a sequential event-queue sampler with lazy candidates and a bound refresh at each window boundary, sharing no scheduling code with the windowed one.

## Metric & gates

- All checks must pass: Philox known answers; exact / sound bounds; separable analytic inclusion, slab law and sticky spells; bit identity (256 × 256 lattice and sparse logistic) with zero bound violations; a non-causal negative control that must break identity; chromatic-Gibbs conditional vs quadrature; coupled-lattice inclusion vs a long Gibbs reference.
- Scores: held-in $-|\text{inclusion}-p|$ on the separable target; held-out $-$RMSE of per-pixel inclusion on a coupled 10 × 10 lattice. Baseline row: two-colour chromatic Gibbs at the same wall time.

## Directions

- Parallel execution of Phase 1 and the rounds (vmap / multi-core / GPU) and $d=10^6$.
- Online Δ tuning with a recorded (predictable) Δ schedule.
- Subsampled per-datum bounds for logistic regression; log-barrier rate components.
