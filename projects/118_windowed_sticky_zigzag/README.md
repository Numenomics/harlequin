# 118 · Windowed Sticky Zig-Zag with Certified Lookahead

Sticky Zig-Zag (Bierkens, Grazzi, van der Meulen, Schauer 2023) samples $\mu(dx)\propto e^{-\Psi(x)}\prod_i(dx_i+\kappa_i^{-1}\delta_0(dx_i))$. Each coordinate moves at unit speed, reflects at rate $[v_i\partial_i\Psi]^+$, sticks at 0, and unsticks after an $\mathrm{Exp}(\kappa_i)$ time. This PoC schedules its events in conservative time windows. Every coordinate generates its candidates on its own, and causal rounds resolve them. The result is bit-identical to an independent sequential sampler that uses the same randomness.

| | |
| :--- | :--- |
| Output | `mcmc_stream` on a mixed Lebesgue + Dirac measure |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. 11/11 checks pass. Bit-identical to the sequential reference on a 256 × 256 lattice. Score −0.0028 held-in / −0.0235 held-out; baseline (chromatic Gibbs, same wall time) −0.0009 / −0.0015 |
| Score | Held-in: $-\lvert\text{mean inclusion}-p\rvert$ on a separable spike-and-slab target. Held-out: $-$RMSE of per-pixel inclusion against a long Gibbs reference on a coupled 10 × 10 lattice. Higher is better |

## The idea

Time is cut into windows $[k\Delta,(k+1)\Delta)$. Speeds are at most 1, so in a window of length $w$ each neighbour stays within $x_j(t_0)\pm w$. The supremum of $|\partial_i\Psi|$ over that box, $\bar\lambda_i$, dominates the reflection rate of coordinate $i$ for every possible event history in the window. Thinning a rate-$\bar\lambda_i$ Poisson process is therefore exact.

- **Counter-addressed randomness.** Reflection candidate $j$ of coordinate $i$ in window $k$ uses Philox-4x32-10 block $(k,j,i,\text{REFLECT})$. The $s$-th unsticking delay uses $(s,0,i,\text{UNSTICK})$. The random numbers therefore do not depend on the order in which events are processed.
- **Phase 1** computes every bound and every candidate of the window, independently per coordinate.
- **Phase 2** runs in rounds. A coordinate is safe when its earliest pending event (time, id) comes before the earliest pending event of every neighbour. The safe coordinates of a round form an independent set: they could run in parallel.
- **Sequential reference** (`sequential_sticky_zigzag`). One global priority queue, lazy candidate generation, and a bound refresh at each window boundary. It shares only the target, the Philox function and the lazy position formula $x_i(s)=a_x+v(s-a_t)$ with the windowed scheduler, and no scheduling code.

Bit identity holds only relative to a fixed randomness and bound protocol. A classic sampler that refreshes bounds after every neighbour event consumes different random numbers, so it can match only in distribution.

## Guarantees

| | |
| :--- | :--- |
| In theory | Sound box bounds plus causal order give the same events as sequential processing. The process is sticky Zig-Zag, so it keeps $\mu$ invariant. |
| Where it can break | Unsound bounds (counted as violations); non-local factors missing from $N(i)$; exact time ties between neighbours (measure zero); dense coupling, where the rounds become sequential. |
| What the harness checks | Philox known-answer vectors. Lattice bound equals the exact corner supremum, and the logistic per-datum bound is sound, with both gradients checked by finite differences. Separable analytic inclusion, slab law and $\mathrm{Exp}(\kappa)$ stuck spells. Bit identity of events and final state on the 256 × 256 lattice and on a sparse logistic target, with zero bound violations. **Negative control**: rounds without the neighbour test must break identity. The chromatic-Gibbs atom probability against quadrature of the full $\Psi$. Coupled-lattice inclusion against a long Gibbs reference. Budget enforcement. |

## Measured (Colab CPU, wall 81 s)

- **256 × 256 lattice** ($d=65{,}536$, Δ = 0.05, $t\in[0,0.1]$, κ = 0.15). 9,813 events (2,821 stick, 6,977 reflect, 15 unstick) from 14,972 candidates. Events and final state are bit-identical. 0 bound violations. 7 rounds per window. 11,905 pending events (including rejected candidates) were safe in the first round of their window. Wall time 4.4 s windowed vs 3.1 s sequential: both are single-threaded Python, so there is no speedup. $\Delta_0=1/(\nu\bar\lambda)$ with the median $\bar\lambda$ = 1.92 would be 0.104.
- **Sparse logistic** ($d=12$, 40 data, neighbourhoods up to the full dimension). 347 events bit-identical, 0.9 rounds per window.
- **Negative control.** Non-causal rounds give 1,267 events vs 1,260: the identity check detects causality violations.
- **Separable target** ($p=0.3$, σ = 1, $T=4000$). Inclusion 0.2972. Slab variance 0.930, KS 0.012. 1,901 stuck spells with mean 5.90 (1/κ = 5.85), KS p = 0.99.
- **Coupled 10 × 10 lattice** (κ = 0.5). Zig-Zag mean inclusion 0.3534 vs reference 0.3520, per-pixel RMSE 0.0235 ($T=400$, 43,102 events, 18.6 s). Chromatic Gibbs in the same 18.6 s (211,323 sweeps): RMSE 0.0015. Gibbs is more than 10× more accurate here. Its reference is itself a long Gibbs run, so this RMSE is mostly the reference's own noise. On the separable target, Gibbs at equal wall time also wins (inclusion error 0.0009 vs 0.0028).

### Bugs fixed in this revision

- The old "bit-identity" check compared the windowed driver with itself: both public functions called `_run_windows_driver`.
- After a reflection, the windowed scheduler kept the stale sticking time. A coordinate could jump to 0 from anywhere, or cross 0 without sticking.
- The chromatic-Gibbs atom probability dropped the slab factor $e^{b^2/(2a)}$. The old quadrature check used a centred kernel with the same omission, so it could not catch the error.
- Removed: checks that could not fail (containment of 0.5 in [0, 1], running the same seed twice, a Δ tuner fed fixed numbers), the unused `DeltaTuner`, the classic sequential sampler, and the per-call JAX overhead on scalar gradients.

## Scope of this PoC

- **No real parallelism.** Phase 1 and the rounds are written so they could be parallelised, but run single-threaded. No vmap, multi-core or GPU, and no speedup claim.
- **Size.** The largest run has $d=65{,}536$, not $10^6$. No §4.2 inclusion-parity run at $10^6$ and no events/second at scale.
- **Δ.** Fixed at 0.05. $\Delta_0$ is reported but not used, and there is no online tuning.
- **Bierkens §4.3.** Full-data logistic bounds only, no subsampling. No analytic log-barrier rate components.
- **Head-to-head.** Chromatic Gibbs on small lattices only, against a Gibbs reference.

## Files

- `windowed_sticky_zigzag.py`: Philox, targets with certified bounds, windowed and sequential schedulers, `bitwise_identical`, chromatic Gibbs.
- `harness.py`: checks, scores, `results.tsv`.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the Colab run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
