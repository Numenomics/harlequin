# 112: Count-Vector Orbit-Mass Estimation under Broken Exchangeability

**Proposal**: GitHub issue #10 in Numenomics/harlequin — *[Proposal A2] Estimate
count-vector orbit masses under broken exchangeability*.

**Research question.** When can a Bayesian sampler move efficiently in
sufficient count-vector space while preserving the exact joint posterior over
distinguishable discrete labels even when the likelihood breaks exchangeability?

## Setup

- **Track**: discrete mixing / sufficient-statistic quotienting under broken symmetry
- **Representation**: `mcmc_stream` (joint draws over labeled discrete `z`, here restored from count-orbit chains; output type per issue)
- **Exactness**: `T0` for the conditional orbit-sum estimator given `(x, n)`; `T2` asymptotically exact joint chain (irreducibility + proper support); PoC verifies both empirically on small enumerable targets. Harness gates use `shared.gates`.
- **Mutable file**: `orbit_mass.py`
- **Immutable files**: `harness.py`, `shared/*`
- **PoC targets** (synthetic, exactly enumerable, small groups; `N=8` binary labeled units in one group):
  - `make_linear_log_f(N, a=0, v_i = i/N, delta)`:  `log f(z; delta) = a * sum_i z_i + delta * sum_i v_i z_i`.
    - per-labeling perturbations `v_i` (distinct per label) break within-group exchangeability
    - `delta` = within-group symmetry-breaking strength; `delta = 0` ⇒ exact exchangeability
    - `delta -> inf` ⇒ a single labeling dominates (per count `n`, the `n` labels with largest `v_i`; globally `z = all-ones` once `a + delta * min(v) > 0`)
    - `a=0, delta=0` ⇒ `f(z)=1` on all `2^N`; `F(n) = C(N,n)`; `F_total = 2^N`
  - Regimes named in issue (grouped variable selection with near-replicate covariates, repeated ordinal labels, occupancy with small within-group perturbations) are **not** instantiated in this PoC; the synthetic `delta` sweep tests the mechanism. See README Scope.

## Math

Partition labeled configurations `z` into exact orbits `O_n` sharing count vector `n`
(here scalar `n = sum_i z_i`, `n in {0..N}`; `O_n` has `|O_n| = C(N,n)` members;
general K-ary case `n in N_0^K`, `|O_n| = N! / prod_k n_k!`; multi-group products
factor).  The partition is exact whether or not `f(x, z)` is exchangeable.

Exact quotient density (continuous external parameters `x`; discrete-only PoC
fixes/omits `x`):

```
F(x, n) = sum_{z in O_n} f(x, z)
```

**Unbiased orbit-sum estimator.** `z_1..z_m` iid from normalized full-support
`r_n(z | x)` on `O_n`:

```
F_hat(x,n) = (1/m) sum_{j=1..m}  f(x, z_j) / r_n(z_j | x)      (nonnegative, unbiased)
E[F_hat] = F(x,n)
```

Proposals on `O_n` (both normalized, full support, batchable):
1. `uniform`: `r_n(z|x) = 1 / |O_n|`.
2. `pilot_tilted`: `r_n(z|x) = (1 - floor) * pilot(z) + floor * (1/|O_n|)`,
   `pilot(z) = f(x,z) / F(x,n)`; pilot mass per labeling gathered in a pilot
   phase; `floor > 0` preserves full support; with `floor = 0`, `r_n ∝ f` ⇒
   zero within-orbit weight variance; PoC uses `floor = 1e-3`; under exact
   exchangeability pilot = uniform.  PoC builds pilot weights *exactly* on
   small orbits; huge orbits would estimate `pilot(z)` from pilot draws
   (simplification).

**Pseudo-marginal Metropolis–Hastings.** Extended state `(x, n, z_{1:m})`
(discrete-only PoC: `(n, z_{1:m})`); valid symmetric proposal on `(x, n)`
(PoC on `n`: `walk` symmetric `n -> n +/- 1`, invalid boundary proposals
rejected; `uniform` on `n`; `x`-proposal hooks reserved, not implemented);
auxiliary pool drawn iid `r_n(. | x, n)` for the *proposed* `(x,n)`;
acceptance uses `F_hat_prop / F_hat_cur` (times proposal-ratio correction if
non-symmetric); **on rejection retain the old auxiliary pool; on acceptance
replace it; never mutate pools in place**; retained `x,n` marginal stationary
`pi(x,n) ∝ F(x,n)`; `F_hat` nonnegative ⇒ pseudo-marginal validity.

**Conditional label restoration.** Choose `j in {1..m}` with probability
proportional to summand `w_j = f(x, z_j) / r_n(z_j | x)`; output `z_j`.
Stationary conditional `P(z | x, n) = f(x,z) / F(x,n)`.  Labeled joint
stationary `P(x, z) = pi(x,n(z)) f(x,z)/F(x,n(z))` = exact labeled posterior
(with `n(z)` the count vector of `z`).

**Exact exchangeability.** If `f(x,z)` is invariant under permutations of
labels (within groups), `f(x,z) = F(x,n)/|O_n|` for all `z in O_n`.  With
uniform `r_n`, every per-draw weight `w_j = F(x,n)` a.s.; within-orbit weight
variance zero; `m=1` exact; `|O_n| * f(x, z_1) = F(x,n)` a.s.; conditional
`P(z|x,n) = Uniform(O_n)`.

## Metric & Gates

**Score** (higher better; results.tsv `held_in_score` / `held_out_score`):

```
score = -combined_err,   combined_err = inclusion_max_err + count_tvd + label_tvd
```
- `inclusion_max_err`: max_i |P(z_i=1)_hat - P(z_i=1)_exact|   (posterior inclusion)
- `count_tvd`:        1/2 sum_n |P(n)_hat - P(n)_exact|      (count)
- `label_tvd`:        1/2 sum_z |P(z)_hat - P(z)_exact|      (per-labeling; full 2^N)
- `held_in`  = combined error at `delta = 0`   (exact exchangeability)
- `held_out` = combined error at `delta = 4`   (broken exchangeability; `DELTA_STRONG`)
- baseline row = `labeled_gibbs` at matched evaluation budget, same metrics.

**Acceptance tests.**
1. **Exact labeled enumeration + orbit multiplicities**: all `2^N` labelings;
   orbits `O_n` disjoint, covering; `|O_n| = C(N,n)` (`multinomial` in
   K-ary); `F(n)` orbit masses; `F_total`; checked *with* broken exchangeability.
2. **Zero within-orbit weight variance at exact exchangeability + uniform r_n**:
   `Var_z[f(z)/r_n(z)] = 0`; `F_hat_m=1 = F(n)`; `|O_n| f(z) = F(n)`;
   `F_hat = F(n)`; restoration `Uniform(O_n)`.  Conditional restoration
   `P(z|n) = f(z)/F(n)` checked separately on broken exchangeability.
   **Unbiasedness**: `E[F_hat] = F(n)`, `F_hat >= 0`, `m` replicate estimates
   vs exactly enumerated `F(n)`, `shared.gates.gate_t0_finite_unbiased`,
   checked for `uniform` + `pilot_tilted`, exact + broken exchangeability.
3. **Symmetry-breaking sweep** `delta in {0, .25, .5, 1, 2, 4, 8, 16}`:
   per `delta`, orbit PMH (`uniform`; `pilot_tilted` variant) vs baselines at
   matched evaluation budget per method per `delta`:
   - **labeled Gibbs**: single-site scan Gibbs on labeled `{0,1}^N` (simple named baseline)
   - **locally balanced flips**: GWG k=1-3 informed multi-flip + exact MH
     (locally balanced proposals; issue #12; ported pattern, k-prob 0.45/0.35/0.20)
   measure posterior inclusion, count, per-labeling probabilities, combined
   error, wall time, actual evaluations, per-step Hamming jumps, within-orbit
   weight variance (uniform vs pilot-tilted; `weight_rel_var`),
   dominant-labeling share, effective number of labelings; **crossover
   strength** `delta*` where orbit loses at matched budget against *both*
   baselines; single-labeling-dominates regime; known-limit checks.

**Other checks.** pseudo-marginal stationary == exact truth (exact +
broken exchangeability; uniform + pilot-tilted); `F(n)` + inclusion + count +
label + dominant-labeling checks; pilot-tilted normalization + full support +
variance reduction; `restore_label` weights; `propose_count` symmetry;
`F=0` handling; evaluation-budget `BudgetExceededError`; `check_no_nans`;
`check_normalized_weights`; `gate_t0_finite_unbiased`; reproducibility.

**Hard gates.** All checks printed `[PASS]/[FAIL]`; `gate_pass` iff all pass;
no NaNs; evaluation budgets; zero NaN; exactness claims verified vs
independent full enumeration; no results logged unless checks pass? (Results
row `status` = `gate_fail` if any check fails; `gate_pass` column recorded.)

## Baseline & Named Comparisons
- **labeled Gibbs** (required simple named baseline)
- **locally balanced flips** (issue #12, `projects/12_discrete_multiflip`,
  k=1-3 GWG; reimplemented in-project; not an import)

## Simplifications (see README Scope)
- Discrete-only PoC; no continuous `x`; no K-ary count vectors in executed
  checks (scalar `n`; math shown); single group; binary `z`.
- Synthetic log-linear target, not grouped variable selection with real
  covariates; `delta` sweep on synthetic symmetry breaking.
- Pilot-tilted `pilot(z)` built exactly on small orbits; no pilot MCMC
  estimation for huge orbits.
- Matched *evaluation* budget per method; crossover measured in accuracy at
  matched budget (with wall time at matched budget), not full
  wall-time-to-fixed-error curves.  Finding a crossover is reported, not
  required; negative results valid.
- Sweep measures which-method-wins at matched budget, not GPU/SIMD batched
  timing (batched evaluation supported in method; timing on CPU; optional
  Colab `--jax-gpu` not used for measured runs).
- `m=4` pool; one symmetric count proposal; one seed family per `delta`
  (replicate seeds not swept); no `x` moves; no occupancy/ordinal targets;
  no claims beyond measured numbers.
