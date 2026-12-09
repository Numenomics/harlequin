# 124 · Automatic 1D Ray Taylor-Model Thinning, Pole-Aware Barrier Horizons & Sticky BPS (AutoHorizon-SPDMP)

Certified 1D-ray Taylor-model bound compilation for sticky piecewise-deterministic Monte Carlo. Given a sum-of-factors potential IR, automatically certify affine Poisson thinning majorants $\bar\lambda(s) = \max(0, a + b s)$ along ray segments $x + s v$, handle analytic log-barrier event streams exactly, choose pole-aware horizons before exploding hyperplanes, and dispatch dense / non-factorizing potentials to global-clock **Sticky Bouncy Particle Sampler** (SBPS) targeting mixed Lebesgue + Dirac atomic measures. (Harlequin proposal N4 / GitHub issue #22; Bierkens, Grazzi, van der Meulen, Schauer 2023.)

| | |
| :--- | :--- |
| Output | Correlated draws `mcmc_stream` on mixed Lebesgue + Dirac atomic measures (components at exactly `0.0` are Dirac atoms; per-coordinate sticky rate `kappa_i`, `0` = non-sticky) |
| Exactness tier | `T2`, asymptotically exact + `T1`, certified zero-violation thinning bounds |
| Status | PoC. One verification run after the fact (fresh Colab VM, `--no-log`): 16/17 checks pass, gate FAILS on the 2× wall-clock check. |
| Score | fraction of harness checks passed per split |

## The idea

Sticky PDMP samplers can explore sparse models and insert exactly-zero components, but a practical user must currently hand-derive per-model Poisson rate bounds (`LinearRateBound`, finite `bound_horizon`, barrier event rules, pole-avoiding horizons). The project ships the central mechanism of proposal N4:

1. **Factor-graph IR.** Scalar symbolic expression DAG factors in coordinates `x0..x_{d-1}`; symbolic differentiation; JAX float64 evaluation; per-coordinate sticky rates `kappa`. Barrier terms are *parsed* from the IR: `-n * log(x_i - wall)` analytic log barriers and `1 / (x_i - wall)**p` exploding poles. Dependency analysis on factor scopes builds coordinate adjacency.
2. **1D ray Taylor-model certified thinning.** On `s in [0, h]`, `x(s) = x + s v`, rate `f(s) = (v_active · ∇_active Ψ_rem(x + s v))^+` (scalar SBPS rate; per-component rates `(v_i d_i Ψ(x + s v))^+` also certified). A first-order Taylor model `f(s) = f(0) + f'(0) s + r(s)` on `[0,h]`, `|r(s)| ≤ ρ`, `ρ = (h²/2) sup_{[0,h]} |f''(s)|`, gives certified **affine majorant** `bar_lam(s) = max(0, a + b s)`, `a = f(0) + ρ`, `b = f'(0)`. The supremum is bounded *soundly* by evaluating symbolically-differentiated `f''` under interval arithmetic; on any enclosure failure a conservative constant interval majorant is used. Since `s` is 1-dimensional regardless of ambient dimension, there is no curse of dimensionality. Thinning samples event times exactly from `max(0, a + b s)` (monotone cumulative-hazard inversion) and accepts at time `t` with probability `λ(t) / bar_lam(t)`; runtime `n_bound_violations` counts any `λ(t) > bar_lam(t)`.
3. **Analytic log-barrier streams + pole-aware horizons.** Potential barrier `-n log(x_i - wall)` is removed from the ordinary rate scan and handled as an *exact* event stream. With velocity component towards the wall, speed `|v_i|`, distance `x_dist = x_i - wall`, `E ~ Exp(1)`,

   ```
   t_pole = (x_dist / |v_i|) * (1 - exp(-E / n))
   ```

   equivalently `∫_0^t n |v_i| / (x_dist - |v_i| s) ds = E`; event occurs strictly before the wall; **zero horizon magic constant**. For non-analytic remainders choose finite horizon

   ```
   h* = argmin_{h in (0, d_wall / |v|)}  (1 + lam_rem_bar(h) h) / E[min(h, tau)]
   ```

   numeric quadrature + grid + refinement; horizons are truncated before any log-barrier / exploding-pole hyperplane. Support is currently restricted to coordinate log barriers `-n log(x_i - wall)`; `1/g^p` poles are detected + horizon-truncated but have no separate analytic event stream.
4. **Dense / non-factorizing auto-dispatch.** `dispatch` returns `sticky_bps` when edge density, max degree, large factors, or full-coordinate factors indicate a dense potential (where per-coordinate local clocks would invalidate at `O(d²)`); `sticky_zigzag` for sparse factorizations. The shipped sampler is SBPS; a sticky Zig-Zag path is not implemented.
5. **Sticky Bouncy Particle Sampler.** Global vector velocity; reflection rate `λ = (⟨v, ∇Ψ⟩_α)^+`; contour reflection on active components `v_α ← v_α - 2 (⟨∇Ψ, v⟩_α / ‖∇Ψ‖_α²) (∇Ψ)_α`; sticky at `x_i = 0` when a component hits zero; per-coordinate unstick at rate `κ_i |v_i|` restoring original velocity direction; half-normal velocity renewal for stuck components keeping sign at refreshment; active components `v_i ~ N(0,1)`; exponential refreshment at rate `λ_ref`. Sticky measure `μ(dx) = C e^{-Ψ(x)} ∏_i (dx_i + (1/κ_i) δ_0(dx_i))`. Snapshot output at fixed time spacing.

## Guarantees

| | |
| :--- | :--- |
| In theory | `bar_lam(s) ≥ λ(s)` on `[0,h]`, `bar_lam(s) = max(0, a + b s)`, certified by `f(s) ≤ f(0) + f'(0)s + (h²/2) sup|f''|` + sound interval enclosure of `f''`. Sound conservative interval fallback. `t_pole` exact for `-n log x` barrier + velocity towards wall. `h*` minimizes the stated efficiency objective on `(0, d_wall/|v|)`. SBPS invariant measure `μ` above (Bierkens et al. 2023 Prop. B.1); exact Dirac atoms at `0` in sticky coordinates. Asymptotic exactness (T2); certified zero-violation thinning (T1). |
| Where it can break | Deep expression graphs loosen 1D intervals (shorter horizons, more null events); interval arithmetic over-approximates (conservative, sound but loose); `sin`/`cos` enclosure conservative `[-1,1]`; first-order (not higher-order) Taylor model; no separate analytic stream for `1/g^p` (only log barrier) or non-coordinate `-n log g(x)`; `wall=0/positive-side` barrier forms only; pole-aware horizon applied in restricted synthetic form; scan-based event selection (not `O(log d)` heap); sticky atoms at `0` per coordinate only; sticky `κ` location-independent; refreshment prevents reducibility but slows mixing; log barrier requires `x_i - wall > 0`. |
| What the harness checks | Certified scalar + per-component affine majorants, dense-scan **zero violations**; certified `f''` interval enclosure (`gate_t1_certified_bounds`); symbolic vs. JAX `f(0), f'(0), ∇Ψ`; `t_pole` hazard inversion + closed form + Monte-Carlo; `h*` vs. independent dense scan; `sample_poisson_affine` vs. numeric inversion; log barrier + pole parse + barrier removal; `t_pole` formula; dispatch; output shape + atomic `0` cells + `check_no_nans`; `MeteredTarget` budget + `check_no_nans`; spike-and-slab inclusion probability; spike-and-slab lower-tail quantiles; diagonal log-barrier Gamma lower-tail diagonal quantiles + positivity; multivariate Gaussian moments + SWD; baseline comparison + wall-clock. |
| Measured | The author could not get a Colab VM. A later verification run of this harness (fresh Colab VM, JAX on CPU, `--no-log`, so not in `results.tsv`) passed all 12 held-in checks, including 0 thinning-bound violations over 36,018 checks, and 4 of 5 held-out checks. It **failed** `baseline_comparison_and_wallclock_2x`: wall 1.90 s against 0.73 s for the hand-derived bound (ratio 2.61, limit 2), though the error was lower (0.0072 against 0.0261). Gate: FAIL. Wall 27.6 s. |

## Files

- `autohorizon_spdmp.py`: symbolic expression DAG + interval arithmetic + JAX evaluation; `FactorGraph`; `ray_taylor_affine_majorant`; `pole_event_time` / `t_pole`; `pole_aware_horizon`; `sample_poisson_affine`; barrier + pole matchers; `dispatch`; `sticky_bps` / `sticky_bps_from_factor_graph`. Mutable.
- `harness.py`: verification harness; checks PASS/FAIL per check; `results.tsv` append; `--no-log`, `--status`, `--desc`, `--mode poc|baseline`. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline + PoC runs.

## Scope of this PoC

Skipped or simplified relative to GitHub issue #22 (nothing below is claimed as measured unless in Measured):

- **Full-scale benchmarks** Bierkens §4.1 (dense interacting SDE networks on $p^2-p$ interaction graphs), §4.3 (large-$N$ subsampled sparse logistic with control variates; here tested on synthetic targets), §4.4 (sparse Cholesky precision $XX^\top$ with exploding $1/X_{jj}$ hyperplanes; here tested on a diagonal $x>0$ log-barrier + `1/x^p` pole synthetic, not the full $p(p+1)/2$ sparse triangular Cholesky). Only acceptance tests checkable on synthetic targets in a few minutes of CPU.
- **Automatic subsampling control-variate bounds (Bierkens §4.3)**: per-datum Lipschitz bounds from IR + $O(1)$-in-$N$ subsampled Zig-Zag *not implemented*; `CertifiedRateBounder` here bounds full-data rates.
- **Dense auto-dispatch**: implemented as dependency analysis + `dispatch` returning `sticky_bps`; per-coordinate sticky Zig-Zag (`sticky_zigzag`) not implemented; SBPS runs regardless.
- **Event queue**: per-event scan over `d` components + scheduled sticking/unsticking/refresh instead of `$O(\log d)$` heap; correctness preserved, not the asymptotic complexity. Dispatcher records which structure *would* be chosen.
- **Taylor model**: certified first-order Taylor model + sound remainder via interval `f''`, not propagation of full Taylor-model arithmetic at every intermediate node; `sin`/`cos` interval enclosures conservative; integer `pow`, `exp`, `log`, `sqrt`, `div`, `mul`, `add`, `sub` supported; no `max`/`min`/abs nodes.
- **Log barriers**: exact analytic stream only for coordinate barrier `-n log(x_i - wall)` on `x_i - wall > 0`; `-n log g(x)` for non-affine/non-coordinate `g`, `1/g(x)^p` (non-coordinate), `0^+ / 0^-` half-open tagging simplified; pole-aware horizon tested standalone + wired in restricted form; pole *event* for `1/g^p` (non-log-barrier) not generated.
- **Pole-aware horizon**: numeric scan + refinement implementing the stated objective under a documented reading ($\bar\lambda_{\text{rem}}(h)$ horizon-dependent remaining-rate bound; `E[min(h,τ)]` under `λ_barrier(s) + \bar\lambda_{\text{rem}}(h)`); not verified against Bierkens' own implementation; `pole_aware` in SBPS truncates at walls and can scan `h*` when enabled.
- **Sticky measure**: `κ_i` location-independent (Bierkens §5.2 extension not attempted); atoms at `0` per coordinate; no coordinate-plane stickiness beyond per-axis; no sticky diagonal Cholesky preservation specifics; no jumps between non-neighboring sub-models.
- **Output**: snapshot stream; no explicit per-component occupancy accumulation in `sticky_bps` output (inclusion probability measured from snapshots); no `log_Z`.
- **Soundness**: certified *affine* bound + checks + dense scans; runtime checks are diagnostics, not a formal verified-remainder proof artifact; `n_bound_violations` counts numeric exceedances (`+1e-7` tolerance).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
