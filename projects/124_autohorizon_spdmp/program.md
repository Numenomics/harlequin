# 124: Automatic 1D Ray Taylor-Model Thinning, Pole-Aware Barrier Horizons & Sticky BPS (AutoHorizon-SPDMP)

You are researching **AutoHorizon-SPDMP** — a certified bound-compilation layer for
Sticky Piecewise Deterministic Monte Carlo.  Instead of hand-deriving per-model
Poisson rate bounds (`LinearRateBound`, `bound_horizon`, pole-avoiding horizons,
barrier event rules), analyze a sum-of-factors potential IR along each 1D ray
segment $x + s v$, $s \in [0, h]$, automatically certify affine Poisson
thinning majorants $\bar\lambda(s) = \max(0, a + b s)$, handle analytic
log-barrier event streams exactly, choose pole-aware horizons, and dispatch
dense / non-factorizing potentials to global-clock **Sticky Bouncy Particle
Sampler** (SBPS), which targets
$\mu(dx) = C e^{-\Psi(x)} \prod_i \bigl(dx_i + \tfrac{1}{\kappa_i}\delta_0(dx_i)\bigr)$
(mixed Lebesgue + Dirac atomic measure; Bierkens et al. 2023).

## Setup
- **Track**: Track P — PDMP / Sticky Sparse Inference (Proposal N4, Harlequin issue #22)
- **Representation**: MCMC stream on mixed Lebesgue + Dirac atomic measures (`mcmc_stream` | `T2` asymptotically exact + `T1` certified zero-violation thinning bounds)
- **Mutable file**: `autohorizon_spdmp.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Factor-graph IR**: scalar expression DAG factors in coordinates $x_0..x_{d-1}$; per-coordinate sticky rates $\kappa_i$ (`0` = non-sticky).
- **Targets (synthetic, verified against independent ground truth)**:
  - Held-in math: scalar + per-component Taylor soundness on synthetic potentials; certified remainder; symbolic vs. JAX derivatives; analytic log barrier; exploding pole; $t_{\text{pole}}$; $h^*$; affine Poisson sampling; dispatch; budgets.
  - Held-out distributional: product spike-and-slab inclusion + quantiles; 1D log-barrier Gamma ($\theta x - n\log x$) lower-tail quantiles; 2D coupled barrier ($\theta x_0 - n\log x_0 + (x_1-\rho x_0)^2/2$, exact Gamma x Gaussian moments); correlated 3D Gaussian; wall-clock vs hand-derived bounds.

## Metric & Gates
- **Primary Metric** (higher is better): fraction of harness checks passed per split.
- **Certified bound**: $\lambda_i(s) \le \max(0, a_i + b_i s) = \bar\lambda_i(s)$ on $[0,h]$, checked with dense scans; **zero violations** allowed; runtime `n_bound_violations == 0`.
- **Certified remainder** (scalar or per-component rate $f(s)$):
  $f(s) \le f(0) + f'(0) s + \tfrac{h^2}{2}\sup_{[0,h]}|f''|$;
  sound interval enclosure of $f''$ via symbolic second differentiation + interval arithmetic; then $a = f(0) + \rho$, $b = f'(0)$, $\rho = \tfrac{h^2}{2}\sup|f''|$.
- **Analytic log barrier**: potential contains $-n \log(x_i - wall)$ (requiring $x_i - wall > 0$); barrier contribution removed from ordinary rate scan; exact event stream.  With velocity component towards the wall, speed $|v_i|$, distance $x_{dist} = x_i - wall$, $E \sim \mathrm{Exp}(1)$:
  $t_{\text{pole}} = \dfrac{x_{dist}}{|v_i|}\bigl(1 - e^{-E/n}\bigr)$,
  equivalently $\int_0^{t_{\text{pole}}} \dfrac{n|v_i|}{x_{dist} - |v_i| s}\,ds = E$; **zero horizon magic constant**.
- **Pole-aware horizon**: for non-analytic remaining rate bound $\bar\lambda_{\text{rem}}(h)$, wall limit $d_{\text{wall}}/|v|$, analytic barrier rate $\lambda_{\text{bar}}(s)$,
  $h^* = \arg\min_{h \in (0, d_{\text{wall}}/|v|)} \dfrac{1 + \bar\lambda_{\text{rem}}(h)\,h}{\mathbb{E}[\min(h,\tau)]}$,
  checked against independent dense scan.
- **Exploding pole terms**: `1 / (x_i - wall)**p` or `(x_i - wall)**(-p)` factors flagged; no bound segment reaches a pole hyperplane; in PoC mode the sampler uses $h^*$ whenever a wall is within the default horizon.
- **Dispatch**: dependency analysis on factor scopes; dense / non-factorizing potentials (high edge density, high max degree, large factors, full-coordinate factors) return `sticky_bps`; sparse factorizations return `sticky_zigzag`.
- **SBPS event rules** (Bierkens et al. 2023 App. B.1): the rate is split into a thinned remainder clock $(\langle v, \nabla\Psi_{\rm rem}\rangle_\alpha)^+$, which reflects $v_\alpha \mapsto v_\alpha - 2\frac{\langle\nabla\Psi_{\rm rem}, v\rangle_\alpha}{\|\nabla\Psi_{\rm rem}\|_\alpha^2}(\nabla\Psi_{\rm rem})_\alpha$, and one exact clock per coordinate barrier, which flips $v_i$ (its gradient is along $e_i$); per-coordinate stick at $x_i = 0$ when hitting; unstick at rate $\kappa_i |v_i|$; unstick restores original velocity direction; refreshment at rate $\lambda_{\text{ref}}$; active components $v_i \sim N(0,1)$; stuck components renew velocity magnitude keeping sign.
- **Evaluation budgets**: `shared.gates.MeteredTarget` counts exactly one gradient per thinning candidate (reflections reuse it) and stops a run at its budget with `BudgetExceededError`; `check_no_nans`; `gate_t1_certified_bounds` on the $f''$ enclosure.
- **Baseline**: *Sticky BPS + hand-derived constant `LinearRateBound` + fixed `bound_horizon`* (mode `baseline`), vs. PoC *AutoHorizon certified affine + pole-aware* (mode `poc`); compare accuracy + wall-clock; acceptance check `wall_poc <= 2 * wall_base`, issue criterion wall-clock within $2\times$ of hand-derived bounds.

## Research Directions (issue N4 deliverables mapping)
1. **IR-driven 1D ray Taylor-model bounder** — `ray_taylor_affine_majorant` on `FactorGraph`; sound first-order Taylor model + certified remainder; scalar SBPS rate + per-component rates; conservative interval fallback.
2. **Analytic log-barrier / pole-aware horizon solver** — `match_log_barrier_coordinate`, `match_pole_coordinate`, `pole_event_time`, `pole_aware_horizon`, `sample_poisson_affine`, wall truncation; `log_barrier_factor`, `pole_factor`.
3. **Dense / non-factorizing auto-dispatch to Sticky BPS** — `dispatch`, `sticky_bps`, `sticky_bps_from_factor_graph`.
4. **Sticky BPS implementation** — `sticky_bps` global vector-velocity reflection clock + stick/unstick scheduling (scan-based heap simplification), refreshment, reflection, sticky atomic components, per-coordinate $\kappa_i$.
5. **Skipped / simplified** — see README "Scope of this PoC": automatic subsampling control-variate bounds (Bierkens §4.3); benchmarks §4.1 / §4.3 / §4.4 full-scale; sticky Zig-Zag implementation; $O(\log d)$ heap; full Taylor-model arithmetic propagation at intermediate nodes; non-coordinate $-n\log g(x)$ / $1/g(x)^p$ analytic streams; `0^+ / 0^-` half-open bookkeeping; pole-aware horizon applied in restricted synthetic form; certified-interval `sin`/`cos` conservative enclosure.
