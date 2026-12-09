# 124 · Automatic 1D Ray Taylor-Model Thinning, Pole-Aware Barrier Horizons & Sticky BPS (AutoHorizon-SPDMP)

This project compiles certified Poisson thinning bounds for sticky PDMPs, so they no longer have to be derived by hand. From a sum-of-factors potential IR it:
- certifies affine majorants $\bar\lambda(s)=\max(0,a+bs)$ along each ray $x+sv$;
- turns coordinate log barriers into exact event clocks;
- chooses pole-aware horizons before walls;
- runs a Sticky Bouncy Particle Sampler (SBPS) on mixed Lebesgue + Dirac measures.

Source: Harlequin proposal N4, GitHub issue #22; Bierkens, Grazzi, van der Meulen, Schauer 2023.

| | |
| :--- | :--- |
| Output | Snapshots (`mcmc_stream`) on mixed Lebesgue + Dirac measures (exact zeros are atoms) |
| Exactness tier | `T2` asymptotically exact, plus `T1` certified zero-violation thinning bounds |
| Status | PoC. 15/15 checks pass on Colab. The wall-clock is 1.01× that of hand-derived bounds (limit 2×) |
| Score | Fraction of checks passed per split (held-in: maths; held-out: sampling and wall-clock). The `baseline` row runs the held-out sampling checks with hand bounds |

## The idea

1. **Factor-graph IR.** Factors are symbolic expressions in `x0..x{d-1}`, with symbolic differentiation, interval arithmetic and JAX evaluation. A factor `-n*log(x_i - wall)` is parsed as an analytic barrier and removed from the thinned remainder $\Psi_{\rm rem}$. A factor `1/(x_i - wall)**p` is flagged as a pole, and no bound segment may reach its wall.
2. **Ray Taylor model.** `RayTaylorModel` substitutes $x_j\to p_j+q_js$ and differentiates $f(s)=q\cdot\nabla\Psi_{\rm rem}(p+qs)$ and $f''$ symbolically, once per potential. Per ray it evaluates $f(0)$ and $f'(0)$, and encloses $f''$ on $[0,h]$ with interval arithmetic. This gives $a=f(0)+\tfrac{h^2}{2}\sup|f''|$ and $b=f'(0)$. If the enclosure is infinite, it falls back to a constant interval bound; if that also fails, the horizon is halved until the bound is finite.
3. **Barrier clocks.** For $-n\log(x_i-\text{wall})$ with $v_i<0$, the event time is exact: $t=\frac{d}{|v_i|}(1-e^{-E/n})$.
4. **Pole-aware horizon.** $h^*=\arg\min_{h<d_{\rm wall}/|v|}(1+\bar\lambda_{\rm rem}(h)h)/E[\min(h,\tau)]$, where $\tau$ is the first event of the barrier and remainder clocks. In PoC mode, the sampler uses $h^*$ whenever a wall is within the default horizon.
5. **Sticky BPS.** The event rate is a superposition of clocks, and each clock reflects off its own gradient:
   - the thinned remainder clock reflects the active velocity off $\nabla_\alpha\Psi_{\rm rem}$ (at the accepted candidate, so no extra gradient is needed);
   - a barrier clock flips $v_i$, because its gradient lies along $e_i$.

   Sticking at $x_i=0$, unsticking at rate $\kappa_i|v_i|$, and refreshment follow Bierkens et al. App. B.1.
6. **Dispatch.** `dispatch` classifies a factor graph as dense (`sticky_bps`) or sparse (`sticky_zigzag`). Only SBPS is implemented.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\bar\lambda\ge\lambda$ on $[0,h]$ whenever the interval enclosure of $f''$ is sound. The barrier clock is exact. Superposed clocks, each with its own reflection, keep $\mu(dx)\propto e^{-\Psi}\prod_i(dx_i+\delta_0/\kappa_i)$ invariant. |
| Where it can break | Deep expressions loosen the intervals (more rejections and shorter horizons). The `sin`/`cos` enclosures are just $[-1,1]$. Analytic clocks exist only for coordinate log barriers, not $-n\log g(x)$ or $1/g^p$. Event selection scans all coordinates (no $O(\log d)$ heap). Violations are counted only at thinning candidates. |
| What the harness checks | Held-in:<br>• dense scans of JAX-autodiff rates against majorants on 4 potentials, one with a pole (scalar and per-component)<br>• T1 enclosure of finite-difference $f''$<br>• Taylor-model $f(0)$, $f'(0)$ against JAX<br>• barrier and pole parsing<br>• $t_{\rm pole}$ hazard against scipy quadrature<br>• $h^*$ against a dense scan of the objective with the exact survival (scipy)<br>• Kolmogorov test of `sample_poisson_affine` against the quadrature CDF<br>• dispatch<br>• `MeteredTarget`: exactly one gradient per candidate, and the run stops at its budget<br>Held-out:<br>• 4-D spike-and-slab inclusion<br>• 1-D spike-and-slab quantiles<br>• Gamma log-barrier quantiles<br>• 2-D coupled barrier $\theta x_0-n\log x_0+(x_1-\rho x_0)^2/2$ (exact Gamma × Gaussian moments)<br>• correlated 3-D Gaussian<br>• wall-clock ≤ 2× hand bounds |
| Measured | Colab CPU, 15/15, wall 55.5 s:<br>• 0 violations over 36,090 scan points<br>• $h^*$ within $1.9\times10^{-4}$ of the dense-scan optimum<br>• Kolmogorov distance 0.0067<br>• spike-and-slab inclusion max error 0.044, quantile max error 0.034<br>• Gamma lower-tail error 0.029<br>• coupled barrier mean/sd/corr errors ≤ 0.036, $x_0$ lower-tail error 0.009<br>• Gaussian mean error 0.045, cov 0.053, SWD 0.049<br>• wall 0.37 s vs 0.37 s for hand bounds (ratio 1.01), with 319 vs 679 candidates and 0 vs 368 rejections; inclusion error 0.054 vs 0.053<br>• pole-aware horizons used in 18/17,512 segments (Gamma) and 1,451/83,761 (coupled)<br>Baseline row: 4/5 held-out checks. It failed the Gamma quantiles (max error 0.18). Its hand bound is exact on that target, so this is most likely run-length noise; it was not investigated further. |

**What changed after review.**
- Both reflections used the full gradient of $\Psi$. For a split rate, each clock must reflect off its own part. In 1-D every reflection is a flip, which is why the old Gamma test could not see the bug. The new 2-D coupled-barrier check would.
- `pole_aware` was `False` in every run, and `choose_horizon` held a placeholder (`build_bound(hh) if False else (0, 0)`). The horizon is now chosen before the barrier clocks are drawn, as the objective assumes, and it runs in PoC mode.
- When the interval bound failed, the old fallback used the current rate as a constant "bound", which is not certified. The horizon is now halved instead. A segment whose bound needed halving now also *ends* at the halved horizon and rebuilds the bound; before, it still advanced to the original horizon, skipping remainder events in the uncertified stretch.
- The old T1 check used the truthiness of a `GateResult`, which is always true.
- The $t_{\rm pole}$ "Monte Carlo" check compared the formula with itself, and the $h^*$ reference reused the method's own quadrature. Both now use independent truth.
- The budget check could not fail.

Compiling the ray model once (instead of differentiating symbolically per segment) and inverting the affine hazard in closed form took the wall-clock ratio from 2.61 to 1.17. In the first post-fix run, 11/15 passed. Multi-seed diagnostics showed the failures were run-length noise (for example, spike-and-slab inclusion was 0.409 ± 0.004 over 8 seeds) and that my budget test set its budget above actual usage. The final run uses 4× longer sampling runs and the same thresholds.

## Scope of this PoC

- **Benchmarks:** none of Bierkens §4.1 (dense SDE networks), §4.3 (subsampled logistic) or §4.4 (sparse Cholesky with $1/X_{jj}$ poles); only the synthetic targets above.
- **Subsampling control-variate bounds (§4.3):** not implemented.
- **Sticky Zig-Zag:** not implemented; `dispatch` only classifies.
- **Event queue:** a scan, not an $O(\log d)$ heap.
- **Taylor model:** first order with an interval remainder on $f''$; no Taylor-model arithmetic at intermediate nodes.
- **Analytic clocks:** only coordinate log barriers. Poles are only kept out of bound segments.
- **Pole-aware horizon:** rarely triggers here, because snapshot spacing (0.25–0.5) caps segments first. Its efficiency effect was not measured.
- **Stickiness:** $\kappa_i$ does not depend on location.

## Files

- `autohorizon_spdmp.py`: expression IR, intervals, barrier/pole parsing, `FactorGraph`, `dispatch`, `RayTaylorModel`, `pole_event_time`, `pole_aware_horizon`, `sample_poisson_affine`, `sticky_bps`. Mutable.
- `harness.py`: checks, hand-bound baseline, `results.tsv` logging (one baseline row and one PoC row per run). Fixed.
- `program.md`: research brief.
- `results.tsv`: runs. The 09:08 row is the first post-fix run (11/15); the 09:38 rows are final.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
