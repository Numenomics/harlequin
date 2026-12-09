# 115 · Sticky Release Rates for Interacting Inclusion Indicators

Sparse sticky Zig-Zag on mixed Lebesgue + Dirac face measures, where a pairwise Ising potential acts on the inclusion indicators $\eta_i=\mathbf 1_{x_i\neq0}$. A stuck coordinate leaves zero at a neighbour-dependent rate, and only the release clocks of its graph neighbours are touched when a site sticks or unsticks.

| | |
| :--- | :--- |
| Output | Mixed-face MCMC stream; exact event-interval occupation times (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact under positivity, reachability and non-explosion |
| Status | PoC. 8/8 checks pass on Colab. Held-out score 0.9916; the collapsed single-site Gibbs baseline scores 0.9962 at the same wall-clock |
| Score | `held_in_score`: checks passed / checks run. `held_out_score`: $\max(0,1-\text{max marginal err}-\text{max pairwise err}-\text{mask TVD})$ against exact enumeration. Higher is better |

## The idea

Let $f_S(x_S)$ be the full unnormalised density on face $S$ (active set $S$, inactive coordinates at zero), including slab and atom constants, the mask potential and any smooth potential restricted to the face. A stuck coordinate $i\notin S$ releases at

$$\kappa_i(x_S)=s_i\,\frac{f_{S\cup\{i\}}(x_S,0_i)}{f_S(x_S)},$$

with orientation $\pm1$ at probability ½ each. Flux balance across $x_i=0$: an active excursion hits zero from either side at rate $s_i f_{S\cup\{i\}}(x_S,0)/2$ per side; release leaves at rate $P_S\,\kappa_i$. A smooth potential with $U_{S\cup\{i\}}(x_S,0)=U_S(x_S)$ cancels. For independent Gaussian slabs and the Ising mask potential $\sum_i h_i\eta_i+J\sum_{(i,j)\in E}\eta_i\eta_j$,

$$\kappa_i=\frac{s_i\,p_i(0)}{A_i}\exp\Big(h_i+J\sum_{j\in N(i)}\eta_j\Big),$$

so $\kappa_i$ depends only on the neighbours' indicators. With $J=h=0$ it is the constant rate of ordinary sticky Zig-Zag.

`StickyMaskZigZag` keeps one event per site in a lazy heap (stale entries are dropped by version number):
- A stuck site holds its release clock.
- An active site holds its next boundary hit or Zig-Zag flip. For $U=x^2/2\tau^2$ and velocity $s v$, the flip rate is $s(a+st)^+/\tau^2$, $a=vx_0$, so the flip comes after $t=(-a+\sqrt{a^2+2\tau^2E})/s$.
- When site $j$ toggles, each stuck neighbour gets its new rate, and its clock is rescaled so that the hazard already accrued is kept: $T_{\rm new}=t+\kappa_{\rm old}(T_{\rm old}-t)/\kappa_{\rm new}$. No other site is touched, so each event costs $O(\deg\log d)$.
- `OccupationTime` integrates indicators, pairwise products, mask time and $x_i^2$ exactly over each event-free interval.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact face-flux release rate, local $O(\deg)$ rate updates with accrued hazard kept, and exact occupation-time estimators. Requires $0<\kappa_i<\infty$ on reachable faces, symmetric slabs with $p_i(0)>0$, $s_i>0$, finite-range potentials and non-explosion. |
| Where it can break | Hard masks or zero-trace faces (they need separate reachability moves); strong ferromagnetic $J$ (slow cluster switching: correct but slow); smooth potentials that do not factor over sites (the release rate is still exact, but active-face events are implemented only for independent Gaussian slabs). |
| What the harness checks | Every check uses unequal speeds $(0.5,1,2,1.5)$, slab scales, atom masses and fields:<br>• `kappa_release` on a density with a coupled smooth term against the closed form, with locality under non-neighbour changes<br>• $P_S\kappa_i=P_{S\cup i}s_ip_i(0)$ for all 32 face transitions against independent enumeration<br>• hand-computed residual-hazard rescale<br>• on a 3×3 grid, only the stuck neighbours are rescheduled and every cached rate stays exact<br>• hand-computed occupation integrals<br>• event budget<br>• the $J=h=0$ run: constant rates, zero neighbour rescales, $P(\eta_i)=1/(1+A_i)$, $E[x_i^2\mid\eta_i]=\tau_i^2$<br>• the $J=0.6$ run on a 2×2 grid ($T=60{,}000$): marginal and pairwise error $<0.02$, mask TVD $<0.04$, relative error of $E[x_i^2\mid\eta_i]$ $<0.05$. |
| Measured | Colab CPU, seed 0, 8/8 PASS, wall 31.0 s. Coupled run: marginal err 0.0014, pairwise 0.0030, mask TVD 0.0040, $x^2$ rel. err 0.0128; 205,237 events in 11.0 s; 0.39 neighbour rescales per event; max heap 22. $J=0$ run: marginal err 0.0031, TVD 0.0047, $x^2$ rel. err 0.0127, 0 neighbour rescales. Baseline, collapsed single-site Gibbs with the same 11.0 s: marginal 0.0008, pairwise 0.0008, TVD 0.0022 (360,099 sweeps). The baseline errors are 1.8–3.8× lower on this target. |

**What changed after review.** The old flip time used $\sqrt{a^2+2s\tau^2E}$, which is correct only at $s=1$. Every old check used $s=1$, so none of them could catch it. In a short trial with the old formula and the speeds above, the marginal error was 0.054 and the $x^2$ error 0.92, so it fails every new gate. Removed:
- the tautological checks: a second copy of the same enumeration compared to itself; "flux splits" of the form $0.5f-0.5f$; a smooth-cancellation test whose two sides were equal by construction
- the unused generic-density path and its budget wrapper
- duplicate scheduling code

`run()` and the tests now share one `set_active` toggle. The old row (`held_out 0.811`, thresholds 0.07/0.09/0.30, speed 1) stays in `results.tsv` for history.

## Scope of this PoC

- Active-face dynamics only for independent Gaussian slabs. Smooth coupled priors enter only the release-rate formula check.
- Grouped release clocks are not implemented.
- The acceptance sweep is not done: no coupling sweep toward long-lived clusters, no rare-mask residence times, no memory or cost per effective occupancy on growing grids, and no blocked Gibbs.
- The baseline samples the collapsed mask marginal directly. That is possible here only because the slabs integrate out in closed form, and it wins on this small target.
- Occupation estimators cover inclusion, pairwise, mask and $x^2$ functionals only. There is no reachability machinery for hard masks.

## Files

- `sticky_release_rates.py`: `kappa_release`, `PairwiseIsingSlabTarget`, `StickyMaskZigZag`, `OccupationTime`, `single_site_gibbs`. Mutable.
- `harness.py`: checks, exact enumeration, matched-wall-clock baseline, `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md). Source: GitHub issue #13.
