# 115 · Sticky Release Rates for Interacting Inclusion Indicators

Sparse sticky Zig-Zag on mixed Lebesgue + Dirac face measures.  Coordinate $i$ is either *stuck* at zero (inactive) or active on face $S\ni i$; a stuck coordinate releases with a neighbor-dependent Poisson rate $\kappa_i(x_S)$ and symmetric two-sided orientation $v_i=\pm1$ with equal probability.  Pairwise Ising inclusion indicators $\eta_i=\mathbf1_{x_i\neq0}$ on a finite-range graph are added to smooth potentials restricted to each active face.

| | |
| :--- | :--- |
| Output | Mixed-face MCMC stream; event-interval occupation time for inclusion, pairwise inclusion, face mass, atomic/stuck time (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact under stated positivity, trace, reachability, regularity, and non-explosion conditions |
| Status | PoC. Measured results below are from the last real Colab harness run; no result is inferred from local partial checks |
| Score | `held_in_score`: checks passed / checks run. `held_out_score`: $\max(0,1-\mathrm{marginal\_err}-\mathrm{pairwise\_err}-\mathrm{mask\_TVD})$. Higher is better. `results.tsv` uses the existing Harlequin columns. |

## The idea

Let $S\subseteq\{1,\dots,d\}$ be active, let inactive coordinates be fixed at zero, and let $f_S(x_S)$ be the unnormalized joint density on face $F_S$ with respect to Lebesgue measure on $S$ and Dirac atoms at zero on $S^c$.  Include slab/atom normalization, inclusion potentials, smooth potentials restricted to $F_S$, and every other face-dependent constant.  For stuck $i\notin S$, the exact face-flux-balanced release rate is

\[
\boxed{\kappa_i(x_S)=s_i\,\frac{f_{S\cup\{i\}}(x_S,0_i)}{f_S(x_S)}.}
\]

The numerator is evaluated on face $S\cup\{i\}$ at $x_i=0$, holding $x_S$ fixed; all other inactive coordinates remain at zero.  This is precisely the release rate proposed in the issue.

### Face flux, both incoming signs, both outgoing orientations

Consider the transition $S\leftrightarrow S\cup\{i\}$ across $x_i=0$, conditioned on unchanged $x_S$.  Flux balance requires flow into the atom on $F_S$ from active excursions on $F_{S\cup\{i\}}$ to equal release flow out of the atom.  The slab at coordinate $i$ is symmetric two-sided: incoming contributions approaching zero from the negative side and from the positive side are equal.  No side is dropped.  Release at rate $\kappa_i$ sends orientation $v_i=+1$ with probability $1/2$ and $v_i=-1$ with probability $1/2$, matching both incoming signs.  With equal outgoing orientation weights and stationarity,

\[
P_S\,\kappa_i(x_S)
=F_{i,+}^{\rm in}(x_S)+F_{i,-}^{\rm in}(x_S)
=P_{S\cup\{i\}}\,\kappa_i^{\rm in}(x_S),
\]

and the expression above is obtained by substituting the boundary flux for $f_{S\cup\{i\}}(x_S,0_i)$.  The harness checks **detailed face fluxes**, not merely a scalar moment: for every $S$ and every $i\notin S$, it checks total incoming = outgoing, incoming positive + incoming negative, outgoing orientation $+1$ + outgoing orientation $-1$, per incoming sign, and per outgoing orientation, on all $2^d$ masks.

### What cancels; what remains local

If there is a common smooth potential $U$, restricted to each face, adding coordinate $i$ at zero on the right face preserves the boundary value:

\[
U_{S\cup\{i\}}(x_S,0_i)=U_S(x_S).
\]

Thus all smooth contributions cancel in the ratio.  They still determine active-face event scheduling; they are absent from the sticky boundary adjustment.  What remains is the change in discontinuous mask potential and fixed slab/atom constants.  For independent symmetric slabs and slab density $p_i$, $\kappa_i$ contains $s_i p_i(0)$ and inactive atom/slab normalization; no unrelated active coordinate is needed.

For a pairwise Ising inclusion mask, let $\eta_k=\mathbf1_{x_k\neq0}$.  A typical log-density contribution is

\[
\sum_i h_i\eta_i + J\sum_{(i,j)\in E}\eta_i\eta_j
\]

(or an equivalent reparametrization of per-site constants into $h_i$), plus a common smooth $-U_S(x_S)$.  Since only terms incident to $i$ can change when $\eta_i$ changes, $\kappa_i$ depends strictly on $\{\eta_j:j\in N(i)\}$, coordinate $i$'s fixed slab/atom constants, $s_i$, $J$, $h_i$, and incident potential conventions.  Non-neighbor inclusion changes cannot change $\kappa_i$.  The implemented `PairwiseIsingSlabTarget` uses independent $x_i\sim N(0,\sigma_i^2)$ on active sites, atom mass at zero on inactive sites, and log inclusion weight $+h_i\eta_i + J\sum_{(i,j)}\eta_i\eta_j$; ferromagnetic attraction corresponds to $J>0$.

### Exactly constant-$\kappa$ recovery

Set mask coupling $J=0$, per-site mask field $h_i=0$, no other mask potential, and fixed slab/atom constants.  Then $\kappa_i(x_S)=\kappa_i$ is independent of every other inclusion indicator.  With unit atom mass, symmetric unit-variance Gaussian slab $p_i(0)=1/\sqrt{2\pi}$, speed $s_i=1$, $\kappa_i=1/\sqrt{2\pi}$.  With per-site atom mass $A_i$, speed $s_i$, slab density $p_i(0)$, the recovered constant is $\kappa_i=s_i p_i(0)/A_i$.  Neighbor toggles cause no rescheduling of stuck neighbor release clocks.  This includes recovery of ordinary constant-$\kappa$ sticky Zig-Zag; the implemented harness checks exact rate equality and scheduler locality, while general constant-$\kappa$ sticky Zig-Zag theory supplies the stationary independent-slab limit.

## Lazy event scheduler

Each site has one currently scheduled event in a CPU min-heap.  Stuck sites hold release clocks; active sites hold their next boundary or smooth event.  Events store `(time, site, kind, version)`.  A reschedule increments `version[i]`; obsolete heap entries are not physically removed but are discarded lazily when popped.  No global scan or heap rebuild occurs on a neighborhood change.

A release clock for stuck $i$ has piecewise-constant rate $\kappa_i$.  If currently scheduled event time is $T_{\rm old}$, current time is $t$, old rate is $\kappa_{\rm old}$, and a neighbor changes $\kappa_{\rm new}$ at $t$, accumulated hazard has reduced the remaining hazard to

\[
\mathcal H=(T_{\rm old}-t)_+\kappa_{\rm old}.
\]

Rather than drawing a fresh exponential, reschedule

\[
T_{\rm new}=t+\frac{\mathcal H}{\kappa_{\rm new}}.
\]

A **sticking** site $j$ cancels its active event, creates a fresh release clock, and removes $j$ from the stuck-neighbor set.  An **unsticking** site $j$ cancels its release event, starts an active event at $x_j=0$ with fresh orientation, and adds $j$ to the active set.  Site $j$ schedules its own event separately.  The release rate's inactive value at $j$ does not enter $\kappa_i$ except through $j\in N(i)$ inclusion.

When any site $j$ sticks or unsticks, the only stuck neighbor release clocks whose local key can change are $i\in N(j)$, $i\neq j$.  The scheduler captures keys before toggling $j$, checks only $N(j)$ afterwards, and reschedules a neighbor only when its key changed; it then checks whether the numeric rate changed to avoid useless heap churn.  Unchanged keys, active sites, and non-neighbors are untouched.  This checks **only release clocks whose neighborhood configuration changed**, not all $d$ sites.  Smooth active events and release hitting events at $j$ are scheduled independently of this neighbor-release invalidation.

For bounded degree, rescheduling at most $\deg(j)$ neighbors costs $O(\deg(j)\log d)$ heap operations; evaluating pairwise-Ising rates inspects only incident edges.  Total per-event update cost is $O(\deg\log d)$ under the finite-range/locality conditions, versus $O(d\log d)$ global invalidation.  Heap storage is $O(d)$ live entries plus lazily cancelled stale entries, bounded in these runs by `max_heap_size`.  Instrumentation records `n_clock_invalidations`, `n_release_reschedules`, `n_neighbor_release_invalidations`, `n_clock_invalidations`, `stale_heap_pops`, `heap_pushes`, `heap_pops`, `kappa_evaluations`, invalidations per event, and maximum heap size.

**Grouped release clocks are not implemented.**  The scheduler records which stuck sites share local neighborhood keys so a follow-up can evaluate grouped exponential clocks / common rate pools for reducing heap churn on large lattices, but no grouped-clock sampler is claimed.

## Occupation-time estimator

On every event-free interval, inclusion is constant.  `OccupationTime` accumulates, for elapsed $\Delta t$,

- per-site active time $\int \eta_i(t)\,dt$ and atomic/stuck time $\int(1-\eta_i(t))\,dt$;
- pairwise co-active time $\int \eta_i(t)\eta_j(t)\,dt$;
- per-mask time $\int \mathbf1_{\eta(t)=m}\,dt$ on small lattices (optionally disabled).

Dividing by total sampled time gives $\mathbb E[\eta_i]$, $\mathbb E[\eta_i\eta_j]$, pairwise inclusion probabilities, face probabilities, and atomic probabilities.  The output representation remains mixed Lebesgue on active faces + Dirac atoms at zero: inclusion occupation is checked against exact atomic/face mass; event-interval accumulation itself uses no discretization inside event-free intervals.  Burn-in is excluded; sample intervals are clipped exactly at burn-in and run end.  Arbitrary mixed-measure functional occupation for smooth test functions on active coordinates is outside this PoC; inclusion observables are implemented and verified.

## Verification harness

```bash
(cd projects/115_sticky_release_rates && uv run python harness.py --no-log)
```

CLI: `--status`, `--desc`, `--notes`, `--no-log`, `--seed`.  Without `--no-log`, append a `baseline` row and a PoC row (`ok`/`gate_fail`, or `--status`) to `results.tsv`; columns match Harlequin: `timestamp`, `git_commit`, `status`, `held_in_score`, `held_out_score`, `gate_pass`, `wall_sec`, `notes`.  A `GATE FAIL` exits nonzero.  `shared.gates.BudgetExceededError`, `shared.gates.TimeoutError`, `shared.gates.run_with_timeout`, `check_no_nans`, `gate_tunable_stability`, event budget `MAX_EVENTS`, rate-evaluation budget `MAX_LOG_DENSITY_EVALS`, wall target, and per-check evaluation instrumentation are used.

Checks printed as `PASS`/`FAIL`, one per check:

1. `face_flux_formula_and_locality`: independently reconstruct $\kappa_i$; numerical formula error; non-neighbor independence; optimized local evaluation equals generic evaluation.
2. `smooth_potential_cancellation`: add a smooth restricted potential satisfying $U_{S\cup\{i\}}(x_S,0_i)=U_S(x_S)$; verify $\kappa_i$ unchanged.
3. `exhaustive_2d_face_flux_balance_and_probabilities`: enumerate all $2^4$ masks; analytically integrate independent Gaussian slabs per mask; independently reconstruct exact analytic per-mask weights; check marginal inclusion, pairwise inclusion, face-mask probabilities; verify all per-face detailed fluxes for every $S,i\notin S$; both incoming signs; both outgoing orientations.
4. `constant_kappa_sticky_zigzag_reduction`: $J=0$, mask field $0$; check per-coordinate constant $\kappa_i$ across reachable masks and unchanged neighborhoods; check no neighbor clock invalidation; scheduler reduction to constant-$\kappa$ sticky Zig-Zag.
5. `lazy_scheduler_residual_hazard`: hand-computed rate-change reschedule $\kappa_{\rm old}=1,\kappa_{\rm new}=2,T_{\rm old}=10,t=4\Rightarrow T_{\rm new}=7$; no independent clock restart; version invalidation.
6. `neighbor_dependent_release_invalidation_locality`: $3\times3$ grid, center toggle; changed stuck neighbors only; no non-neighbor version changes; active sites not rescheduled; key-change instrumentation.
7. `occupation_time_estimator`: independently known intervals; marginal, pairwise, mask, atomic time; clipping semantics covered by construction.
8. `evaluation_budget_enforced`: `BudgetedLogFaceDensity` rejects a second call at `max_evals=1` using `shared.gates.BudgetExceededError`; scheduler event/rate budgets are separately enforced.
9. `pdmp_occupation_vs_exhaustive_and_baseline`: separable Gaussian + pairwise Ising on $2\times2$; $J=.5$; run sticky Zig-Zag burn 20 + sample 200; compare max marginal error `<.07`, max pairwise error `<.09`, mask TVD `<.30`; compare **single-site discrete Gibbs** (`n_sweeps=200`, `burn_in_sweeps=50`, `thin=1`, matched graph/coupling/field) errors on same truth.  Report PoC vs baseline numbers; no claim PoC wins in matched budgets or wall time.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact face-flux release rate; stationarity on supported mixed faces; local finite-range invalidation; $O(\deg\log d)$ scheduler updates; no restarting of accumulated hazard; equal incoming/outgoing signs and orientations; constant-$\kappa$ reduction; exact event-interval occupation for inclusion observables. |
| Positivity | $f_S(x_S)>0$, $f_{S\cup\{i\}}(x_S,0_i)>0$, and hence $0<\kappa_i(x_S)<\infty$ on every reachable stuck configuration; slab density at zero $p_i(0)>0$; atom mass $A_i>0$; speeds $s_i>0$; no $0/0$, hard masks, or zero-trace faces. |
| Trace regularity | Smooth restricted potentials satisfy $U_{S\cup\{i\}}(x_S,0_i)=U_S(x_S)$; slab/atom constants are fixed per coordinate; finite-range potentials; integrable active-face potentials; local rate functions are finite with no accumulation of boundary hits; no singular trace changes beyond the sticky zero boundary. |
| Irreducibility | Every supported face/mask and required sign excursion is reachable; positive sticking and release; positive orientation weights; positive slab mass around zero; mask transitions cannot be blocked by hard constraints; inaccessible faces are excluded; zero-trace or hard-mask cases require separate reachability moves. |
| Non-explosion | Total event hazard in finite time is finite; rates are locally bounded along trajectories / on compacts with integrable bounds; no finite-time accumulation of infinitely many sticks/releases; finite-range pairwise Ising plus regular smooth restrictions suffice with appropriate global integrability; harness `max_events` is an evaluation safeguard, not a proof. |
| Where it can break | Violated positivity or reachability; zero trace; hard masks; discontinuities beyond inclusion-at-zero; non-symmetric slab; unequal orientation; mask potentials with infinite range; singular smooth potentials; non-local rate changes; boundary accumulation; stiffness/long-lived clusters (slow, not incorrect); numerical overflow in $\kappa$; arbitrary smooth scheduling not implemented in this PoC. |
| What the harness checks | Core claims above on synthetic targets, independent exhaustive ground truth, scheduler correctness, occupation accuracy, exact reduction, budget enforcement, simple baseline comparison. |
| Measured | See **Measured results** and `results.tsv`, generated only from real Colab runs. |

## Measured results

**Final real Colab run** (fresh VM, JAX on CPU, 2026-12-09 UTC; full harness; no `--no-log`).  All checks were evaluated, not merely constructed.  `results.tsv` contains the `baseline` row and PoC `ok` row from this run.  The remote checkout has no `.git`, so its `git_commit` field is `unknown`; the final local commit SHA is reported separately.  Nothing below comes from local partial checks.

| Check | Measured result | Outcome |
| :--- | :--- | :--- |
| `face_flux_formula_and_locality` | `formula_err=0`, `nonneighbor_err=2.22e-16`, `local_eval_err=2.22e-16`; non-neighbor `2`; `kappa=.887862` | PASS |
| `smooth_potential_cancellation` | `smooth_cancellation_err=0`; `kappa=.595152` | PASS |
| `exhaustive_2d_face_flux_balance_and_probabilities` | `masks=16`, `face_transitions=32`, `max_flux_err=1.25e-16`, `max_outgoing_balance_err=6.25e-17`, `max_incoming_balance_err=0`, `marginal_err=0`, `pairwise_err=0`, `face_tvd=0` | PASS |
| `constant_kappa_sticky_zigzag_reduction` | `max_rate_err=3.89e-16`, `checks=68`, `no_neighbor_invalidations=true` | PASS |
| `lazy_scheduler_residual_hazard` | scheduled `7`, expected `7`, `err=0` | PASS |
| `neighbor_dependent_release_invalidation_locality` | `site=4`, `deg=4`, `rescheduled=[1,3,5,7]`, `key_changed=[1,3,5,7]`, `nonneighbor_unaffected=true`, `candidates=[1,3,5,7]` | PASS |
| `occupation_time_estimator` | `inclusion_err=0`, `pairwise_err=0`, `mask_err=0`, `atom/stuck` identity checked, masks checked | PASS |
| `evaluation_budget_enforced` | over-budget second call rejected with `BudgetExceededError`, `eval_count=1`; event/rate budgets implemented | PASS |
| `pdmp_occupation_vs_exhaustive_and_baseline` | below | PASS |

**PDMP vs exhaustive + baseline**, separable Gaussian + pairwise Ising on $2\times2$, $J=.5$, $h=0$, unit slab/atom/speed, all $2^4$ exact masks; burn 20 + sample 200; `seed=0`:

| Estimator | Max marginal error | Max pairwise error | Face-mask TVD | Accuracy score |
| :--- | ---: | ---: | ---: | ---: |
| **PoC sticky Zig-Zag occupation** | `.0492` | `.0492` | `.0905` | `.8111` |
| **Single-site discrete Gibbs** baseline | `.0292` | `.0344` | `.1018` | `.8346` |

Passing checks require PoC max marginal `<.07`, max pairwise `<.09`, face-mask TVD `<.30`; **no baseline-win check**.  The simple baseline was more accurate on this short run's reported marginal/pairwise/face-mask errors; this does **not** establish a scaling advantage.  No matched wall-clock or evaluation budget is claimed.  Fixed-run scheduler measurements: `events=665`, `kappa_evals=485`, `log_density_evals=0`, `clock_invalidations=1189`, `n_neighbor_release_invalidations=260`, `invalidations_per_event=1.788`, `stale_heap_pops` recorded, `max_heap_size` recorded; PoC component wall `.03s`, baseline component wall printed `.00s`; total harness wall `.49s`.  Baseline updates = `1000`.  Full harness `checks=9/9`, `held_in_score=1`, `held_out_score=.811128`, `wall=.49s`, `gate_pass=true`; `results.tsv` PoC `held_in_score=1`, `held_out_score=.811128`.  Harness scoring calls `mask_tvd`, `check_no_nans`, `gate_tunable_stability`, `BudgetExceededError`, `run_with_timeout`, `shared` float64.

**Whether the issue's central claim held up.**  The exact derivation is **confirmed**: face-flux release rate, both incoming signs, equal orientations, smooth cancellation, pairwise-Ising locality, constant-$\kappa$ reduction, correct local neighbor invalidation, residual-hazard rescheduling, and occupation-time correctness all passed independent checks.  On the stationary synthetic PDMP test, accuracy against exhaustive truth passed its stated thresholds.  But the stronger performance claims are **not established by this PoC**: no grouped clocks, no long-lived-cluster sweep, no rare-mask analysis, no scaling/memory/cost-per-effective-occupancy measurements, no blocked Gibbs comparison, and no matched-budget PoC win.  Arbitrary smooth scheduling and several reachability/regularity cases remain outside scope.  The simple baseline was not consistently worse on the short fixed test; a negative comparison is reported rather than hidden.

## Scope of this PoC

Implemented faithfully:

- Exact $\kappa_i(x_S)=s_i f_{S\cup\{i\}}(x_S,0_i)/f_S(x_S)$ evaluation for arbitrary user-supplied `log_face_density`.
- CPU lazy event scheduler with per-site versioned cancellation, fresh sticky/release transitions, equal orientation, neighbor-only release invalidation, local keys, residual-hazard rescheduling, event instrumentation, and occupation-time accumulation.
- Full separable-Gaussian slab + pairwise-Ising inclusion PDMP on finite graphs; exact event scheduling for separable Gaussian active coordinates; sticky boundary and release scheduling driven by the exact neighbor-dependent $\kappa_i$; per-site speeds, slab scales, atom mass, field, Ising coupling.
- Analytic small-lattice exhaustive checks and single-site discrete Gibbs baseline.

Simplified or skipped:

- **Arbitrary smooth spatial interactions:** `kappa_release` verifies exact smooth cancellation, and the release rate remains correct, but full smooth active-event scheduling is implemented only for separable Gaussian slabs, not arbitrary smooth potentials or coupled Gaussian smooth priors.  The issue's claimed general smooth spatial PDMP sampling is not fully implemented.
- **Common smooth potential numeric run:** cancellation is checked symbolically/numerically at the boundary; no full sampling run on a nontrivial smooth coupled target.
- **Grouped release clocks:** not implemented; only locality/stale-churn instrumentation and analysis hooks.  No claim that grouped scheduling was measured on large lattices.
- **Acceptance sweep:** no sweep of Ising coupling toward long-lived clusters; no rare-mask residence times; no memory measurement; no cost per effective regional occupancy; no growing-grid comparison; no blocked discrete Gibbs; no matched-budget win claim.  Baseline is only single-site discrete Gibbs on fixed $2\times2$ synthetic truth.
- **General measure output:** occupation-time estimator covers inclusion, pairwise inclusion, face mass, atomic/stuck time; it does not implement arbitrary mixed Lebesgue + Dirac test-function occupation.
- **Reachability:** no extra moves for hard masks, zero-trace faces, inaccessible clusters, or constrained masks; strictly positive locality conditions are required.
- **Conditional slab checks:** harness verifies independent symmetric two-sided Gaussian slabs; it does not prove general slab regularity.  Non-explosion, irreducibility, and trace conditions are stated, not established for arbitrary targets.
- **Production performance:** no GPU, distributed, JIT, grouped heap, sparse lattice-scale, rare-event, or memory-optimized implementation.  `O(deg log d)` refers to scheduler invalidation/rate locality under bounded degree, not total cost independent of smooth potential evaluation.
- **Full issue scope:** no real-posterior benchmark, no `cascade_pdmp.rs` integration, no upgrades outside `projects/115_sticky_release_rates`.

## Files

- `sticky_release_rates.py`: exact release-rate formula; `PairwiseIsingSlabTarget`; local pairwise-Ising evaluation; `StickyMaskZigZag`; lazy `_HeapEvent` scheduler; `_reschedule_release_rate`; occupation-time accumulator; `BudgetedLogFaceDensity`; `single_site_discrete_gibbs`.  Mutable PoC implementation.
- `harness.py`: executable independent verification, budgets, PASS/FAIL checks, baseline + PoC logging.  Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline row plus PoC row(s) from real runs; no local scaffold results.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).  Source proposal: GitHub issue #13 in `Numenomics/harlequin`.
