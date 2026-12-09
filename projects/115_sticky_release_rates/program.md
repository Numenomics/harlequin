# 115: Sticky Release Rates for Interacting Inclusion Indicators

You are researching **face-flux-balanced sticky release rates** for a sparse sticky Piecewise Deterministic Markov Process. Discontinuous finite-range binary mask potentials on inclusion indicators are combined with smooth potentials restricted to each active face. The proposal derives, for stuck coordinate $i\notin S$,

\[
\kappa_i(x_S)=s_i\,\frac{f_{S\cup\{i\}}(x_S,0_i)}{f_S(x_S)},
\]

and asks for exact local scheduling, not a global rescan.

## Setup

- **Representation**: MCMC stream / mixed-measure occupation-time output (`harness_mcmc_stream.py` base; custom mixed Lebesgue + Dirac checks | `T2` Asymptotically Exact)
- **Mutable file**: `sticky_release_rates.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Synthetic target**: independent symmetric two-sided Gaussian slabs on active coordinates, per-site Dirac atoms at zero on inactive coordinates, and pairwise Ising inclusion log-potential

\[
\sum_i h_i\eta_i + J\sum_{(i,j)\in E}\eta_i\eta_j,
\qquad \eta_i=\mathbf 1_{x_i\neq 0},
\]

on a small finite-range graph.  Separable Gaussian active-coordinate events are implemented; arbitrary smooth interactions are addressed at the exact release-rate cancellation check but are outside the full scheduler PoC.
- **Small-lattice truth**: enumerate all $2^d$ masks.  Per mask, integrate independent Gaussian slabs analytically; inactive sites contribute atom mass.  Independently constructed pure-NumPy enumeration checks marginal inclusion, pairwise inclusion, face-mask probabilities, and all per-face fluxes.

## Metric & Gates

- **Primary Metric** (higher is better in `results.tsv`): `held_in_score` is checks passed / checks run; `held_out_score` is
  `max(0, 1 - max_marginal_err - max_pairwise_err - mask_tvd)`.  The `baseline` row uses the matching accuracy score for a **single-site discrete Gibbs** baseline.
- **Hard Gate**:
  - Exact $\kappa_i=s_i f_{S\cup\{i\}}(x_S,0)/f_S(x_S)$ and smooth-boundary cancellation
  - Flux balance for every ordered face transition $S\leftrightarrow S\cup\{i\}$; incoming contributions from both signs; equal outgoing orientation weights
  - Local dependence only on inclusion indicators of $i$'s graph neighbors plus fixed slab/atom constants; non-neighbor checks
  - Constant per-coordinate $\kappa_i$ recovery for sticky Zig-Zag when mask coupling and per-site mask field are zero
  - Lazy event invalidation: when $j$ toggles, only currently stuck $i\in N(j)$ whose local key changed are candidates; only changed rates cause heap rescheduling; no non-neighbor version changes
  - Residual-hazard rescheduling, not restarting an independent exponential:
    $\mathcal H=\kappa_{\rm old}(T_{\rm old}-t)_+$,
    $T_{\rm new}=t+\mathcal H/\kappa_{\rm new}$
  - Equal release orientation probabilities; occupation-time marginals, pairwise inclusion, face masses, atomic time
  - PDMP occupation-time marginals and pairwise inclusion against exhaustive truth; accuracy thresholds `max_marginal_err < .07`, `max_pairwise_err < .09`, `mask_tvd < .30`
  - Finite outputs, `shared.gates.BudgetExceededError`, `check_no_nans`, `gate_tunable_stability`, `shared.gates.run_with_timeout`
  - Event budget `<= 250,000`, rate-evaluation budget `<= 500,000`, wall-clock `<= 600 s`; full harness target `< ~10 min`
- **Baseline**: single-site discrete Gibbs updates on inclusion indicators, same graph, coupling, field, $2^d$ exact target truth; no claim of matched wall-clock or evaluation budget.
- **Conditions**: strictly positive reachable traces; $\kappa_i>0$; symmetric two-sided slab with density $p_i$ and $p_i(0)>0$; $s_i>0$; finite-range graph; equal release orientation; stationary face densities including normalizers; smooth restriction satisfies $U_{S\cup\{i\}}(x_S,0_i)=U_S(x_S)$; trace regularity, local integrability, irreducibility/reachability of all supported faces, positive release, no hard constraints or zero-trace faces, and non-explosion.  Separate reachability moves are needed for violations.

## Research Directions

- **Face-flux derivation**: Differentiate the mixed-measure stationary flux across the zero hyperplane for coordinate $i$.  Smooth terms cancel when adding $i$ at zero because $U_{S\cup\{i\}}(x_S,0_i)=U_S(x_S)$.  Pairwise Ising changes cancel except incident edges on $i$; slab/atom normalization is coordinate-fixed; symmetry contributes equally from both incoming signs; symmetric release splits half to orientation $+1$ and half to orientation $-1$.
- **Local scheduler**: Store per-site exponential hazard targets and piecewise-constant rates.  On a rate change preserve residual hazard.  Cancel stale entries lazily by version; reschedule only stuck neighbors.  Heap operation $O(\log d)$; per event $O(\deg(i)\log d)$; inspect only incident edges for $\kappa_i$.
- **Grouped clocks**: not implemented.  Instrument unique local keys, rescheduling counts, stale pops, heap size, and invalidations per event to measure whether stuck sites sharing neighborhood configurations share clocks on growing grids.
- **Skipped acceptance sweep**: no sweep of Ising coupling to long-lived clusters; no rare-mask residence-time study; no memory or cost-per-effective-regional-occupancy measurements; no growing-grid comparison to single-site or blocked discrete Gibbs.
- **Scope**: see README `Scope of this PoC`.
