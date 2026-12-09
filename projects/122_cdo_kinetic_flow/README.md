# 122 · Symplectically Split Continuous–Discrete–Ordinal Kinetic Flow (CDO-Kinetic Flow)

A branchless, non-reversible Markov kernel for mixed-measure posteriors on
$\mathbb{R}^{d_c}\times\mathbb{Z}^{d_o}\times\prod_m\{1,\dots,K_m\}$ that uses a
**persistent ordinal momentum** to glide coherently across wide count lattices
instead of diffusing with $\pm1$ random walk. One step is the symmetric Strang
split "continuous half-step → categorical Gibbs → persistent ordinal glide →
continuous half-step".

| | |
| :--- | :--- |
| Output | Correlated mixed-state chains (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact w.r.t. $\mathrm{Leb}^{d_c}\otimes\mathrm{Count}^{d_o+d_{\mathrm{cat}}}$ |
| Status | PoC. All 10 checks PASS. Kinetic TVD 0.0062 vs baseline 0.0182; wide-lattice MinESS/eval 1.184 vs 0.133 (8.9× higher) |
| Score | Held-in $-\mathrm{TVD}_{kc}-\max_c|\hat p(c)-p(c)|-0.02\,\mathrm{wall}$; held-out $\mathrm{MinESS}/1\mathrm{k}\,\mathrm{evals}-0.5\,\mathrm{rel.var.err}-0.02\,\mathrm{wall}$. Higher is better |

## The idea

Real mixed-measure posteriors combine continuous effects, unbounded integer or
ordinal latent counts, and unordered categorical indicators. Existing kernels
treat the count coordinates as unordered categories (losing their linear
order) or use reversible $\pm1$ proposals (diffusive on wide lattices).
`cdo_kinetic_flow.py` augments the state with continuous momentum
$p\in\mathbb{R}^{d_c}$ and persistent ordinal momentum
$m\in\{-1,+1\}^{d_o}$ and applies:

1. **Continuous half-step** — fixed-$L$ leapfrog on $(x,p)$ at fixed $(k,c)$,
   with a ChEES-style persistent momentum (flip on MH rejection) and an exact
   MH correction on the true potential.
2. **Persistent ordinal lattice glide** — for each count coordinate $j$,
   propose $k_j\mapsto k_j+m_j$ with Metropolis probability
   $\min(1,e^{\Delta_j})$, $\Delta_j=\ell(x,k+m_je_j,c)-\ell(x,k,c)$. Accept
   **keeping** $m_j$; on rejection **bounce** $m_j\mapsto-m_j$. A small
   probability $\eta_{\mathrm{ord}}\ll1/2$ flips $m_j$ to prevent trapping.
   The accept-keep / reject-bounce lifting satisfies skew detailed balance
   under the momentum-flip involution $S(k,m)=(k,-m)$, so its marginal on $k$
   is exact; persistence makes the $k$-trajectory ballistic rather than
   diffusive.
3. **Categorical update** — exact conditional Gibbs on each small unordered
   block.
4. **Second continuous half-step**.

All factors preserve $\tilde\pi(x,k,c,m)=\pi(x,k,c)\,2^{-d_o}$; their composition
therefore has the exact target as its $(x,k,c)$ marginal (Tier 2). The kernel is
branchless and batched with `jax.lax.scan`, and runs in `float64`.

## Guarantees

| | |
| :--- | :--- |
| In theory | The lattice map $\phi(k,m)=((k+m)\bmod K,-m)$ is an involution; the accept-keep/reject-bounce glide satisfies skew detailed balance w.r.t. $S(k,m)=(k,-m)$ and preserves $\tilde\pi$ exactly, including under the measure-preserving momentum refresh. HMC and conditional Gibbs each preserve the target conditional. Tight $(x,k)$ coupling can be handled by an optional conditional-centering translation $x\mapsto x+\hat\mu(k',c)-\hat\mu(k,c)$ (unit Jacobian, exact MH ratio). |
| Where it can break | The skew-detailed-balance property holds for the $\eta_{\mathrm{ord}}=0$ lifting; the extra refresh preserves stationarity but not skew balance. Strong $(x,k)$ coupling with no centering shift gives near-zero ordinal acceptance. High-epistasis categorical blocks still need multi-flip moves. A finite ring stand-in is used for the wide lattice instead of unbounded $\mathbb{Z}$ (simplification, below). |
| What the harness checks | Involutivity (exact), enumerated glide transition-matrix stationarity and skew balance ($<10^{-10}$), mixed-target TVD and category error against the analytic discrete marginal ($<0.02$), T2 `gate_asymptotic_exact` on SWD/moment error, wide-lattice MinESS/eval ratio vs reversible baseline ($>1.5$), coupled-target acceptance with/without centering, `CountedTarget` budget, zero NaNs, wall cap 480 s. |
| Measured | Held-in (`mixed_enum_4x2`): TVD 0.00619 (baseline 0.01820), category-prob error 0.00310 (baseline 0.01119), $x$-mean error 0.0346, SWD 0.0294, moment error 0.0131, 560,000 evals. Held-out (`wide_count_64`): MinESS/1k evals 1.184 (baseline 0.133, 8.91×), ordinal mean error 0.423, relative variance error 0.032. Coupling: acceptance 0.0000 → 0.8196 with centering. Scores: kinetic held-in -0.1130 / held-out 1.0358 vs baseline -0.1583 / -0.1415. Wall 42.48 s (kinetic run) on a fresh Colab CPU VM. |

## Scope of this PoC

- Implemented the full symmetric Strang-split kernel with continuous, ordinal
  and categorical blocks, persistent ordinal momentum, partial refresh, and
  the optional conditional-centering shift. Uses exact conditional Gibbs;
  the $g(t)=\sqrt t$ Suwa–Todo locally balanced categorical update is **not**
  implemented (exact Gibbs is exact but costs $K_m$ target calls per block).
- Tests use three synthetic analytic targets on **periodic** ordinal rings
  (a finite stand-in for $\mathbb{Z}$; boundary mass is negligible on the wide
  target). The full issue benchmarks — multi-changepoint Poisson regression,
  zero-inflated hierarchical counts, mixed factor models, GPU vectorisation,
  and the drop-in `TCE` mutation kernel — are **not** implemented here.
- The comparison baseline is the identical kernel with $\eta_{\mathrm{ord}}=1/2$
  ("reversible $\pm1$ Metropolis-within-HMC"), not a separately coded Gibbs+
  RWMH sampler; it isolates the effect of persistent ordinal momentum.
- Ordinal ESS is measured on the count coordinate with `shared.metrics.min_ess`;
  for long ballistic trajectories the Geyer IPS estimator can be conservative.
  The reported MinESS/eval ratio is therefore a lower-bound-style comparison
  under an identical evaluator.
- Continuous momentum is refreshed with probability 0.1 (ChEES-style
  persistence plus occasional refresh) to keep the continuous block ergodic.

## Files

- `cdo_kinetic_flow.py`: mixed-state kernel, involution, leapfrog half-step,
  persistent ordinal glide, categorical Gibbs, metered and jitted samplers.
- `harness.py`: analytic suites, exact enumeration checks, reversible baseline
  comparison, T2/budget gates, PASS/FAIL report, `results.tsv` logging.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
