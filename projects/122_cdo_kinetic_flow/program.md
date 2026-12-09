# 122: Symplectically Split Continuous–Discrete–Ordinal Kinetic Flow (CDO-Kinetic Flow)

You are researching **CDO-Kinetic Flow** — a branchless, non-reversible Markov
kernel for mixed-measure posteriors on
$\mathbb{R}^{d_c}\times\mathbb{Z}^{d_o}\times\prod_m\{1,\dots,K_m\}$ that
exploits the linear ordering of the integer/ordinal coordinates instead of
treating them as unordered categories.

## Setup

- **Proposal**: GitHub issue #20, "[Proposal N2] Symplectically Split
  Continuous–Discrete–Ordinal Kinetic Flow" (Numenomics/harlequin).
- **Track**: Mixed-measure non-reversible MCMC.
- **Representation**: `mcmc_stream` (`templates/harness_mcmc_stream.py`).
- **Exactness tier**: `T2`, asymptotically exact w.r.t.
  $\mathrm{Leb}^{d_c}\otimes\mathrm{Count}^{d_o+d_{\mathrm{cat}}}$.
- **Mutable file**: `cdo_kinetic_flow.py`.
- **Immutable files**: `harness.py`, `shared/*`.
- **Suites** (all analytic, no reference cache needed):
  All ordinal coordinates live on bounded lattices $\{0,\dots,K-1\}$;
  proposals past an end are rejected (the momentum bounces at the walls).
  - Held-in `mixed_enum_4x2`: $d_c=1$, one count coordinate with $K=4$, one
    categorical coordinate with $C=2$. Because
    $x\mid(k,c)\sim N(\mu_{kc},\sigma^2)$, the discrete marginal is exactly
    $\pi(k,c)\propto\exp(a_k+b_c)$.
  - Held-out `wide_count_64_tau20` (nearly flat) and `wide_count_64_tau6`
    (peaked, sd about 6): one count coordinate with $K=64>30$, plus
    $c\in\{0,1\}$ and $x\in\mathbb{R}$. Used for the MinESS/eval comparison
    against the reversible baseline.
  - `coupled_8`: strong $(x,k)$ coupling (conditional mode of $x$ shifts by 5
    per unit $k$, $\sigma=0.3$) used to test the conditional-centering remedy.

## Method under test

Augment $(x,k,c)$ with continuous momentum $p\in\mathbb{R}^{d_c}$ and
**persistent ordinal momentum** $m\in\{-1,+1\}^{d_o}$. One step is the symmetric
Strang split

$$\Phi_{\epsilon/2}^{\mathrm{cont}}\circ\Phi^{\mathrm{cat}}\circ\Phi^{\mathrm{ord}}\circ\Phi_{\epsilon/2}^{\mathrm{cont}}.$$

1. **Continuous half-step**: fixed-$L$ leapfrog on $(x,p)$ holding $(k,c)$
   fixed, ChEES-style persistent momentum (flip on MH rejection), exact MH
   correction on the true potential, small refresh probability for ergodicity.
2. **Persistent ordinal lattice glide**: for coordinate $j$ with direction
   $m_j$, accept $k_j\mapsto k_j+m_j$ with probability
   $\min(1,e^{\ell(k_j+m_j)-\ell(k_j)})$ **keeping $m_j$**; on rejection,
   **bounce $m_j\mapsto-m_j$**. A partial refresh flips $m_j$ with probability
   $\eta_{\mathrm{ord}}\ll1/2$. The underlying accept-keep / reject-bounce
   lifting satisfies skew detailed balance under the momentum-flip involution
   $S(k,m)=(k,-m)$; the refresh is measure preserving. Setting
   $\eta_{\mathrm{ord}}=1/2$ re-uniforms $m$ and recovers the reversible $\pm1$
   Metropolis baseline. Optional conditional-centering shift
   $x\mapsto x+\hat\mu(k',c)-\hat\mu(k,c)$ keeps acceptance high under strong
   $(x,k)$ coupling.
3. **Categorical update**: exact conditional Gibbs on each small block.
4. **Second continuous half-step**.

Each factor preserves $\tilde\pi(x,k,c,m)=\pi(x,k,c)\,2^{-d_o}$, so the
$(x,k,c)$ marginal is exact (Tier 2). The implementation is branchless over
chains/particles (`jax.lax.scan`) and uses `float64`.

## Metric & gates

- **Primary score** (higher is better):
  - held-in: $-\mathrm{TVD}_{kc}-\max_c|\hat p(c)-p(c)|-0.02\,\mathrm{wall}$;
  - held-out: $\mathrm{MinESS}/1000\,\mathrm{evals}-0.5\,\mathrm{rel.var.err}-0.02\,\mathrm{wall}$.
- **Hard checks** (each printed PASS/FAIL by `harness.py`):
  1. Lattice glide involution $\phi(k,m)=(k+m,-m)$ satisfies
     $\phi\circ\phi=\mathrm{id}$ exactly.
  2. The transition matrix of `ordinal_glide_step` itself (read off by probing
     its accept boundary) is exactly stationary for the conditional of $k$ and
     satisfies skew detailed balance for $\eta=0$ (residual $<10^{-10}$).
  3. Mixed-target TVD $<0.02$ and category-probability error $<0.02$ against
     the analytic discrete marginal (held-in).
  4. Exact $x$ mean and sd (relative error $<0.08$); `gate_asymptotic_exact`
     with SWD $<0.08$ and moment error $<0.05$ vs i.i.d. exact draws.
  5. Both bounded $K=64$ lattices: kinetic MinESS/eval $>1.5\times$ the
     reversible $\pm1$ Metropolis-within-HMC baseline ($\eta=0.5$), plus the
     ordinal mean.
  6. Conditional centering restores acceptance on the strongly coupled target.
  7. Evaluation budgets via `CountedTarget` (validated analytically), zero
     NaNs, wall cap $<900\,\mathrm{s}$.

## Baseline

Named baseline: **reversible $\pm1$ Metropolis-within-HMC**, implemented by the
identical kernel with $\eta_{\mathrm{ord}}=1/2$ (momentum re-uniformed before
every glide) and no conditional-centering shift. It isolates the effect of the
persistent ordinal momentum.

## Research directions

- Extend the skew-detailed-balance proof to a full symplectic Strang proof
  including the continuous and categorical factors.
- Replace exact conditional Gibbs with the locally balanced $g(t)=\sqrt t$
  Suwa–Todo update for large $K_m$ (skipped in this PoC).
- Add the conditional centering shift to the method's public API for targets
  whose conditional mode is known or learned during warmup.
- Test multi-changepoint Poisson regression, zero-inflated hierarchical counts,
  and mixed continuous–ordinal–categorical factor models in `Numenomics/apin`.
