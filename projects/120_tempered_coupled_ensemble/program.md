# 120: Tempered Coupled Ensemble (TCE)

You are researching a **width- and temperature-controlled ensemble engine**: one loop that
covers importance sampling at $T=0$, waste-free tempered SMC at $T\ge 1$, stationary ensemble
MCMC, and an unbiased coupled tail, with MBAR as the shared readout.

## Setup
- **Track**: Ensemble & Tempering Engines (PoC rollout)
- **Representation**: MCMC Stream + Weighted Particle Cloud (`harness_mcmc_stream.py`,
  `harness_weighted_particles.py` | `T2` draws, `T0` coupled expectations)
- **Mutable file**: `tempered_coupled_ensemble.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites**:
  - Held-in: `gmm_4mode_10d` (4 separated mixture modes, unequal weights)
  - Held-out: `student_t_10d` (heavy-tailed, correlated)

## Metric & Gates
- **Primary Metric** (higher is better): held-in $-(\text{mode-weight TVD} + |\Delta\log Z|)$;
  held-out $-(|\Delta\log Z| + |\widehat{\mathbb E}_{T0}[H] - \mathbb E_\pi[H]|)$
- **Hard Gate**:
  - $|\log\hat Z - \log Z| \le 0.25$ against the exact normalized target
  - Forward/reverse residual $\chi^2/\text{dof} \le 5$
  - Sliced-Wasserstein distance $\le 2.5$ and moment error $\le 2.5$
  - Mode-weight TVD $\le 0.20$
  - $T0$ tail probability unbiased within $3.5$ standard errors over 64 lag-1 replicates, all
    of which must meet, and $E[\max(0,\tau-1-t)]$ dominates the empirical tail gap at
    $t \in \{10,25,50\}$
  - Batched-gradient throughput at $B=128$ at least that at $B=8$
  - Target evaluation and wall budgets
- **Baseline**: self-normalized importance sampling from $q_0$ with as many target evaluations
  as TCE spent on the same target.

## Research Directions
- **Free width $W$**: measure $c(B)$ and set $W=\arg\max_B B/c(B)$; test the $\tau_k$ cost
  law that predicts wall time per effective draw for each kernel.
- **Adaptive thermodynamic ladder**: choose $\Delta\lambda$ by ESS bisection, estimate
  $T^* \approx \Lambda^2/(vW)$, and test whether the ladder length shrinks as $1/W$ or is
  width-independent under an ESS-fraction rule.
- **Cross-fold metric adaptation**: whiten each half of the ensemble with the covariance of
  the other half, stopping warmup at $n^* = (d_m n_{\text{req}}^2)^{1/3}$.
- **StateGraph readout**: MBAR free energies, pooled $T2$ weights, mode masses, and the
  cycle-residual $\chi^2$ as a convergence alarm.
- **$T0$ coupled tail**: compose synchronous HMC with maximal-reflection MALA, estimate
  meeting times and $P(\tau>t)$ TV bounds, and measure before/after transport. Separated
  modes are the expected stress case.
