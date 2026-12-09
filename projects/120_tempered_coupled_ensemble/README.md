# 120 · Tempered Coupled Ensemble (TCE)

A single ensemble engine steered by free parallel width $W$ and a continuous temperature path: adaptive tempering warmup, MBAR readout with a cycle-residual $\chi^2$, and an $L$-lag coupled tail that returns finite-sample unbiased $T0$ expectations together with meeting-time total-variation bounds.

| | |
| :--- | :--- |
| Output | MCMC stream + weighted particle cloud (`mcmc_stream`, `weighted_particles`) |
| Exactness tier | `T2` ensemble draws, `T0` coupled-tail expectations |
| Status | PoC. Held-in score -0.258, held-out score -0.160; IS baseline -10.108 / -8.903 |
| Score | Held-in $-(\text{mode-weight TVD} + \lvert\Delta\log Z\rvert)$; held-out $-(\lvert\Delta\log Z\rvert + \lvert\widehat{\mathbb E}_{T0}[H] - \mathbb E_\pi[H]\rvert)$. Higher is better |

## The idea

Multi-route samplers usually pick one algorithm per problem: importance sampling for easy
targets, tempered SMC for multimodal ones, HMC for the stationary phase, and a separate
coupled chain when someone wants an unbiased estimate. `tempered_coupled_ensemble.py`
makes width and temperature the two controls of one engine:

1. **Free width and kernel law.** `select_width` times the batched gradient $c(B)$ for
   $B \in \{8, 16, 32, 64, 128\}$ and returns $W = \arg\max_B B/c(B)$. On the CPU used here
   the per-sample cost falls from 55 µs at $B=8$ to 4.7 µs at $B=128$, so $W=128$ is selected.
2. **Adaptive tempering warmup.** $W$ particles start from a normalized reference $q_0$ and
   walk $\pi_\lambda \propto q_0^{1-\lambda} p^{\lambda}$. Each rung's step is chosen by
   bisection so the importance-weight ESS hits a target fraction, followed by systematic
   resampling and HMC rejuvenation. The metric is adapted every rung; with cross-fitting the
   two halves are each whitened by the covariance estimated on the *other* half.
3. **StateGraph readout.** MBAR over the particles of every rung solves the estimating
   equations for $\log Z_\lambda$ (anchored at $Z_0=1$), pools all rungs into $T2$ weights at
   $\beta=1$, and reports mode masses. A forward/reverse exponential-averaging residual per
   edge gives a cycle-closure $\chi^2$ diagnostic.
4. **$T0$ coupled tail.** Replicate pairs run a composition of synchronously coupled
   preconditioned HMC (shared momentum, shared MH uniform, contracts the gap) and maximally
   reflection-coupled MALA (whose coupling atom makes the chains coalesce exactly). The
   Glynn-Rhee / Jacob-O'Leary-Atchadé estimator is finite-sample unbiased, and the meeting
   time gives $\mathrm{TV}(\mathrm{law}(X_t), \pi) \le P(\tau > t)$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every kernel preserves $\pi$ by an exact Metropolis-Hastings test; MBAR is the maximum-likelihood readout of the same path energies; the coupled-tail estimator is unbiased for any common starting law $\pi_0$ once the chains meet, and $P(\tau>t)$ is a valid TV upper bound. |
| Where it can break | Mode masses inherit the SMC's mode-balance error: HMC cannot cross the 8-sigma-separated mixture modes, so low-weight modes can be depleted by resampling. Meeting times grow across separated modes, and the correction sum inflates the variance of the $T0$ estimate on heavy-tailed targets. The adaptive metric and ladder are tuned inside the run, so the $T2$ claim is asymptotic, not exact. |
| What the harness checks | Held-in `gmm_4mode_10d` and held-out `student_t_10d`: $\lvert\Delta\log Z\rvert \le 0.25$ vs the exact normalized target, cycle $\chi^2/\text{dof} \le 5$, SWD and moment error $\le 2.5$, mode-weight TVD $\le 0.20$, evaluation and wall budgets; $T0$ tail-probability unbiasedness at $3.5$ SE over 64 replicates, the TV bound at $t \in \{10,25,50\}$, and batched-gradient throughput at $B=128$ versus $B=8$. |
| Measured | GMM: $\lvert\Delta\log Z\rvert = 0.098$, mode TVD $= 0.160$, SWD $= 0.779$, 32,384 evals, 10 rungs. Student-$t$: $\lvert\Delta\log Z\rvert = 0.013$, SWD $= 0.974$, 14,464 evals, 5 rungs; $T0$ tail mean $0.648 \pm 0.251$ against true $0.500$, mean meeting time $14.5$, 204,800 evals. Wall time 43.8 s on the CPU workstation (Colab allocation returned HTTP 503 during this run). |

## Scope of this PoC

The issue is a full multi-route engine; this PoC implements its central loop and a
verification harness on synthetic targets.

- **Implemented faithfully:** adaptive geometric tempering with ESS bisection, cross-fitted
  metric adaptation, MBAR $\log Z$ and pooled weights, cycle-residual $\chi^2$, mode masses,
  width calibration by measured batched cost, and a $T0$ coupled tail with exact meeting and a
  TV bound.
- **Simplified:** the HMC kernel is fixed-length leapfrog with online step-size adaptation,
  not the full ChEES/MEADS versus pooled-warmup-NUTS kernel race with $\tau_k$ prediction.
  The coupled tail composes synchronous HMC with reflection-coupled MALA instead of a
  maximal coupling of HMC proposals (an exact maximal coupling of HMC proposals is not
  tractable here). The $T0$ $\hat Z$ frozen second pass, $L>1$ lags, independent islands, and
  transport before coupling are not implemented.
- **Measured negative result:** the adaptive ladder does **not** shrink with width under an
  ESS-fraction rule: $W=32$ used 4 rungs and $W=128$ used 5 on `student_t_10d`. With
  $\text{ESS}_{\text{target}} \propto W$ the per-rung temperature increment is essentially
  width-independent, which contradicts the issue's $T^* \propto 1/W$ cost law. The
  $\mathcal O(\sqrt d)$ ladder growth and the $n^*$ warmup-stopping law are not tested.
- **Not tested:** GPU kernel races, the $3\times$ wall-clock win over pooled-warmup NUTS,
  scale-tail functionals beyond one tail probability, false-success rates, and the DDM core.

## Files

- `tempered_coupled_ensemble.py`: width selection, adaptive tempered SMC, MBAR/χ² readout,
  synchronous-HMC + reflection-MALA coupled tail, and the $T0$ estimator. Mutable.
- `harness.py`: GMM and Student-$t$ suites, MBAR/SWD/mode/T0/TV/width checks, baseline, and
  `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
