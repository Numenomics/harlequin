# 120 · Tempered Coupled Ensemble (TCE)

A single ensemble engine steered by free parallel width $W$ and a continuous temperature path: adaptive tempering warmup, MBAR readout with a forward/reverse residual $\chi^2$, and a lag-1 coupled tail that returns finite-sample unbiased $T0$ expectations together with meeting-time total-variation bounds.

| | |
| :--- | :--- |
| Output | MCMC stream + weighted particle cloud (`mcmc_stream`, `weighted_particles`) |
| Exactness tier | `T2` ensemble draws, `T0` coupled-tail expectations |
| Status | PoC, **gate fails**: $\lvert\Delta\log Z\rvert$ is 0.40 (GMM) and 0.34 (Student-$t$) against a 0.25 gate. Held-in score -0.569, held-out -0.584; equal-budget IS baseline -2.285 / -0.060 |
| Score | Held-in $-(\text{mode-weight TVD} + \lvert\Delta\log Z\rvert)$; held-out $-(\lvert\Delta\log Z\rvert + \lvert\widehat{\mathbb E}_{T0}[H] - \mathbb E_\pi[H]\rvert)$. Higher is better |

## The idea

Multi-route samplers usually pick one algorithm per problem: importance sampling for easy
targets, tempered SMC for multimodal ones, HMC for the stationary phase, and a separate
coupled chain when someone wants an unbiased estimate. `tempered_coupled_ensemble.py`
makes width and temperature the two controls of one engine:

1. **Free width and kernel law.** `select_width` times the batched gradient $c(B)$ for
   $B \in \{8, 16, 32, 64, 128\}$ and returns $W = \arg\max_B B/c(B)$; the harness runs the
   engine at the selected $W$.
2. **Adaptive tempering warmup.** $W$ particles start from a normalized reference $q_0$ and
   walk $\pi_\lambda \propto q_0^{1-\lambda} p^{\lambda}$. Each rung's step is chosen by
   bisection so the importance-weight ESS hits half the ensemble, followed by systematic
   resampling at every rung and HMC rejuvenation. The metric is adapted every rung; with cross-fitting the
   two halves are each whitened by the covariance estimated on the *other* half.
3. **StateGraph readout.** MBAR over the particles of every rung solves the estimating
   equations $Z_k=\sum_n e^{-u_k(x_n)}/\sum_j N_j e^{-u_j(x_n)}/Z_j$ for $\log Z_\lambda$
   (anchored at $Z_0=1$), pools all rungs into $T2$ weights at $\beta=1$, and reports mode
   masses. A forward/reverse exponential-averaging residual per adjacent edge gives a
   $\chi^2$ diagnostic (the ladder is a chain, so there are no cycles to close).
4. **$T0$ coupled tail.** Replicate pairs run a lag-1 coupling: $X_1\sim K(X_0,\cdot)$, then
   $(X_{t+1}, Y_t)$ move jointly under a composition of synchronously coupled preconditioned
   HMC (shared momentum and MH uniform, contracts the gap) and reflection-maximally coupled
   MALA (whose coupling atom makes the chains meet exactly). With
   $\tau=\inf\{t: X_t=Y_{t-1}\}$ the Jacob-O'Leary-Atchadé estimator
   $H_{k:m}=\overline{h}(X)_{k:m}+\sum_{l=k+1}^{\tau-1}\min(1,\tfrac{l-k}{m-k+1})(h(X_l)-h(Y_{l-1}))$
   is unbiased, and $\mathrm{TV}(\mathrm{law}(X_t),\pi)\le E[\max(0,\tau-1-t)]$
   (Biswas, Jacob & Vanetti 2019).

## Guarantees

| | |
| :--- | :--- |
| In theory | Every kernel preserves its target by an exact Metropolis-Hastings test; MBAR is the maximum-likelihood readout of the path energies *if* each rung's particles are draws from that rung; the lag-1 coupled estimator is unbiased for any common starting law $\pi_0$ provided every pair meets, and $E[\max(0,\tau-1-t)]$ bounds $\mathrm{TV}(\mathrm{law}(X_t),\pi)$. |
| Where it can break | Three HMC steps per rung do not equilibrate the resampled particles, so MBAR's equilibrium assumption fails and its $\log Z$ is biased; at $W=128$ both MBAR and the SMC product estimator miss $\log Z$ by 0.2-0.4. The Gaussian reference has lighter tails than the Student-$t$ target. Mode masses inherit the SMC's mode-balance error: HMC cannot cross the 8-sigma-separated mixture modes, so low-weight modes can be depleted by resampling. Meeting times grow across separated modes, and the correction sum inflates the variance of the $T0$ estimate on heavy-tailed targets. The adaptive metric and ladder are tuned inside the run, so the $T2$ claim is asymptotic, not exact. |
| What the harness checks | Held-in `gmm_4mode_10d` and held-out `student_t_10d`: $\lvert\Delta\log Z\rvert \le 0.25$ vs the exact normalized target, forward/reverse $\chi^2/\text{dof} \le 5$, SWD and moment error $\le 2.5$, mode-weight TVD $\le 0.20$, evaluation and wall budgets; $T0$ estimate of $P(x_0>0)=1/2$ (exact by symmetry) within $3.5$ SE over 64 replicates with every pair met, the lag-1 TV bound at $t \in \{10,25,50\}$, and batched-gradient throughput at $B=128$ versus $B=8$. The baseline is self-normalized IS from the same $q_0$ with as many target evaluations as TCE spent on that target (tempering plus coupled tail). |
| Measured | Colab CPU, $W=128$ selected ($c(B)/B$ falls from 95 µs at $B=8$ to 6.8 µs at $B=128$). GMM: $\lvert\Delta\log Z\rvert = 0.402$ (**fail**; SMC product estimator 0.213), mode TVD $= 0.167$, SWD $= 0.509$, $\chi^2/\text{dof}=0.84$, 32,384 evals, 10 rungs. Student-$t$: $\lvert\Delta\log Z\rvert = 0.338$ (**fail**; SMC 0.389), SWD $= 0.918$, 10,880 evals, 4 rungs; $T0$ tail estimate $0.747 \pm 0.103$ against $0.500$ ($z=2.4$), all 64 pairs met, mean meeting time 13.8 (max 43), 205,824 evals; TV bound $5.31 / 1.20 / 0.00$ at $t=10/25/50$, so it is informative only from $t\approx 45$. IS baseline at equal evaluations: GMM $\log\hat Z = 1.596$, mode TVD 0.689; Student-$t$ $\log\hat Z=-0.014$, $P(x_0>0)=0.454$. On the Student-$t$ the baseline beats TCE (-0.060 vs -0.584). Wall time 52.4 s. |

## Scope of this PoC

The issue is a full multi-route engine; this PoC implements its central loop and a
verification harness on synthetic targets.

- **Implemented faithfully:** adaptive geometric tempering with ESS bisection, cross-fitted
  metric adaptation, MBAR $\log Z$ and pooled weights, forward/reverse $\chi^2$, mode masses,
  width calibration by measured batched cost (used to set $W$), and a lag-1 $T0$ coupled tail
  with exact meeting and a TV bound.
- **Simplified:** the HMC kernel is fixed-length leapfrog with online step-size adaptation,
  not the full ChEES/MEADS versus pooled-warmup-NUTS kernel race with $\tau_k$ prediction.
  The coupled tail composes synchronous HMC with reflection-coupled MALA instead of a
  maximal coupling of HMC proposals (an exact maximal coupling of HMC proposals is not
  tractable here). The $T0$ $\hat Z$ frozen second pass, $L>1$ lags, independent islands, and
  transport before coupling are not implemented.
- **Measured negative result:** the adaptive ladder does **not** shrink with width under an
  ESS-fraction rule: $W=32$ and $W=128$ both used 4 rungs on `student_t_10d`. With
  $\text{ESS}_{\text{target}} \propto W$ the per-rung temperature increment is essentially
  width-independent, which contradicts the issue's $T^* \propto 1/W$ cost law. The
  $\mathcal O(\sqrt d)$ ladder growth and the $n^*$ warmup-stopping law are not tested.
- **Measured negative result:** with three HMC steps per rung the MBAR readout misses the
  0.25 $\log Z$ gate on both targets. The $\chi^2$ diagnostic stays near 1, so it does not flag this
  bias. The result is from one seed per target.
- **Not tested:** GPU kernel races, the $3\times$ wall-clock win over pooled-warmup NUTS,
  scale-tail functionals beyond one tail probability, false-success rates, and the DDM core.

## Fixes after review

- MBAR used $\sum_j N_j e^{+\log Z_j - u_j}$ in the denominator; the estimating equation needs $e^{-\log Z_j - u_j}$. The earlier 0.098 / 0.013 $\log Z$ errors came from the wrong equation; with the correct one the gate fails.
- The coupled tail ran both chains in step and compared $h(X_s)$ with $h(Y_{s-1})$, and stopped the sum at the meeting of $X_t$ with $Y_t$. That estimator is not unbiased. It is now a proper lag-1 coupling with $\tau=\inf\{t:X_t=Y_{t-1}\}$. The TV bound $P(\tau>t)$ holds only when one chain starts at stationarity; it is now $E[\max(0,\tau-1-t)]$. An unmet pair now fails the $T0$ check instead of being dropped.
- The IS baseline dropped $\max\log w$ from $\log\hat Z$ (the "-10.1" baseline), scored its held-out side with the mean of $x_0$ against a tail probability, and always logged `gate_pass=True`. It now uses the same functional, the same evaluation budget, and its own gates.
- Rungs whose ESS stayed above $0.6W$ were not resampled, so MBAR treated weighted particles as draws. Every rung is now resampled.
- The measured $W=\arg\max B/c(B)$ was only reported; a fixed `WIDTH=128` was used. The engine now runs at the measured $W$.
- The MALA drift ignored the preconditioner ($g$ instead of $L^\top g$). Removed unused config fields, result fields, the `ladder` override and helpers.

## Files

- `tempered_coupled_ensemble.py`: width selection, adaptive tempered SMC, MBAR/χ² readout,
  lag-1 synchronous-HMC + reflection-MALA coupled tail, and the $T0$ estimator.
- `harness.py`: GMM and Student-$t$ suites, MBAR/SWD/mode/T0/TV/width checks, equal-budget IS
  baseline, and `results.tsv` logging.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs. The first two rows predate the fixes below.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
