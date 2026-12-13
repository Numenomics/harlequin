# 139 · Floquet discrete time-crystal subharmonic HMC

An MCMC sampler for rotated, ill-conditioned anharmonic posteriors that calibrates a frozen phonon normal-mode preconditioner during warmup and drives each 5-step HMC cycle through $\approx 2.25$ radians ($\approx 129^\circ$), inducing period-doubled antithetic oscillations across the mode.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 38.34 held-in / $-0.526$ held-out, baseline $-1.367$ / $-1.727$ |
| Score | Mean over targets of `min_ess_per_1k_evals - 1.5 * swd`, higher is better |

## The idea

On a rotated crystal potential whose normal-mode frequencies span $\omega_{\min} \approx 0.28$ to $\omega_{\max} \approx 18$ (condition number $> 3{,}000$), isotropic leapfrog HMC must set its step size to the stiffest optical mode and crawls by random walk along the softest acoustic mode. In a Period-2 Discrete Time Crystal (DTC), a periodically driven oscillator responds at twice the drive period ($x_{t+1} \approx -x_t$), flipping sign every stroboscopic cycle. In Markov chain Monte Carlo, negative odd-lag autocorrelation ($\rho_1 < 0$) shrinks integrated autocorrelation time $\tau_{\text{int}} = 1 + 2\sum_{k \ge 1} \rho_k$ below 1 and produces super-efficient split-ESS exceeding the raw draw count.

`run_floquet_time_crystal` in `floquet_time_crystal.py` spends at most 120 warmup calls running bounded L-BFGS and $2D$ central-difference gradient probes to freeze the equilibrium $\mu_*$ and normal-mode factor $L_{\text{phonon}} = Q \operatorname{diag}(1 / (1.28 \hat\omega_d))$. During sampling, 8 chains run 5-leapfrog-step preconditioned HMC with state-independent jittered step size $\epsilon \sim \mathrm{Unif}(0.41, 0.48)$, so every normal mode advances by phase $\Phi_F = 5\epsilon \approx 2.25\text{ rad}$ ($\cos \Phi_F \approx -0.63 < 0$) per stroboscopic cycle while random jitter prevents rational resonance locking.

## Tricks

- Equalizing all $D$ eigenfrequencies via $L_{\text{phonon}}$ lets one scalar Floquet drive phase $\Phi_F \in (\pi/2, \pi)$ flip every coordinate across $\mu_*$ simultaneously in 5 leapfrog steps (`15,720` total calls out of the `35,000` cap).
- Stiffening the quadratic Hessian frequencies by $1.28\times$ compensates for the positive quartic restoring force $c_4 u^4$ away from the origin so outer trajectories stay stable at large step sizes.
- Drawing $\epsilon \sim \mathrm{Unif}(0.41, 0.48)$ independently of the state preserves exact symplectic reversibility and ergodicity across irrational phase multiples.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\mu_*$ and $L_{\text{phonon}}$ are frozen before the chain starts, and each jittered leapfrog trajectory is corrected by an exact Metropolis-Hastings energy test (rejecting any non-finite proposal), leaving $p$ strictly invariant. |
| Where it can break | On the two 10D–12D held-out targets (`optical_acoustic_gap_10d` and `stiff_floquet_lattice_12d`), the autoregressive quadratic shear chain $z_d = w_d - s\, z_{d-1}^2$ creates large gradients at the origin that cap the 95-call warmup L-BFGS before reaching $\mu_*$. Off-center Hessian probing then mis-scales the softest sheared modes, dropping held-out `min_ess` per 1k calls to 0.064 (though SWD still improves $3\times$ over baseline, from 1.184 to 0.393). |
| What the harness checks | At least 6 chains, no NaNs, at most 35,000 target evaluations per target, SWD $\le 4.5$ and mean error per $\sqrt D \le 4.5$, wall time $\le 10$ s. |
| Measured | Held-in: `min_ess` per 1,000 calls 38.99 (`~610` ESS from `2,880` total kept draws via $\rho_1 < 0$), SWD 0.434 (baseline: 0.048 ESS/1k, 0.943 SWD). Held-out: 0.064 ESS/1k, SWD 0.393 (baseline: 0.048 ESS/1k, 1.184 SWD). Wall time 3.23 s. |

## Good to know

- "Discrete time crystal" refers here to engineered period-doubled ($2 T_F$) stroboscopic sign-alternation of a preconditioned HMC chain (akin to antithetic/over-relaxed HMC), not a many-body disordered spin chain avoiding thermalization.
- Unimodal smoothness near $\mu_*$ is essential: on multimodal targets separated by wide barriers, a single quadratic phonon frame cannot flip across modes.

## Files

- `floquet_time_crystal.py`: warmup L-BFGS + central-difference phonon spectroscopy and 5-step Period-2 stroboscopic HMC (`run_floquet_time_crystal`). Editable.
- `harness.py`: four 8D–12D rotated anharmonic sheared crystal targets, budget enforcement, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
