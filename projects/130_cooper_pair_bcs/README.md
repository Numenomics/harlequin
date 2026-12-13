# 130 · Superconducting BCS Cooper-pair antipodal samplers

An annealed sequential Monte Carlo (SMC) sampler that pairs 512 walkers into opposite-position, opposite-momentum Cooper singlets around a fitted Fermi-surface reference and uses antipodal Andreev reflections to balance asymmetric multi-vortex lattices.

| | |
| :--- | :--- |
| Output | Weighted particles and $\log \hat Z$ (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.768 held-in / 0.745 held-out, baseline $-1.037$ / $-1.302$ |
| Score | Mean over targets of `ess_ratio - 0.5 * |log_Z_err| - 0.5 * swd - 0.1 * min(k_hat, 2.0)`, higher is better |

## The idea

Unpaired linear-schedule AIS from a broad isotropic Gaussian wastes most of its volume in transverse dimensions, accumulates high-variance work fluctuations, and strands uneven numbers of particles across separated wells once the temperature rises. Borrowing from Bardeen-Cooper-Schrieffer (BCS) pairing of opposite-momentum electrons $(\mathbf{k}, -\mathbf{k})$ and Andreev particle-hole reflection, pairing trajectories antithetically around a calibrated center cancels odd-order fluctuations and jumps directly across symmetry-related barriers.

`run_cooper_pair_bcs` in `cooper_pair_bcs.py` first probes 512 antipodal pairs to fit a reference Gaussian $\pi_0 = \mathcal N(\mu_F, L_F L_F^\top)$. It initializes 256 Cooper pairs $\theta_{i,\pm} = \mu_F \pm L_F z_i$ with stratified $\chi^2_D$ radial norms. Across up to 20 cooling stages, it picks the next $\beta$ by bisecting the conditional ESS of cached log-density ratios to $0.84$, resamples systematically whenever ESS drops below $0.70 N$, rejuvenates particles with 2-step $L_F$-preconditioned HMC using opposite whitened momenta $(+u_i, -u_i)$, and on even stages proposes the Andreev reflection $\theta' = 2\mu_F - \theta$.

## Tricks

- Because $\pi_0(\theta) = \mathcal N(\mu_F, \Sigma_F)$ is symmetric around $\mu_F$, the reflection $\theta' = 2\mu_F - \theta$ satisfies $\pi_0(\theta') = \pi_0(\theta)$ and $\nabla \log \pi_0(\theta') = -\nabla \log \pi_0(\theta)$ identically, with unit Jacobian. Its tempered Metropolis acceptance ratio reduces to $\exp[\beta (\log p(\theta') - \log p(\theta))]$ and transfers mass directly between opposite vortices with unequal weights.
- Bisecting $\Delta \beta$ reuses `lp1 - lp0` from the end of the previous stage, so adaptive temperature selection costs zero target evaluations.
- Stratified $\chi^2_D$ radii (`gammaincinv`) paired with antipodal signs give exact $\pi_0$ marginals while removing first-moment and radial Monte Carlo variance at $\beta = 0$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each marginal particle starts from $\pi_0$, every HMC and Andreev kernel leaves $\pi_\beta$ invariant, and the SMC normalizing-constant product is consistent as $N \to \infty$. |
| Where it can break | CESS-adaptive $\beta$ steps and ESS-triggered resampling introduce a small $O(1/N)$ finite-sample bias in $\hat Z$ (hence `T2`, not `T0`). On strongly lopsided targets whose modes do not sit roughly opposite the global centroid $\mu_F$, reflecting across $\mu_F$ lands in low density and rejects. Notice also that systematic resampling breaks the strict $(i, i + N/2)$ index pairing of positions, though opposite-momentum refreshment continues across halves. |
| What the harness checks | 512 finite particles and normalized weights, at most 30,000 target calls per target, $\lvert \log \hat Z - \log Z \rvert \le 2.0$, resampled SWD $\le 3.0$ and moment error $\le 3.0$, wall time $\le 10$ s. |
| Measured | Held-in: final ESS ratio 0.909, $\lvert \log \hat Z \rvert$ error 0.044, SWD 0.239. Held-out: ESS ratio 0.866, $\lvert \log \hat Z \rvert$ error 0.026, SWD 0.208. Wall time 1.37 s. |

## Good to know

- Every benchmark target pushes an unequal-weight multi-vortex Gaussian mixture through a triangular quadratic or sinusoidal shear of unit Jacobian, so $\log Z = 0$ holds exactly while coordinates are non-linearly coupled.
- The final ESS ratio (0.909 / 0.866) reflects weight uniformity after the last SMC resampling checkpoint near $\beta = 1$; the $\log Z$ accuracy and resampled SWD carry the end-to-end transport signal.

## Files

- `cooper_pair_bcs.py`: Fermi-surface fit, stratified Cooper singlets, CESS-adaptive SMC, opposite-momentum HMC and Andreev reflection (`run_cooper_pair_bcs`). Editable.
- `harness.py`: sheared vortex-ring, Josephson junction and Abrikosov hex-lattice targets, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
