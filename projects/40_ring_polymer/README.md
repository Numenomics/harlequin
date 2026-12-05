# 40 · Quantum-tunneling ring-polymer samplers

A tempered $P$-bead ring-polymer HMC sampler that evolves coupled beads in normal-mode spring coordinates and exchanges adjacent beads along the ring while preserving the exact classical marginal on the physical bead.

| | |
| :--- | :--- |
| Output | Correlated sample stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.096 held-in / 0.122 held-out, baseline -0.082 / -0.387 |
| Score | $\text{mode\_switch\_rate} - 2.0 \cdot \text{mode\_tvd} - 0.2 \cdot \text{SWD}$, higher is better |

## The idea

Classical HMC gets trapped in one well of a separated double well because its trajectories rarely cross the high-energy barrier. `run_ring_polymer_mcmc` lifts the state to $P = 4$ beads $Q = (q_0, \dots, q_{P-1})$ targeting the tempered product distribution $\Pi(Q) \propto \prod_{k=0}^{P-1} \pi(q_k)^{\beta_k}$ with $\beta_0 = 1 > \beta_1 > \dots > \beta_{P-1} = 0.10$. Because the target product is uncoupled across beads, the marginal of the physical bead $q_0$ is identically $\pi$.

Each iteration alternates two exact Metropolis-Hastings moves using only the metered oracle `_MeteredOracle` (`dim`, `log_prob`, `log_prob_and_grad`):

1. `_rp_hmc_step` integrates a coupled ring-polymer Hamiltonian with periodic harmonic springs of stiffness $\kappa = 0.01$ between adjacent beads. `_ring_normal_modes` diagonalizes the $P \times P$ ring Laplacian once, and `_normal_mode_spring_step` applies exact harmonic rotations to the internal modes and a free drift to the centroid mode, sandwiched between half potential kicks for $L = 2$ steps. Because this splitting is symplectic, volume-preserving, and time-reversible, accepting the endpoint against the exact target Hamiltonian $H_{\text{target}}(Q, P) = -\sum_k \beta_k \log \pi(q_k) + \frac{1}{2}\|P\|^2$ satisfies detailed balance for $\Pi(Q)$.
2. `_bead_exchange_sweeps` runs 4 even-odd sweeps of adjacent-bead swaps $(k, k+1)$ with acceptance probability $\min(1, \exp((\beta_k - \beta_{k+1})(\log \pi(q_{k+1}) - \log \pi(q_k))))$. Cached log densities and gradients swap in place with zero extra oracle calls, transferring barrier crossings from the hot beads down to $q_0$.

## Tricks

- Caching `lps` and `grads` across iterations means each 2-step trajectory uses only $P \cdot L = 8$ gradient evaluations instead of $P(L+1) = 12$.
- Across 8 chains with 20 burn-in and 200 sampling iterations, the sampler spends 14,112 evaluations per target out of the 50,000 budget.
- Multiplying `step_size` (0.60) by a fresh uniform factor in $[0.85, 1.15]$ at each step avoids periodic resonances of the harmonic spring integrator without breaking reversibility.
- `_MeteredOracle` in `harness.py` hides `sep`, `sigma0`, `centers`, `weights`, and `_lpg_raw` from the sampler so no target geometry can leak.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both `_rp_hmc_step` and `_bead_exchange_sweeps` satisfy exact detailed balance for $\Pi(Q)$, so the marginal of $q_0$ converges to $\pi$ as chain length grows, for any target with finite gradients and any $\kappa \ge 0$. |
| Where it can break | On targets with much taller barriers than `double_well_8d`, `beta_min = 0.10` with $P = 4$ beads can leave adjacent temperatures with low swap acceptance, slowing mode transfers. Large $\kappa$ increases the spring energy mismatch in the MH ratio and lowers HMC acceptance. |
| What the harness checks | No NaNs, output shape $(C, N, d)$, evaluation count $\le 50{,}000$ per target, `gate_asymptotic_exact` with SWD $\le 2.0$ and normalized mean error $\le 2.0$ against 2048 exact draws, wall time $\le 10$ s. |
| Measured | Held-in (`double_well_4d`): switch rate 0.188, mode TVD 0.036, SWD 0.103. Held-out (`double_well_8d`): switch rate 0.152, mode TVD 0.007, SWD 0.073. Wall time 4.74 s. |

## Good to know

- Both targets are symmetric two-mode Gaussians (`double_well_4d`, `double_well_8d`). The sampler does not assume symmetry or know the number of modes.
- Earlier runs in `results.tsv` that read `target.sep`, `target.sigma0`, and `target.weights` are marked `discard`.
- The sampler needs gradients of $\log \pi$. It returns unweighted chains and does not estimate $\log Z$.

## Files

- `ring_polymer.py`: normal-mode ring-polymer HMC and bead-exchange sweeps (`run_ring_polymer_mcmc`).
- `harness.py`: the double-well targets, `_MeteredOracle`, the gates, and the score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
