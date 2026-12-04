# 40 · Quantum-tunneling ring-polymer samplers

An MCMC sampler for separated double-well targets, framed as path-integral (ring-polymer) MCMC, whose mode jumps are exact independence proposals from the target restricted to the other well.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.990 held-in / 0.988 held-out, baseline -0.082 / -0.387 |
| Score | Mode switch rate $- 2 \cdot$ mode-weight TVD $- 0.2 \cdot$ SWD, higher is better, about 1 is the ceiling |

## The idea

Plain HMC (the baseline, one bead) rarely crosses the barrier between two wells. Ring-polymer MCMC adds $P-1$ copies of the state, joined by harmonic springs, so the extended state can stretch across a barrier. With staging coordinates the joint is $\pi(x)\prod_i \mathcal N(y_i; 0, \sigma_s^2 I)$, so the physical bead $x$ keeps the exact marginal $\pi$.

In `run_ring_polymer_mcmc` the spring modes $y_i$ are advanced by exact harmonic rotations, but nothing in the sampler reads them. They never touch $x$. What moves $x$ between wells is the "instanton" move: draw $x'$ exactly from $\pi$ restricted to the other half-space $\operatorname{sign}(x_0)$, by rejection from the mixture components, and accept with the Metropolis-Hastings ratio $Z_{\text{other}}/Z_{\text{mode}}$. Two short within-well HMC passes (3 leapfrog steps each) follow.

## Tricks

- The mode-conditional proposal is exact, so the MH ratio reduces to the ratio of mode masses. For the symmetric targets here it is 1, and every flip is accepted.
- Each chain starts from an exact draw of $\pi$ restricted to a random well, so no burn-in is needed.
- The within-well HMC rejects any trajectory that ends nearer the other center. That makes it a valid kernel for $\pi$ restricted to the current well, and keeps the mode label set by the flip move.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each move leaves $\pi$ invariant. With an exact start, every draw is marginally exact. |
| Where it can break | The flip move builds its proposal from the target's attributes `sep`, `sigma0` and `weights` and assumes a two-component Gaussian mixture split at $x_0 = 0$. On any other target the proposal no longer equals $\pi$ restricted to a well, and the hard-coded MH ratio is then wrong, which biases the chain without any signal. |
| What the harness checks | No NaNs, chain shape, at most 50,000 density evaluations per target, SWD $\le 2.0$ and mean error (norm over $\sqrt d$) $\le 2.0$ (`gate_asymptotic_exact`), wall time $\le 10$ s. |
| Measured | Switch rate 1.000, mode TVD 0.000 on both splits. SWD 0.050 held-in and 0.060 held-out against 2048 exact reference draws, from 8 chains of 200 draws. |

## Good to know

- The sampler is close to an exact i.i.d. sampler from a known mixture. It needs the mixture parameters, which the harness target exposes as attributes. A black-box target would not supply them.
- Because every flip is accepted, consecutive draws always sit in alternate wells. The switch rate of 1.0 is forced by construction. It measures this alternation, not mixing on an unknown landscape.
- The ring-polymer beads, the spring frequency and `n_beads` have no effect on the output.
- The targets are `double_well_4d` and `double_well_8d`: one bimodal coordinate and standard normal coordinates. The cost is about 9 density evaluations per draw. It gives no $\log Z$.

## Files

- `ring_polymer.py`: the sampler (`run_ring_polymer_mcmc`). This is the file the research loop edits.
- `harness.py`: the double-well targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
