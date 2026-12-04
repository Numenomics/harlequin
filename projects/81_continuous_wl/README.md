# 81 · Continuous Wang-Landau density-of-states samplers

Flat-histogram sampling in energy for deep-well multimodal targets: learn the density of states $g(E)$, freeze it, sample $\propto 1/g(E(x))$, then reweight to the posterior and estimate $\log Z$. The estimate $\hat g$ is piecewise linear in $E$, and 4 walkers share it.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.548 held-in / -1.06 held-out, baseline -0.720 / -1.30 |
| Score | Minus the mean over targets of mode-weight TVD $+ 0.5 \lvert \log Z \text{ error} \rvert$, higher is better |

## The idea

A chain on a multimodal target rarely crosses the high-energy barriers between wells. Wang-Landau (WL) instead targets $\pi_{WL}(x) \propto 1/g(U(x))$ with $U = -\log p$, where $g$ is the density of states. Under $\pi_{WL}$ every energy level is visited about equally often, so the chain spends time at barrier energies and moves between wells. Importance weights $p(x)\, \hat g(U(x))$ then recover the posterior.

`run_continuous_wl` in `continuous_wl.py` works on the box $[-4, 4]^D$. It draws 256 uniform probes, improves the 8 lowest-energy ones by 25 greedy random-walk steps each, and sets 48 equal energy bins from the lowest energy minus 8 to the highest plus 4. Phase 1 runs 4 walkers for 1,200 steps each. Each walker accepts by $\log \hat g(U) - \log \hat g(U')$ and adds the modification factor $f$ to the bin of its current energy. Phase 2 freezes $\hat g$ and records 2,400 states, 600 per walker.

## Tricks

- $\log \hat g$ is stored at bin centers and read by linear interpolation, so the acceptance ratio is continuous in $E$. The update is still a hard increment of one bin.
- Schedule: $f$ starts at 1 and halves whenever the visited bins pass a flatness test (checked every 50 steps: smallest count $\ge$ half the mean). Once $f \le 0.05$ it switches to the $1/t$ rule $f = 48/t$, with a floor of $10^{-4}$.
- The proposal mixes four symmetric moves: a local Gaussian random walk (60%), a large random walk (18%), a uniform draw in the box (12%) and a random sign flip of half the coordinates plus small noise (10%). The uniform and sign-flip moves can jump straight between wells. Proposals outside the box are rejected.
- Freezing $\hat g$ makes phase 2 an ordinary Metropolis chain with a fixed target. The adaptive WL bias does not reach the recorded states.
- $\log Z$ comes from $Z = \mathrm{Vol} \cdot E_{\pi_{WL}}[p\, \hat g] / E_{\pi_{WL}}[\hat g]$, which needs no normalizer of $\pi_{WL}$.

## Guarantees

| | |
| :--- | :--- |
| In theory | For any frozen $\hat g$, the self-normalized weighted states and the $\log Z$ ratio estimate are consistent as phase 2 grows. The ratio estimate is not unbiased at finite length. |
| Where it can break | A poor $\hat g$ leaves $\pi_{WL}$ far from flat. Then few states land at low energy, those states carry most of the weight, and the mode weights and $\log Z$ get noisy. The flatness test ignores empty bins, so it can pass while some energies are never visited. Energies outside the bin range share the end values of $\hat g$. Mass outside the box is never sampled. |
| What the harness checks | No NaNs, finite $\log Z$, normalized weights, finite TVD and $\log Z$ error, scaled weighted-mean error $< 3.0$, at most 50,000 target calls, wall time $\le 10$ s. |
| Measured | Mode-weight TVD 0.266 held-in and 0.323 held-out. $\lvert \log Z \text{ error} \rvert$ 0.564 and 1.47. Wall time 2.36 s. |

## Good to know

- The gain over the baseline is in mode weights. The held-out $\log Z$ error (1.47) is slightly worse than the baseline's (1.42).
- The harness measures TVD on 1,000 draws resampled by weight, with each draw assigned to its nearest well center. Resampling noise is part of the TVD.
- `program.md` lists "frozen-`g_hat` unbiasedness on `log_Z` and moments" as a gate. The harness does not test it. The only accuracy gate is the mean error $< 3.0$, which is loose on a box of half-width 4.
- The swaps between walkers exchange states of chains with the same target. They are a relabeling and do not change what the walkers sample.
- The sampler needs only $\log p$, no gradients. It uses at most about 7,700 target calls per target of the 50,000 allowed. The targets are Gaussian mixtures with known $\log Z$, and their mass outside the box is negligible.

## Files

- `continuous_wl.py`: the Wang-Landau sampler. This is the file the research loop edits.
- `harness.py`: the deep-well targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
