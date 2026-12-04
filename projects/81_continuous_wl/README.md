# 81 · Continuous Wang-Landau density-of-states samplers

Flat-histogram sampling in energy for deep-well multimodal targets: learn the density of states $g(E)$, freeze it, sample $\propto 1/g(E(x))$, then reweight to the posterior and estimate $\log Z$. The code so far is the baseline, a binned 1D Wang-Landau. The continuous $g(E)$ in the title is not built.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.720 held-in / -1.30 held-out |
| Score | Minus the mean over targets of mode-weight TVD $+ 0.5 \lvert \log Z \text{ error} \rvert$, higher is better |

## The idea

A chain on a multimodal target rarely crosses the high-energy barriers between wells. Wang-Landau (WL) instead targets $\pi_{WL}(x) \propto 1/g(U(x))$ with $U = -\log p$, where $g$ is the density of states. Under $\pi_{WL}$ every energy level is visited equally often, so the chain spends time at barrier energies and moves between wells. Importance weights $p(x)\,g(U(x))$ then recover the posterior. `program.md` proposes spline or kernel estimates of $g$, a $1/t$ schedule, replica-exchange WL, and binning on energy plus a reaction coordinate.

`run_continuous_wl` in `continuous_wl.py` works on the box $[-4, 4]^D$. It sets 24 equal energy bins from 200 uniform probes (from the minimum minus 2 to the 90th percentile plus 2). Phase 1 runs 800 random-walk steps (step 0.8) that accept with $\log g(b) - \log g(b')$ and add a modification factor to the current bin. The factor starts at 0.5 and halves every 200 steps. Phase 2 freezes $g$ and runs 1,200 more steps, keeping every state.

## Tricks

- Freezing $g$ makes phase 2 an ordinary Metropolis chain with a fixed target $\pi_{WL}$. The adaptive WL bias does not reach the returned draws.
- Proposals outside the box are rejected, so $\pi_{WL}$ is a proper density on a bounded set.
- $\log Z$ comes from the identity $Z = \text{Vol} \cdot E_{\pi_{WL}}[p\, g] / E_{\pi_{WL}}[g]$, which needs no normalizer of $\pi_{WL}$.
- Nothing further is built. The bins are fixed, the schedule is a fixed halving, and there is one chain.

## Guarantees

| | |
| :--- | :--- |
| In theory | For any frozen $g$, the self-normalized weighted draws and the $\log Z$ ratio estimate are consistent as phase 2 grows. The ratio estimate is not unbiased at finite length. |
| Where it can break | 800 adaptation steps with 4 halvings are few, and the code does not check that the histogram is flat. A poor $g$ slows phase 2, and its 1,200 correlated draws then give noisy mode weights. Mass outside the box is never sampled. Energies below the lowest bin edge all fall into bin 0. |
| What the harness checks | No NaNs, finite $\log Z$, normalized weights, finite TVD and $\log Z$ error, scaled weighted-mean error $< 3.0$, at most 50,000 target calls, wall time $\le 10$ s. |
| Measured | Mode-weight TVD 0.295 held-in and 0.589 held-out. $\lvert \log Z \text{ error} \rvert$ 0.849 and 1.42. Wall time 0.75 s. |

## Good to know

- `program.md` lists "frozen-`g_hat` unbiasedness on `log_Z` and moments" as a gate. The harness does not test it. The only accuracy gate is the mean error $< 3.0$, which is loose on a box of half-width 4.
- The targets are Gaussian mixtures with known $\log Z$ and mode weights. Their mass outside the box is negligible, so the box restriction costs nothing here.
- The sampler needs only $\log p$, no gradients. It uses about 2,200 target calls per target of the 50,000 allowed.
- The method gives $\log Z$ and can move between separated wells. It has no built-in check that the histogram became flat.

## Files

- `continuous_wl.py`: the Wang-Landau sampler. This is the file the research loop edits.
- `harness.py`: the deep-well targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
