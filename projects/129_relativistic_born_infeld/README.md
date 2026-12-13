# 129 · Special-relativistic Maxwell-Jüttner HMC

Hamiltonian Monte Carlo with Einstein's relativistic kinetic energy $K(u) = m c^2 (\sqrt{1 + \lVert u \rVert^2} - 1)$ and exact closed-form rejection sampling from the $D$-dimensional Maxwell-Jüttner momentum distribution, built to stop leapfrog trajectories from blowing up on steep quartic and sextic walls.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 13.10 held-in / $-0.824$ held-out (iter2: 12.11 / $-0.340$), baseline 0.267 / $-1.404$ |
| Score | Mean over targets of `ess_per_1k - 1.5 * swd`, higher is better |

## The idea

In Newtonian HMC, velocity $\dot\theta = M^{-1} p$ grows linearly with momentum without bound. On a target that mixes heavy-tailed coordinates ($\nu = 2.4$ Student-t) with stiff super-Gaussian cliffs ($\exp(-\lvert x/\sigma \rvert^6)$), a step size big enough to cross the flat tails hits a sextic cliff, receives a huge gradient kick, and shoots off to infinity. In special relativity, the Lorentz factor $\gamma(u) = \sqrt{1 + \lVert u \rVert^2}$ bounds every coordinate's standardized speed below the speed of light $c$, no matter how large a momentum impulse the gradient delivers.

`run_relativistic_hmc` in `relativistic_hmc.py` runs 10 chains at $m = 1$ and $c = 1.85$. A 130-step relativistic warmup adapts a diagonal scale vector $s_d$ via coordinate-wise median absolute deviation (MAD) and tunes a base step size $\epsilon$, then freezes both. Stationary transitions draw whitened momentum $u$ exactly from $\pi(u) \propto \exp(-m c^2(\sqrt{1 + \lVert u \rVert^2} - 1))$, apply state-independent proper-time jitter $\epsilon_c \sim \mathrm{Unif}(0.35\epsilon, 1.25\epsilon)$, integrate 4 leapfrog steps with bounded velocity $v = c\, s \odot u / \sqrt{1 + \lVert u \rVert^2}$, and apply the exact $\Delta H_{\text{rel}}$ Metropolis test.

## Tricks

- Exact Maxwell-Jüttner momentum refreshment without tables or approximations: changing radial momentum $r = \lVert u \rVert$ to relativistic kinetic energy $k = a(\sqrt{1 + r^2} - 1)$ ($a = m c^2$) makes the log-ratio against a $\mathrm{Gamma}(D/2, \theta)$ envelope strictly concave on $[0, \infty)$, so its exact global maximum $k^*$ solves one quadratic equation and vectorized rejection accepts over 90% of draws.
- MAD scale estimation during warmup resists outlier spikes on the $\nu = 2.4$ Cauchy-Student coordinates, where sample variance is unstable.
- State-independent per-step jitter $\epsilon_c$ breaks near-periodic wall-bouncing resonances on the sextic canyon, lifting held-out `ess_per_1k` from 0.035 (iter1) to 0.486 (iter2) at a small cost in held-in ESS (13.25 to 12.25). `update_readme.py` ranks runs by held-in score and therefore lists iter1 as Best.

## Guarantees

| | |
| :--- | :--- |
| In theory | Warmup parameters are frozen before kept draws begin. The Maxwell-Jüttner rejection sampler is exact, the relativistic leapfrog integrator is volume-preserving and reversible, and the Metropolis test leaves $p$ invariant. |
| Where it can break | Bounding speed below $c$ prevents blowups, not rejections: if $\epsilon c s_d$ still steps too far into a narrow curved sextic wall, energy error rises and proposals reject. Diagonal MAD scaling also cannot untwist strong off-diagonal correlations. |
| What the harness checks | At least 6 chains, frozen-chain variance guard, no NaNs, at most 40,000 target evaluations per target, SWD $\le 4.5$ and mean error $\le 4.5$, wall time $\le 10$ s. |
| Measured | Iter1 (highest held-in): `ess_per_1k` 13.25 held-in / 0.035 held-out, SWD 0.101 / 0.573, 8.06 s. Iter2 (jittered proper time): `ess_per_1k` 12.25 / 0.486, SWD 0.094 / 0.551, 5.75 s. |

## Good to know

- The directory name mentions Born-Infeld; the code implements the position-independent Einstein-Dirac kinetic square root in momentum space, not a field-dependent Born-Infeld action.
- All four targets have exact closed-form i.i.d. reference samplers built from Gamma-power Generalized Normal draws $\pm \sigma G^{1/\beta}$ and Student-t draws.

## Files

- `relativistic_hmc.py`: exact Maxwell-Jüttner momentum sampler, relativistic leapfrog step and MAD warmup (`run_relativistic_hmc`). Editable.
- `harness.py`: quartic canyon, quartic funnel and Cauchy-sextic hybrid targets, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
