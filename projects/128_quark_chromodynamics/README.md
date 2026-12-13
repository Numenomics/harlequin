# 128 · SU(3) quark color-confinement and spin-exchange samplers

An ensemble MCMC sampler that groups 12 chains into four Red-Green-Blue baryon triplets and updates one color charge at a time, using frozen complementary diquarks to set local funnel scales, rank-1 flux-tube directions, and involutive midpoint reflections.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.867$ held-in / 0.311 held-out, baseline $-1.404$ / $-1.171$ |
| Score | Mean over targets of `ess_per_1k - 1.5 * swd`, higher is better |

## The idea

Fixed-metric HMC struggles when local curvature changes by orders of magnitude across space, as in curved funnels and pinched hourglasses: a step size small enough for the throat barely moves in the mouth. Standard interacting-particle flows learn local geometry from neighbors, but coupling a particle's step metric to its own position breaks naive reversibility unless you compute Riemannian metric derivatives.

`run_quark_qcd_sampler` in `quark_qcd_sampler.py` divides 12 walkers into three color sectors ($R, G, B$) of 4 walkers each, plus a binary helicity spin $s \in \{-1, +1\}$. Sweeping through $c \in \{R, G, B\}$, it freezes the 8 walkers of the two complementary colors $(c', c'')$, sorts them along the leading coordinate into 4 locally confined diquark pairs $(\theta_a, \theta_b)$, and assigns each active walker an independent random diquark channel. From $\delta = \theta_a - \theta_b$ it builds the symmetric linear preconditioner $L(v) = s_{\text{AF}} \odot v + \gamma_{\text{tube}} (\hat\delta^\top v)\hat\delta$, runs 2-step leapfrog HMC, and every second sweep proposes an involutive spin-flip reflection $\theta' = 2\mu_{\text{diquark}} - \theta$ across an intra- or inter-baryon diquark midpoint.

## Tricks

- Because $L$ and $\mu_{\text{diquark}}$ depend only on the complementary colors $(c', c'')$, which stay fixed while color $c$ updates, $L$ is constant along the active leapfrog trajectory. No Christoffel symbols or determinant derivatives are needed, and plain Metropolis-Hastings preserves the exact product posterior $p^{\otimes 12}$.
- Diquark separation $\lvert \theta_{a,d} - \theta_{b,d} \rvert$ acts like QCD asymptotic freedom: diquarks sitting in a narrow funnel throat shrink $s_{\text{AF}}$ down to $0.02$, while diquarks in the wide mouth open $s_{\text{AF}}$ up to $6.5$ and stretch proposals along the flux-tube vector $\delta$.
- Reflecting across a partner diquark midpoint ($\theta' = \theta_a + \theta_b - \theta$, $\lvert \det(-I) \rvert = 1$) jumps straight across the narrow waist of the bimodal hourglass target in one evaluation.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every color-sector HMC update and midpoint reflection is reversible with respect to $p(\theta_c)$ given the frozen complementary colors, so the joint stationary distribution is $\prod_{i=1}^{12} p(\theta_i)$ with uniform spins. |
| Where it can break | Sorting complementary walkers along coordinate 0 pairs diquarks well when the multiscale funnel axis aligns with coordinate 0, as in these targets. If the funnel axis is rotated across many coordinates, coordinate-0 sorting can pair walkers from different funnel depths and inflate $s_{\text{AF}}$. With only 4 baryons, the 4 diquarks also span 10D–12D subspaces coarsely. |
| What the harness checks | At least 6 chains, non-degenerate chain variance guard against frozen 0%-acceptance chains, no NaNs, at most 45,000 evaluations per target, SWD $\le 4.5$ and mean error $\le 4.5$, wall time $\le 10$ s. |
| Measured | Held-in: `ess_per_1k` 1.186, SWD 1.369. Held-out: `ess_per_1k` 1.942, SWD 1.087. Wall time 5.75 s. |

## Good to know

- The spin variable $s_c \in \{-1, +1\}$ flips whenever a midpoint reflection is accepted, tracking parity flips, though the transition probabilities do not branch on $s_c$ (so parity reversibility holds unconditionally).
- "SU(3)" and "Cornell flux tube" refer to the 3-color conditional-update partition and the rank-1 diquark stretching term; no non-Abelian matrix gauge integral is evaluated.
- `harness.py` guards `min_ess` by setting ESS to 1.0 if any chain has variance below $10^{-12}$, preventing a stalled chain from scoring artificial ESS.
- Distinct from 2D planar baryon slope interpolators: this project is a 6D–10D 3-color block-preconditioned HMC sampler with involutive midpoint reflections (`mcmc_stream`).

## Files

- `quark_qcd_sampler.py`: 3-color baryon sweep, confined diquark preconditioner and midpoint spin-flip reflection (`run_quark_qcd_sampler`). Editable.
- `harness.py`: curved-funnel, twisted flux-tube and pinched-hourglass targets, budget counter, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
