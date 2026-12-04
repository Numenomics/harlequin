# 28 · Controlled non-equilibrium diffusions

Annealed importance sampling (AIS) over 32 levels from a Gaussian prior to the target, with MALA moves whose proposal drift is pushed toward the target score, and Jarzynski weights that give an unbiased estimate of $Z$.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.104$ held-in / $-0.206$ held-out, baseline $-0.121$ / $-0.487$ |
| Score | Mean ESS/M minus $0.5 \times$ the standard deviation of $\log \hat Z$ across seeds minus $0.2 \times$ SWD, higher is better |

## The idea

AIS moves particles through the geometric path $\pi_k \propto p_0^{1 - \beta_k} p^{\beta_k}$ with $p_0 = N(0, 1.5^2 I)$. Each level adds the Jarzynski increment $(\beta_k - \beta_{k-1})(\log p - \log p_0)$ at the current state, then applies a $\pi_k$-invariant kernel. The mean of $e^{\log w}$ is then an unbiased estimate of $Z$, whatever the kernel. A better kernel only lowers the variance.

`run_controlled_ais` in `diffusion_bridge.py` runs 128 particles through 32 levels with three MALA substeps per level. The proposal drift is $\tfrac{1}{2}\epsilon^2 [\nabla \log \pi_k + \gamma (\nabla \log p - \nabla \log \pi_k)]$ with $\gamma = 0.35 (1 - \beta_k)$. This tilts early moves toward the target score. A Metropolis-Hastings test with the matching reverse drift keeps each move $\pi_k$-invariant. The "control" acts only on the proposal. There is no learned control $u_t(x)$ and no Girsanov path weight.

## Tricks

- The extra target-score term in the drift pulls particles toward the target modes while $\beta$ is small. The MH correction absorbs it, so the weights stay the plain AIS weights.
- The schedule is $\beta_k = (k/32)^{1.7}$, which spends more levels at small $\beta$.
- Three MALA substeps per level give each particle more moves at the same number of levels.
- The step size depends on $\beta$ only: $\epsilon = 0.18\,(0.75 + 0.5\,\lvert \beta - 0.5 \rvert)$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each kernel is $\pi_k$-invariant, so $\hat Z$ is unbiased for any number of levels. The weighted particles are consistent for the target as the number of particles grows. |
| Where it can break | With 32 levels the incremental weights vary a lot, and a few particles carry most of the weight. In a multimodal target the mode proportions come out wrong if particles do not move between modes. The estimate stays unbiased but has high variance. |
| What the harness checks | Finite, normalized weights and a finite $\log \hat Z$. $\lvert \overline{\hat Z} / Z - 1 \rvert \le 3.5$ standard errors over 4 seeds. Per seed, SWD $\le 2.0$ and mean error $\le 2.0$ on 512 weighted resamples against exact reference draws. At most 25,000 evaluations per seed, and wall time $\le 10$ s. |
| Measured | ESS/M 0.097 held-in and 0.087 held-out. Standard deviation of $\log \hat Z$ 0.157 and 0.348. SWD 0.612 and 0.594. |

## Good to know

- An ESS/M below 0.1 means about 12 of the 128 particles carry the weight. The gain over the baseline is mostly in the $\log \hat Z$ spread. The held-in SWD got worse (0.506 in the baseline).
- The unbiasedness gate uses only 4 replicates. It catches gross bias and little else.
- SWD is in raw units. The targets are two-component Gaussian mixtures with component standard deviations 0.7 to 0.85, so a gate of 2.0 is loose.
- The code computes a weighted particle mean `mu_ctrl` at every level and never uses it. The docstring mentions mean-shift control and acceptance-based step-size adaptation. Neither is in the code.
- The method needs gradients of $\log p$ and a normalized base density. It gives $\log Z$ directly.

## Files

- `diffusion_bridge.py`: the annealed sampler (`run_controlled_ais`). This is the file the research loop edits.
- `harness.py`: the two mixture targets with known $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
