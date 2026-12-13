# 126 · Fractal Romanesco phyllotaxis densities

A gradient-free importance-sampling proposal that probes the target along three self-similar generations of golden-angle Fibonacci spirals, pools all evaluated florets with deterministic-mixture weights, and fits an anisotropic Gaussian mixture with an exact normalized $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.455 held-in / 0.588 held-out, baseline 0.024 / $-0.271$ |
| Score | Mean over targets of `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd`, higher is better |

## The idea

On a Romanesco broccoli bud, florets pack along Fermat spirals separated by the golden angle $\varphi_{\text{gold}} = 2\pi / \phi^2 \approx 137.508^\circ$, and each floret sprouts a smaller spiral at a golden scale ratio. Unlike uniform grids that explode with dimension or random draws that leave Poisson gaps, golden-angle Kronecker spirals fill disks and balls evenly at every sample count.

`fit_and_sample_romanesco` in `romanesco_phyllotaxis.py` first spends $13D$ evaluations on 1D probes along each coordinate axis to separate up to 3 non-Gaussian active axes from Gaussian background axes. It then runs three generations of Rayleigh-Vogel spirals in the active subspace: 340 primary florets at scale $R_0 = 2.05$, 32 secondary sub-florets around each of 18 diverse high-density buds at scale $R_1 = R_0 / \phi^2$, and 18 tertiary micro-florets around each of 26 finer buds at scale $R_2 = R_1 / \phi$. Finally, it pools all three generations under their exact mixture proposal density and runs 14 steps of importance-weighted EM (at zero extra target calls) to fit a 26-floret + 1-halo Gaussian mixture.

## Tricks

- Turning Vogel's uniform-disk radius $\sqrt{u_0}$ into the Rayleigh Box-Muller radius $\sqrt{-2 \ln(1 - u_0)}$ while advancing the azimuth by $2\pi / \phi^2$ keeps the golden-angle spiral layout and makes every generation's marginal pushforward an exact closed-form Gaussian.
- A Cranley-Patterson uniform shift $u_0 \sim \mathrm{Unif}([0, 1)^D)$ per bud justifies evaluating every floret under the pooled 3-generation mixture denominator $q_{\text{pool}}$, so early exploratory probes and fine micro-florets share one consistent weight system.
- Background ambient variances are estimated per floret with empirical-Bayes shrinkage (`0.65 * local + 0.35 * global`), which prevents narrow central cores from under-dispersing outer ring components.
- A 1% broad halo component guards the importance weights in far tails.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every component of $q$ is a non-degenerate full-space Gaussian and $\log q$ is evaluated by exact `logsumexp`. Self-normalized importance sampling with $q$ is consistent as the sample size grows. |
| Where it can break | The initial 1D axis sondage passes only through the origin and selects axis-aligned coordinates. A thin spiral or ring rotated obliquely across all $D$ coordinates can fool the 1D screen into mislabeling active directions as ambient. |
| What the harness checks | Gradient-free interface (`allow_grad = False`), at most 1,500 `log_prob` calls during fit, 1,000 finite draws and finite $\log q$, $\lvert \log \hat Z - \log Z \rvert \le 2.0$, finite Pareto $\hat k$, resampled SWD $\le 2.0$ and mean error $\le 2.0$, wall time $\le 10$ s. |
| Measured | Held-in: IS-ESS 0.543 per draw, Pareto $\hat k$ 0.304, resampled SWD 0.085. Held-out: IS-ESS 0.664, Pareto $\hat k$ 0.289, SWD 0.065. Wall time 1.04 s. |

## Good to know

- All four benchmark targets place their non-Gaussian spiral, ring, crescent or starburst geometry in the first three coordinates and independent Gaussians in the remaining coordinates, which suits the axis-aligned Stage-0 screen.
- The final 1,000 target evaluations used by `harness.py` to score importance weights do not count against the 1,500-call fit budget.
- On 8D targets the solver uses $104 + 340 + 576 + 468 = 1{,}488$ evaluations out of 1,500. Beyond $D = 8$ the fixed bud counts would need to shrink to stay under 1,500 calls.
- Distinct from any 2D planar-grid Romanesco interpolator: this project fits a 5D–8D continuous Rayleigh-Vogel Gaussian mixture proposal on unbounded $\mathbb R^D$.

## Files

- `romanesco_phyllotaxis.py`: apical axis screen, 3-generation Rayleigh-Vogel spiral sprouting, pooled AMIS weights and subspace EM (`fit_and_sample_romanesco`). Editable.
- `harness.py`: the four multiscale spiral/ring/crescent/starburst targets, budget enforcement, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
