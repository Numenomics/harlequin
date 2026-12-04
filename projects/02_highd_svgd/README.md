# 02 · High-D SVGD

Stein variational gradient descent (SVGD) with 64 particles and an anisotropic kernel, aimed at the variance collapse SVGD shows in 10 to 50 dimensions.

| | |
| :--- | :--- |
| Output | A particle cloud scored as draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -12.3 held-in / -11.1 held-out, baseline -12.9 / -11.8 |
| Score | $-(\text{mean SWD} + \text{mean variance error})$, higher is better |

## The idea

SVGD moves particles along $\phi(x_i) = \frac{1}{n}\sum_k [K(x_k, x_i)\nabla \log p(x_k) + \nabla_{x_k} K(x_k, x_i)]$. The first term pulls particles to high density. The second term pushes them apart. With an RBF kernel and the median-heuristic bandwidth, the bandwidth grows with the dimension, the repulsion weakens, and the cloud underestimates the posterior variance.

`interaction.py` uses the kernel $K(x, y) = \exp(-\lVert x - y \rVert^2 / h_0) + \frac{\beta}{d} \sum_j \exp(-(x_j - y_j)^2 / h_j)$ with $\beta = 0.15\,d$. The second term gives every coordinate its own median-heuristic bandwidth $h_j$. Both terms are PSD, so the sum is PSD.

## Tricks

- The per-coordinate RBF term keeps a repulsive force in each coordinate even when the isotropic bandwidth $h_0$ is large.
- The repulsion term is multiplied by 256. The update is $K\nabla \log p + 256\,\nabla K$, which equals 256 times the SVGD velocity for the flattened target $p^{1/256}$. So the stationary points of the flow are those of SVGD on $p^{1/256}$, not on $p$. Inside the 160 to 400 step budget the flow does not reach them.
- Per-coordinate AdaGrad divides each step by the root of the summed squared velocities. Gradients are clipped to $\pm 10^3$.
- Gaussian noise with amplitude $0.15$ is added to each step and decays linearly to zero over the first 100 steps.
- The step count grows with the dimension: 160 steps in 10D, plus 6 per extra dimension (400 in 50D).

## Guarantees

| | |
| :--- | :--- |
| In theory | SVGD with a PSD kernel approximates a gradient flow of the KL divergence in the many-particle, small-step limit. With 64 particles and a finite run there is no exactness claim. The bias is tuned through the kernel and the schedule. |
| Where it can break | The 256 repulsion factor changes the target of the flow, so a converged run would over-disperse. The measured SWD stays near 11 on every split, so the finite runs are far from the reference. |
| What the harness checks | `compute_kernel` on the final particles is symmetric with minimum eigenvalue $\ge -10^{-6}$. Exactly 64 finite particles with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s, at most 50,000 gradient evaluations per target. No accuracy gate. |
| Measured | SWD 11.59 held-in and 10.55 held-out, variance error 0.74 and 0.52. The baseline had SWD 12.11 and 10.89, variance error 0.83 and 0.88. |

## Good to know

- SWD here is in raw coordinates, not in posterior standard deviations. In the funnels the $x$ coordinates have marginal variance $e^{4.5} \approx 90$ and heavy tails, so the funnel targets probably dominate the mean.
- The gain over plain RBF SVGD is small. SWD fell by 0.52 held-in and 0.34 held-out, from values near 11 to 12.
- The PSD gate checks `compute_kernel`. The update uses that kernel's gradient times 256, which the gate does not see.
- Particles start at $\mathcal{N}(0, I)$. The method needs gradients of $\log p$ only. It gives no $\log Z$ and no failure signal.
- Three runs failed the 20 s wall gate (29 s, 22 s and 33 s) before the final version passed at 17.25 s.

## Files

- `interaction.py`: the kernel and the SVGD loop. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
