# 11 · Metric discovery for Riemannian HMC

HMC with a fixed per-chain metric equal to the local Hessian of $-\log p$, and a split Hamiltonian whose quadratic part is integrated exactly.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 198 held-in / -7.04 held-out, baseline 44.6 / -8.25 |
| Score | Minimum ESS per 1,000 gradient evaluations minus $0.5 \times$ mean SWD, higher is better |

## The idea

Riemannian HMC adapts the mass matrix to the local curvature, but a dense position-dependent metric costs $O(d^3)$ per step and needs an implicit integrator. The brief asks for an $O(d)$ position-dependent metric. The code does something else. Each chain gets one fixed metric $A$: the Hessian of $-\log p$ at a point near its local mode, eigen-clipped to be positive definite. It stays fixed during sampling, so the kernel is plain Euclidean HMC with mass matrix $A$, which is exact with a Metropolis step.

The Hamiltonian is split as $H = H_{\text{ref}} + R$ with $H_{\text{ref}} = \frac12 (q-\mu)^\top A (q-\mu) + \frac12 p^\top A^{-1} p$ and $R = U - \frac12 (q-\mu)^\top A (q-\mu)$. This is split HMC in the sense of Shahbaba et al. In the eigenbasis of $A$, every mode of $H_{\text{ref}}$ is an oscillator with frequency 1, so its flow is an exact rotation by angle $t$. One proposal is a half kick from $R$, the exact rotation, and a half kick, with $t \sim U(0, 2\epsilon)$ drawn per chain. It costs one gradient.

## Tricks

- A rotation by $t$ moves every eigen-direction of $A$ the same fraction of its period, so the conditioning of the target does not limit the step. On a Gaussian target $R$ vanishes and the proposal is the exact flow.
- The Hessian is built once per chain from $d + 1$ batched gradient calls (forward differences with $\delta = 10^{-4}$). Its eigenvalues are clipped to $[10^{-4}, 10^4] \times \lambda_{\max}$.
- The center $\mu$ starts at the mean of the last 13 pilot draws and takes two Newton steps with the same Hessian, with the step length capped.
- A 40-step diagonal-mass HMC pilot with dual averaging places the chains. The rotation scale $\epsilon$ is then tuned for 25 steps toward acceptance 0.75 and frozen.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each piece of the splitting is an exact Hamiltonian flow, so the composition is symplectic and reversible, and a random $t$ independent of the state keeps it so. With the Metropolis step and a fixed $A$ the chain is exact in the long-run limit. |
| Where it can break | The metric is fixed. On the funnel the right scale of $x$ depends on $v$, and one Hessian cannot follow it. Funnel draws stay far from the reference. Sampling starts right after 25 tuning steps, with no further burn-in. |
| What the harness checks | SWD $\le 20$ and scaled mean error $\le 20$. Wall time $\le 15$ s. At most 50,000 evaluations per target. The score counts gradient calls. |
| Measured | Minimum ESS per 1,000 gradients 201.1 held-in and 1.85 held-out. SWD 6.77 held-in and 17.79 held-out. The baseline had 48.1 and 0.57 for ESS, 6.93 and 17.65 for SWD. |

## Good to know

- The held-in score is mostly the 100-dimensional Gaussian. There the proposal is near exact, ESS reaches its cap of 1,500 draws, and the run uses about 2,500 gradients. That one target gives roughly 600 per 1,000. The funnel and Rosenbrock add little.
- The funnel did not improve. Held-out SWD 17.79 sits close to the gate limit of 20 and slightly above the baseline's 17.65.
- Nothing here is $O(d)$. The metric is a dense $d \times d$ matrix with an eigendecomposition, and building it costs $d + 1$ gradients per chain.
- SWD is in raw coordinates. The method needs gradients, is local and gives no $\log Z$.

## Files

- `metric.py`: the pilot, the metric and the split-HMC sampler. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
