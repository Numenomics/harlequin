# 133 · Acoustic cymatics and Chladni standing-wave generators

An implicit sampler that sees only the first-order score $s(\theta) = \nabla \log p(\theta)$ (no $\log p$ values) on a 1,200-query budget, reconstructs log wave-amplitude across a 2D vibrating plate in the free-edge Chladni Neumann cosine eigenbasis, and deposits draws by Born's rule $\lvert \psi_0 \rvert^2$.

| | |
| :--- | :--- |
| Output | Unweighted draws without a tractable $\log q$ (`implicit_generator`) |
| Exactness tier | `T4`, projection with a persistent basis-truncation gap |
| Status | PoC. Score $-0.061$ held-in / $-0.092$ held-out, baseline $-0.636$ / $-0.563$ |
| Score | Minus the mean over targets of `swd + 0.5 * energy_distance + 2.0 * mmd_rbf`, higher is better |

## The idea

Without $\log p(\theta)$, you cannot run Metropolis-Hastings or reweight proposals, and short score-driven particle flows get trapped inside local basins with wrong relative mode weights because scores vanish along nodal lines. On a bowed Chladni brass plate, global standing-wave eigenmodes span the entire plate across nodal lines. Writing $\psi_0 = \sqrt{p}$ and $\chi = \log \psi_0 = \tfrac12 \log p$, the score field satisfies $\nabla \chi = \tfrac12 s(\theta)$ everywhere, including across deep nodal valleys.

`generate_cymatic_samples` in `cymatic_chladni.py` first spends 160 score queries on linear score regression $s(x) \approx A x + b$: coordinates where the linear fit has near-zero residual are identified as Gaussian harmonic ambient modes (with precision $-\tfrac12(A + A^\top)$), while the two coordinates with largest non-linear score residual form the Chladni plate. It then queries scores on a jittered $32 \times 32 = 1{,}024$-point plate mesh (1,184 total calls) and expands $\chi(u, v)$ in the $19 \times 19$ free-edge Neumann cosine basis $\phi_{j,k}(u, v) = \cos(j\pi(u+L)/2L)\cos(k\pi(v+L)/2L)$. Solving one $360 \times 360$ Kirchhoff-Love biharmonic-regularized Helmholtz-Hodge linear system integrates $\nabla \chi \approx \tfrac12 s_{\text{plate}}$ globally, after which `cos_f @ alpha_grid @ cos_f.T` evaluates Born-rule intensity $\lvert \psi_0 \rvert^2 = e^{2\chi}$ on a $180 \times 180$ mesh for stratified sampling.

## Tricks

- Working in log-amplitude $\chi = \log \psi_0$ avoids double-well quantum tunneling localization: an earlier experiment (`discard` in `results.tsv`) solved $(\nabla - \tfrac12 s)\psi = 0$ directly as a linear wavepacket eigenproblem and collapsed onto a single lobe of the 4-lobe cloverleaf because separated wells had four nearly degenerate near-zero eigenvalues. Integrating $\nabla \chi = \tfrac12 s$ in cosine modes couples all lobes across nodal lines and recovers their true relative weights.
- Inverse-impedance weights $(1 + 0.015\lVert s \rVert^2)^{-1/2}$ keep steep outer boundary gradients from distorting interior wave phases, while the biharmonic plate-bending penalty $1.5 \times 10^{-4}(\omega_j^2 + \omega_k^2)^2$ damps high-frequency ringing.
- Separable 1D cosine matrix multiplication evaluates all 361 modes across 32,400 fine cells in under a millisecond.

## Guarantees

| | |
| :--- | :--- |
| In theory | For any distribution that factors into a smooth 2D plate density on $[-L, L]^2$ times a Gaussian in the remaining coordinates, the Helmholtz-Hodge cosine projection converges to $\tfrac12 \log p_{\text{plate}}$ up to a constant as probe density and mode order grow. At fixed $19 \times 19$ modes and $[-3.1, 3.1]^2$ truncation, a small projection gap remains (`T4`). |
| Where it can break | The method assumes non-Gaussian structure concentrates in a 2D coordinate-aligned subspace. If three or more coordinates interact non-linearly, or if the 2D ring/fringe plane is rotated across all $D$ axes without first rotating into the eigenvectors of score residual covariance, the 2D plate slice misses off-plane coupling. Mass outside $[-3.1, 3.1]^2$ is also truncated. |
| What the harness checks | Score-only oracle (`ScoreOnlyChladniTarget` exposes no `log_prob`), at most 1,200 score queries, 1,000 finite draws of shape `(1000, D)`, `gate_projection_generalization`, wall time $\le 10$ s. |
| Measured | Held-in: SWD 0.061, Energy Distance 0.001, RBF MMD 0.0000. Held-out: SWD 0.081, Energy Distance 0.013, RBF MMD 0.0020. Wall time 3.56 s. |

## Good to know

- All four targets place their double-ring, 4-lobe cloverleaf, 6-lobe hexagonal rosette or 3-fringe interference pattern in coordinates $(0, 1)$ with independent Gaussian ambient coordinates, matching the solver's structural decomposition.
- Most of the 3.56 s wall time is spent inside `harness.py` computing pairwise Euclidean and RBF matrices for `energy_distance` and `mmd_rbf`; the solver itself takes under 0.15 s.

## Files

- `cymatic_chladni.py`: score-residual subspace split, Chladni Neumann cosine Helmholtz-Hodge solver and Born-rule mesh sampler (`generate_cymatic_samples`). Editable.
- `harness.py`: score-only Chladni targets, budget enforcement, discrepancy metrics and gates. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs, including the discarded linear-$\psi$ localization run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
