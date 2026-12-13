# 70 · Ultrametric / p-adic tree-space samplers

Mode jumping on hierarchical multimodal targets using a subdominant ultrametric tree. `sample_padic_ultrametric` discovers modes during burn-in, estimates each mode's local covariance from finite-difference Hessians, freezes the tree geometry, and then runs target-evaluated preconditioned HMC interleaved with Voronoi-reversible ultrametric mode-jump Metropolis-Hastings moves.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.924 held-in / 0.793 held-out, baseline -0.524 / 0.021 |
| Score | Mode switch rate minus 2 times mode-weight TVD minus 0.2 times SWD. Higher is better |

## The idea

When modes sit on a hierarchy of scales, Euclidean distances between them induce a subdominant ultrametric: the minimax edge length along the minimum spanning tree of the mode centers. That ultrametric defines a p-adic ball tree whose branch heights guide mode-to-mode jump probabilities.

`sample_padic_ultrametric` in `padic_sampler.py` runs in two stages. During burn-in, `_discover_modes` launches 64 normalized gradient ascent trajectories from $N(0, 2.5^2 I)$ for up to 60 steps, merges endpoints within 0.4 of a cluster mean, and runs up to 8 backtracking gradient polish steps per center $\mu_i$. `_estimate_local_cholesky` then computes a forward finite-difference Hessian of `target.value_and_grad` at each $\mu_i$, clips the eigenvalues of $-H_i$ to $[10^{-2}, 10^4]$, and stores the local Cholesky factor $L_i$ with $\Sigma_i = L_i L_i^T$. `_subdominant_ultrametric` computes the pairwise ultrametric matrix $U$ and freezes the off-diagonal jump probabilities $q(j \mid i) \propto \exp(-0.3 U_{ij})$.

With all tree parameters frozen, 8 chains run 40 burn-in steps and 500 recorded steps in $x$-space. Each step alternates two target-invariant kernels. First, a 3-step preconditioned HMC kernel (`eps=0.45`) using `target.value_and_grad` and the Cholesky factor of the mean local covariance updates $x$ with a standard Metropolis-Hastings test. Second, an ultrametric mode-jump kernel finds the nearest mode $i$ in Euclidean distance, proposes $j \sim q(\cdot \mid i)$, maps $x_{\text{prop}} = \mu_j + L_j L_i^{-1}(x - \mu_i)$, rejects immediately if $x_{\text{prop}}$ is not nearest to $\mu_j$, and otherwise accepts with $\log \alpha = (\log p(x_{\text{prop}}) - \log p(x)) + (\log |\det L_j| - \log |\det L_i|) + (\log q(i \mid j) - \log q(j \mid i))$.

## Tricks

- Rejecting any proposed jump whose endpoint falls outside Voronoi cell $V_j$ guarantees that the forward map $T_{i \to j}$ and reverse map $T_{j \to i}$ pair the exact same regions, so detailed balance holds for any continuous target $p(x)$ without assuming Gaussian modes or equal weights.
- Evaluating `target.value_and_grad(x_jump)` during the mode-jump test gives both the log-density and the gradient for a single oracle call, so an accepted jump feeds directly into the next HMC leapfrog step with no extra gradient call.
- Estimating $L_i$ from finite differences of `target.value_and_grad` avoids assuming normalized densities or isotropic scales, so arbitrary additive constants in $\log p$, unequal mode weights, and anisotropic local shapes are handled directly.
- Running 40 burn-in MCMC steps per chain after initializing at $\mu_{c \bmod k} + L_{c \bmod k} z$ lets the exact mode-jump chain equilibrate when true mode weights are unequal.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both kernels are strictly reversible with respect to $p(x)$ once $\mu_i$, $L_i$, the HMC preconditioner, and $q(j \mid i)$ are frozen. The chain is `T2` asymptotically exact for any smooth continuous density whose modes are connected by the HMC kernel or the tree jumps. |
| Where it can break | Modes missed by the 64-start gradient ascent have no tree leaf and can only be reached by local HMC. If modes overlap heavily, Voronoi boundary rejections reduce the mode-jump acceptance rate. Very sharp local curvature outside the eigenvalue clip $[10^{-2}, 10^4]$ can degrade HMC acceptance. |
| What the harness checks | At most 50,000 oracle calls per target, zero NaNs, SWD at most 5.0, mean error per $\sqrt{d}$ at most 5.0 against 1,024 reference draws, and wall time at most 10.0 s. |
| Measured | Held-in (4 modes, 6 D): score 0.924, switch rate 0.950, mode-weight TVD 0.007, SWD 0.060, 21,020 calls. Held-out (8 modes, 10 D): score 0.793, switch rate 0.844, mode-weight TVD 0.022, SWD 0.037, 20,303 calls. Wall time 3.53 s. |

## Good to know

- Requires first-order derivatives (`target.value_and_grad`). It does not estimate $\log Z$.
- Mode discovery is local multi-start ascent from $N(0, 2.5^2 I)$; modes much farther from the origin need a broader initial design.
- On the 8-mode target, sibling modes are separated by $1.0$ ($2.5\sigma$), so about 15% of jumps cross the sibling Voronoi boundary and reject to preserve exact reversibility. That explains why the held-out switch rate is 0.844 rather than near 1.0.
- The sampler uses about 20,000 to 21,000 calls per target out of the 50,000 budget, with roughly 3,500 calls spent on mode discovery and Hessian estimation.

## Files

- `padic_sampler.py`: mode discovery, local Hessian Cholesky estimation, subdominant ultrametric tree construction, and the target-evaluated HMC plus mode-jump chain.
- `harness.py`: hierarchical 4-mode and 8-mode targets, budget metering, gates, and scoring.
- `program.md`: research brief and metric definition.
- `results.tsv`: recorded benchmark runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
