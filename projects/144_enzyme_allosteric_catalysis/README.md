# 144 · Enzymatic induced-fit and allosteric catalysis MCMC

An MCMC sampler for multimodal posteriors whose modes have incompatible shapes and orientations (orthogonal $8.5:1$ cigars paired with curved non-Gaussian banana wells behind $> 20$-nat barriers). A frozen warmup learns well conformations and saddle bridges, then coupled Apo (exact target) and Holo (saddle-bridged) chains mix via preconditioned HMC, replica exchange, and Jacobian-corrected Cholesky transport.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 39.06 held-in / 34.22 held-out, baseline $-0.435$ / $-0.844$ |
| Score | Mean over targets of `min_ess_per_1k_evals - 2.0 * swd - 3.0 * mode_tvd`, higher is better |

## The idea

Standard mode-jumping proposals translate or reflect offsets $x - \mu_j$ into $\mu_k + R(x - \mu_j)$. When well $j$ is a thin vertical cigar ($\sigma = (0.15, 1.25)$) and well $k$ is a thin horizontal cigar ($\sigma = (1.25, 0.15)$) or a curved banana, isometric jumps land 8 standard deviations up the wall of well $k$ and reject $> 95\%$ of the time. Biological enzymes accelerate transitions without shifting equilibrium free energies by binding substrates into a transition-state-stabilized complex ("Holo"), reshaping conformation ("induced fit"), and releasing back to free solution ("Apo", unmodified $p(\theta)$).

`run_enzyme_catalysis_sampler` in `enzyme_catalysis_sampler.py` spends $\sim 2{,}300$ warmup evaluations finding well peaks from 32 damped-ascent seeds, running short 45-step local HMC chains inside each pocket to capture full empirical spread (including curved banana arms), calibrating relative well weights on 480 importance draws, and freezing an active-site mixture $q_{\text{enz}}$ that blends the $K$ broadened wells (80%) with $\binom{K}{2}$ pairwise transition-state bridge Gaussians $\Sigma_{ij}^{\text{bridge}} = \tfrac12(\Sigma_i + \Sigma_j) + 0.28\Delta\mu_{ij}\Delta\mu_{ij}^\top$ (20%). During sampling (`400` cycles, `~21,500` total calls out of `40,000`), 8 Apo chains ($\pi_0 = p$) and 8 Holo chains ($\log \pi_1 = 0.28\log p + 0.72\log q_{\text{enz}}$) alternate three reversible moves: 2-step HMC with a randomly drawn frozen Cholesky metric, zero-call Apo $\leftrightarrow$ Holo replica swaps, and an induced-fit conformational transport $x' = \mu_k + L_k H_u L_j^{-1}(x - \mu_j)$ with Householder involution $H_u = I - 2 u u^\top$ and exact Jacobian term $\log\lvert\det L_k\rvert - \log\lvert\det L_j\rvert$. Only the 8 Apo chains are returned.

## Tricks

- Choosing the HMC mass factor $L_m$ uniformly at random from $\{0.82 L_1, \dots, 0.82 L_K, 0.19 I_D\}$ independently of the current state keeps every 2-step leapfrog trajectory strictly symplectic (avoiding position-dependent Christoffel corrections) while still giving both full-cigar steps and fine banana-tip steps.
- Blending 72% empirical pocket covariance with 28% apex Hessian covariance sizes the banana well's $L_k$ to its full bent envelope rather than its thin $0.19$ apex, keeping both Apo $\leftrightarrow$ Holo swap acceptance and Cholesky transport into the banana well high.
- Adding a $0.5\%$ uniform floor to soft well-assignment probabilities $r_j(x)$ ensures positive forward and reverse jump densities everywhere on $\mathbb R^D$.

## Guarantees

| | |
| :--- | :--- |
| In theory | All well means, Cholesky factors, weights and saddle bridges are frozen before burn-in and sampling. All three kernels satisfy detailed balance on the joint $\pi_0^{\otimes 8} \otimes \pi_1^{\otimes 8}$ state space, so the returned Apo marginal is asymptotically exact for $p$. |
| Where it can break | Any well missed by the 32 initial damped-ascent seeds (which initialize within radius $3.2$, down-weighted by $0.45\times$ on coordinates $d \ge 2$) receives no conformational Cholesky factor and no bridge, leaving only rare random HMC crossings. In dimensions $D \gtrsim 25$, estimating full $D \times D$ empirical pocket covariances from 70 warmup draws per well would require shrinkage or low-rank factors. |
| What the harness checks | At least 6 chains, no NaNs, at most 40,000 target calls per target (`~21,500` used), SWD $\le 4.5$ and mean error per $\sqrt D \le 4.5$, wall time $\le 10$ s. |
| Measured | Held-in: `min_ess` per 1,000 calls 39.41, mode-weight TVD 0.041, SWD 0.116 (baseline HMC: 0.274 ESS/1k, 0.098 TVD, 0.208 SWD). Held-out: 34.48 ESS/1k, mode-weight TVD 0.025, SWD 0.091 (baseline: 0.291 ESS/1k, 0.173 TVD, 0.308 SWD). Wall time 6.38 s. |

## Good to know

- Both mechanisms work together: linear Cholesky transport $L_k H_u L_j^{-1}$ gives near-100% acceptance between the orthogonal Gaussian cigars, while the Holo saddle bridge and fine isotropic metric $0.19 I_D$ equilibrate the non-Gaussian curved tails of the banana well where linear transport alone under-reaches.

## Files

- `enzyme_catalysis_sampler.py`: active-site pocket warmup, saddle-bridge Holo mixture, random-metric HMC, Apo/Holo replica swaps and Jacobian-corrected Cholesky transport (`run_enzyme_catalysis_sampler`). Editable.
- `harness.py`: four 5D–8D mixtures of orthogonal $8.5:1$ tilted cigars and exact curved banana wells, budget counter, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
