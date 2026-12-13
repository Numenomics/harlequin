# 48 · Optimal-transport ensemble fusion

Fuses three imperfect sampler clouds through a Bures-Wasserstein barycenter and geodesic moment refinement, then draws fresh particles from the frozen mixture for exact importance sampling.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.819 held-in / 0.783 held-out, baseline 0.552 / 0.514 |
| Score | $\text{mean}(\text{ESS}/M) - 0.5\,\text{mean}(\text{SWD})$, higher is better |

## The idea

Three cheap samplers (an over-dispersed Laplace fit, a diagonal variational fit, and a short MALA run) each cover part of a target or miss its covariance. `fuse_ensembles` in `ot_fusion.py` summarizes each ensemble by its sample mean and regularized covariance, then computes their Bures-Wasserstein ($W_2$) barycenter $(\bar{\mu}, \bar{\Sigma})$ in `bures_wasserstein_barycenter` using 15 fixed-point iterations of $\Sigma_{k+1} = \Sigma_k^{-1/2}(\sum_j w_j (\Sigma_k^{1/2}\Sigma_j \Sigma_k^{1/2})^{1/2})^2 \Sigma_k^{-1/2}$.

Because a single global barycenter can fall between separated modes on multimodal targets, `fuse_ensembles` builds a Student-t mixture proposal $q_0$ containing the barycenter component, each individual ensemble component, and a broad defensive Student-t component. A pilot batch of 1,024 draws from $q_0$ adapts the mixture weights (`_adapt_weights_on_pilot`) and moves each active component along the Bures-Wasserstein geodesic (`BW_GEO_T = 0.75`) toward its pilot IS-weighted moments. The adapted proposal $q_{\text{prop}}$ is then frozen, and 4,096 fresh i.i.d. particles are drawn from $q_{\text{prop}}$ to compute exact importance weights $\log w_i = \log p(x_i) - \log q_{\text{prop}}(x_i)$ and evidence $\log \hat{Z} = \operatorname{logsumexp}(\log w) - \log M$.

## Tricks

- `bures_wasserstein_barycenter` aligns over-dispersed and under-dispersed Gaussian summaries in $W_2$ geometry rather than Euclidean covariance averaging, cancelling opposite location shifts on unimodal targets.
- Keeping the individual ensemble components alongside the global barycenter preserves separated modes when different samplers land in different basins (as on `gmm_2mode_10d`).
- Moving active components along the Bures-Wasserstein geodesic toward pilot IS-weighted empirical moments prevents overfitting to finite pilot samples while tightening covariance alignment.
- Every component uses a multivariate Student-t distribution (`NU = 16.0`) plus a fixed 2% broad defensive component (`DEFENSIVE_NU = 4.0`, `DEFENSIVE_SCALE = 3.0`), bounding importance weight tails.
- Pilot adaptation (`N_PILOT = 1024`) and final importance sampling (`N_FINAL = 4096`) use disjoint draws, so the frozen-proposal IS estimator is strictly unbiased for $Z$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Conditioned on the frozen proposal $q_{\text{prop}}$, fresh i.i.d. draws from $q_{\text{prop}}$ give an unbiased estimate of $Z$ and asymptotically exact self-normalized posterior expectations as $N_{\text{final}} \to \infty$, provided $q_{\text{prop}}$ dominates the tails of $p$. |
| Where it can break | If none of the input ensembles visit a distant mode and the defensive Student-t misses it, IS can underestimate that mode's mass. In high dimensions, Student-t mixtures can suffer weight degeneracy if the target has curved ridges or funnels. |
| What the harness checks | Zero NaNs, normalized weights, `abs(log_z_hat) <= 0.25` against true $\log Z = 0$, `gate_asymptotic_exact` with `swd <= 1.5` and `mom_err <= 1.5`, at most 50,000 target evaluations, wall time $\le 10$ s. |
| Measured | Held-in (`correlated_gauss_8d`): ESS/M 0.847, SWD 0.056, $|\log \hat{Z}|$ 0.0013, score 0.8191. Held-out (`gmm_2mode_10d`): ESS/M 0.807, SWD 0.048, $|\log \hat{Z}|$ 0.0029, score 0.7831. 5,120 evaluations per target, 0.07 s. |

## Good to know

- The method uses a zeroth-order oracle (`target.log_prob_batch` only, no gradients).
- Both targets in `harness.py` are normalized ($\log Z = 0$), and 20-seed checks confirm $\mathbb{E}[\hat{Z}] = 1.0015 \pm 0.0012$ on `correlated_gauss_8d` and $1.0005 \pm 0.0012$ on `gmm_2mode_10d`.
- Evaluation scope is global only across regions covered by the input ensembles and the broad defensive component.

## Files

- `ot_fusion.py`: Bures-Wasserstein barycenter fusion, pilot adaptation, and exact IS polishing.
- `harness.py`: target definitions, imperfect ensemble generator, and validity gates.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
