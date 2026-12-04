# 48 · Wasserstein-barycenter heterogeneous ensembles

Fuses three imperfect sample sets (a Laplace fit, a diagonal VI fit and a short MALA run) into one weighted particle set, by importance weights against a fitted Student-t mixture whose component weights are tuned on the same particles.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.594 held-in / 0.600 held-out, baseline 0.552 / 0.514 |
| Score | Mean IS-ESS over particle count $- 0.5 \cdot$ mean SWD, higher is better |

## The idea

Each of the three samplers is wrong in its own way, and the goal is one weighted set that represents the posterior. The title and brief point at Wasserstein barycenters and entropic OT. The code uses no transport. It uses mixture importance sampling with an M-PMC weight update.

`fuse_ensembles` pools the $3 \times 256$ draws. It fits one multivariate Student-t ($\nu = 12$) to each ensemble from its sample mean and covariance, and adds a broad defensive Student-t ($\nu = 4$, 3 times the pooled covariance) with fixed mass 0.02. It calls `log_prob_batch` once on all 768 particles. Eight M-PMC sweeps then update the three free mixture weights, $\alpha_j \leftarrow \sum_i w_i r_{ij}$, with responsibilities $r_{ij} = \alpha_j q_j(x_i)/q_{\text{mix}}(x_i)$ and weights $w_i \propto p(x_i)/q_{\text{mix}}(x_i)$. The returned weights are $p(x_i)/q_{\text{mix}}(x_i)$, normalized, and $\log \hat Z$ is their log mean.

## Tricks

- Student-t components have heavier tails than the Gaussian targets, which bounds $p/q$ in the tails.
- The defensive component keeps $q_{\text{mix}}$ away from zero between and around the ensembles.
- The M-PMC sweeps reuse the cached $\log p$ values, so the whole method costs exactly 768 target evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized IS is consistent when the particles are drawn from the density in the denominator. |
| Where it can break | Here they are not. The particles come from the three original samplers in equal shares. The denominator is a fitted Student-t mixture with weights tuned on the same particles, plus a defensive component that was never sampled. The weighted cloud then targets $p \cdot q_{\text{true}} / q_{\text{mix}}$, which equals $p$ only if $q_{\text{mix}}$ matches the true pooled sampling density. The bias is silent, and it applies to $\log \hat Z$ too. |
| What the harness checks | No NaNs, finite $\log \hat Z$, particle shape, normalized weights, at most 50,000 evaluations per target, SWD $\le 1.5$ and mean error (norm over $\sqrt d$) $\le 1.5$ on 2048 resampled draws (`gate_asymptotic_exact`), wall time $\le 10$ s. |
| Measured | IS-ESS ratio 0.633 and SWD 0.078 held-in, IS-ESS ratio 0.639 and SWD 0.078 held-out, against 2048 exact reference draws. |

## Good to know

- The ESS term rewards flat weights, not correct ones. The M-PMC update moves $q_{\text{mix}}$ toward $p$ at the sampled points, which flattens the weights whether or not $q_{\text{mix}}$ describes where the particles came from.
- The ensembles are synthetic. The harness draws them from Gaussians around the truth (`correlated_gauss_8d`) or around each mode (`gmm_2mode_10d`). The fitted components are then close to the true sampling densities, and the measured SWD of 0.078 suggests the bias is small on these targets. The harness has no test that would detect it.
- The method cannot reach mass that no ensemble covers. It needs $\log p$ values only, no gradients, and runs in 0.04 s.

## Files

- `ot_fusion.py`: the mixture fit, the M-PMC sweeps and the weights (`fuse_ensembles`). This is the file the research loop edits.
- `harness.py`: the targets, the synthetic ensembles, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
