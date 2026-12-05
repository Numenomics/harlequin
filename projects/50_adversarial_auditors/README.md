# 50 · Adversarial posterior-failure auditors

A classifier that reads a finished multi-chain MCMC output plus 500 target evaluations and returns the probability that the draws do not represent the posterior.

| | |
| :--- | :--- |
| Output | Audit scores (`certified_audit`) |
| Exactness tier | `T1`, certified containment |
| Status | PoC. Score 0.983 held-in / 0.963 held-out, baseline 0.657 / 0.658 |
| Score | $0.5\,$ROC-AUC $+ 0.5\,(1 - \text{Brier})$ over labelled chain sets, higher is better |

## The idea

Convergence diagnostics such as $\hat R$ compare chains with each other. They cannot see a failure that every chain shares, such as a missing mode or clipped tails. The target score $\nabla \log p$ can see it. Stein's identity says $\mathbb{E}_p[\mathcal{A}_p \phi(x)] = 0$ for the Langevin Stein operator $\mathcal{A}_p \phi = \phi \cdot \nabla \log p + \nabla \cdot \phi$. If the draws come from some other distribution, the sample mean of $\mathcal{A}_p \phi$ drifts away from zero for a suitable test function $\phi$.

`audit_chain` in `auditor.py` spends the whole budget on passive evaluations. It takes 125 evenly spaced draws from each of the 4 chains and calls `value_and_grad` once on each. `_compute_features` turns $\log p$ and $\nabla \log p$ at those 500 points into 10 Stein and log-density features. A fixed logistic map with weights `_WEIGHTS` turns those features into `p_broken`.

## Tricks

- Every Stein statistic is a z-score: the sample mean of the Stein terms divided by its own standard error. If the draws are correct, each one is roughly standard normal whatever the target dimension or scale. One set of logistic weights can then transfer to unseen targets.
- Test functions are bounded or localized, so heavy tails do not swamp them: a centered radial $\phi(x) = (x - \text{med}) \log(1 + (r/r_{\text{med}})^2)$ in `z_stlog`, $\tanh$ of IQR-scaled coordinates in `z_bnd`, and soft sigmoid shells at radial quantiles 0.55 to 0.95 in `shell_max`. The shell scan locates where the mass is wrong, which catches truncated tails.
- `_ksd_max` runs a multi-scale RBF kernel Stein discrepancy on coordinates scaled by their IQR, with the median heuristic bandwidth times 0.35, 0.5, 1, and 2. The largest U-statistic z-score wins.
- Two further identities test scale: `z_scale` checks $\mathbb{E}[(x - \mu) \cdot \nabla \log p] = -d$ and `_matrix_identity` checks the diagonal of $\mathbb{E}[(x - \text{med}) \nabla \log p^\top] = -I$. `_radial_bias` at the 60% quantile compares the observed radial density with the one the score predicts.
- An active layer of k-means seeded gradient-ascent probes (`_scout_features`) is in the code, switched off (`_USE_SCOUTS = False`). On this cache the evaluations did more good as passive draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each Stein statistic has mean zero under the target, so a large value is evidence of a mismatch. The tier label says certified containment. This code certifies nothing: it outputs a calibrated probability estimate. |
| Where it can break | A failure that leaves the tested moments of the Stein terms unchanged goes unseen. The logistic weights are fitted to the four failure types in the cache and can be miscalibrated on others. |
| What the harness checks | At most 500 `log_prob` plus `grad_log_prob` calls per chain set, `p_broken` finite and in $[0, 1]$, total wall time $\le 30$ s for all 100 chain sets. |
| Measured | Held-in: ROC-AUC 0.9967, average precision 0.9970, Brier 0.0308 (score 0.9829). Held-out: ROC-AUC 0.9775, average precision 0.9813, Brier 0.0509 (score 0.9633). 500 evaluations per chain set, 18.02 s. |

## Good to know

- The test chains are synthetic. `scripts/build_cache.py` draws 4000 i.i.d. reference draws per set and breaks half of them by dropping one mode, shrinking toward the mean by a factor 0.65 to 0.80, shifting the mean by $0.45\sigma$, or cutting the outer 15% by radius. The draws have no autocorrelation, so the cache does not test stuck or slowly mixing chains.
- The logistic weights in `_WEIGHTS` are hard-coded and fitted with L2 regularization (0.2) on the held-in split, so the held-in score is an in-sample number.
- The method needs first-order oracle access ($\log p$ and $\nabla \log p$). It does not use chain order or between-chain statistics.
- Both splits are small (60 held-in and 40 held-out chain sets), so one misranked pair moves ROC-AUC by about 0.001 held-in and 0.0025 held-out.

## Files

- `auditor.py`: the auditor. This is the file the research loop edits.
- `harness.py`: loads the labelled cache, runs the auditor under a counted budget, and scores it. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
