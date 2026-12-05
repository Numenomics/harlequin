# 65 · Optimal warp-bridge evidence estimators

Log-evidence estimation within 1,000 target evaluations using a Laplace-weighted sinh-arcsinh warped mixture proposal, genuine target draws from independent Metropolis-Hastings, and a log-space Meng-Wong bridge fixed point.

| | |
| :--- | :--- |
| Output | A single expectation, $\log Z$ (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $-0.049$ held-in / $-0.168$ held-out, baseline $-0.618$ / $-0.825$ |
| Score | Minus the root mean square error of $\log \hat Z$ over 3 seeds, averaged over targets. Higher is better, 0 is perfect |

## The idea

Bridge sampling (Meng and Wong 1996) estimates $Z = \int \tilde p(x)\,dx$ from target draws $x_i \sim p$ and proposal draws $y_j \sim q$. The optimal bridge function $r^*(x; Z) = (s_1 \tilde p(x)/Z + s_2 q(x))^{-1}$ depends on $Z$, so the estimator iterates a fixed-point equation to convergence. Warping $q$ onto $p$ increases overlap between the two densities and lowers estimator variance.

`estimate_log_z` in `warp_bridge.py` fits a warped defensive mixture proposal `q`, freezes it, and splits the remaining evaluation budget between proposal draws $y_j \sim q$ and genuine target draws $x_i \sim p$ from an independent Metropolis-Hastings chain (`_imh_sample_p`). `_mw_bridge_logspace` then solves the Meng-Wong fixed point strictly in log-space with no weight trimming.

## Tricks

- `_fit_proposal` runs multi-start L-BFGS-B (8 restarts for $d \le 8$, 5 for $d > 8$, up to 18 calls each), deduplicates modes within Euclidean distance 0.45 (up to 6 modes), and computes central-difference full Hessians (`_estimate_precision`) at each mode.
- Each discovered Gaussian component gets a Laplace evidence weight proportional to $\exp(\log \tilde p(\mu_k) + \log \lvert \det L_k \rvert)$ mixed with a 4% uniform floor, plus a 5% defensive Student-t component (`_StudentTDefensive`, $\nu = 5$, scale $2.5 \bar L + 0.1 I$) so $q$ stays heavy-tailed everywhere.
- A 48-draw pilot batch from the initial Laplace mixture fits per-coordinate sinh-arcsinh warp parameters $(\epsilon_k, \delta_k)$ in `_fit_sinh_arcsinh_warp` by regularized weighted maximum likelihood (L2 penalty 0.05 toward $\epsilon = 0, \delta = 1$) at zero extra target calls. The warped proposal is then frozen before bridge sampling.
- Remaining evaluations split roughly 55% to antithetic QMC draws $y_j \sim q$ (Halton sequence with Cranley-Patterson shift when one component is present) and 45% to `_imh_sample_p`. Because independent Metropolis-Hastings proposals are i.i.d. from the frozen $q$, all burn-in and post-burn proposals evaluate in one `target.log_prob_batch` call, followed by the exact sequential MH accept-reject loop (discarding up to 24 burn-in steps).
- `_mw_bridge_logspace` iterates $\log Z_{t+1} = \mathrm{logmeanexp}_j(\ell_q(y_j) - \mathrm{logaddexp}(\log s_1 + \ell_q(y_j) - \log Z_t, \log s_2)) - \mathrm{logmeanexp}_i(-\mathrm{logaddexp}(\log s_1 + \ell_p(x_i) - \log Z_t, \log s_2))$ until $\lvert \Delta \log Z \rvert < 10^{-11}$, avoiding overflow or underflow for any magnitude of $\log Z$.

## Guarantees

| | |
| :--- | :--- |
| In theory | With a frozen normalized proposal $q$, stationary target draws from independent Metropolis-Hastings, and no weight trimming, the Meng-Wong bridge estimator is consistent for $\log Z$ as $n_1, n_2 \to \infty$. |
| Where it can break | If multi-start L-BFGS-B misses a separated mode, both $q$ and the short IMH chain can under-represent that mode and bias $\log \hat Z$ downward. Short IMH burn-in (up to 24 steps) can leave small finite-sample correlation when $q$ matches $p$ poorly. |
| What the harness checks | At most 1,000 calls (evaluations plus gradients) per target and seed. Finite $\log \hat Z$. Over 3 seeds, absolute mean error $\le 2.0$ and RMSE $\le 3.0$ per target. Wall time $\le 10$ s. |
| Measured | Mean RMSE of $\log \hat Z$ is 0.0485 held-in (score $-0.048532$) and 0.1680 held-out (score $-0.167975$), gate pass `True`, wall time 0.44 s. |

## Good to know

- The four harness targets are rotated Gaussians (8 D and 12 D) and isotropic Gaussian mixtures with 2 and 4 modes (6 D and 8 D). On Gaussian targets the regularized sinh-arcsinh warp stays near $(\epsilon = 0, \delta = 1)$; on skewed or heavy-tailed targets it activates nonlinear warping.
- `estimate_log_z` requires first-order gradients (`target.value_and_grad` and `target.grad_log_prob`) for mode discovery and Hessians, plus `target.log_prob_batch` for pilot and bridge draws.
- The harness gates allow mean error up to 2.0 nats and RMSE up to 3.0 nats over 3 seeds per target, which is loose relative to the measured errors.

## Files

- `warp_bridge.py`: proposal fitting, sinh-arcsinh warp, IMH target sampler, and log-space Meng-Wong bridge estimator.
- `harness.py`: analytical-evidence targets, gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
