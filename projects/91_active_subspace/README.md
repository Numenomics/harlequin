# 91 · Active-subspace posterior factorization

Importance sampling for 50- to 100-dimensional inverse problems that discovers the low-rank likelihood subspace from posterior gradients, fits a refined proposal in that subspace, and pairs it with the exact Gaussian prior on the orthogonal complement.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.981 held-in / 0.986 held-out, baseline -0.056 / -0.075 |
| Score | Mean IS ESS fraction minus 0.2 times mean SWD, higher is better |

## The idea

In a high-dimensional inverse problem with a standard normal prior $N(0, I_d)$ and a likelihood that acts only on $r \ll d$ linear combinations $U^\top x$, the posterior equals the prior on the orthogonal complement $U_\perp$. Factoring the proposal as $q(x) = q_{\text{active}}(U^\top x) N(U_\perp^\top x; 0, I_{d-r})$ puts all fitting effort into $r$ coordinates while keeping $\log q(x)$ exact and normalized over all $d$ dimensions.

`fit_and_sample_active_subspace` in `active_subspace.py` estimates $U$ from the eigendecomposition of the likelihood-gradient outer product $C = E_{\text{prior}}[g_{\text{lik}} g_{\text{lik}}^\top]$ (`_detect_active_subspace`), fits a full-covariance Laplace Gaussian in subspace coordinates (`_subspace_laplace`), refines it with Population Monte Carlo (PMC) candidates selected by out-of-sample ESS (`_refine_active_density`), and returns 2000 full-space draws with exact $\log q$.

## Tricks

- `_detect_active_subspace` draws 128 prior points (`N_GRAD_DRAWS=128`), evaluates `target.value_and_grad_batch`, recovers the likelihood gradient $g_{\text{lik}} = \nabla \log p(x) + x$ under the $N(0, I_d)$ prior, and keeps eigenvectors of $C$ whose eigenvalues exceed `1e-7` times the leading eigenvalue (`RANK_REL_TOL=1e-7`, capped at `RANK_MAX=12`). A QR step enforces exact orthonormality of `u_mat`.
- `_subspace_laplace` runs L-BFGS-B in the $r$-dimensional subspace, computes the central-difference precision matrix (`_fd_precision`, `FD_EPS=1e-5`), and applies one guarded Newton polish step. On linear-Gaussian targets, this Laplace density equals the exact posterior.
- `_refine_active_density` draws 8000 stage-A samples (`N_STAGE_A=8000`) from the Laplace proposal and fits three extra candidates: a moment-matched Gaussian and weighted-EM full-covariance Gaussian mixtures (`_fit_gmm`) with $K \in \{2, 4\}$ components (2 restarts, up to 60 EM iterations).
- Each candidate is scored out of sample on 3000 fresh draws (`N_VALIDATE=3000`) with `_ess_of_logw` so selection does not overfit the stage-A pool.
- Full-space sampling draws `z_s` from the chosen active density and projects standard normal noise onto the orthogonal complement via `u_perp = w_perp - (w_perp @ u_mat) @ u_mat.T`. Because $[U, U_\perp]$ is orthogonal with unit Jacobian, `log_q` is exact over all $d$ dimensions.

## Guarantees

| | |
| :--- | :--- |
| In theory | Because `u_mat` has orthonormal columns and both `q_active` and $N(0, I_{d-r})$ are normalized densities, $q(x)$ is exact and normalized in $\mathbb{R}^d$ with zero truncation bias. Self-normalized IS is consistent and the mean importance weight is an unbiased estimator of $Z$. |
| Where it can break | The decomposition assumes the prior is $N(0, I_d)$ so $g_{\text{lik}} = g_{\text{post}} + x$ holds and the complement matches $N(0, I_{d-r})$. If the true active rank exceeds `RANK_MAX=12`, if weak likelihood directions fall below `RANK_REL_TOL`, or if the active posterior has modes outside the Laplace support, ESS drops. |
| What the harness checks | No NaNs, exact output shapes, SWD $\le 3.0$ and mean error $\le 2.0$ per $\sqrt d$ on IS-resampled draws against reference draws, $\lvert \log \hat Z - \log Z \rvert \le 2.5$, at most 50,000 evaluations per target, and wall time $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.9941, mean SWD 0.066, mean $\log Z$ error 0.000. Held-out: ESS fraction 1.0000, mean SWD 0.068, mean $\log Z$ error 0.000. Wall time 3.12 s. |

## Good to know

- The held-out targets (`active_inv_80d`, `active_inv_100d`) and `active_inv_50d` are linear-Gaussian in the 4D active subspace, so `_subspace_laplace` recovers the exact posterior and achieves an ESS fraction of 1.0000. `active_nonlinear_60d` has a non-Gaussian quartic likelihood where PMC mixture refinement lifts ESS.
- In `_refine_active_density`, `ACCEPT_DELTA = 0.003` is compared against unnormalized ESS (up to 3000) rather than ESS fraction, so any candidate beating the incumbent by more than 0.003 raw ESS is accepted and `ACCEPT_RATIO = 1.01` has no effect. This does not affect statistical validity.
- Each target uses about 22,500 evaluations out of the 50,000 cap, mostly `log_prob_batch` calls during stage-A fitting and out-of-sample validation.
- For `active_nonlinear_60d`, the harness reference draws and `true_log_z` come from IS with 25,000 prior draws in the active subspace, so the reference has small Monte Carlo error.
- The method needs first-order gradients of $\log p$ for subspace discovery and subspace MAP and Hessian estimation.

## Files

- `active_subspace.py`: the active-subspace detector, subspace Laplace and PMC fitter, and full-space sampler. This is the file the research loop edits.
- `harness.py`: the targets, reference draws, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
