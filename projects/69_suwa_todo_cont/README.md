# 69 · Continuous-space Suwa-Todo lifting

A target-exact, non-reversible continuous MCMC sampler that applies the Suwa-Todo geometric weight allocation to an importance-weighted candidate pool drawn from a frozen Laplace-preconditioned defensive mixture.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 344.3 held-in / 258.2 held-out, baseline 0.051 / 0.030 |
| Score | Minimum split-ESS per 1,000 target calls minus 0.5 times SWD minus 0.5 times the rejection rate, averaged over targets. Higher is better |

## The idea

The Suwa-Todo geometric allocation (Suwa and Todo 2010, Eq. 10) builds a transition matrix $P$ over $K$ discrete states with weights $w$ that satisfies global balance, $\sum_i w_i P_{ij} = w_j$, without detailed balance. Its self-transition mass is $\max(0, 2 \max_k w_k - 1)$, which is zero whenever no single state holds more than half the weight.

`sample_suwa_todo_cont` in `suwa_todo_cont.py` lifts this discrete allocation to continuous space with exact target invariance. Given the current state $x_0$ and a frozen proposal $q$, each step draws $K - 1$ auxiliary candidates $x_1, \dots, x_{K-1} \sim q$. Conditional on the unordered pool $\{x_0, \dots, x_{K-1}\}$, the joint stationary density $p(x_0)\prod_{m \ne 0} q(x_m)$ assigns state $m$ exact conditional weight $w_m \propto p(x_m)/q(x_m)$. `suwa_todo_allocation` builds $P$ from these target-evaluated weights and selects the next state directly, with no Metropolis-Hastings accept-reject step.

## Tricks

- `_fit_preconditioner` runs L-BFGS-B (up to 30 iterations) to locate the MAP $\mu$ and computes the local precision $H = -\nabla^2 \log p(\mu)$ by central differences of `target.value_and_grad`, clipping eigenvalues to $[10^{-3}, 10^6]$ before Cholesky factorization.
- `_DefensiveProposal` freezes the normalized mixture $q(x) = 0.85 N(x; \mu, \Sigma) + 0.15 t_5(x; \mu, 1.5^2 \Sigma)$ before any chain begins. The heavy-tailed Student-t component keeps $p/q$ bounded on non-Gaussian tails such as multivariate Student-t posteriors.
- With default `pool_size = 3`, each step draws 2 fresh auxiliary candidates from $q$. Because auxiliary candidates are i.i.d. from the frozen $q$, all candidate densities across all chains and steps evaluate in one vectorized `target.log_prob_batch` call.
- Before calling `suwa_todo_allocation`, each pool is randomly permuted (`rng.permutation`) so equal-weight ties break symmetrically, preserving exact permutation equivariance and global balance.
- Every transition uses the true `target.log_prob_batch` values through $\log w_m = \log p(x_m) - \log q(x_m)$, with 20 burn-in steps discarded per chain and self-transitions (`nxt_orig == 0`) counted in `reject_rate`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Because $q$ is frozen before sampling and every transition applies `suwa_todo_allocation` to exact importance weights $w_m \propto p(x_m)/q(x_m)$ on a symmetric pool, the kernel satisfies exact global balance for any continuous target $p$ where $q > 0$. |
| Where it can break | When $q$ is centered on a single mode, separated modes receive little mass from $q$ and mixing between modes is slow. On targets with severe nonlinear curvature or much heavier tails than $t_5$, a single high-weight state can hold $w_{\max} > 0.5$ and increase self-transitions. |
| What the harness checks | At most 100,000 target calls per target. No NaNs. Reported `reject_rate` in $[0, 1]$. Unstandardized SWD $\le 5.0$ and mean error per $\sqrt{d} \le 5.0$ against 1,024 exact reference draws. Wall time $\le 10$ s. |
| Measured | Held-in score 344.311510 (`hi_ess1k=344.430`, `hi_rej=0.120`), held-out score 258.241032 (`ho_ess1k=258.405`, `ho_rej=0.194`), gate pass `True`, wall time 2.42 s. |

## Good to know

- `harness.py` tests both correlated Gaussians (`corr_gaussian_8d`, `aniso_gaussian_10d`, `corr_gaussian_14d`, `aniso_gaussian_16d`) and correlated multivariate Student-t targets (`corr_student_8d`, `corr_student_12d`, $\nu = 8$).
- `sample_suwa_todo_cont` uses first-order gradients (`target.value_and_grad`) during burn-in preconditioning and `target.log_prob_batch` during sampling.
- The kernel is local to the mode found by L-BFGS-B from the origin and does not estimate $\log Z$.

## Files

- `suwa_todo_cont.py`: Suwa-Todo geometric allocation, frozen defensive preconditioner, and pool MCMC sampler.
- `harness.py`: correlated Gaussian and Student-t targets, gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
