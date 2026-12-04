# 91 · Active-subspace posterior factorization

Importance sampling (IS) for 50- to 100-dimensional inverse problems whose likelihood acts on a 4-dimensional subspace. The code is still the baseline: a full-dimensional diagonal Laplace proposal.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.056 held-in / -0.075 held-out |
| Score | Mean IS ESS fraction minus 0.2 × mean SWD, higher is better |

## The idea

The brief asks for an active-subspace proposal. Find the $r = 4$ directions $U$ that the likelihood informs, from the eigenvectors of the gradient outer product $E[g g^\top]$ or a Gauss-Newton matrix. Fit a rich proposal in those 4 coordinates and use the exact prior on the orthogonal complement: $q(x) = q_{\text{act}}(U^\top x) \, p_{\text{prior}}(U_\perp^\top x)$. Then $\log q$ is exact over all $d$ dimensions. None of that is built yet.

The baseline finds the MAP with at most 60 L-BFGS-B iterations and takes central differences of the gradient for the diagonal of the Hessian. It draws 2000 points from $N(\mu, \operatorname{diag}(h)^{-1})$ and returns them with the exact Gaussian $\log q$.

## Tricks

- Curvatures are floored at 0.1 so the proposal stays finite in flat directions.
- Nothing further is built. The active subspace is a random rotation, so the posterior correlations sit off the coordinate axes and a diagonal proposal cannot represent them.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is normalized with full support, so self-normalized IS is consistent as the number of draws grows, and the plain IS mean of $w$ is an unbiased estimate of $Z$. |
| Where it can break | A diagonal Gaussian misfits the rotated 4-dimensional posterior and the non-Gaussian likelihood of `active_nonlinear_60d`. Few weights then dominate, and the estimates of $Z$ and of moments have high variance. |
| What the harness checks | No NaNs and the right shapes. On IS-resampled draws, SWD $\le 3.0$ and mean error $\le 2.0$ per $\sqrt d$. $\lvert \log \hat Z - \log Z \rvert \le 2.5$. At most 50,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.0103, mean SWD 0.333, mean $\log Z$ error 0.447. Held-out: ESS fraction 0.0063, SWD 0.407, $\log Z$ error 0.984. Wall 0.71 s. |

## Good to know

- An ESS fraction near 1% means about 13 to 21 effective draws out of 2000, averaged over targets.
- SWD looks good because most of the 50 to 100 dimensions follow the $N(0, I)$ prior, which $q$ roughly matches. Random projections mostly see those directions. SWD says little about the 4 directions that matter.
- For the linear targets the posterior is Gaussian and $\log Z$ is closed-form. For `active_nonlinear_60d` both come from IS with 25,000 prior draws in the active subspace, so the reference has its own error.
- Each `value_and_grad` call counts as one evaluation plus one gradient, so it costs 2 against the budget. The baseline stays far below the 50,000 limit.
- The method needs gradients of $\log p$.

## Files

- `active_subspace.py`: the proposal. This is the file the research loop edits.
- `harness.py`: the targets, reference draws, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
