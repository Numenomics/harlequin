# 97 · Learned perturb-and-MAP

Importance sampling (IS) from a learned strictly convex surrogate energy whose linearly perturbed argmin defines a global bijection with an exact implicit-differentiation Jacobian.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Implemented. Score 0.885 held-in / 0.712 held-out (baseline 0.052 / -0.018) |
| Score | Mean IS ESS fraction minus 0.2 × mean SWD, higher is better |

## The idea

Raw perturb-and-MAP solves $x^*(\eta) = \arg\max_x [\log p(x) + \eta^\top x]$ directly on the target, which breaks global bijectivity when $\log p$ is not globally concave (such as `funnel_4d` and `funnel_6d`). Instead, `fit_and_sample_perturb_map` in `perturb_map.py` learns a strictly convex surrogate energy $\tilde{E}_\phi(z)$ in whitened coordinates $z = S^{-1}(x - \mu)$:
$$\tilde{E}_\phi(z) = \frac{1}{2} z^\top (L L^\top + \epsilon I) z + g_0^\top z + \sum_{k=1}^{24} w_k \, \psi(v_k^\top z + b_k), \qquad \psi(u) = \frac{1}{2}\operatorname{softplus}(u)^2, \quad w_k \ge 0.$$
Because $\nabla^2 \tilde{E}_\phi(z) \succeq \epsilon I \succ 0$ everywhere, $z \mapsto \nabla \tilde{E}_\phi(z)$ is a global diffeomorphism on $\mathbb{R}^d$. Drawing $\eta \sim t_{\nu}(0, I_d)$ ($\nu = 10$) and solving $z^*(\eta) = \arg\min_z [\tilde{E}_\phi(z) - \eta^\top z]$ yields a unique global optimum with closed-form inverse $\eta = \nabla \tilde{E}_\phi(z^*)$ and exact normalized density via implicit differentiation:
$$\log q(x^*) = \log p_\eta(\nabla \tilde{E}_\phi(z^*)) + \log \det \nabla^2 \tilde{E}_\phi(z^*) - \log \lvert \det S \rvert.$$

Training `_ConvexEnergy` maximizes the exact log-likelihood $\sum_i w_i \log q_\phi(z_i)$ over exploratory posterior draws without any Newton solves during optimization. After L-BFGS-B finishes, `solve_perturb_map` solves the 1,500 perturbed argmin problems in batch via damped Newton iterations to residual tolerance $10^{-11}$.

## Tricks

- `_probe_posterior` collects training draws in three stages using only `target.value_and_grad` and `target.log_prob_batch`: MAP plus central-difference Hessian, two rounds of adaptive Student-t IS (1,500 and 2,000 draws), and 24 steps of preconditioned MALA on 256 walkers (about 16,330 total counted calls out of the 80,000 cap).
- The convex ridge basis $\psi(u) = \frac{1}{2}\operatorname{softplus}(u)^2$ has strictly positive second derivative everywhere and activates quadratic curvature selectively across half-spaces, so it captures both the curved mean in `skew_hier` and the scale variation in `funnel`.
- Training uses exact analytical gradients of $\log p_\eta(\nabla \tilde{E}_\phi(z)) + \log \det \nabla^2 \tilde{E}_\phi(z)$ with L-BFGS-B (`maxiter = 110`, $L_2$ weight $2 \times 10^{-4}$) and BLAS matrix products for batched Hessians.
- Perturbation noise $\eta$ is drawn from a multivariate Student-t distribution with $\nu = 10$ degrees of freedom so $q$ has slightly heavier tails than a Gaussian in whitened space.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\nabla^2 \tilde{E}_\phi(z) \succeq 0.05 I$ everywhere, so $z^*(\eta)$ is a global bijection and $q$ is strictly normalized over $\mathbb{R}^d$. Plain IS is unbiased for $Z$ and self-normalized IS is consistent as the sample size grows. |
| Where it can break | If the exploratory MALA probe misses a remote mode or extreme funnel neck, $\tilde{E}_\phi$ fits only the explored region and IS weights can spike in uncovered tails. If Newton's method fails to converge within 35 steps on an extreme perturbation, $\nabla \tilde{E}_\phi(z^*)$ still evaluates the exact density at $z^*$, though the sample distribution shifts slightly from $p_\eta$. |
| What the harness checks | No NaNs and exact shapes `(1500, d)` and `(1500,)`. On IS-resampled draws, SWD $\le 3.0$ and mean error $\le 2.0$ per $\sqrt d$. $\lvert \log \hat Z - \log Z \rvert \le 2.5$. At most 80,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: score 0.885, ESS fraction 0.900, mean SWD 0.078, mean $\log Z$ error 0.011. Held-out: score 0.712, ESS fraction 0.731, mean SWD 0.092, mean $\log Z$ error 0.022. Wall 7.94 s. |

## Good to know

- The method needs first-order gradients (`target.value_and_grad` and `target.value_and_grad_batch`) during the exploratory probe and uses about 16,330 of the 80,000 allowed calls per target.
- Each `value_and_grad` call counts as one evaluation plus one gradient (2 calls against the budget).
- The funnels use $v \sim \mathcal{N}(0, 0.7^2)$, a mild funnel with exact reference draws and $\log Z = 0$.
- The skewed hierarchical targets build their reference draws and $\log Z$ from 30,000 prior IS draws, so the reference has its own Monte Carlo noise.
- Wall time is 7.94 s against the 10 s cap, driven mainly by L-BFGS-B over 1,536 training points and 24 ridge units in 6D.

## Files

- `perturb_map.py`: the learned convex perturb-and-MAP sampler (`fit_and_sample_perturb_map`).
- `harness.py`: the targets, the reference, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
