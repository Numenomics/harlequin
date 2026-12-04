# 86 · Curl-gauge Liouville flow matching

A four-step affine flow from a Gaussian or Student-t base, fitted to the target without target samples and corrected by importance sampling (IS) with an exact $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.200 held-in / -1.73 held-out, baseline -0.574 / -2.10 |
| Score | Mean IS ESS fraction minus 0.2 × mean SWD minus 0.1 × mean $\min(\hat k, 2)$, higher is better |

## The idea

The brief asks for a velocity field $v_\phi(x,t)$, trained only by minimizing the Liouville PDE residual along trajectories from $N(0, I)$, with a divergence-free curl term to straighten paths. It is integrated in at most four steps, and $\log q$ comes from $\int \nabla \cdot v \, dt$. IS then removes the remaining bias.

The code builds a much simpler version. Each mixture component has an affine field $v_k(x) = (S_k - I)x + d_k + \alpha J x$, so one Euler step is $x \mapsto M_k x + d_k$ with $M_k = S_k + \alpha J$. Four steps compose to one affine map. The flow is therefore a mixture of up to 8 Gaussians or Student-t's, and $\log q$ is exact from the inverse map and $4 \log \lvert \det M_k \rvert$. No Liouville residual is computed. The components are fitted by importance-weighted EM against the unnormalized target.

## Tricks

- Mode search finds the component centres. 24 Adam runs of 80 steps from wide Gaussian starts are deduplicated at distance $0.5\sqrt{d}$. A central-difference Hessian of the gradient at each mode, with clipped eigenvalues, gives the component scale $B_k$.
- $S_k = B_k^{1/4}$, and $d_k$ solves $(I + M + M^2 + M^3) d_k = \mu_k$. With $\alpha = 0$ the four steps land exactly on mean $\mu_k$ and scale $B_k$.
- EM weights are tempered. Each of the 6 rounds draws 1536 points and raises the IS weights to a power from 1 down to 0.03 until the weight ESS reaches 40%. This keeps the covariance update from collapsing onto a few draws. Covariances are shrunk toward their diagonal.
- Eleven candidate flows compete: Gaussian, $t_8$ and $t_4$ bases, the mixture with curl $\alpha = 0.12$, single and diagonal Laplace fits, and a broad "bulk" fit from tempered IS around the origin. Each is scored on fresh draws by weight ESS, a moment-ratio gap, a mode-coverage check and the log-weight spread. The harness normalization check is replayed. Candidates whose log weights have a standard deviation above 200 are dropped.
- $J$ is a block-diagonal skew matrix, so $\nabla \cdot (Jx) = 0$ for the continuous field. The Euler step $S + \alpha J$ still changes the determinant, and the code uses the exact `slogdet`, so $\log q$ stays exact.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is a normalized density with full support. Self-normalized IS with $\log w = \log p - \log q$ is consistent as the number of draws grows. |
| Where it can break | A mode that no Adam start reaches gets almost no mass, and finite-sample IS does not recover it. Gaussian candidates on heavy-tailed targets give weights with infinite variance. A held-in mean $\hat k$ of 1.42 shows the weights are unreliable on at least one target. |
| What the harness checks | Reported step count between 1 and 4. A normalization check $E_q[N(\hat\mu, \hat\sigma^2)/q] \in [0.1, 10]$ on 512 draws. SWD of IS-resampled draws $\le 8.0$ ($\le 25.0$ on `neals_funnel_20d`) and mean error $\le 6.0$ per $\sqrt d$. At most 50,000 evaluations per target, wall $\le 25$ s, no NaNs. |
| Measured | Held-in: ESS fraction 0.277, mean $\hat k$ 1.42, mean SWD 1.97. Held-out: ESS fraction 0.423, mean $\hat k$ 0.576, mean SWD 10.45. Wall 5.1 s. |

## Good to know

- The step count is self-reported. Nothing counts Euler steps. Because each field is affine, four steps buy no more flexibility than one.
- The normalization check only asks for a ratio within a factor of 10. `build_flow` runs the same check on its candidates before it picks one.
- The SWD gate is four times looser than the default `T2` gate of 2.0. The held-out SWD of 10.45 is a mean that includes the funnel, which may go to 25.
- It needs gradients. Each Hessian costs $2d$ gradient calls, so up to 1600 calls for 8 modes in 100 dimensions. The code calls `target.log_prob` through its own `vmap` and adds the counts to the `CountedTarget` counters by hand.
- The score can rise through ESS while $\hat k$ stays above 0.7, and the $\hat k$ term is capped at 2.
- The flow gives no $\log Z$ estimate, and the harness does not ask for one.

## Files

- `curl_liouville_fm.py`: mode search, EM fit and candidate selection. This is the file the research loop edits.
- `harness.py`: the targets, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
