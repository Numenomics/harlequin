# 86 · Curl-gauge Liouville flow matching

A four-step continuous-time flow trained with zero target samples by minimizing the Liouville continuity PDE residual and terminal reverse KL, with an exact normalized $\log q$ for importance sampling (IS) polishing.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.302 held-in / -1.926 held-out, baseline -0.574 / -2.101 |
| Score | Mean IS ESS fraction minus 0.2 times mean SWD minus 0.1 times mean $\min(\hat k, 2)$, higher is better |

## The idea

`build_flow` in `curl_liouville_fm.py` parameterizes a four-step time-dependent velocity field $v_\phi(x, t_k) = v_{\text{lin}}(x, t_k) + v_{\text{coup}}(x, t_k)$ integrated from $z \sim N(0, I)$ over step size $\Delta t = 1/4$. The linear field $v_{\text{lin}}(x, t_k) = a_k \odot x + b_k + \alpha_k J x$ combines a diagonal dilation $a_k$ with a $2 \times 2$ block skew-symmetric curl gauge $J$ satisfying $\nabla \cdot (J x) = 0$. The coupling field $v_{\text{coup}}(x, t_k)$ partitions coordinates into conditioning $x_A$ and active $x_B$ subsets with $v_B(x) = s_k(x_A) \odot x_B + \tau_k(x_A)$, where $s_k$ carries exact divergence $\sum_{i \in B} s_{k,i}(x_A)$ and $\tau_k(x_A)$ is a divergence-free nonlinear shear/curl term.

Parameters $\phi$ are trained without target samples inside a single compiled `jax.lax.scan` loop. At each iteration, `_forward_trajectory` simulates paths from $N(0, I)$, detaches the four step midpoints via `stop_gradient`, queries `MeteredTarget.value_and_grad`, and minimizes the centered Liouville PDE residual along the geometric annealing path $\pi_t(x) \propto p_0(x)^{1-t} \pi(x)^t$ together with the terminal reverse KL $\mathbb{E}_{z \sim p_0}[\log q_\phi(x_1) - \log \pi(x_1)]$. `_inverse_log_q` computes exact normalized $\log q(x)$ by reversing the four exact sub-flows and the monotone radial warp.

## Tricks

- `_block2_lin_step` integrates $\dot x = a_k \odot x + b_k + \alpha_k J x$ analytically via the exact $2 \times 2$ block matrix exponential with exact log-determinant $\Delta t \sum_i a_{k,i}$.
- `_coup_step` integrates $\dot x_B = s_k(x_A) \odot x_B + \tau_k(x_A)$ analytically using `_phi1(u) = (exp(u) - 1) / u` with exact log-determinant $\Delta t \sum_{i \in B} s_{k,i}(x_A)$ and exact closed-form inverse.
- `_make_masks` alternates four masks (even/odd, odd/even, first-half/second-half, second-half/first-half) so pairwise and hierarchical couplings are both covered across the four steps.
- `_radial_forward` applies a learnable monotone radial warp $y = (1 + \|z\|^2 / d)^\gamma z$ at $t = 0$ with exact Newton inversion in `_radial_inverse` (8 iterations) to accommodate heavy-tailed targets while collapsing near the identity on Gaussian targets.
- `_mlp_apply` bounds coupling amplitudes with `damp = 1 / (1 + 0.002 * d^2)` inside `tanh`, preventing small-width MLP overfitting in 100 dimensions while keeping 10D and 20D flows flexible.
- A 25-step Adam warm start on 8 random starts and a Hutchinson diagonal curvature probe initialize the diagonal scales and translation before the `jax.lax.scan` optimization.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each of the four flow steps and the radial warp are smooth bijections with exact closed-form log-determinants, so `log_q_fn` is an exact normalized density with full support. Self-normalized IS with $\log w = \log p - \log q$ is consistent as sample count grows. |
| Where it can break | A single unimodal base pushed through four steps can under-cover widely separated modes if the reverse-KL term dominates, and the dimension-scaled coupling cap limits off-diagonal expressivity in 100 dimensions. Finite-sample IS weights degrade if target tails are heavier than the learned radial warp. |
| What the harness checks | Reported `n_steps` between 1 and 4, normalization self-check $E_q[N(\hat\mu, \hat\sigma^2)/q] \in [0.1, 10]$ on 512 draws, SWD of IS-resampled draws $\le 8.0$ ($\le 25.0$ on `neals_funnel_20d`), mean error $\le 6.0$ per $\sqrt d$, at most 50,000 metered evaluations per target via `MeteredTarget`, wall time $\le 25$ s, and zero NaNs. |
| Measured | Held-in: ESS fraction 0.294, mean $\hat k$ 0.658, mean SWD 2.650. Held-out: ESS fraction 0.275, mean $\hat k$ 0.618, mean SWD 10.700. Wall 16.75 s. |

## Good to know

- `harness.py` wraps every target in `MeteredTarget` so batched `jax.vmap` calls inside `build_flow` and `harness.py` are metered per element through the public API with no access to `.target`.
- Both held-in mean $\hat k$ (0.658) and held-out mean $\hat k$ (0.618) stay below 0.7 on the verified run.
- Held-out mean SWD (10.700) is dominated by `neals_funnel_20d`, whose wide variance scale has a 25.0 SWD gate.
- The method requires first-order gradients of $\log \pi$ through `MeteredTarget.value_and_grad` and `MeteredTarget.log_prob` (with custom VJP). It does not return a $\log Z$ estimate.

## Files

- `curl_liouville_fm.py`: four-step curl-gauge Liouville flow, PDE residual + reverse-KL training loop, and exact inverse density.
- `harness.py`: targets, `MeteredTarget` metering, normalization and asymptotic gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (earlier EM Gaussian/Student-t runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
