# 78 · Set-valued contractive CFTP

Coupling from the past (CFTP) with a bounding zonotope: push an enclosing zonotope forward from time $-T$ to $0$ through a target-evaluating implicit midpoint Langevin map until its enclosing radius drops below 0.05, then emit the coalesced centers as approximate $\varepsilon$-coalescent draws.

| | |
| :--- | :--- |
| Output | Independent draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable-bias approximate $\varepsilon$-coalescent CFTP (approaches exact Gaussian stationarity as $\varepsilon \to 0$; carries $O(h^2)$ implicit midpoint discretization bias on curved log-concave targets) |
| Status | PoC. Score -2.350596 held-in / -2.715864 held-out, baseline -5.299187 / -5.782372 |
| Score | $-$mean $\log(1 + T) - 2 \times$ mean SWD, with $T$ the backward horizon. Higher is better |

## The idea

CFTP produces zero-burn-in draws when a coupled transition map, run from time $-T$ to $0$ with shared noise, maps all starting states in a bounding set to a tiny coalesced region. The baseline ran an L2-ball enclosure with a small-step forward Euler Langevin map and needed a mean horizon of 242.3 steps held-in and 281.5 held-out.

`zonotope_cftp.py` replaces forward Euler with an implicit midpoint Langevin map `step_operator`, solving $y - \frac{h}{2}\nabla \log p(y) = x + \frac{h}{2}\nabla \log p(x) + \sqrt{2h}\,\xi$ directly against `counted_target.value_and_grad`. For any strongly log-concave target, this map is unconditionally contractive for every $h > 0$. For any Gaussian target, its stationary covariance matches $H^{-1}$ for every $h > 0$, so larger step sizes contract in under 10 steps with zero discretization bias.

On every call to `sample_zonotope_cftp`, damped Newton (`_newton_mode`) locates the mode and a central finite-difference Hessian (`_fd_hessian_neg`) measures the curvature spectrum $[m, L]$ and eigenbasis $Q$. The solver builds an initial zonotope $Z_{-T} = c_{\text{init}} + (r_{\text{init}} Q)[-1, 1]^d$ enclosing $B_2(c_{\text{init}}, r_{\text{init}})$, propagates the generator matrix $G_{t+1} = J_{\text{mode}} G_t$ and a nonlinear remainder radius $e_{t+1}$ forward from $-T$ to $0$, and doubles $T$ while reusing the backward noise tape $\xi_{-T}, \dots, \xi_{-1}$ until the enclosing L2 radius `_zonotope_l2_radius(gen, rem)` is at most 0.05.

## Tricks

- Each call calibrates from scratch with no cross-seed state cache, so all 8 seeds in the mean-consistency gate are independent.
- `step_operator` is stateless and solves the proximal midpoint equation with safeguarded Barzilai-Borwein iterations using `counted_target.value_and_grad`. Inside `sample_zonotope_cftp`, `_solve_implicit_midpoint_batch` preconditions the same equation with $(I + \frac{h}{2} H_{\text{mode}})^{-1}$, converging to $10^{-9}$ residual in 1 step on Gaussians and 3 to 6 steps on non-Gaussian targets.
- `_estimate_nonlinearity` probes the Hessian along extreme eigenvectors to separate Gaussian targets (where $h^* = 2/\sqrt{mL}$ has zero discretization bias) from curved targets (where $h$ is capped at $0.9 / \sqrt{L}$ to keep $O(h^2)$ error small).
- On non-Gaussian targets, `sample_zonotope_cftp` also propagates $2d$ antipodal extremal points of $B_2(c_{\text{init}}, r_{\text{init}})$ along certificate 0 and inflates $r_{\text{final}}$ to at least $1.5$ times their empirical spread around the center.
- `harness.py` checks `ct_check.total_calls > 0` inside `_verify_containment` so a target-free surrogate map cannot pass containment.

## Guarantees

| | |
| :--- | :--- |
| In theory | Unconditionally contractive for strongly log-concave targets. Because termination uses a finite coalescence radius $\varepsilon = 0.05$ rather than exact point coupling and implicit midpoint has no Metropolis-Hastings correction, the implementation is tunable-bias approximate (`T3`): Gaussian stationary error shrinks with $\varepsilon$, and curved log-concave targets retain $O(h^2)$ step-size bias. |
| Where it can break | Non-log-concave or multimodal targets where the proximal objective is not strongly convex, or strongly non-quadratic targets where the $O(h^2)$ midpoint bias exceeds tolerance at moderate $h$. |
| What the harness checks | Containment: 2 certificates times 3 random points in the initial ball mapped with `step_operator` must land within $r_{\text{final}}$ of $c_{\text{final}}$ with `ct_check.total_calls > 0`. Mean-consistency gate (`gate_t0_finite_unbiased`): coordinate-0 seed means across 8 seeds within 3.5 standard errors of the reference mean. Pooled SWD $\le 1.5$, zero NaNs, at most 250,000 target calls per seed, wall time $\le 20$ s. |
| Measured | Mean horizon $T = 7.7$ held-in and $13.0$ held-out. Mean SWD $0.0963$ held-in and $0.0891$ held-out. Wall time $14.04$ s. All gates pass. |

## Good to know

- Requires a first-order oracle (`log_prob` and `value_and_grad`) and assumes unimodal, strongly log-concave local geometry around the mode.
- Exploration scope is strictly local to the strongly log-concave basin containing the mode.
- The non-Gaussian targets (`ridge_logistic_4d` and `quartic_gauss_6d`) use MALA reference draws generated inside `harness.py`.

## Files

- `zonotope_cftp.py`: local calibration, stateless `step_operator`, and backward-doubling zonotope CFTP `sample_zonotope_cftp`.
- `harness.py`: targets, containment and mean-consistency gates, and scoring.
- `program.md`: project brief.
- `results.tsv`: recorded runs, with earlier Gaussian-surrogate runs marked `discard`.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
