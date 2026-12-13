# 90 · Contact-geometry / Nosé-Hoover thermostatted samplers

A Contact / Nosé-Hoover thermostatted HMC sampler that augments whitened phase space with a thermostat friction variable $\xi$ and includes the exact phase-space volume compression factor in the Metropolis-Hastings acceptance test.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 103.71 held-in / 23.35 held-out, baseline 22.97 / 14.59 |
| Score | Mean minimum ESS per 1000 target evaluations minus 0.5 times mean SWD, higher is better |

## The idea

`run_chains` in `contact_sampler.py` augments whitened coordinates $(z, p)$ with a scalar Nosé-Hoover thermostat variable $\xi \sim N(0, Q^{-1})$ (thermal mass $Q = 2 d$) and a contact volume variable $s$ satisfying $\dot s = -d \xi$. The extended Hamiltonian is $H(z, p, \xi) = -\log p(\mu + L z) + \frac{1}{2}\|p\|^2 + \frac{1}{2} Q \xi^2$.

`_contact_nose_hoover_z` integrates $L$ steps of the symmetric palindromic splitting $D(h/2) \circ C(h/2) \circ B(h/2) \circ A(h) \circ B(h/2) \circ C(h/2) \circ D(h/2)$, where $D$ updates $\xi$, $C$ contracts momentum via $p \leftarrow e^{-(h/2)\xi} p$ with exact log Jacobian $-d (h/2) \xi$, $B$ kicks momentum with $\nabla_z \log p$, and $A$ drifts position. Under the involution $R(z, p, \xi) = (z, -p, -\xi)$, every sub-step reverses cleanly, so $R \circ \Psi_h^L$ is an exact involution with exact log-Jacobian $\Delta s = \sum (-d (h/2) \xi)$. The Metropolis-Hastings acceptance ratio uses $\log \alpha = H(z_0, p_0, \xi_0) - H(z_1, p_1, \xi_1) + \Delta s$.

## Tricks

- Between trajectories, `run_chains` applies partial Gaussian refreshment to $(p, \xi)$ with correlation $c = 0.2$, followed by exact Horowitz GHMC sign handling: accepted proposals keep $(+p_1, +\xi_1)$ and rejected proposals negate to $(-p_0, -\xi_0)$.
- `_contact_nose_hoover_z` returns the endpoint gradient `gz` so accepted steps reuse it without an extra oracle call.
- Trajectory length $L$ is jittered uniformly over $\{3, 4, 5, 6, 7\}$ to avoid harmonic resonances.
- Warmup runs in `_warm_block` and freezes all preconditioner and step-size parameters before sampling begins. `_fd_hessian` checks curvature constancy at two warmup points; targets with relative covariance drift below `0.02` use the clipped inverse-Hessian Cholesky factor $L$ and step $h = 0.48$, while non-quadratic targets use a diagonal variance preconditioner and $0.85$ times the warmup-adapted step size.

## Guarantees

| | |
| :--- | :--- |
| In theory | The partial refreshment leaves $N(0, I) \times N(0, Q^{-1})$ invariant, the palindromic integrator with exact $\Delta s$ satisfies detailed balance under $R$, and the post-MH flip preserves $\pi_{\text{ext}}(z, p, \xi)$. The frozen kernel leaves the target posterior invariant. |
| Where it can break | Warmup is finite (140 iterations for non-quadratic targets), so poor initial diagonal scales on steep funnels can yield low acceptance or slow mixing. Full finite-difference Hessians cost $4d$ gradient calls during warmup, which grows linearly with dimension. Like all local HMC methods, chains can miss separated modes. |
| What the harness checks | No NaNs, all draws within $\pm 10^6$, SWD $\le 8.0$ on `ill_cond_gaussian_100d` and $\le 5.0$ elsewhere, mean error $\le 3.5$ per $\sqrt d$ against cached references, cross-chain invariance via `gate_t2_exact_start_invariance` between chain halves, at most 150,000 evaluations per target, and wall time $\le 15$ s. |
| Measured | Held-in: 103.814 min ESS per 1000 evaluations, mean SWD 0.2053. Held-out: 23.383 min ESS per 1000 evaluations, SWD 0.0632. 4 chains of 200 draws. Wall 4.84 s. |

## Good to know

- The sampler needs first-order gradients through `target.value_and_grad` and produces no $\log Z$ estimate.
- `run_chains` calls `target.value_and_grad` sequentially, so `CountedTarget` meters every warmup, Hessian, and sampling evaluation directly.
- Held-in metrics average `ill_cond_gaussian_100d` and `eight_schools`, while held-out evaluates `hier_logistic`.
- Finite-difference Hessian whitening is restricted to targets whose curvature is nearly constant across two warmup points; hierarchical targets fall back to diagonal preconditioning.

## Files

- `contact_sampler.py`: Contact / Nosé-Hoover integrator, warmup preconditioning, and Horowitz GHMC loop.
- `harness.py`: targets, `gate_t2_exact_start_invariance` and asymptotic gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (earlier broken GHMC run marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
