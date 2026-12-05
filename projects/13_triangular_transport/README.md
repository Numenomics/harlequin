# 13 · Triangular transport maps

Lower-triangular Knothe-Rosenblatt transport maps with exact closed-form log-determinants, fitted by ELBO ascent and used as importance-sampling proposals.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Pass. Score -0.0231 held-in / -0.0133 held-out, baseline -0.113 / -0.358 |
| Score | Mean IS-ESS ratio minus $0.1 \times$ mean $\min(\hat k, 2)$ minus $0.2 \times$ mean SWD, higher is better |

## The idea

A monotone lower-triangular map $x = T(z)$ has a lower-triangular Jacobian with positive diagonal, so $\log\lvert\det \nabla T(z)\rvert$ is the sum of the log diagonal entries and $\log q(x) = \log \rho(z) - \log\lvert\det \nabla T(z)\rvert$ is exact. Importance weights $p(x) / q(x)$ then correct the remaining variational error.

`fit_and_sample` in `transport.py` first fits a lower-triangular affine map $T_{\text{aff}}(z) = \mu + L z$ with 80 Adam steps (`_fit_affine`). It then warm-starts a nonlinear Knothe-Rosenblatt map (`_fit_nonlinear_kr`) identically at $T_{\text{aff}}(z)$ and trains it for 85 Adam steps via chain-rule ELBO ascent (`_elbo_vjp_jit`). The nonlinear map shifts each coordinate by linear and second-order Hermite terms $h_i(z_{<i}) = c_i + \sum_{j<i} a_{ij} z_j + \sum_{j<i} b_{ij} (z_j^2 - 1)$ and passes $v_i = z_i + h_i$ through a strictly increasing monotone function built from a linear term, six centered softplus ramps, and a smooth tail continuation `_sinh_ext`. Four candidates (affine and nonlinear maps, each paired with a standard Gaussian or Student-t $\nu = 2.5$ reference) are scored by IS-ESS on a 192-draw validation batch, and 512 fresh independent draws from the frozen winner are returned.

## Tricks

- `_sinh_ext` equals $\sinh(u)$ for $\lvert u\rvert \le 10$ and continues linearly with slope $\cosh(10)$ beyond $\lvert u\rvert > 10$, so its derivative is $\cosh(\operatorname{clip}(u, -10, 10))$ identically on $\mathbb{R}$.
- Centered softplus ramps $\operatorname{softplus}(\lambda(v - t_k)) - \operatorname{softplus}(-\lambda t_k)$ vanish at $v = 0$, allowing `_init_theta_from_affine` to start the nonlinear map directly at the converged affine solution.
- Module-level JIT compilation (`_map_logdet_jit`, `_elbo_vjp_jit`) and matching batch size 32 across `_fit_affine` and `_fit_nonlinear_kr` avoid repeated XLA recompilation.
- Candidate selection uses a separate 192-draw validation batch before generating 512 fresh output draws from `out_rng`, removing validation double-dipping.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with an exact normalized $q$ whose support covers $p$ is asymptotically exact as sample count grows. |
| Where it can break | On strongly curved targets like 10D Rosenbrock, a finite-width Hermite-2 map can leave $\hat k > 0.7$, so IS variance remains high. The diagnostic $\hat k$ flags this directly. |
| What the harness checks | `MeteredTarget` enforces at most 50,000 target evaluations (counting `vmap` batches accurately). `_check_triangular_and_jacobian` checks upper triangle $\le 10^{-6}$, positive diagonal, and `log_det_fn` within $10^{-5}$ of finite-difference `slogdet` at two bulk draws $z \sim \mathcal{N}(0, I)$ and one tail draw $z \sim \mathcal{N}(0, 15^2 I)$. SWD $\le 5$, scaled mean error $\le 5$, and wall time $\le 5$ s. |
| Measured | IS-ESS ratio 0.263 held-in and 0.730 held-out. Mean $\hat k$ 0.775 held-in and -0.076 held-out. Mean SWD 1.041 held-in and 3.757 held-out. Wall time 4.66 s. The affine Gaussian baseline had ESS 0.235 and 0.415, $\hat k$ 0.835 and 0.267, SWD 1.322 and 3.730. |

## Good to know

- The map uses dense lower-triangular conditioning on all earlier coordinates $z_{<i}$, so parameter count scales as $O(d^2)$.
- SWD is evaluated on unweighted draws from $q$ in raw coordinates.
- The method needs first-order gradients for ELBO training, explores locally, and does not return $\log Z$.

## Files

- `transport.py`: `_sinh_ext`, `_map_logdet_core`, `_fit_affine`, `_fit_nonlinear_kr`, and `fit_and_sample`.
- `harness.py`: `MeteredTarget` wrapping, bulk and tail Jacobian checks, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
