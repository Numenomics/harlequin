# 93 · Deterministic chaotic-billiard thermostat samplers

A mass-whitened Hamiltonian Monte Carlo (HMC) sampler that replaces per-step pseudo-random numbers with one seeded Arnold cat-map and scrambled Sobol torus field.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 27.63 held-in / 9.64 held-out, baseline 0.021 / -0.359 |
| Score | Mean minimum ESS per 1000 target evaluations minus 0.5 times mean SWD, higher is better |

## The idea

Standard HMC draws a fresh normal momentum and a uniform Metropolis threshold from a pseudo-random generator on every iteration. Replacing those draws with a measure-preserving chaotic map on a torus removes per-step PRNG calls while keeping the uniform marginal distribution required for exact HMC transitions.

`run_chains` in `chaotic_billiard.py` builds one seeded $(d + 1)$-dimensional torus field (`_chaotic_uniforms`) up front, pushes its first $d$ columns through the inverse normal CDF `ndtri` for momenta and its last column through `np.log` for Metropolis thresholds, and runs mass-whitened leapfrog HMC (`_leapfrog`) with a full shrinkage-regularized mass matrix (`_mass_factor`) learned during warmup and frozen before sampling.

## Tricks

- `_chaotic_uniforms` generates a power-of-two pool of scrambled Sobol points in $[0, 1)^{d+1}$, applies the unimodular Arnold cat map $(2a + b, a + b) \bmod 1$ to consecutive coordinate pairs, adds an incommensurate golden-ratio Kronecker shift (`_GOLDEN`), and reorders the pool using a deterministic 2D cat-map orbit to remove temporal anti-correlation.
- Warmup runs for `w = 4 * n_warmup` iterations (600 iterations when `n_warmup=150`), split into three equal stages (`cuts = (w // 3, 2 * w // 3)`). At each cut, `_mass_factor` computes the lower Cholesky factor `a` of the sample covariance with 5% diagonal shrinkage (`shrink=0.05`, `inflate=1.0`), resets `log_eps = np.log(0.25)`, and clears the history buffer.
- During warmup, `log_eps` adapts toward `_ACC_TARGET = 0.75` at rate `_ADAPT_RATE = 0.05`, clipped to $[10^{-3}, 0.6]$. The leapfrog step count tracks a fixed trajectory length `_TRAJECTORY = 1.6` via `clip(round(1.6 / max(eps, 0.02)), 4, 12)`. After warmup, `a`, `eps`, and `n_steps` stay fixed.
- `_leapfrog` integrates in whitened coordinates $q = A x$ with identity kinetic energy, using `solve_triangular` and $g_x = A^\top \nabla \log p(q)$ so ill-conditioned targets like `ill_cond_gaussian_100d` mix rapidly without dense matrix inversions.

## Guarantees

| | |
| :--- | :--- |
| In theory | Owen-scrambled Sobol points have $\text{Uniform}(0, 1)^{d+1}$ marginals, and both the unimodular Arnold cat map and Kronecker shift preserve Lebesgue measure on the torus. With a frozen mass factor `a`, step size `eps`, and step count `n_steps`, each HMC transition leaves the target posterior marginally invariant. |
| Where it can break | Because the torus field is deterministic and finite, subtle temporal correlations in the cat-map permutation could bias finite-sample estimates without raising a warning. Heavy-tailed targets like `student_t_10d` (2.5 degrees of freedom) can still trigger occasional leapfrog overflows during warmup, which `_leapfrog` rejects cleanly. |
| What the harness checks | No NaNs, exact chain shape `(4, 250, dim)`, draws within $\pm 10^6$, SWD $\le 8.0$ on `ill_cond_gaussian_100d` and $\le 5.0$ elsewhere, mean error $\le 3.5$ per $\sqrt d$ against cached reference draws, at most 150,000 evaluations per target, and wall time $\le 15$ s. |
| Measured | Held-in: 28.78 ESS per 1000 evaluations, mean SWD 2.29. Held-out: 9.78 ESS per 1000 evaluations, SWD 0.29. Wall time 12.27 s (4 chains of 250 draws). |

## Good to know

- `run_chains` expands warmup by `_WARMUP_MULT = 4` (600 warmup steps instead of 150). All warmup gradient evaluations are counted in `ct.grad_count` and wall time.
- `field[:, 0, :dim]` initializes both the starting position `q` and the iteration-0 momentum `z`. This occurs only at warmup step 0.
- `harness.py` does not verify the zero-PRNG property directly. The held-in mean SWD (2.29) is dominated by heavy-tailed `student_t_10d` (2.5 degrees of freedom) in raw units, where the per-target gate is 5.0.
- The targets are `rosenbrock_10d` and `student_t_10d` held-in, and `ill_cond_gaussian_100d` held-out.
- The sampler is local, needs first-order gradients of $\log p$, and gives no estimate of $\log Z$.

## Files

- `chaotic_billiard.py`: the zero-PRNG cat-map/Sobol HMC sampler. This is the file the research loop edits.
- `harness.py`: the run settings, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
