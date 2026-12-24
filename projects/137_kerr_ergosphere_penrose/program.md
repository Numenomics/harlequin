# Project 137: Kerr Black-Hole Ergosphere Frame-Dragging MCMC (`kerr_ergosphere_sampler.py`)

## Objective
Maximize `ess_per_1k - 1.5 * swd` on ultra-thin circulating orbital rings, counter-rotating vortices, and spiral whirlpool posteriors while preserving exact marginal invariance (`T2`, MCMC Stream).

## Files
- **Mutable**: `kerr_ergosphere_sampler.py` (`run_kerr_ergosphere_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_per_1k - 1.5 * swd`
- **Hard Gate**: Bounded SWD (`<= 4.5`) and moment error (`<= 4.5`), `C >= 6` chains, non-frozen chain variance guard, zero NaNs, `<= 35,000` evaluations per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard curl-free leapfrog HMC (bounces radially across thin ring walls instead of orbiting).
- **Ideas**: Augment phase space with spin chirality $s \in \{-1, +1\}$ and a position-dependent skew-symmetric Lense-Thirring frame-dragging tensor $B(\theta_{\text{mid}}) = -B(\theta_{\text{mid}})^\top$ integrated at the leapfrog midpoint via exact orthogonal Cayley rotation $R = (I - \frac{\epsilon}{2}s B)^{-1}(I + \frac{\epsilon}{2}s B)$, which preserves kinetic energy to machine precision and satisfies exact detailed balance under $(p, s) \mapsto (-p, -s)$.
