# 27 · Gauge-fixed / quotient-space sampling

An HMC sampler for targets with continuous gauge symmetries that detects gauge directions from the Jacobian of the invariant observable and runs exact Faddeev-Popov quotient-space HMC on both scaling and rotation gauges.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 266.83 held-in / 111.86 held-out, baseline 39.27 / 81.42 |
| Score | Minimum ESS of the invariant observable per 1000 gradient evaluations, minus $0.5 \times$ SWD, higher is better |

## The idea

In a bilinear model $y \approx u \odot v$ or a factorization $Y \approx W W^\top$, the likelihood is flat along continuous gauge orbits ($u_i \mapsto c u_i$, $v_i \mapsto v_i / c$, or $W \mapsto W R$ with $R \in O(2)$). Ambient HMC wastes gradient evaluations drifting along those orbits, even though only the invariant observable ($u \odot v$ or the upper triangle of $W W^\top$) is identified.

`run_gauge_sampler` in `gauge_fixer.py` computes a finite-difference Jacobian of `target.invariant_observable` at one random probe point and reads the gauge directions from its null space. When the null space has more than $\max(1, d/4)$ dimensions, `_ScalingQuotient` runs HMC on the quotient coordinates $z_i = u_i v_i$ with the exact Bessel-$K_0$ Faddeev-Popov marginal prior. When `_is_paired_so2_gauge` detects a 1-D paired-row $SO(2)$ rotation orbit, `_RotationQuotient` runs HMC on the lower-triangular $O(2)$ QR slice with the exact polar volume Jacobian $\log r$.

## Tricks

- `_ScalingQuotient` infers the isotropic Gaussian prior scale $s_0$ directly from two black-box `target.log_prob` calls along the scaling orbit $(u, v) = (1, 1)$ and $(2, 0.5)$, where the likelihood is invariant. It never reads private target attributes.
- On the scaling branch, integrating out the scaling orbit gives the Bessel prior $K_0(\lvert z_i \rvert / s_0^2)$. `logp_grad` evaluates `target.log_prob_and_grad` on the symmetric slice ($u_i = \mathrm{sign}(z_i)\sqrt{\lvert z_i \rvert}$, $v_i = \sqrt{\lvert z_i \rvert}$), cancels the slice prior $\lvert z_i \rvert / s_0^2$, adds $\log K_0$, and pulls gradients back via the chain rule.
- On the rotation branch, `_RotationQuotient` fixes $W[\text{pivot}, 1] = 0$ and $W[\text{pivot}, 0] = r > 0$ to eliminate the $SO(2)$ rotation, and enforces $W[\text{pivot2}, 1] > 0$ to fix the $\mathbb{Z}_2$ column-sign reflection. Integrating out the angle contributes the exact Faddeev-Popov term $\log r$ (gradient $+1/r$ on $r$), and proposals leaving the positive half-space are rejected.
- Before sampling on the rotation branch, 18 gradient steps pick the largest-norm row as `pivot` and largest column-1 row as `pivot2`. Two damped Newton steps in quotient coordinates find the mode and compute a symmetrized positive-definite finite-difference Hessian as a frozen dense mass matrix.
- Step sizes and leapfrog counts are randomized per iteration ($\epsilon \in [0.22, 0.28]$, $L \in \{2, 3\}$ on the scaling quotient; $\epsilon \in [0.55, 0.72]$, $L = 2$ on the whitened rotation quotient).

## Guarantees

| | |
| :--- | :--- |
| In theory | Both branches run HMC with Metropolis correction on a fixed quotient target and fixed mass matrix. The scaling quotient targets the exact marginal of $u \odot v$, and the $O(2)$ QR quotient targets the exact marginal of $W W^\top$, so invariant observables are asymptotically exact. |
| Where it can break | The scaling branch assumes paired products under an isotropic Gaussian prior. The rotation branch assumes paired-row $O(2)$ symmetry and falls back to ambient HMC for other 1-D gauges. If `pivot` or `pivot2` has posterior mass near zero, boundary rejections can slow mixing while keeping detailed balance exact. |
| What the harness checks | No NaNs. At most 40,000 evaluations per target. SWD $\le 1.5$ and moment error (mean and standard deviation) $\le 1.5$ on the invariant observable against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | Invariant ESS per 1000 evaluations 266.84 held-in and 111.87 held-out. SWD 0.022 held-in and 0.017 held-out. Wall time 0.65 s. |

## Good to know

- Both quotient branches return a slice representative in ambient space rather than a draw of the full ambient parameters. Only the gauge-invariant observable follows the posterior marginal, and the harness scores only the invariant observable.
- SWD and moment error are in raw units of the observable, where the 1.5 gate is loose (the baseline already passed with SWD 0.024 and 0.019).
- The reference draws are approximate: per-coordinate sampling-importance-resampling from 8,000 prior draws for `bilinear_scale_10d`, and a short 8-chain HMC run for `matrix_rot_8d`.
- The method needs gradients of $\log p$ and a callable `invariant_observable`. The finite-difference Jacobian calls only the observable and does not count against the oracle budget.

## Files

- `gauge_fixer.py`: online gauge detection and both Faddeev-Popov quotient samplers (`run_gauge_sampler`). This is the file the research loop edits.
- `harness.py`: the two targets, reference draws, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
