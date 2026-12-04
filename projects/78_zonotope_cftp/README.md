# 78 · Set-valued contractive CFTP

Coupling from the past (CFTP) with a bounding set: push a ball that holds all starting states forward through a coupled contractive map until it is small, then emit its center as a draw. The current code runs this scheme on a Gaussian approximation of the target, so its draws come from that approximation and not from the posterior.

| | |
| :--- | :--- |
| Output | Independent draws (`mcmc_stream`) |
| Exactness tier | `T0`, finite-sample unbiased (claimed; see below) |
| Status | PoC. Score -0.887 held-in / -0.892 held-out, baseline -5.30 / -5.78 |
| Score | $-$mean $\log(1 + T) - 2 \times$ mean SWD, with $T$ the backward horizon. Higher is better |

## The idea

CFTP gives exact draws when a coupled update map, run from time $-T$ to $0$ with shared noise, sends every starting state to one point. For continuous states one tracks a set that encloses all paths. `program.md` proposes zonotopes or affine arithmetic for that set and a contractive coupled Langevin or proximal map. The baseline used an L2 ball and a small-step contractive Langevin map, which needed a mean horizon of 242 steps held-in and 282 held-out.

The current `zonotope_cftp.py` replaces the Langevin map. It first finds the mode by damped Newton with a finite-difference Hessian, sets the covariance $C$ to the inverse negative Hessian, and refines mean $m$ and $C$ with up to 2 rounds of self-normalized importance sampling (4,096 Gaussian draws each). The update map is then $\Phi(x, \xi) = m + \rho (x - m) + \sqrt{1 - \rho^2}\, L \xi$ with $L L^\top = C$ and $\rho = e^{-4}$. This map does not evaluate the target. Its stationary law is $\mathcal N(m, C)$.

## Tricks

- Shared additive noise makes the map an exact contraction: two paths differ by $\rho^T (x - y)$. A ball of radius $6\sqrt d$ shrinks below the coalescence radius 0.5 in one step, so $T = 1$.
- The importance-sampling rounds stop early when the ESS exceeds 95% of the pilot size. On a Gaussian target the Laplace moments are then kept as they are.
- The calibration is cached per target object, so all 8 seeds reuse one Newton fit and one importance-sampling pilot.
- No zonotope or affine-arithmetic set is built. The bounding set is a ball, and "coalescence" means the ball's radius is below 0.5. The code does not check that paths actually meet.

## Guarantees

| | |
| :--- | :--- |
| In theory | The draws are close to independent draws from $\mathcal N(m, C)$ (the residual radius is $6\sqrt d\, e^{-4}$). They are exact for the posterior only if the posterior is that Gaussian. |
| Where it can break | Any non-Gaussian target. The method matches the first two moments by importance sampling and misses everything else, with no warning. Errors in $m$ and $C$ are shared by every seed, so averaging over seeds does not remove them. |
| What the harness checks | Containment: 2 certificates times 3 random points in the initial ball, mapped with `step_operator`, must land within $r_{\text{final}}$ of the final center. The T0 gate: the seed means of coordinate 0 over 8 seeds must lie within 3.5 standard errors of the reference mean. SWD $\le 1.5$ on the pooled 256 draws, no NaNs, at most 250,000 target calls, wall time $\le 20$ s. |
| Measured | $T = 1.0$ on every target. SWD 0.0968 held-in and 0.0992 held-out. Wall time 6.42 s. |

## Good to know

- The containment check cannot fail for this map. Any affine map with shared additive noise contracts a ball exactly, whatever the target is. The check confirms the arithmetic and says nothing about the target.
- The horizon term in the score is set by the solver: a larger $h$ gives a smaller $T$. Most of the gain over the baseline comes from $T$ falling from 242 and 282 to 1.
- The T0 gate looks at one coordinate's mean with 32 draws per seed. A Gaussian approximation with correct moments passes it. It does not test the shape of the distribution.
- Three of the five targets are Gaussian. On those the Laplace fit is exact up to finite-difference error. The ridge logistic and quartic targets are mildly non-Gaussian. The harness reports only the SWD averaged over targets, so the per-target error on those two is not visible. Their references come from MALA runs in the harness.
- `program.md` mentions 12 seeds. The harness uses 8.
- The method needs gradients (for the Newton fit and the finite-difference Hessian) and $\log p$ for the pilot.

## Files

- `zonotope_cftp.py`: the calibration, `step_operator` and `sample_zonotope_cftp`. This is the file the research loop edits.
- `harness.py`: the targets, the containment and T0 gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
