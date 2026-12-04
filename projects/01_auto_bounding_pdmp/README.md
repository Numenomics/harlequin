# 01 · Auto-bounding PDMPs

A Bouncy Particle Sampler (BPS) that builds its own Poisson-thinning bounds from local derivative probes, so no one has to derive a rate bound by hand for each model.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 3.66 held-in / 16.11 held-out, baseline 0.42 / 2.63 |
| Score | Minimum ESS per 1000 gradient evaluations, higher is better |

## The idea

BPS moves in straight lines and bounces off the gradient at the events of a Poisson process with rate $\lambda(t) = \max(0, -v \cdot \nabla \log p(\theta + t v))$. You cannot sample those events directly, so you thin: draw candidate events from a bound $\bar\lambda(t) \ge \lambda(t)$ and accept each with probability $\lambda / \bar\lambda$. The sampler is exact only if the bound holds, and it is cheap only if the bound is tight.

`propose_bound` in `bounder.py` returns a linear bound $a + bt$ on a window $[0, t_{\max}]$. It probes the target at both ends of the window, fits a polynomial to the rate between them, and puts the tightest line above that polynomial.

## Tricks

- One probe returns three numbers. A nested JVP through the gradient gives the rate $r$, its slope $r'$ and its curvature $r''$ along the ray. The harness counts this as one gradient evaluation.
- $(r, r', r'')$ at both ends fix a quintic Hermite interpolant with $O(t_{\max}^6)$ error. A blanket Lipschitz bound has to cover the worst case over the window. The interpolant follows the actual rate, so far fewer candidate events are rejected.
- The window length comes from the same local data. $t_{\max} \propto |r'|^{-1/2}$ gives long windows where the rate is flat. A cap at $\kappa |r'| / |r''|$ keeps the fit accurate where the curvature changes fast, which is what heavy-tailed targets need.
- When no event fires in a window, the next window starts at the probed end point with the same velocity. The end data becomes the new start data, and that segment costs one probe.
- The line is raised by 1% of its own peak to absorb interpolation error. The interpolation error peaks inside the window, so the peak is the right scale and the end values are not.

## Guarantees

| | |
| :--- | :--- |
| In theory | BPS with a valid thinning bound and velocity refreshment leaves the posterior invariant. Draws are exact in the limit of long run time. |
| Where it can break | The bound is an interpolant plus a guard. It is not a proven majorant. A rate spike between the two probes that the quintic misses biases the sampler. |
| What the harness checks | $\lambda \le \bar\lambda$ at every candidate event, with zero violations allowed. Standardized sliced Wasserstein distance (SWD) $\le 2.0$ and mean error $\le 0.6\sigma$ against cached reference draws. |
| Measured | 0 violations. SWD 0.30 held-in and 1.65 held-out, in units of posterior standard deviation, from 4 chains of 300 draws. |

## Good to know

- The violation check only looks at candidate event times. A violation between candidates goes unseen, so zero violations is evidence that the bound holds and not a proof.
- A probe costs more than one gradient evaluation in real compute, and the score counts it as one. The wall time still fell from 24 s to 19 s against the baseline.
- The held-out SWD is close to the gate limit. The baseline bounder scored 1.60 on the same targets.
- The sampler is local. Nothing in it moves a chain between separated modes, and it gives no estimate of $\log Z$.
- It needs third-order directional derivatives of $\log p$.

## Files

- `bounder.py`: the bounder. This is the file the research loop edits.
- `harness.py`: the BPS loop, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
