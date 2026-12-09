# 114: Randomized Bracket-Level Unbiasing of Normalized Posterior Functionals

You are researching **randomized bracket-level telescoping** for normalized posterior functionals $\mu = \int h f / \int f$: given a convergent sequence of deterministic enclosures $[a_\ell^{\text{lo}}, a_\ell^{\text{hi}}] \ni \mu$ with a verified positive denominator lower bound, draw a level $L$ with probabilities $p_\ell$ and return the Rhee–Glynn single-term estimator

$$H = a_0 + \frac{\Delta_L}{p_L}, \qquad \Delta_\ell = a_\ell - a_{\ell-1}.$$

Whenever $\sum_\ell |\Delta_\ell| < \infty$ and $a_\ell \to \mu$, $\mathbb{E}[H] = \mu$ exactly, removing the finite-sample ratio bias of self-normalized importance sampling and of fixed-level deterministic quadrature.

## Setup
- **Track**: Track R — Unbiased Estimation & Coupling (Rollout: Wave 3)
- **Representation**: Functional (`harness_functional.py` | `T0` Finite-Sample Unbiased)
- **Mutable file**: `randomized_bracket_unbias.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Families** on $[0,1]$:
  - Held-in: `smooth_cosine`, $f = 1 + 0.5\cos(2\pi x)$, $h = x^2$, $\mu = 1/3 + 1/(4\pi^2)$
  - Held-out: `rough_sqrt_kink`, $f = 1 + 0.5\sqrt{|x-1/2|}$, $h = x$, $\mu = 1/2$
  - Negative control: `near_singular`, $f = (x+\varepsilon)^{-\alpha}$ with $\alpha = 0.8$; the idealized bracket has $s = 1-\alpha = 0.2$

## Metric & Gates
- **Primary Metric** (higher is better): $-\log_{10}(\mathrm{MSE}(H)\cdot\overline{W})$, the variance-work efficiency of the estimator at matched work. Baseline: SNIS at the same mean work.
- **Hard Gate**:
  - Every bracket contains $\mu$ (`gate_t1_certified_bounds`) and every denominator lower bound is positive.
  - Measured $2s > r$ on the smooth family, and `gate_t0_finite_unbiased` (`tol_sigma=3`) on the single-term replicates for the smooth and rough families.
  - In the valid regime both the work tail $\sum p_\ell W_\ell$ and variance tail $\sum \Delta_\ell^2/p_\ell$ decrease; in the negative control ($2s \le r$) no $\gamma$ makes both summable.
  - Event-probability variant: finite expected work when $s > r$, geometrically growing truncated expected work when $s < r$.
  - Cap residual $|a_{\text{cap}} - \mu| \le$ cap width; the replicate logger resumes without dropping censored replicates.

## Research Directions
- **Bracket Engine**: deterministic enclosures of numerator and denominator via forward-mode interval AD, with second-order Taylor panel bounds where curvature is finite and a plain interval enclosure otherwise; ratio division only when the denominator lower bound is verified positive.
- **Explicit $(s, r)$ Regime**: $s$ from the geometric decay of bracket widths, $r$ from the growth of per-level work ($n_\ell = 2^{\rho\ell}$ panels, $\rho$ target evaluations per panel-pair). $p_\ell \propto 2^{-\gamma\ell}$ needs $r < \gamma < 2s$.
- **Event-Probability Variant**: draw $U \sim \mathrm{Unif}(0,1)$ once, refine while $U$ stays inside the nested bracket, and return $a_0 + \sum_{\ell=1}^{\tau} \Delta_\ell / w_{\ell-1}$; then $\mathbb{P}(\tau \ge \ell) = w_{\ell-1}$ and $\mathbb{E}[\text{work}] = W_0 + \sum_{\ell\ge1} W_\ell w_{\ell-1}$, finite iff $s > r$.
- **Precision Floor**: float64 interval arithmetic caps the attainable level; the capped estimator is unbiased for $a_{\text{cap}}$ with residual bias bounded by the cap width. Arbitrary precision is out of scope for this PoC.
- **Censoring-Safe Logging**: an append-only JSONL replicate logger that records and resumes censored replicates instead of dropping them.
