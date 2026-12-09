# 112: Count-Vector Orbit-Mass Estimation under Broken Exchangeability

You are researching **pseudo-marginal sampling on count orbits** (GitHub issue #10, proposal A2): move in count space, estimate each orbit's mass $F(n)=\sum_{z\in\mathcal{O}_n}f(z)$ with an unbiased importance-sampling estimator, and restore exact labeled draws, even when $f$ is not exchangeable.

## Setup

- **Representation**: `mcmc_stream` of restored labeled draws.
- **Exactness**: `T0` for $\widehat F(n)$ given $n$; `T2` for the joint chain.
- **Mutable file**: `orbit_mass.py`. **Fixed**: `harness.py`, `shared/*`.
- **Target**: $N=8$ binary labels, $\log f(z)=\delta\,v\cdot z$, $v_i=i/N$; δ = 0 is exactly exchangeable, large δ makes one labeling dominate. Truth by enumerating all $2^N$ labelings.

## Method

1. $z_1..z_m$ i.i.d. from $r_n$ on $\mathcal{O}_n$; $\widehat F(n)=\frac1m\sum_j f(z_j)/r_n(z_j)$.
2. MH on $(n, z_{1:m})$ with $n\to n\pm1$; accept with $\widehat F_{\text{prop}}/\widehat F_{\text{cur}}$; keep the pool on rejection.
3. Restore $z_j$ with probability $\propto f(z_j)/r_n(z_j)$.
4. $r_n$: uniform, or a conditional-Bernoulli tilt with $\theta_n$ fitted from a pilot of uniform draws (pilot cost charged to the budget).

## Metric & gates

- Score: $-(\text{inclusion max err}+\text{count TVD}+\text{labeling TVD})$ at 8000 evaluations, mean of 3 seeds; held-in δ = 0, held-out δ = 4.
- All checks must pass (`gate_pass`): partition and multiplicities, $m=1$ exactness at δ = 0, unbiasedness via `gate_t0_finite_unbiased(...).passed`, tilted-proposal normalization and sampler, restoration, chain vs exact truth, pool retention, budget, reproducibility.
- Baselines at the same evaluation budget: labeled Gibbs (N evaluations per sweep) and locally balanced flips (issue #12, 2 per step). The baseline row in `results.tsv` is locally balanced flips, the stronger one.

## Directions

- Moment-matched pilot fits and adaptive pilot size.
- Continuous parameters $x$, K-ary counts, several groups, and the issue's real regimes.
- Wall time to a fixed error with batched evaluation on GPU.
