# 112 · Count-Vector Orbit-Mass Estimation under Broken Exchangeability

Labeled binary configurations $z\in\{0,1\}^N$ split into exact orbits $\mathcal{O}_n=\{z:\sum_i z_i=n\}$ with $|\mathcal{O}_n|=\binom{N}{n}$. A pseudo-marginal chain moves on the count $n$, estimates the orbit mass $F(n)=\sum_{z\in\mathcal{O}_n}f(z)$ without enumeration, and restores a labeled draw from the auxiliary pool. The restored labeled stream targets $f(z)/\sum_z f(z)$ exactly, whether or not $f$ is exchangeable.

| | |
| :--- | :--- |
| Output | Restored labeled draws (`mcmc_stream`) |
| Exactness tier | `T0` for the orbit-sum estimator given $n$; `T2` for the joint chain |
| Status | PoC. 17/17 checks pass. Score −0.237 held-in / −0.147 held-out; baseline (locally balanced flips) −0.168 / −0.094. The orbit chain loses to locally balanced flips at every tested symmetry-breaking strength. |
| Score | $-(\text{inclusion max err} + \text{count TVD} + \text{labeling TVD})$ at a matched budget of 8000 evaluations, mean of 3 seeds. Held-in: δ = 0 (exchangeable). Held-out: δ = 4. Higher is better |

## The idea

Draw $z_1,\dots,z_m$ i.i.d. from a normalized full-support $r_n$ on $\mathcal{O}_n$. Then $\widehat F(n)=\frac1m\sum_j f(z_j)/r_n(z_j)$ is nonnegative and unbiased. Metropolis–Hastings on $(n, z_{1:m})$ with the symmetric proposal $n\to n\pm1$ accepts with $\widehat F_{\text{prop}}/\widehat F_{\text{cur}}$ and keeps the old pool on rejection. Picking $z_j$ with probability proportional to $f(z_j)/r_n(z_j)$ gives a labeled draw with conditional law $f(z)/F(n)$.

`orbit_mass.py` provides two choices of $r_n$:

1. **Uniform**, $r_n=1/\binom{N}{n}$. Under exact exchangeability every weight equals $F(n)$, so $m=1$ is exact.
2. **Tilted**, a conditional-Bernoulli law $r_n(z)=e^{\theta_n\cdot z}/e_n(e^{\theta_n})$ ($e_n$ is the elementary symmetric polynomial). It is normalized and full-support for any finite $\theta_n$, and it is sampled and evaluated by an $O(Nn)$ dynamic program, so it does not need the orbit to be enumerable. A pilot phase fits $\theta_n=\operatorname{logit}\hat\pi_n$ from 32 uniform draws per orbit (self-normalized inclusion estimates). The pilot's evaluations are charged to the same budget. The fitted law is then frozen, so $\widehat F$ stays unbiased.

The synthetic target is $\log f(z)=\delta\,v\cdot z$ with $v_i=i/N$, $N=8$. δ = 0 is exactly exchangeable. Large δ makes the all-ones labeling dominate. The target is log-linear, so the conditional-Bernoulli family contains $f/F$ on each orbit. This is a favourable case for the tilted proposal.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\widehat F$ is unbiased and nonnegative for any normalized full-support $r_n$. The pseudo-marginal chain keeps $F(n)$ invariant. Restoration gives $f(z)/F(n)$. |
| Where it can break | High weight variance when one labeling dominates a huge orbit and $r_n$ misses it. A poor pilot (too few draws) makes the tilted proposal worse than uniform. When counts are nearly as many as labelings, quotienting gains nothing. |
| What the harness checks | Truth is exact enumeration of all 256 labelings. Checks: orbit partition and multiplicities; zero weight variance and exact $m=1$ at δ = 0; unbiasedness of $\widehat F$ (`gate_t0_finite_unbiased`, using its `.passed` field) for uniform and tilted $r_n$ at δ = 1 and 4; tilted $r_n$ sums to 1 on each orbit and its sampler matches its density; label restoration; chain inclusion / count / labeling error at δ = 0, 1 (uniform) and δ = 4 (tilted); pool retention on rejection; budget; reproducibility. |
| Measured | 17/17 checks pass (Colab CPU, wall 117 s). Unbiasedness z-scores 0.05–1.78. The tilted law cuts $\mathrm{Var}(w)/E[w]^2$ at δ = 4 from 5.29 to 2.65. |

## Sweep at matched budget

Each method gets 8000 log-density evaluations per δ (gradients count as evaluations). Labeled Gibbs pays one evaluation per site update (it caches $\log f$ of the current state). Locally balanced flips (issue #12, Gibbs-with-Gradients $k=1..3$) pays 2 per step. The orbit chains run until the budget is spent; the tilted chain pays its pilot from the same budget. Mean combined error over 3 seeds:

| δ | orbit (uniform) | orbit (tilted) | labeled Gibbs | locally balanced flips | $\mathrm{Var}(w)/E[w]^2$ uniform → tilted, $n=4$ | dominant labeling prob. |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.258 | 0.237 | 0.269 | **0.168** | 0.000 → 0.374 | 0.004 |
| 0.25 | 0.254 | 0.293 | 0.298 | **0.173** | 0.011 → 0.209 | 0.007 |
| 0.5 | 0.232 | 0.262 | 0.265 | **0.165** | 0.046 → 0.266 | 0.011 |
| 1 | 0.257 | 0.227 | 0.280 | **0.174** | 0.189 → 0.611 | 0.025 |
| 2 | 0.201 | 0.211 | 0.218 | **0.113** | 0.725 → 0.339 | 0.083 |
| 4 | 0.144 | 0.147 | 0.120 | **0.094** | 4.586 → 0.733 | 0.275 |
| 8 | 0.057 | 0.056 | 0.068 | **0.047** | 12.33 → 15.66 | 0.596 |
| 16 | 0.018 | 0.031 | 0.026 | **0.015** | 44.48 → 0.661 | 0.862 |

- At matched evaluations, an orbit chain beats labeled Gibbs at every δ except 4. Neither orbit chain beats locally balanced flips at any δ, so there is no win-then-lose crossover in the grid. The issue's question "where does the quotient lose" has the answer "everywhere on this target, against #12".
- The 32-draw pilot helps where the within-orbit weight variance is large (δ = 2, 4, 16). At small δ it fits noise and is worse than uniform. At δ = 8 it misses the high-mass labelings and is also worse.
- Mean Hamming distance between successive recorded draws (orbit / Gibbs / flips): 3.32 / 3.99 / 1.74 at δ = 0 and 0.15 / 0.25 / 0.15 at δ = 16. One orbit step costs $m=4$ evaluations, one Gibbs sweep 8, one flip step 2.
- Wall times at matched budget are 0.8–1.0 s for the orbit chains and Gibbs and 1.7 s for flips (Python per-evaluation overhead, CPU).

Before this revision the harness reported 25/25 checks and a crossover "δ* = 0". Its four unbiasedness checks tested the truthiness of a `GateResult` object, so they could not fail. Labeled Gibbs was charged 2N evaluations per sweep instead of N. The "pilot-tilted" proposal was built by enumerating every orbit exactly (an oracle). The orbit chain spent only part of its budget at large δ.

## Scope of this PoC

- Discrete only: no continuous parameters $x$ and no $x$ moves.
- One group of $N=8$ binary labels. K-ary count vectors and multiple groups are not implemented.
- One synthetic log-linear target. The issue's regimes (grouped variable selection with near-replicate covariates, repeated ordinal labels, occupancy models) are not instantiated.
- Error at a matched evaluation budget, not wall time to a fixed error. No GPU or SIMD batching.
- The pilot fit is a simple logit of self-normalized inclusion estimates. It does not moment-match the conditional-Bernoulli law and does not adapt its size.

## Files

- `orbit_mass.py`: orbits, uniform and conditional-Bernoulli $r_n$ with pilot fit, orbit-sum estimator, label restoration, pseudo-marginal chain, labeled Gibbs, locally balanced flips, synthetic target, exact enumeration and metrics.
- `harness.py`: checks, δ sweep, scores, `results.tsv`.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the Colab run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
