# 87 · Discrete-jump flow matching (CTMC)

A continuous-time Markov chain (CTMC) annealing bridge on binary states $\{0, 1\}^D$ with locally-balanced single-bit-flip jump rates and exact path-space Girsanov importance weights.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.927 held-in / 0.923 held-out, baseline 0.616 / 0.647 |
| Score | Mean ESS fraction of the final weights minus 0.5 times mean $\lvert \log \hat Z - \log Z \rvert$, higher is better |

## The idea

`run_discrete_energy_fm` in `discrete_energy_fm.py` builds a continuous-time annealing bridge from the uniform reference $p_0(x) = 2^{-D}$ ($\log Z_0 = D \log 2$) to the binary target $p(x) \propto \exp(f(x))$. Time $t \in [0, 1]$ splits into 128 equal intervals with midpoint inverse temperatures $\beta_s = (s + 0.5) / 128$. On each interval, 128 particles evolve under an exact Gillespie CTMC whose single-bit-flip rate for coordinate $j$ is $R_s(x \to x^{\oplus j}) = \gamma \exp(\operatorname{clip}(0.5 \beta_s \widehat\Delta_j(x), -20, 20))$, where $\widehat\Delta_j(x) = (1 - 2 x_j) \partial_j f(x)$ is the first-order energy change from `target.value_and_grad_batch`.

Because the reverse-time CTMC uses the same rate family $R_s$, the exit-rate integrals $\int_0^1 (\tilde\lambda_t(x_t) - \lambda_t(x_t)) \, dt$ cancel identically. The exact path-space Girsanov log weight for each particle is $\log w = f(x_1) + \sum_k \log(R_{s_k}(x_k \to x_{k-1}) / R_{s_k}(x_{k-1} \to x_k))$, and $\log \hat Z = D \log 2 + \operatorname{logsumexp}(\log w) - \log M$.

## Tricks

- `_compute_log_rates` uses the locally-balanced square-root rate $g(u) = \exp(u/2)$ clipped symmetrically to $[-20, 20]$. Symmetric clipping keeps $g(-u) / g(u) = \exp(-u)$ exact on the unclipped range while preventing overflow.
- `run_discrete_energy_fm` calibrates the global jump intensity $\gamma$ once from the initial particle exit rate at $\beta = 0.5$ so expected jumps stay near 62% of `target.max_evals` (capped at 240 jumps per particle).
- Each Gillespie jump calls `target.value_and_grad_batch` once on the jumping subset of particles. That single call supplies both the reverse rate for the Girsanov weight update and the forward rates for the next waiting time.
- The sampler builds no polynomial surrogate and assumes no multilinear energy structure, so the Girsanov weight stays unbiased on arbitrary binary energies.

## Guarantees

| | |
| :--- | :--- |
| In theory | The path-space Girsanov weight gives an unbiased estimate $\mathbb{E}[\hat Z] = Z$ for any positive rate family $R_s$ and any binary energy $f$, even when $\widehat\Delta_j(x)$ differs from the exact bit-flip energy difference. Weighted particle expectations are consistent as particle count grows. |
| Where it can break | On strongly frustrated or multimodal spin systems with high energy barriers, single-bit flips can mix slowly along the linear $\beta_s$ schedule, raising weight variance and lowering ESS. Very large jump-count fluctuations could approach the 50,000 evaluation budget if exit rates grow sharply with $\beta$. |
| What the harness checks | Over 3 seeds per target, $\hat Z$ must pass `check_unbiased_z` within 5 standard errors of exact $2^D$ enumeration. Finite normalized weights, zero NaNs, at most 50,000 evaluations per target, and wall time $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.931, mean $\lvert \log \hat Z - \log Z \rvert$ 0.0085. Held-out: ESS fraction 0.933, mean $\lvert \log \hat Z - \log Z \rvert$ 0.0194. Wall 1.14 s. |

## Good to know

- The benchmark targets have 8 to 12 binary spins with couplings and fields drawn with standard deviation 0.25, plus a three-spin factor on `ising_factor_10d` and `ising_12d`. Exact $\log Z$ comes from full $2^D$ enumeration in `EnumerableIsingTarget`.
- The method requires first-order gradients of a continuous relaxation of the discrete energy via `target.value_and_grad_batch`.
- The unbiasedness check uses 3 seeds and a 5-sigma tolerance, and `harness.py` checks weight ESS and $\log Z$ accuracy without checking marginal TVD of the particles.
- Global exploration relies on annealing from uniform draws at $\beta = 0$. It has no proof of mode coverage on harder spin glasses.

## Files

- `discrete_energy_fm.py`: CTMC annealing bridge, locally-balanced rates, and Girsanov weights.
- `harness.py`: binary Ising and factor targets, exact enumeration, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (earlier polynomial-surrogate run marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
