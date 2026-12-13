# 121 · TailFlow-SBI: Heavy-Tailed Flow Matching + Self-Healing NPE/NLE Bridge

Conditional rectified flow matching from a heavy-tailed Student-$t_\nu$ source ($\nu > 4$) for simulation-based inference, paired with a likelihood-ratio head for out-of-distribution detection, truncated sequential refinement, and prior shift without retraining.

Also tests multi-fidelity control-variate training and split-conformal coverage diagnostics against dense-quadrature Student-$t$ posteriors.

| | |
| :--- | :--- |
| Output | Conditional posterior draws with a per-draw change-of-variables $\log q$ (`implicit_generator`) + `certified_audit` calibration |
| Exactness tier | `T4` projection / generalization + `T5` split-conformal coverage |
| Status | PoC. Score $-W_1$: -0.076 held-in / -0.284 held-out (Gaussian-base baseline -0.050 / -0.231). 20 of 24 checks pass; the held-out accuracy bars, multi-fidelity training and TSNPE truncation safety fail |
| Score | $-\overline{W_1}$ to the quadrature posterior, mean over observations and 3 training seeds. Higher is better |

## The idea

Gaussian-source flows have exponentially thin tails, so a flow that must reach polynomial posterior tails has to stretch its source a lot. `tailflow_sbi.py` implements:

1. **Student-$t_\nu$ base flow matching.** $x_0\sim t_\nu(0,I)$, $x_t=(1-t)x_0+t\,x_1$, regress $v(x_t,t,y)$ onto $x_1-x_0$, sample by Euler steps. The log density of each draw is $\log q = \log p_0(x_0) - \sum_k \log\lvert\det(I + \Delta t\,J_v)\rvert$. That is the exact density of the discrete sampler only if every Euler step is injective; nothing enforces this (a step can fold where $1 + \Delta t\,v' < 0$), so it is checked empirically below.
2. **Multi-fidelity control variate.** With coupled pairs $(y_H, y_L)$ that share $\theta$ and the simulator's Gaussian draw, the loss $L_L(\text{low pool}) + [L_H - L_L](\text{coupled pairs})$ has an unbiased gradient for the high-fidelity objective ($\mathbb{E}[g_H] = \mathbb{E}[g_L] + \mathbb{E}[g_H - g_L]$).
3. **Prior-free ratio head.** A classifier on joint vs shuffled $(\theta, y)$ pairs; its logit estimates $\log p(y\mid\theta) - \log p(y)$. It drives
   - *prior shift with zero retraining*: random-walk Metropolis on $p_{\text{new}}(\theta)\,r(y_{\text{obs}},\theta)$, warm-started from $q$;
   - *the NPE/NLE consistency diagnostic* $D(y) = \mathrm{Var}_{q}[\log p(\theta) + \log r(y,\theta) - \log q(\theta\mid y)]$, which is 0 when both heads are exact.
4. **OOD triggers.** Summary-space energy score of $y_{\text{obs}}$ against the prior predictive, and $D(y_{\text{obs}})$; both thresholds are the 95th percentile over in-distribution observations.
5. **TSNPE refinement.** New simulations draw $\theta$ from the prior truncated to a widened central $1-10^{-3}$ interval of $q(\theta\mid y_{\text{obs}})$, mixed 50/50 with prior replay. Any such mixture is proportional to the prior inside the region, so the refined posterior at $y_{\text{obs}}$ is unbiased if the region covers it. (Plain SNPE with $q$ as proposal would learn the posterior under the wrong prior.)
6. **Calibration.** Split-conformal threshold $k=\lceil(n+1)(1-\alpha)\rceil$, conformalized quantile regression, and a classifier two-sample test.

## Guarantees

| | |
| :--- | :--- |
| In theory | A perfect velocity field and exact ODE recover $q(\theta\mid y)$; the CV gradient is unbiased; at the BCE optimum $r = p(y\mid\theta)/p(y)$, so $p_{\text{new}}(\theta)\,r(y,\theta) \propto p_{\text{new}}(\theta\mid y)$; TSNPE is unbiased at $y_{\text{obs}}$ when the region contains the posterior; split-conformal coverage $\ge 1-\alpha$ under exchangeability. |
| Where it can break | A truncation region read off an under-dispersed $q$ cuts posterior mass. The CV correction only helps when $\ell_H - \ell_L$ has low variance; here the fidelities differ exactly in the tails. Conformal coverage is marginal, not conditional on $y_{\text{obs}}$. |
| What the harness checks | Target $\theta\sim t_5(0,1)$, $y=\theta+0.5\,t_4$ noise: both factors are Student-$t$, so the posterior has polynomial tails. Ground truth is a dense-quadrature posterior with exact quantiles. Sampler and log density vs scipy; flow $\log q$ vs a histogram of its own draws; $W_1$ and extreme-quantile error ($q \in \{0.001, 0.01, 0.99, 0.999\}$, 20k draws) at 4 held-in and 4 held-out observations; $t$-base vs Gaussian base over 3 seeds; multi-fidelity (400 high + 4000 coupled low) vs 400 high-fidelity simulations; ratio head vs analytic $\log r$; OOD triggers at $y=40$ with false-alarm rates on fresh in-distribution $y$; TSNPE region mass under the true posterior and $W_1$ before/after at $y=6$; prior shift to $t_5(1.5,1)$ vs quadrature; conformal and CQR coverage; C2ST at $y_{\text{obs}}$; wall clock. |

## Measured

Colab CPU, 417 s, `results.tsv` rows of 2026-12-09T08:53. 20 / 24 checks pass.

| Metric (mean of 3 seeds) | Gaussian base | Student-$t_5$ base |
| :--- | :--- | :--- |
| $W_1$ held-in | **0.050** | 0.076 |
| $W_1$ held-out | **0.231** | 0.284 (FAIL, bar 0.20) |
| Extreme-quantile error held-in | 0.336 | **0.191** (better in 3/3 seeds) |
| Extreme-quantile error held-out | 0.875 | **0.635** (better in 3/3 seeds; FAIL, bar 0.30) |

- **Central claim:** the $t_5$ base reduces extreme-quantile error by 43% held-in and 27% held-out, in every seed, at a cost in overall $W_1$. Held-out observations ($y \in \{-4, 2, 3, 5\}$) lie further in the prior-predictive tails; neither base meets the accuracy bars there.
- **Multi-fidelity (FAIL):** $W_1$ 0.163 with CV training vs 0.163 with the 400 high-fidelity simulations alone; tail error 0.403 vs 0.335. Training on the 4000 low-fidelity simulations alone is biased ($W_1$ 0.272), and the correction removes that bias, but it buys nothing over the high-fidelity data alone: the Gaussian-noise simulator differs from the $t_4$ one exactly in the tails, so the correction term is not low-variance.
- **Ratio head:** RMSE 0.179 on $\log r$ (spread of true $\log r$: 0.943).
- **OOD:** energy score 78.4 vs threshold 5.1; $D(40) = 1.58$ vs threshold 0.059; false-alarm rates 0.025 and 0.000 on 40 fresh in-distribution observations.
- **TSNPE:** $W_1$ at $y=6$ improves 0.604 → 0.506 with 500 new simulations, and held-in $W_1$ for that seed improves 0.055 → 0.036. The truncation region $[-1.70, 9.31]$ holds 0.99863 of the true posterior, short of the 0.999 bar (FAIL): the region comes from an under-dispersed $q$, so the refined posterior is slightly truncated.
- **Prior shift:** $W_1$ 0.042 after correction vs 0.450 without, with no retraining or new simulations; MH acceptance 0.76.
- **Calibration:** split-conformal coverage 0.8945 (exact 0.9002); CQR coverage 0.9165 at target 0.90 (raw flow quantiles 0.8845); C2ST at $y_{\text{obs}}=0.8$: accuracy 0.524.
- **Change-of-variables $\log q$:** within 3.3% of a 200k-draw histogram in 30 central bins.

An earlier version of this PoC reported 42/42 passing checks. About half of them could not fail (path-geometry identities, the control-variate identity checked against itself, a `GateResult` used as a boolean, budget constants, shape checks). Its posterior was light-tailed (Gaussian prior), its local refinement trained on $q$-proposal simulations without correction, and its OOD threshold was set from the OOD score itself. Those checks and code paths are gone.

## Scope of this PoC

- **No learned summary encoder.** Both heads condition on raw scalar $y$; no equivariant set/graph encoder, no joint training of a shared encoder.
- **No SCANDAL score augmentation and no stratified fidelity allocation**; one coupled low-fidelity simulator only.
- **Prior shift uses random-walk Metropolis**, not TCE.
- **Synthetic scalar target only**: no accumulator diffusions, Lotka–Volterra or SIR/SEIR suites, and no BayesFlow / NPE comparison at matched budget.
- **Calibration is marginal**: CQR intervals and a C2ST against an oracle reference at one $y_{\text{obs}}$; no amortized LC2ST, no conformal HPD regions at 90% / 95%, no SBC.
- **One TSNPE round**, not an acquisition-driven (BALD) loop.

## Files

- `tailflow_sbi.py`: Student-$t$ source, conditional rectified flow with change-of-variables $\log q$, single- and multi-fidelity flow matching, ratio head, synthetic target and quadrature truth, conformal / CQR / C2ST, OOD scores, TSNPE refinement, prior-shift MCMC. Mutable.
- `harness.py`: the checks above; appends baseline and PoC rows to `results.tsv`. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs (rows before 2026-12-09T08:53 come from the earlier, light-tailed version).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
