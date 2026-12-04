# 18 · Gradient-free fixed-point variational inference

A diagonal Gaussian fitted with no gradients and at most 2000 log-density calls, by damped fixed-point moment matching with self-normalized importance weights.

| | |
| :--- | :--- |
| Output | Normalized density with samples (`tractable_density`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -1.77 held-in / -3.85 held-out, baseline -1.95 / -3.88 |
| Score | $-(\text{SWD} + 0.5 \cdot \text{mean error})$, averaged over targets, higher is better |

## The idea

Black-box VI with the score-function (REINFORCE) gradient needs no model gradients, but its variance is high and it spends many evaluations per step. The baseline used it with a leave-one-out control variate.

`fit_bbvi` in `fixed_point_vi.py` drops the gradient and iterates a moment-matching fixed point. It draws from the current $q = N(\mu, \operatorname{diag}(\sigma^2))$, weights the draws by $w_i \propto p(x_i) / q(x_i)$, and moves $\mu$ and $\sigma$ part of the way to the weighted mean and standard deviation. The fixed point matches the first two moments of $p$ in each coordinate. That is the forward-KL ($\mathrm{KL}(p \Vert q)$) projection onto diagonal Gaussians, so $q$ covers the mass of $p$ and does not lock onto one mode.

## Tricks

- All past draws are reused. The 2000 evaluations come in 7 rounds (400, 300, 300, 300, 300, 200, 200). After each round the code pools every draw so far and recomputes $\log q$ under the current iterate, which costs no target calls. Each round runs 4 fixed-point updates on the pool.
- The updates are damped. The step $a$ falls from 0.7 to 0.45 to 0.25 over the rounds. If the importance ESS drops below 5, the step shrinks to 30% of its value.
- $\sigma$ starts at 3.5 and has a floor (0.8 in the first two rounds, 0.35 until the last round). This keeps the proposal wide while the pool is small.
- After the last round, five more updates on the full pool with steps 0.5 down to 0.05 refine the fit at no cost.
- Log weights are clipped at 50 below the maximum, so a single extreme draw cannot take all the weight.

## Guarantees

| | |
| :--- | :--- |
| In theory | With exact moments, the fixed point is the diagonal Gaussian with the same mean and marginal variances as $p$. Even then the gap to $p$ remains: no correlations, one mode, Gaussian tails. |
| Where it can break | Self-normalized importance estimates from a mismatched $q$ are biased and noisy. On multimodal or banana-shaped targets the result is a wide blob over the modes. On heavy tails the variance estimate is unstable. |
| What the harness checks | Zero gradient calls (gradient methods raise an error), at most 2000 log-density calls per target, $\sigma > 0$, returned $\log q$ matches the diagonal Gaussian to $10^{-5}$, no NaN, held-out score $\ge -50$ (`T4` gate), wall time $\le 15$ s. |
| Measured | SWD 1.34 held-in and 3.75 held-out. Mean error 0.85 held-in and 0.19 held-out. |

## Good to know

- The gain over the baseline is small. The held-out mean error rose from 0.10 to 0.19, and the held-out score barely moved.
- Held-in uses `rosenbrock_10d` and `gmm_4mode_10d`. Held-out is `student_t_10d` with $\nu = 2.5$, where SWD is dominated by the heavy tails that no Gaussian can match.
- The "moment error" in the score is the error of the mean only, $\lVert \bar x_q - \bar x_p \rVert / \sqrt{d}$. SWD is not standardized.
- The notes of the best run mention an adaptive temperature. The code has no tempering.
- It needs only log-density values. It gives no $\log Z$ estimate, although the importance weights could give one.

## Files

- `fixed_point_vi.py`: the fitting method. This is the file the research loop edits.
- `harness.py`: the no-gradient wrapper, the budget, the density checks, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
