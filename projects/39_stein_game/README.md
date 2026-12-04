# 39 · Adversarial Stein-game inference

A linear pushforward $G(z) = \mu + Lz$ trained from target scores alone by amortized Stein variational gradient descent, with an adversary that reweights the kernel scales of the Stein discrepancy.

| | |
| :--- | :--- |
| Output | A sampler with no density (`implicit_generator`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.217 held-in / -0.348 held-out, baseline -0.468 / -0.657 |
| Score | $-(\mathrm{SWD} + 0.5 \cdot \text{relative variance error})$, higher is better, 0 is perfect |

## The idea

The generator may only call `grad_log_prob_batch`. Kernelized Stein discrepancy (KSD) measures how far a sample is from $p$ using only $\nabla \log p$. The baseline fits a diagonal pushforward by SPSA on an RBF KSD.

`fit_and_sample_stein_game` pushes a batch of 64 draws through $G$, computes the SVGD direction $\phi(x_i) = \frac{1}{B-1}\sum_{j \ne i} [k(x_j, x_i)\nabla \log p(x_j) + \nabla_{x_j} k(x_j, x_i)]$, and moves the parameters along it by the chain rule: $\mu$ by the mean of $\phi$, $L$ by $\phi^\top z / B$ restricted to the lower triangle. This is amortized SVGD with Adam. The kernel is a mixture of inverse multiquadric (IMQ) kernels at four scales (0.5, 1, 2, 4, each multiplied by $\sqrt{2d}$). The "game" is over the mixture weights. A critic holds softmax weights over the scales and does one gradient-ascent step per iteration on the weighted KSD estimate, so the scale where the current sample looks worst gets more weight in the generator's direction.

## Tricks

- The full lower-triangular $L$ captures correlations. The diagonal baseline cannot.
- The adversarial scale weights replace a hand-picked bandwidth. A scale whose weight drops below $10^{-3}$ is skipped to save work.
- The diagonal of $L$ is clipped to $[0.12, 4]$ and off-diagonal entries to $[-3, 3]$ after each step. This keeps the output covariance non-degenerate, which is a hard gate.
- The learning rate decays linearly to 70% of its start value over the 140 steps. 140 steps of 64 draws use 8,960 of the 10,000 gradient evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | The SVGD direction is the steepest descent direction of $\mathrm{KL}(q \,\Vert\, p)$ in the kernel's RKHS. Restricted to maps $\mu + Lz$, the fixed points zero that direction projected onto $(\mu, L)$. For a Gaussian target the target is such a point. For other targets a gap remains. |
| Where it can break | Non-Gaussian structure is lost without any signal. Each step uses a fresh batch of 64 draws, so the fit carries stochastic-gradient noise. The clips on $L$ can bind on a target with very large or small scales, which biases the fit. |
| What the harness checks | No NaNs, output shape $(512, d)$, sample covariance minimum eigenvalue $> 10^{-4}$, SWD below that of $\mathcal N(0, I)$ draws, held-out score $\ge -10$ (`gate_t4_projection_generalization`), at most 10,000 gradient evaluations per target, wall time $\le 10$ s. |
| Measured | SWD 0.133 and variance error 0.169 held-in, SWD 0.213 and variance error 0.270 held-out, against 1024 exact reference draws. |

## Good to know

- Both targets are Gaussians (`correlated_gauss_8d`, `ill_cond_gauss_12d`). The Gaussian family contains them, so all of the measured error is optimization and finite-batch error.
- There is no parametric Stein critic in the code. Runs that added a linear critic (iter1, iter4) scored worse and were removed.
- A run with 150 steps scored better held-out (-0.304) at the same held-in score. The file keeps 140 steps.
- The output uses plain Gaussian $z$, so the 512 draws carry their own Monte Carlo noise in the score.
- It needs gradients of $\log p$ only. It gives no density and no $\log Z$. It is local. Each step costs $O(B^2 d)$ per kernel scale.

## Files

- `stein_game.py`: the generator, the Stein directions and the scale critic (`fit_and_sample_stein_game`). This is the file the research loop edits.
- `harness.py`: the score-only targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
