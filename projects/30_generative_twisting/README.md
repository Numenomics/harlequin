# 30 · Optimal twisting for pretrained generative priors

A 32-particle sequential Monte Carlo (SMC) sampler that conditions a diffusion-model prior on a linear observation, in the style of the Twisted Diffusion Sampler (TDS), with moment-matched Gaussian twisting potentials.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.762 held-in / 0.663 held-out, baseline 0.390 / 0.048 |
| Score | Mean ESS/32 of the final weights minus $0.5 \times$ SWD, higher is better |

## The idea

The prior is a Gaussian mixture used as a stand-in for a pretrained diffusion model, with exact scores $\nabla \log p_t(x_t)$ along a variance-preserving SDE ($\beta = 3$). The observation is $y = A x_0 + \varepsilon$, $\varepsilon \sim N(0, 0.35^2 I)$. Guided reverse diffusion (DPS) adds a likelihood gradient to the score but samples a biased distribution. TDS adds twisting potentials $\psi_t(x_t) \approx p(y \mid x_t)$ and SMC weights to correct for the guidance.

`run_twisted_smc` in `twister.py` runs 40 Euler-Maruyama steps of the reverse SDE from $t = 1$ to $t = 0.01$. For each particle it computes the exact mean $m_t$ and an isotropic variance $v_t$ of $p(x_0 \mid x_t)$ under the mixture prior, and sets $\psi_t = N(y; A m_t, \sigma_y^2 I + v_t A A^\top)$. The drift adds $\lambda \nabla_{x_t} \log \psi_t$, with $\lambda$ ramping from 0.1 to 1 as $t \to 0$. The incremental weight is $\log \psi_{t'}(x_{t'}) - \log \psi_t(x_t)$, and the last step uses the exact likelihood $p(y \mid x)$ in place of $\psi$. The sampler resamples systematically when ESS falls below 16.

## Tricks

- For a Gaussian-mixture prior $p(x_0 \mid x_t)$ is a mixture of Gaussians in closed form. The code uses its exact mean and collapses its covariance to one scalar per particle. The likelihood projection then needs only one eigendecomposition of $A A^\top$, cached on the target.
- The gradient of $\log \psi_t$ through $m_t$ uses a scalar Jacobian $\sum_k r_k v_k \alpha_t / \sigma_t^2$ that ignores the derivative of the responsibilities $r_k$. It is clipped at $2 / \alpha_t$.
- Guidance is tempered by $\lambda(t) = \mathrm{clip}(1.05 - t, 0.1, 1)$, so early, noisy steps get little likelihood pull.

## Guarantees

| | |
| :--- | :--- |
| In theory | TDS with the full weight $p(x_{t'} \mid x_t)\, \psi_{t'}(x_{t'}) / [\tilde q(x_{t'} \mid x_t)\, \psi_t(x_t)]$ and an exact prior reverse kernel is consistent as the number of particles grows. |
| Where it can break | The code's weight leaves out the ratio of the prior reverse kernel to the guided proposal kernel. Without resampling the weights telescope to $\log p(y \mid x_{\mathrm{final}}) - \log \psi_1(x_{\mathrm{init}})$ and do not correct for the guidance drift. The Euler-Maruyama steps and the stop at $t = 0.01$ add discretization bias. The result is a biased sampler at any particle count. The `T2` label does not hold for this code. |
| What the harness checks | Exactly 32 particles. Finite, normalized weights. Per seed (3 seeds), SWD $\le 2.0$ and mean error $\le 2.0$ on 512 weighted resamples against 1024 exact posterior draws. Wall time $\le 10$ s. |
| Measured | ESS/32 0.889 held-in and 0.855 held-out. SWD 0.254 held-in and 0.383 held-out. |

## Good to know

- The ESS/32 term measures how even the weights are. The weights omit the proposal correction, so a high ESS/32 says nothing about accuracy. Only the SWD term measures accuracy.
- SWD is in raw units. The prior components have standard deviation 0.7, so a gate of 2.0 is loose.
- The final correction after the loop adds $\log p(y \mid x) - \log \psi$ with $\psi$ already equal to $\log p(y \mid x)$ at the same points. It adds zero.
- The sampler needs the exact mixture parameters of the prior to form $p(x_0 \mid x_t)$. A real pretrained network would give only an approximate denoiser. The harness does not count model evaluations and has no evaluation budget.
- It gives no estimate of $\log Z$.

## Files

- `twister.py`: the twisted SMC sampler (`run_twisted_smc`). This is the file the research loop edits.
- `harness.py`: the mixture prior, the linear observation model, the exact posterior, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
