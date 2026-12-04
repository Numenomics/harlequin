# 33 · Thermodynamic hardware-co-designed samplers

Underdamped Langevin dynamics driven by a simulated analog gradient chip with 6-bit quantization and 5% per-channel gain and offset mismatch, with online calibration of the mismatch.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score $-0.307$ held-in / $-0.220$ held-out, baseline $-0.912$ / $-0.674$ |
| Score | $-(\mathrm{SWD} + 0.5 \times \text{relative variance error})$, higher is better (0 is perfect) |

## The idea

Analog or thermodynamic hardware can return a force $\nabla \log p(x)$ fast, but the readout is wrong in known ways. Here the simulator quantizes the input to 64 levels on $[-6, 6]$, applies a fixed per-channel gain $G_i \in [0.95, 1.05]$ and offset $o_i \in [-0.05, 0.05]$, adds noise with standard deviation 0.03, and quantizes the output to 64 levels on $[-12, 12]$. Langevin dynamics on that readout samples a shifted and rescaled distribution.

`run_thermo_sampler` in `thermo_sampler.py` estimates the offset and gain, divides them out, and runs a BAOAB-style underdamped Langevin integrator (friction 1.2, step 0.07 to 0.10) without a Metropolis correction. Four chains run 450 steps each, and the last 300 are kept.

## Tricks

- Paired probes cancel the offset. The code reads $g(x + d_1)$ and $g(-x + d_2)$. For a target with an odd gradient, half the sum is the offset and half the difference is $G \odot \nabla \log p(x)$. Paired probes run at 24 calibration batches, every 5th step during warmup, and every 40th step after.
- The gain comes from the Stein identity $E[x_i\, \partial_i \log p(x)] = -1$. During warmup the code averages $x_i$ times the offset-corrected readout and moves the gain estimate toward minus that average, clipped to $[0.7, 1.3]$. A regression slope from the calibration probes gives the starting value.
- Each input gets uniform dither over one quantization bin, so input quantization error averages out across calls. The first 60 steps average two readouts per gradient.
- Every 50 steps the code reads the gradient near $x = 0$ and blends it into the offset estimate.
- The second half-kick uses a fresh readout only on even steps and reuses the first readout, taken before the move, on odd steps. This saves hardware calls at the cost of a stale gradient.

## Guarantees

| | |
| :--- | :--- |
| In theory | Underdamped Langevin with an exact gradient has the target as its stationary law in continuous time. The discretization adds an $O(\Delta t^2)$ bias for BAOAB. With noisy or miscalibrated gradients the bias also depends on the calibration error. |
| Where it can break | The paired-probe offset trick and the offset read near $x = 0$ assume the gradient is odd and vanishes at the origin, which holds for both harness targets because both are centred at 0. A target with a nonzero mode gets a wrong offset and a shifted chain. The Stein gain estimate uses warmup states that are not yet in equilibrium. There is no Metropolis step to remove the bias. |
| What the harness checks | At least one hardware call and at most 15,000. No NaNs. All draws within $\lvert x \rvert \le 10^4$. Wall time $\le 10$ s. |
| Measured | SWD 0.204 held-in and 0.128 held-out. Mean relative variance error 0.207 held-in and 0.185 held-out. |

## Good to know

- The stability gate cannot fail: the code clips $x$ to $[-5.5, 5.5]$ and $v$ to $[-10, 10]$ every step. Accuracy enters only through the score.
- A 20% variance error is large in absolute terms. The improvement over the baseline is a factor of about 1.7 on variance error and 3.6 on held-in SWD.
- The error-feedback term starts at zero and only changes when the gradient hits the $\pm 20$ clip. Otherwise it stays at zero, so it has no effect in normal operation.
- The held-out reference comes from a short HMC run (8 chains, 250 kept steps). It is not exact.
- The sampler needs only gradient readouts. It never evaluates $\log p$ and gives no $\log Z$.

## Files

- `thermo_sampler.py`: the calibrated Langevin sampler (`run_thermo_sampler`). This is the file the research loop edits.
- `harness.py`: the hardware simulator, the targets, the reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
