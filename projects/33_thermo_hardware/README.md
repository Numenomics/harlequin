# 33 · Thermodynamic hardware-co-designed samplers

Dithered underdamped Langevin dynamics driven by a simulated analog gradient chip with 6-bit quantization and 5% per-channel gain and offset mismatch, with online thermostat compensation for readout noise.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score $-0.142$ held-in / $-0.173$ held-out, baseline $-0.912$ / $-0.674$ |
| Score | $-(\mathrm{SWD} + 0.5 \times \text{relative variance error})$, higher is better (0 is perfect) |

## The idea

Analog or thermodynamic hardware can return a force $\nabla \log p(x)$ fast, though the readout has finite resolution and device mismatch. Here `AnalogThermoHardware.analog_grad` in `harness.py` quantizes the input to 64 levels on $[-6, 6]$, applies a fixed per-channel gain $G_i \in [0.95, 1.05]$ and offset $o_i \in [-0.05, 0.05]$, adds Gaussian noise with standard deviation 0.03, and quantizes the output to 64 levels on $[-12, 12]$. Overdamped Langevin dynamics on raw quantized readouts accumulates quantization bias, discretization error, and excess thermal variance.

`run_thermo_sampler` in `thermo_sampler.py` linearizes the 6-bit input quantizer with uniform dithering, integrates underdamped Langevin dynamics with a 1-evaluation-per-step BAOAB scheme (friction 1.2, step 0.08 during the first 50 steps and 0.12 after), and subtracts the estimated gradient noise contribution from the Ornstein-Uhlenbeck thermostat variance. Eight chains run for 1,600 steps with 400 burn-in steps and thinning by 4, yielding 300 kept draws per chain.

## Tricks

- Uniform input dithering (`_dither`) adds noise on $[-b/2, b/2]$ where $b = 12/63$ is one input quantization bin, so quantization error averages out across steps without assuming target symmetry or a zero mode.
- Exact 1-eval-per-step velocity-Verlet force reuse carries the fresh gradient at $x_{t+1}$ from the second half-kick of step $t$ to the first half-kick of step $t+1$, preserving second-order BAOAB accuracy.
- `_dithered_grad_and_var` takes two dithered readouts per step during burn-in and every 20th step thereafter (one readout on other sampling steps) to maintain an exponential moving average `single_read_var_ema` of the combined analog and quantization readout variance.
- The Ornstein-Uhlenbeck velocity step uses an SGHMC thermostat variance $(1 - c_1^2) - 0.25\,\Delta t^2 (1 + c_1^2)\,\hat{\sigma}_g^2 / n_{\mathrm{avg}}$, preventing readout noise from inflating the stationary kinetic temperature.

## Guarantees

| | |
| :--- | :--- |
| In theory | Underdamped Langevin with exact gradients targets $p(x)$ in continuous time, and BAOAB has $O(\Delta t^2)$ discretization bias. With uncalibrated 5% gain and offset mismatch, the stationary law has a bounded $O(0.05)$ mean shift and relative variance error. |
| Where it can break | Fixed per-channel gain and offset mismatch cannot be identified from gradient-only calls without a known symmetry or potential evaluations, so the sampler leaves that ~5% mismatch uncompensated. Strong curvature or gradients clipped at $\pm 12$ by the hardware output range will add bias. There is no Metropolis correction. |
| What the harness checks | At least one call and at most 15,000 calls to `hardware.analog_grad`. Zero NaNs. All draws within $\lvert x \rvert \le 10^4$. Wall time $\le 10$ s. |
| Measured | SWD 0.115 held-in and 0.143 held-out. Mean relative variance error 0.054 held-in and 0.059 held-out. Wall time 1.11 s using 2,061 hardware calls per target. |

## Good to know

- Relative variance error (5.4% held-in, 5.9% held-out) sits close to the 5% analog gain mismatch floor of the chip.
- The stability gate cannot fail because `run_thermo_sampler` clips $x$ to $[-5.5, 5.5]$ and $v$ to $[-10, 10]$ each step. Accuracy enters only through the score.
- The held-out reference comes from a short HMC run (8 chains, 250 kept steps) in `harness.py`, so it has finite-sample Monte Carlo noise.
- The sampler needs only gradient readouts from `analog_grad`. It never evaluates $\log p$ and gives no $\log Z$.
- Mixing is local to the modes reached from the $\mathcal{N}(0, 0.8^2 I)$ initialization.

## Files

- `thermo_sampler.py`: the dithered BAOAB sampler (`run_thermo_sampler`). This is the file the research loop edits.
- `harness.py`: the hardware simulator, the targets, the reference draws, the gates, and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
