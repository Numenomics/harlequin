"""Thermo Hardware Sampling solver (Project 33).

Dithered underdamped Langevin (BAOAB) through a 6-bit quantized,
5%-mismatched analog hardware simulator. Uses uniform input dithering to
linearize 6-bit input quantization, 1-eval/step velocity-Verlet force reuse,
and online SGHMC thermostat compensation for analog and quantization readout
noise. Makes no zero-mean or odd-symmetry assumptions on the target.
"""

from __future__ import annotations

import numpy as np


def _dither(rng: np.random.Generator, x: np.ndarray, bin_width: float) -> np.ndarray:
    """Uniform dither over one quantization bin to linearize input quantization."""
    return x + rng.uniform(-0.5 * bin_width, 0.5 * bin_width, size=x.shape)


def _dithered_grad_and_var(
    hardware,
    x: np.ndarray,
    rng: np.random.Generator,
    n_avg: int,
    bin_width: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Average n_avg dithered analog gradient readouts and estimate single-read variance."""
    if n_avg <= 1:
        xd = np.clip(_dither(rng, x, bin_width), -5.8, 5.8)
        return hardware.analog_grad(xd), None

    reads = []
    for _ in range(n_avg):
        xd = np.clip(_dither(rng, x, bin_width), -5.8, 5.8)
        reads.append(hardware.analog_grad(xd))
    stacked = np.stack(reads, axis=0)
    mean_g = np.mean(stacked, axis=0)
    var_single = np.var(stacked, axis=0, ddof=1)
    return mean_g, np.mean(var_single, axis=0)


def run_thermo_sampler(
    hardware,
    dim: int,
    seed: int = 0,
    n_chains: int = 8,
    n_steps: int = 1600,
    burn_in: int = 400,
    step_size: float = 0.12,
    thin: int = 4,
) -> np.ndarray:
    """Dithered BAOAB underdamped Langevin through AnalogThermoHardware."""
    rng = np.random.default_rng(seed)
    bin_width = 12.0 / 63.0

    x = rng.normal(0.0, 0.8, size=(n_chains, dim))
    v = rng.normal(0.0, 1.0, size=(n_chains, dim))

    n_keep = (n_steps - burn_in) // thin
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    single_read_var_ema = np.full(dim, 0.02, dtype=np.float64)
    friction = 1.2

    def get_dt(step_idx: int) -> float:
        if step_idx < 50:
            return min(step_size, 0.08)
        return step_size

    # Initial gradient evaluation before the BAOAB loop (1-eval/step force reuse)
    g_obs_curr, g_var_curr = _dithered_grad_and_var(
        hardware, x, rng, n_avg=2, bin_width=bin_width
    )
    if g_var_curr is not None:
        single_read_var_ema = g_var_curr.copy()
    g_curr = np.clip(g_obs_curr, -20.0, 20.0)

    for step in range(n_steps):
        dt_s = get_dt(step)
        c1_s = np.exp(-friction * dt_s)
        # Use 2 dithered reads during burn-in (and every 20th step) to track readout noise
        n_avg = 2 if (step < burn_in or step % 20 == 0) else 1

        # SGHMC thermostat compensation for analog + quantization gradient noise
        eff_noise_var = single_read_var_ema / float(n_avg)
        thermostat_var = np.maximum(
            0.0,
            (1.0 - c1_s * c1_s) - 0.25 * (dt_s * dt_s) * (1.0 + c1_s * c1_s) * eff_noise_var,
        )
        c2_s = np.sqrt(thermostat_var)[None, :]

        # B: first half-kick using current gradient at x_t
        v = v + 0.5 * dt_s * g_curr
        # A: first half-drift
        x = x + 0.5 * dt_s * v
        # O: Ornstein-Uhlenbeck thermostat with noise-compensated diffusion
        noise = rng.normal(0.0, 1.0, size=(n_chains, dim))
        v = c1_s * v + c2_s * noise
        # A: second half-drift
        x = x + 0.5 * dt_s * v
        x = np.clip(x, -5.5, 5.5)

        # Evaluate gradient at updated position x_{t+1}
        g_obs_next, g_var_next = _dithered_grad_and_var(
            hardware, x, rng, n_avg=n_avg, bin_width=bin_width
        )
        if g_var_next is not None:
            single_read_var_ema = 0.92 * single_read_var_ema + 0.08 * g_var_next
        g_next = np.clip(g_obs_next, -20.0, 20.0)

        # B: second half-kick using fresh gradient at x_{t+1}
        v = v + 0.5 * dt_s * g_next
        v = np.clip(v, -10.0, 10.0)

        # Carry g_next forward as g_curr for the next step (exact 1-eval/step BAOAB)
        g_curr = g_next

        if step >= burn_in and (step - burn_in) % thin == 0:
            idx_k = (step - burn_in) // thin
            if idx_k < n_keep:
                chains[:, idx_k, :] = x

    return chains
