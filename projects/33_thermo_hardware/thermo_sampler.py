"""Baseline Thermo Hardware Sampling solver (Project 33).

Literature baseline: Uncalibrated noisy Langevin dynamics (ULA) running
strictly through the 6-bit quantized, 5%-mismatched analog hardware simulator.
"""

from __future__ import annotations

import numpy as np


def run_thermo_sampler(
    hardware,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.08,
) -> np.ndarray:
    """Uncalibrated ULA through AnalogThermoHardware."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_chains, dim))
    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(n_steps):
        grad = hardware.analog_grad(x)
        noise = rng.normal(0.0, 1.0, size=(n_chains, dim))
        x = x + 0.5 * (step_size ** 2) * grad + step_size * noise
        if step >= burn_in:
            chains[:, step - burn_in, :] = x

    return chains
