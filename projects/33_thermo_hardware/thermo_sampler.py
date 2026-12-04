"""Thermo Hardware Sampling solver (Project 33).

Calibrated underdamped Langevin through a 6-bit quantized, 5%-mismatched
analog hardware simulator. Uses paired-probe offset cancellation, Stein-identity
gain estimation, input dithering, gradient averaging, and error feedback.
"""

from __future__ import annotations

import numpy as np


def _dither(rng: np.random.Generator, x: np.ndarray, bin_width: float) -> np.ndarray:
    # Uniform dither over one quantization bin to linearize hardware quantizer.
    return x + rng.uniform(-0.5 * bin_width, 0.5 * bin_width, size=x.shape)


def _quantize_input_like(x: np.ndarray) -> np.ndarray:
    # Mirror harness quantizer for error-feedback reference (not used for hw call).
    lo, hi = -6.0, 6.0
    levels = 63.0
    clipped = np.clip(x, lo, hi)
    scaled = (clipped - lo) / (hi - lo) * levels
    return np.round(scaled) / levels * (hi - lo) + lo


def _avg_grad(hardware, x: np.ndarray, rng: np.random.Generator, n_avg: int, bin_width: float) -> np.ndarray:
    g = np.zeros_like(x)
    for _ in range(n_avg):
        xd = np.clip(_dither(rng, x, bin_width), -5.8, 5.8)
        g += hardware.analog_grad(xd)
    return g / float(n_avg)


def _paired_debiased_grad(
    hardware,
    x: np.ndarray,
    rng: np.random.Generator,
    n_avg: int,
    bin_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (debiased_grad, offset_estimate) using g(x),g(-x) symmetry."""
    gp = np.zeros_like(x)
    gm = np.zeros_like(x)
    for _ in range(n_avg):
        d1 = rng.uniform(-0.5 * bin_width, 0.5 * bin_width, size=x.shape)
        d2 = rng.uniform(-0.5 * bin_width, 0.5 * bin_width, size=x.shape)
        xp = np.clip(x + d1, -5.8, 5.8)
        xn = np.clip(-x + d2, -5.8, 5.8)
        gp += hardware.analog_grad(xp)
        gm += hardware.analog_grad(xn)
    gp /= float(n_avg)
    gm /= float(n_avg)
    offset = 0.5 * (gp + gm)
    debiased = 0.5 * (gp - gm)
    return debiased, offset


def run_thermo_sampler(
    hardware,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.08,
) -> np.ndarray:
    """Calibrated underdamped Langevin through AnalogThermoHardware."""
    rng = np.random.default_rng(seed)
    bin_width = 12.0 / 63.0

    # --- Calibration: paired probes for offset + mild gain seed ---
    n_calib = 24
    offset_acc = np.zeros(dim, dtype=np.float64)
    xs_cal, gs_cal = [], []
    for _ in range(n_calib):
        x_probe = np.clip(rng.normal(0.0, 1.0, size=(n_chains, dim)), -3.0, 3.0)
        g_deb, off = _paired_debiased_grad(hardware, x_probe, rng, n_avg=1, bin_width=bin_width)
        offset_acc += off.mean(axis=0)
        xs_cal.append(x_probe.copy())
        gs_cal.append(g_deb.copy())
    offset_est = offset_acc / float(n_calib)

    Xc = np.concatenate(xs_cal, axis=0)
    Gc = np.concatenate(gs_cal, axis=0)
    denom = np.mean(Xc * Xc, axis=0) + 1e-6
    slope = np.mean(Gc * Xc, axis=0) / denom
    med_abs_slope = float(np.median(np.abs(slope))) + 1e-6
    raw_gain = np.abs(slope) / med_abs_slope
    gain_est = np.clip(1.0 + 0.15 * (raw_gain - np.mean(raw_gain)), 0.85, 1.15)

    # --- Sampling: BAOAB underdamped Langevin ---
    x = rng.normal(0.0, 0.8, size=(n_chains, dim))
    v = np.zeros((n_chains, dim), dtype=np.float64)

    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    off_ema = offset_est.copy()
    gain_ema = gain_est.copy()
    stein_num = np.zeros(dim, dtype=np.float64)
    stein_den = 0.0
    err_fb = np.zeros((n_chains, dim), dtype=np.float64)

    friction = 1.2
    warmup_steps = min(burn_in, 120)

    def get_dt(step_idx: int) -> float:
        if step_idx < 40:
            return 0.07
        if step_idx < burn_in:
            return 0.10
        return 0.09

    def get_n_avg(step_idx: int) -> int:
        return 2 if step_idx < 60 else 1

    for step in range(n_steps):
        dt_s = get_dt(step)
        c1_s = np.exp(-friction * dt_s)
        c2_s = np.sqrt(np.maximum(0.0, 1.0 - c1_s * c1_s))

        use_paired = (step < warmup_steps and (step % 5 == 0)) or (step % 40 == 0)
        n_avg = get_n_avg(step)

        if use_paired:
            g_deb, off_obs = _paired_debiased_grad(hardware, x, rng, n_avg=n_avg, bin_width=bin_width)
            alpha_off = 0.15 if step < warmup_steps else 0.05
            off_ema = (1.0 - alpha_off) * off_ema + alpha_off * off_obs.mean(axis=0)
            g_raw_corrected = g_deb
        else:
            g_obs = _avg_grad(hardware, x, rng, n_avg=n_avg, bin_width=bin_width)
            g_raw_corrected = g_obs - off_ema[None, :]

        g_corr = g_raw_corrected / gain_ema[None, :]
        g_use = np.clip(g_corr + err_fb, -20.0, 20.0)
        err_fb = np.clip(0.2 * (g_use - np.clip(g_corr, -20.0, 20.0)), -2.0, 2.0)

        if step < warmup_steps:
            stein_num += np.mean(x * g_raw_corrected, axis=0)
            stein_den += 1.0
            if step % 10 == 0 and stein_den >= 10:
                est = -stein_num / max(stein_den, 1.0)
                est = np.clip(est, 0.7, 1.3)
                gain_ema = 0.7 * gain_ema + 0.3 * est

        # BAOAB
        v = v + 0.5 * dt_s * g_use
        x = x + 0.5 * dt_s * v
        noise = rng.normal(0.0, 1.0, size=(n_chains, dim))
        v = c1_s * v + c2_s * noise
        x = x + 0.5 * dt_s * v

        # Second half-kick
        if step % 2 == 0:
            g_obs2 = _avg_grad(hardware, x, rng, n_avg=1, bin_width=bin_width)
            g_corr2 = np.clip((g_obs2 - off_ema[None, :]) / gain_ema[None, :], -20.0, 20.0)
        else:
            g_corr2 = g_use
        v = v + 0.5 * dt_s * g_corr2

        x = np.clip(x, -5.5, 5.5)
        v = np.clip(v, -10.0, 10.0)

        if step % 50 == 0 and step > 0:
            z = np.zeros((n_chains, dim), dtype=np.float64)
            z_d = np.clip(_dither(rng, z, bin_width), -0.5, 0.5)
            g0 = hardware.analog_grad(z_d)
            off_ema = 0.9 * off_ema + 0.1 * np.mean(g0, axis=0)

        if step >= burn_in:
            chains[:, step - burn_in, :] = x

    return chains
