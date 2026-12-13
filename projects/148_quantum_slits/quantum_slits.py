"""Treat probes as coherent apertures, summing amplitudes before squaring."""

import numpy as np


def diffraction(offset):
    # Three lobes of a windowed sinc. Normalize so a flat wave stays flat.
    kernel = np.where(np.abs(offset) < 3, np.sinc(offset) * np.sinc(offset / 3), 0)
    return kernel / kernel.sum(axis=1, keepdims=True)


def fit(probe, points):
    """Superpose signed diffraction patterns emitted by square-root densities."""
    slits = (np.indices((16, 16)).reshape(2, -1).T + 0.5) / 16
    log_p = probe(slits)
    amplitude = np.exp(0.5 * (log_p - log_p.max())).reshape(16, 16)
    # Only the distinct coordinates need a diffraction matrix.
    x, ix = np.unique(points[:, 0], return_inverse=True)
    y, iy = np.unique(points[:, 1], return_inverse=True)
    ux = diffraction(x[:, None] * 16 - 0.5 - np.arange(16))
    uy = diffraction(y[:, None] * 16 - 0.5 - np.arange(16))
    wave = ux @ amplitude @ uy.T
    return np.log(wave[ix, iy] ** 2 + 1e-16)
