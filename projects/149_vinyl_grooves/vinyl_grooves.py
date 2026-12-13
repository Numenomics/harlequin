"""Read the posterior along closed grooves, like tracks on a record."""

import numpy as np
from scipy.interpolate import CubicSpline


def square_to_disk(uv):
    return uv * np.sqrt(1 - 0.5 * uv[:, ::-1] ** 2)


def disk_to_square(xy):
    # Solve x² = u²(1 - v²/2), y² = v²(1 - u²/2) for the smaller root.
    a = 2 + xy**2 - xy[:, ::-1] ** 2
    return 2 * xy / np.sqrt(a + np.sqrt(np.maximum(0, a**2 - 8 * xy**2)))


def fit(probe, points):
    """Use periodic interpolation along each groove and splines between grooves."""
    offset = square_to_disk(2 * points - 1)
    distance = np.linalg.norm(offset, axis=1)
    phase = np.arctan2(offset[:, 1], offset[:, 0]) / (2 * np.pi) % 1
    radii = (np.arange(8) + 0.5) / 8
    tracks = []
    for i, radius in enumerate(radii):
        # 4 + 12 + ... + 60 probes. Shift the stylus on alternate revolutions.
        n = 8 * i + 4
        shift = 0.5 * (i % 2)
        theta = 2 * np.pi * (np.arange(n) + shift) / n
        ray = np.column_stack((np.cos(theta), np.sin(theta)))
        square = disk_to_square(radius * ray)
        values = probe(0.5 + 0.5 * square)
        # Trigonometric interpolation with half weight on the Nyquist pair.
        coeff = np.fft.rfft(values) / n
        coeff[1:-1] *= 2
        angle = 2 * np.pi * (phase - shift / n)
        tracks.append(np.polynomial.polynomial.polyval(np.exp(1j * angle), coeff).real)
    # Interpolate radial basis weights once, then evaluate one dot product per cell.
    basis = CubicSpline(radii, np.eye(len(radii)))(distance)
    return np.einsum("ij,ji->i", basis, tracks)
