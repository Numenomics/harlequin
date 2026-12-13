"""A sheet of artificial pigment cells decides where to sample next."""

import numpy as np
from scipy.ndimage import gaussian_filter

from projects.planar_tools import lattice, refine, spline


def fit(probe, points):
    """Short-range excitation and long-range inhibition organize probe sites."""
    sites = lattice(12)
    values = probe(sites)
    skin = lattice(56, 1 / 112)
    image = spline(values.reshape(12, 12)).ev(*skin.T).reshape(56, 56)
    light = np.exp(0.35 * (image - image.max()))
    cells = np.random.default_rng(119).uniform(0, 0.25, size=light.shape)
    for _ in range(20):
        local = gaussian_filter(cells, 0.9)
        surround = gaussian_filter(cells, 3.2)
        cells = np.tanh(2.4 * local - 2.0 * surround + light)
    # Each firing spot suppresses its neighbors before the next fires.
    priority = (1 + cells).ravel() * (0.15 + light.ravel())
    spots = []
    for _ in range(112):
        i = priority.argmax()
        spots.append(skin[i])
        dist2 = ((skin - skin[i]) ** 2).sum(axis=1)
        priority *= -np.expm1(-dist2 / (2 * 0.043**2))
    return refine(probe, points, sites, values, np.asarray(spots))
