"""Fold four mirrored worlds onto a common quadrant and separate their symmetries."""

import numpy as np
from scipy.interpolate import RectBivariateSpline

from projects.planar_tools import lattice


def fit(probe, points):
    """Interpolate four parity channels in squared distance from each crease."""
    radius = np.linspace(0.055, 1, 8)
    quadrant = lattice(8) * (1 - radius[0]) + radius[0]
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    copies = 0.5 + 0.5 * signs[:, None] * quadrant
    values = probe(copies.reshape(-1, 2)).reshape(4, -1)
    xy = 2 * points - 1
    result = np.zeros(len(points))
    for powers in ((0, 0), (1, 0), (0, 1), (1, 1)):
        parity = np.prod(signs**powers, axis=1)
        channel = (parity @ values) / 4
        # Odd parts vanish on their crease. Remove that zero before interpolation.
        reduced = channel / np.prod(quadrant**powers, axis=1)
        surface = RectBivariateSpline(radius**2, radius**2, reduced.reshape(8, 8))
        result += np.prod(xy**powers, axis=1) * surface.ev(*(xy**2).T)
    return result
