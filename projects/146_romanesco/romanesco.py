"""Golden-angle florets that bud again wherever the first generation finds mass."""

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator

GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))


def spiral(n, phase=0):
    i = np.arange(n)
    theta = i * GOLDEN_ANGLE + phase
    return np.sqrt((i + 0.5) / n)[:, None] * np.column_stack(
        (np.cos(theta), np.sin(theta))
    )


def fit(probe, points):
    """Grow two generations of nested spirals around separated high-density tips."""
    rays = spiral(108)
    # Stretch the disk to the square, then anchor all corners for interpolation.
    radius = np.linalg.norm(rays, axis=1) / np.max(np.abs(rays), axis=1)
    sites = np.vstack(
        ([0, 0], [0, 1], [1, 0], [1, 1], 0.5 + 0.5 * rays * radius[:, None])
    )
    values = probe(sites)
    for radius in (0.13, 0.065):
        merit = values.copy()
        buds = []
        for i in range(9):
            tip = sites[np.argmax(merit)]
            buds.append(tip + radius * spiral(8, i * GOLDEN_ANGLE))
            merit[np.linalg.norm(sites - tip, axis=1) < radius] = -np.inf
        # Reflect florets that grow across a wall back into the domain.
        children = 1 - np.abs(1 - np.abs(np.vstack(buds)))
        sites = np.vstack((sites, children))
        values = np.concatenate((values, probe(children)))
    return CloughTocher2DInterpolator(sites, values)(points)
