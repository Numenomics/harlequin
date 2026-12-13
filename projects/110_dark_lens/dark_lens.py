"""Use the field of a mass discrepancy to deflect a second set of sightlines."""

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.special import softmax


def fit(probe, points):
    """Bend probe locations with a softened two-dimensional gravitational field."""
    axis = np.linspace(0, 1, 12)
    sites = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    values = probe(sites)
    # Integrate the excess over a flat prior with trapezoidal boundary weights.
    area = np.prod(np.where((sites == 0) | (sites == 1), 0.5, 1.0), axis=1)
    excess = softmax(values + np.log(area)) - area / area.sum()
    rays = (np.indices((14, 8)).reshape(2, -1).T + 0.5) / [14, 8]
    for _ in range(3):
        delta = sites[None, :, :] - rays[:, None, :]
        field = (excess / (np.sum(delta**2, axis=2) + 0.07**2))[..., None] * delta
        pull = field.sum(axis=1)
        rays = np.clip(
            rays + 0.075 * pull / (1 + np.linalg.norm(pull, axis=1, keepdims=True)),
            0,
            1,
        )
    # Quantize the unit-square coordinates before triangulating. Roundoff in
    # the field can otherwise flip diagonals of co-circular grid sites.
    rays = rays.round(12)
    locations = np.vstack((sites, rays))
    measurements = np.concatenate((values, probe(rays)))
    return CloughTocher2DInterpolator(locations, measurements)(points)
