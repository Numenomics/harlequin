"""Geometry for square-grid pilots and adaptive probe placement."""

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, RectBivariateSpline
from scipy.spatial.distance import cdist


def lattice(side, margin=0.0):
    axis = np.linspace(margin, 1 - margin, side)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def spline(values):
    axis = np.linspace(0, 1, len(values))
    return RectBivariateSpline(axis, axis, values)


def spaced_sites(candidates, merit, existing, count):
    """Greedily maximize merit times distance from all previous measurements."""
    distances = cdist(candidates, existing).min(axis=1)
    chosen = []
    for _ in range(count):
        i = np.argmax(merit * distances)
        chosen.append(i)
        distances = np.minimum(
            distances, np.linalg.norm(candidates - candidates[i], axis=1)
        )
    return candidates[chosen]


def refine(probe, points, sites, values, extra):
    """Take a final batch of measurements and interpolate their log densities."""
    return CloughTocher2DInterpolator(
        np.vstack((sites, extra)), np.concatenate((values, probe(extra)))
    )(points)
