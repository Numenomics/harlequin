"""Treat distant slices of a density as fossils of the same migrating population."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import logsumexp, softmax

from projects.planar_tools import lattice


def migrate(values, x, y):
    """Track conditional quantiles through x and place a narrow kernel at each."""
    layers = np.linspace(0, 1, len(values))
    fine = (np.arange(256) + 0.5) / 256
    logs = CubicSpline(layers, values, axis=1)(fine)
    mass = softmax(logs, axis=1)
    cdf = mass.cumsum(axis=1) - 0.5 * mass
    ranks = (np.arange(96) + 0.5) / 96
    fossils = np.array([np.interp(ranks, row, fine) for row in cdf])
    tracks = PchipInterpolator(layers, fossils)(x)
    marginal = CubicSpline(layers, logsumexp(logs, axis=1))(x)

    # Reflect both boundary images so a flat population stays flat at the walls.
    def population(locations):
        kernels = -0.5 * ((y[:, None] - locations) / 0.012) ** 2
        return logsumexp(kernels, axis=1)

    direct = population(tracks)
    reflected = np.logaddexp(population(-tracks), population(2 - tracks))
    return marginal + np.logaddexp(direct, reflected)


def fit(probe, points):
    """Let either axis play the role of time, then pool the two migrations."""
    layers = probe(lattice(16)).reshape(16, 16)
    x, y = points.T
    return np.logaddexp(migrate(layers, x, y), migrate(layers.T, y, x))
