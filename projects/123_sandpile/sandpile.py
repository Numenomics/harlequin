"""Build an avalanche record from a coarse posterior and probe active fault lines."""

import numpy as np
from scipy.ndimage import convolve
from scipy.special import softmax

from projects.planar_tools import lattice, refine, spaced_sites, spline


def fit(probe, points):
    """Use the number of topplings as a map of where unresolved mass can spread."""
    sites = lattice(12)
    values = probe(sites)
    terrain = lattice(48, 1 / 96)
    logs = spline(values.reshape(12, 12)).ev(*terrain.T)
    sand = np.floor(5200 * softmax(logs)).astype(int).reshape(48, 48)
    activity = np.zeros_like(sand)
    neighbors = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    # Synchronous toppling. Grains leave the system at the edges.
    while sand.max() >= 4:
        spill = sand // 4
        activity += spill
        sand = sand % 4 + convolve(spill, neighbors, mode="constant")
    merit = np.sqrt(1 + activity.ravel())
    extra = spaced_sites(terrain, merit, sites, 112)
    return refine(probe, points, sites, values, extra)
