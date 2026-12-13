"""A gatekeeper spends measurements where two rival thermometers disagree."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import rel_entr, softmax

from projects.planar_tools import lattice, refine, spaced_sites, spline


def fit(probe, points):
    """Ask the target to settle local bets between two orders of averaging."""
    sites = lattice(12)
    values = probe(sites)
    candidates = lattice(45, 1 / 90)
    axis = np.linspace(0, 1, 12)
    grid = values.reshape(12, 12)
    # One observer smooths energies, the other smooths Boltzmann weights.
    energy = softmax(spline(grid).ev(*candidates.T))
    density = RegularGridInterpolator((axis, axis), softmax(grid))(candidates)
    density /= density.sum()
    mixture = (energy + density) / 2
    disagreement = rel_entr(energy, mixture) + rel_entr(density, mixture)
    merit = np.sqrt(np.maximum(0, disagreement) + 0.01 * mixture)
    extra = spaced_sites(candidates, merit, sites, 112)
    return refine(probe, points, sites, values, extra)
