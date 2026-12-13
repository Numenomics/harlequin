"""Let probes compete for mutually independent quantum states."""

import numpy as np
from scipy.spatial.distance import cdist

from projects.planar_tools import lattice, refine, spline


def fit(probe, points):
    """Greedily maximize a determinant with a density-weighted Gaussian kernel."""
    sites = lattice(12)
    values = probe(sites)
    states = lattice(32, 1 / 64)
    surface = spline(values.reshape(12, 12)).ev(*states.T)
    amplitude = 0.025 + np.exp(0.2 * (surface - surface.max()))
    # Pivoted Cholesky picks a state and removes its projection from every other one.
    diagonal = amplitude**2
    basis = np.empty((112, len(states)))
    chosen = []
    for i in range(len(basis)):
        j = diagonal.argmax()
        chosen.append(j)
        d2 = cdist(states[j : j + 1], states, metric="sqeuclidean")[0]
        row = amplitude[j] * amplitude * np.exp(-d2 / (2 * 0.063**2))
        projection = basis[:i, j] @ basis[:i]
        basis[i] = (row - projection) / np.sqrt(diagonal[j])
        diagonal -= basis[i] ** 2
        diagonal[j] = 0
    return refine(probe, points, sites, values, states[chosen])
