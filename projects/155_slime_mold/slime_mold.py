"""Grow a resistor network from food patches and probe its busiest tubes."""

import numpy as np
from scipy.special import softmax

from projects.planar_tools import lattice, refine


def fit(probe, points):
    """Reinforce conductive paths from dense patches to a uniform drain."""
    sites = lattice(12)
    values = probe(sites)
    nodes = np.arange(144).reshape(12, 12)
    edges = np.vstack(
        [
            np.column_stack((a[:, :-1].ravel(), a[:, 1:].ravel()))
            for a in (nodes, nodes.T)
        ]
    )
    # Inject at dense patches, drain uniformly. Fix the last node's pressure to zero.
    source = softmax(values) - 1 / len(values)
    incidence = (np.eye(144)[edges[:, 0]] - np.eye(144)[edges[:, 1]])[:, :-1]
    food = np.exp(0.25 * (values[edges].mean(axis=1) - values.max()))
    conductance = 0.05 + food
    for _ in range(8):
        laplacian = incidence.T @ (conductance[:, None] * incidence)
        pressure = np.linalg.solve(laplacian, source[:-1])
        flux = np.abs(conductance * (incidence @ pressure))
        conductance = 0.55 * conductance + 0.45 * (0.01 + food * np.sqrt(flux * 144))
    # Keep a stable tie-break for the constant target.
    order = np.argsort(conductance, kind="stable")[-112:]
    extra = sites[edges[order]].mean(axis=1)
    return refine(probe, points, sites, values, extra)
