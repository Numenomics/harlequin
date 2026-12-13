"""Probe the middle of attractive shortcuts before committing mass to them."""

import numpy as np
from scipy.spatial import Delaunay


def fit(probe, points):
    """Use midpoint scouts on promising edges to detect ridges and false bridges."""
    axis = np.linspace(0, 1, 12)
    sites = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    values = probe(sites)
    mesh = Delaunay(sites)
    tri = mesh.simplices
    pairs = np.array([[0, 1], [1, 2], [2, 0]])
    edges, index = np.unique(
        np.sort(tri[:, pairs], axis=2).reshape(-1, 2), axis=0, return_inverse=True
    )
    predicted = values[edges].mean(axis=1)
    scouts = np.argsort(predicted)[-112:]
    gap = np.zeros(len(edges))
    gap[scouts] = probe(sites[edges[scouts]].mean(axis=1)) - predicted[scouts]

    cell = mesh.find_simplex(points)
    transform = mesh.transform[cell]
    uv = np.einsum("ijk,ik->ij", transform[:, :2], points - transform[:, 2])
    bary = np.column_stack((uv, 1 - uv.sum(axis=1)))
    linear = np.sum(bary * values[tri[cell]], axis=1)
    # Each quadratic correction peaks at its own midpoint and vanishes on other edges.
    shape = 4 * np.prod(bary[:, pairs], axis=2)
    return linear + np.sum(shape * gap[index.reshape(-1, 3)[cell]], axis=1)
