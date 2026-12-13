"""Drive a virtual room in reverse to reproduce all measured pressures."""

import numpy as np

from projects.planar_tools import lattice


def modes(x):
    return np.cos(np.pi * x[:, None] * np.arange(48))


def fit(probe, points):
    """Infer loudspeaker strengths through a bank of damped standing waves."""
    axis = np.linspace(0, 1, 16)
    values = probe(lattice(16)).reshape(16, 16)
    values -= values.mean()
    # High spatial frequencies cost more energy. Each source radiates all modes.
    k = np.arange(48) ** 2
    response = (4 + k[:, None] + k[None, :]).astype(float) ** -2
    basis = modes(axis)
    radiation = np.kron(basis, basis)
    transfer = (radiation * response.ravel()) @ radiation.T
    sources = np.linalg.solve(transfer, values.ravel()).reshape(16, 16)
    amplitudes = response * (basis.T @ sources @ basis)
    x, ix = np.unique(points[:, 0], return_inverse=True)
    y, iy = np.unique(points[:, 1], return_inverse=True)
    wave = modes(x) @ amplitudes @ modes(y).T
    return wave[ix, iy]
