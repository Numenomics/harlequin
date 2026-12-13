"""Bend a thin plate through log densities and drill where it is under stress."""

import numpy as np
from scipy.interpolate import RBFInterpolator


def fit(probe, points):
    """Refine the thin plate at high bending energy near plausible mass."""
    axis = np.linspace(0, 1, 12)
    sites = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    values = probe(sites)
    candidates = (np.indices((48, 48)).reshape(2, -1).T + 0.5) / 48
    for _ in range(2):
        plate = RBFInterpolator(sites, values, kernel="thin_plate_spline")
        surface = plate(candidates).reshape(48, 48)
        dx, dy = np.gradient(surface)
        xx, xy = np.gradient(dx)
        yx, yy = np.gradient(dy)
        stress = xx**2 + xy**2 + yx**2 + yy**2
        priority = ((stress + 1e-8) * np.exp(0.5 * (surface - surface.max()))).ravel()
        # A hole relieves stress locally. Keep the next drill away from all holes.
        spacing = np.min(np.sum((candidates[:, None] - sites) ** 2, axis=2), axis=1)
        holes = []
        for _ in range(56):
            index = np.argmax(priority * spacing)
            holes.append(candidates[index])
            spacing = np.minimum(
                spacing, np.sum((candidates - candidates[index]) ** 2, axis=1)
            )
        sites = np.vstack((sites, holes))
        values = np.concatenate((values, probe(holes)))
    return RBFInterpolator(sites, values, kernel="thin_plate_spline")(points)
