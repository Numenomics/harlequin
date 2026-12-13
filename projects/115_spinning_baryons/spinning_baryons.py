"""Recover a local slope from a rotating triplet around each central probe."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, RBFInterpolator

from projects.planar_tools import lattice


def fit(probe, points):
    """Pair two directional Hermite reconstructions from alternating three-arm rotors."""
    centers = lattice(8, margin=0.045)
    spin = np.indices((8, 8)).sum(axis=0).ravel() % 2
    angles = (2 * np.arange(3) + spin[:, None]) * np.pi / 3
    arms = 0.044 * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    anchors = probe(centers)
    sites = (centers[:, None] + arms).reshape(-1, 2)
    satellites = probe(sites).reshape(-1, 3)
    # The three equally spaced arms have second moment (3 r²/2) I.
    slopes = np.einsum("ni,nij->nj", satellites - anchors[:, None], arms)
    slopes *= 2 / (3 * 0.044**2)
    values = anchors.reshape(8, 8)
    dx, dy = slopes.T.reshape(2, 8, 8)
    axis = centers[::8, 0]
    mixed = (np.gradient(dx, axis, axis=1) + np.gradient(dy, axis, axis=0)) / 2
    # Three differences give two slope components. Preserve the remaining
    # information by fitting the discrepancies at all measured locations.
    observed = np.vstack((centers, sites))
    prediction = hermite(axis, values, dx, dy, mixed, np.vstack((observed, points)))
    residual = (
        np.concatenate((anchors, satellites.ravel())) - prediction[: len(observed)]
    )
    correction = RBFInterpolator(observed, residual, kernel="thin_plate_spline")
    return prediction[len(observed) :] + correction(points)


def hermite(axis, values, dx, dy, mixed, points):
    # Hold the last patch at its edge outside the centers. The outer arms
    # provide direct observations for the residual there.
    x, y = np.clip(points, axis[0], axis[-1]).T
    along_x = CubicHermiteSpline(axis, values, dx)(x)
    along_dy = CubicHermiteSpline(axis, dy, mixed)(x)
    # Apply the four local Hermite basis functions along y for each requested point.
    eye = np.eye(8)
    zero = np.zeros_like(eye)
    h = CubicHermiteSpline(axis, eye, zero)(y)
    dh = CubicHermiteSpline(axis, zero, eye)(y)
    return (h * along_x + dh * along_dy).sum(axis=1)
