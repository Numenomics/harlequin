"""Encode log density as the timing of pulses on rotating clocks."""

import numpy as np

from projects.planar_tools import lattice, spline


def fit(probe, points):
    """Resolve cycle ambiguity with a slow clock and refine with a faster clock."""
    values = probe(lattice(16)).reshape(16, 16)
    values -= values.max()
    # The slowest clock spans the observed range without a full phase wrap.
    period = max(24.0, 3 * np.ptp(values))
    estimate = None
    while period >= 12:
        scale = period / (2 * np.pi)
        phase = np.exp(1j * values / scale)
        re = spline(phase.real).ev(*points.T)
        im = spline(phase.imag).ev(*points.T)
        tick = np.arctan2(im, re) * scale
        # A weak phasor signals cancellation. Retain the slow clock in that case.
        confidence = np.clip(np.hypot(re, im), 0, 1) ** 4
        if estimate is None:
            estimate = tick
        else:
            unwrapped = tick + period * np.rint((estimate - tick) / period)
            estimate += confidence * np.clip(unwrapped - estimate, -0.5, 0.5)
        period /= 2
    return estimate
