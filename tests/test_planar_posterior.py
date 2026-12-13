"""Contracts for the planar posterior proposals and their IS correction."""

from importlib import import_module

import numpy as np
import pytest

from shared.gates import BudgetExceededError
from templates import planar_posterior as bench

PROJECTS = [
    "109_romanesco",
    "110_dark_lens",
    "111_quantum_slits",
    "112_vinyl_grooves",
    "113_ant_bridges",
    "114_ice_fracture",
]

SECOND_BATCH = [
    "115_spinning_baryons",
    "116_pulsar_clocks",
    "117_maxwell_demon",
    "118_slime_mold",
    "119_cuttlefish_skin",
    "120_origami_universe",
    "121_fossil_migration",
    "122_fermi_sea",
    "123_sandpile",
    "124_echo_chamber",
]


@pytest.mark.parametrize("project", PROJECTS + SECOND_BATCH)
def test_fit_uses_only_relative_density_and_stays_within_budget(project):
    fit = import_module(f"projects.{project}.{project[4:]}").fit
    mass, calls = bench.fit_proposal(fit, bench.range_fix)
    shifted, _ = bench.fit_proposal(fit, lambda x: bench.range_fix(x) + 10)
    assert calls == bench.PILOT
    assert mass.shape == (bench.SIDE**2,)
    assert mass.min() >= 0.05 / mass.size
    np.testing.assert_allclose(mass.sum(), 1)
    np.testing.assert_allclose(mass, shifted, atol=1e-9)
    truth, _, _ = bench.reference(bench.range_fix)
    assert np.abs(mass - truth).sum() / 2 < 0.15


@pytest.mark.parametrize("project", SECOND_BATCH)
def test_no_repeat_queries_or_spurious_modes_on_a_flat_target(project):
    fit = import_module(f"projects.{project}.{project[4:]}").fit
    sites = []

    def flat(points):
        sites.extend(points)
        return np.full(len(points), -13.0)

    mass, _ = bench.fit_proposal(fit, flat)
    assert len(np.unique(sites, axis=0)) == bench.PILOT
    np.testing.assert_allclose(mass * mass.size, 1, atol=1e-6)


def test_vinyl_round_trip():
    vinyl = import_module("projects.112_vinyl_grooves.vinyl_grooves")
    square = np.vstack((2 * bench.grid(32) - 1, [1, 1], [0, 0], [-1, 0]))
    disk = vinyl.square_to_disk(square)
    np.testing.assert_allclose(vinyl.disk_to_square(disk), square, atol=2e-8)


def test_weight_correction_recovers_known_evidence():
    # A two-level continuous density with Z = 3 and cell masses exactly known.
    def log_prob(x):
        return np.log(np.where(x[:, 0] < 0.5, 2.0, 4.0))

    truth, log_z, _ = bench.reference(log_prob)
    draws, weights, estimate = bench.sample(truth, log_prob, np.random.default_rng(4))
    np.testing.assert_allclose([log_z, estimate], np.log(3))
    np.testing.assert_allclose(weights, np.log(3))
    assert np.all((draws >= 0) & (draws < 1))
    assert np.any(draws * bench.SIDE % 1 != 0.5)


def test_pilot_counts_points_across_batches():
    def over_budget(probe, points):
        probe(points[: bench.PILOT])
        return probe(points[:1])

    with pytest.raises(BudgetExceededError):
        bench.fit_proposal(over_budget, bench.range_fix)


@pytest.mark.parametrize("target", bench.HELD_IN + bench.HELD_OUT)
def test_reference_converges(target):
    mass, z, _ = bench.reference(target)
    coarse, z_coarse, _ = bench.reference(target, 256)
    assert abs(z - z_coarse) < 1e-4
    assert np.abs(mass - coarse).sum() / 2 < 0.002
