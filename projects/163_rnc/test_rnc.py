"""Verification tests for 163_rnc patches: default Shift-B off, fast fibers, intra-logsumexp scouting.

Run: uv run pytest projects/163_rnc/test_rnc.py -q
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fiber import FiberReduction, discover_fibers  # noqa: E402
from rnc import RNCConfig, run_rnc  # noqa: E402
from targets_rnc import ALL_TARGETS, mixture_unbalanced_20d, poisson_hier  # noqa: E402


def test_transport_off_by_default():
    assert RNCConfig().transport is False


def test_gaussian_fiber_envelope_gradient_exact():
    """Envelope-theorem Gaussian fiber matches finite differences without 3rd-order AD through z*."""
    t = ALL_TARGETS["eight_schools_centered"]()
    plan = discover_fibers(t.log_prob, t.theta_init, jax.random.PRNGKey(0))
    assert plan is not None and plan.gaussian
    red = FiberReduction(t.log_prob, plan, t.dim)
    assert red.cost_vg_warm == 8.0
    phi = jnp.array([[2.0, 0.5], [-1.0, 1.2]])
    aux = red.init_aux(2)
    lp, g, _, _ = red.value_and_grad(phi, aux, warm=False)
    h = 1e-6
    for i in range(2):
        for j in range(2):
            e = jnp.zeros((2, 2)).at[i, j].set(h)
            lp_p = red.value_and_grad(phi + e, aux, warm=False)[0][i]
            lp_m = red.value_and_grad(phi - e, aux, warm=False)[0][i]
            fd = float((lp_p - lp_m) / (2 * h))
            assert abs(float(g[i, j]) - fd) < 1e-6, (float(g[i, j]), fd)


def test_poisson_fiber_uses_differentiable_gh_and_matches_fd():
    """1-D non-Gaussian fibers automatically extract per-block log_local and run 15-node GH."""
    t = poisson_hier(n_gold=100)
    plan = discover_fibers(t.log_prob, t.theta_init, jax.random.PRNGKey(0))
    assert plan is not None and not plan.gaussian
    red = FiberReduction(t.log_prob, plan, t.dim)
    assert red.use_gh is True
    assert red.cost_vg_warm < 15.0  # down from 36.0
    phi = jnp.array([[0.8, -0.4]])
    lp, g, aux, _ = red.value_and_grad(phi, red.init_aux(1), warm=False)
    h = 1e-6
    for j in range(2):
        e = jnp.zeros((1, 2)).at[0, j].set(h)
        lp_p = red.value_and_grad(phi + e, aux, warm=True)[0][0]
        lp_m = red.value_and_grad(phi - e, aux, warm=True)[0][0]
        fd = float((lp_p - lp_m) / (2 * h))
        assert abs(float(g[0, j]) - fd) < 1e-5, (float(g[0, j]), fd)


def test_intra_logsumexp_scouting_recovers_narrow_mode_20d():
    """White-box intra-logsumexp scouting recovers the 3 % narrow mode in 20-D."""
    t = mixture_unbalanced_20d(n_gold=4000)
    r = run_rnc(t.log_prob, t.theta_init, jax.random.PRNGKey(0), RNCConfig())
    assert r.info["n_modes_scouted"] == 2
    lab = np.argmin(((r.samples[:, None] - t.mode_means[None]) ** 2).sum(-1), 1)
    frac = np.bincount(lab, minlength=2) / len(lab)
    tvd = float(0.5 * np.abs(frac - t.mode_weights).sum())
    assert tvd < 0.02, (frac, tvd)
    assert abs(r.log_z - t.log_z) < 0.15, r.log_z
