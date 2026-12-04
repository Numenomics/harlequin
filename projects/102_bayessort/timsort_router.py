"""[MUTABLE] BayesSort adaptive escalation-cascade router.

Baseline: Conservative Stage-3 router that scouts basins in Stage 1 and
always escalates to Stage 3 (preconditioned HMC for unimodal/stiff targets,
tempered SMC for multimodal-looking targets) so 100% of accuracy gates pass
while leaving large room to slash portfolio cost via Stage 1/2 early exits.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from primitives import (  # noqa: F401
    prim_geom_hmc,
    prim_global_smc,
    prim_pathfinder_is,
    prim_scout_lbfgs,
    prim_stein_audit,
    prim_tail_repair,
)
from shared.gates import ExecToken, MeteredTarget


def solve_bayessort(
    target: MeteredTarget,
    key: jax.Array,
    tokens: dict[str, ExecToken],
) -> dict[str, Any]:
    """Route ``target`` through the 3-stage BayesSort escalation cascade."""
    k1, k3 = jax.random.split(key)

    # Stage 1: Fast mode & curvature scout (single-use stage1 token)
    tokens["stage1"].consume()
    scout = prim_scout_lbfgs(target, k1, n_starts=24, max_steps=75)

    # Conservative baseline: always escalate to Stage 3
    tokens["stage3"].consume()
    if scout["n_basins"] > 1 and scout["grad_norm"] < 1.2:
        res = prim_global_smc(target, k3, init_modes=scout["modes"])
        stage_used = 3
    else:
        res = prim_geom_hmc(
            target,
            k3,
            init_pos=scout["modes"][0],
            inv_hess_diag=scout["inv_hess_diag"],
        )
        stage_used = 3

    return {
        "draws": np.asarray(res["draws"], dtype=np.float64),
        "log_w": np.asarray(res["log_w"], dtype=np.float64),
        "log_Z": float(res["log_Z"]),
        "stage_used": stage_used,
    }
