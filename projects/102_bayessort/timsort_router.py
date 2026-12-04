"""[MUTABLE] BayesSort adaptive escalation-cascade router.

Timsort-inspired 3-stage cascade driven purely by cheap diagnostic signatures
(``n_basins``/``grad_norm`` from a multi-start scout, Pareto ``k_hat`` and ESS
from importance sampling, and IMQ-KSD Stein audits):

* Stage 1 (fast early exit): single-basin targets that pass the IS audit
  (``k_hat`` bounded, healthy ESS, small KSD) return immediately.
* Stage 2 (surgical tail repair): single-basin targets with heavy-tail evidence
  (``k_hat >= 0.7``) get one defensive Student-t tail-repair proposal; if the
  repaired proposal audits clean, return without paying for Stage 3.
* Stage 3 (escalation): whatever survives goes to tempered SMC (multimodal
  scouts) or preconditioned geometric HMC (stiff/funnel/unrepaired targets),
  with the chain length scaled by the scout's diagonal curvature spread.

Each stage consumes its own single-use ``ExecToken`` at the stage boundary, so
no adaptive-bias information is carried across stages.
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

# Diagnostic acceptance thresholds (dimensionless / scale-free signatures only).
MAX_KHAT = 0.70          # Pareto-k tail diagnostic: below this IS variance is finite
MIN_ESS_FRAC = 0.03      # fraction of proposal draws that must carry weight
MAX_KSD = 3.0            # IMQ-KSD Stein discrepancy ceiling for a trusted proposal
SCOUT_STARTS = 24        # enough starts to resolve 8-mode mixtures
SCOUT_STEPS = 75

# Curvature-spread ladder: wider diagonal curvature mismatch needs a longer
# warmup + sampling phase for the preconditioned chains to traverse the target.
# The boundaries are orders of magnitude of the scout's diagonal curvature
# proxy, so the ladder is scale-free: well-conditioned targets get minimal
# chains, extreme anisotropy gets the full budget.
CURV_SPREAD_MID = 1.0e1
CURV_SPREAD_FULL = 2.0e2
CHEAP_HMC = {"n_warmup": 40, "n_samples": 56}
MID_HMC = {"n_warmup": 100, "n_samples": 120}
FULL_HMC = {"n_warmup": 200, "n_samples": 240}


def _hmc_budget(scout: dict[str, Any]) -> dict[str, int]:
    """Scale the HMC chain length with the scout's curvature spread (generic)."""
    inv_hess = np.asarray(scout["inv_hess_diag"], dtype=np.float64).ravel()
    lo = float(np.min(inv_hess))
    hi = float(np.max(inv_hess))
    spread = hi / lo if lo > 0.0 and np.isfinite(hi) else np.inf
    if spread > CURV_SPREAD_FULL:
        return dict(FULL_HMC)
    if spread > CURV_SPREAD_MID:
        return dict(MID_HMC)
    return dict(CHEAP_HMC)


def _audit_ok(pf: dict[str, Any], n_draws: int) -> bool:
    """Return True when a weighted proposal is trustworthy enough to early-exit."""
    k_hat = float(pf["k_hat"])
    ess_frac = float(pf["ess"]) / float(n_draws)
    if not np.isfinite(k_hat) or k_hat >= MAX_KHAT:
        return False
    if not np.isfinite(ess_frac) or ess_frac < MIN_ESS_FRAC:
        return False
    return True


def solve_bayessort(
    target: MeteredTarget,
    key: jax.Array,
    tokens: dict[str, ExecToken],
) -> dict[str, Any]:
    """Route ``target`` through the 3-stage BayesSort escalation cascade."""
    k1, k2, k3 = jax.random.split(key, 3)

    # --- Stage 1: fast mode & curvature scout + importance-sampling probe -----
    tokens["stage1"].consume()
    scout = prim_scout_lbfgs(target, k1, n_starts=SCOUT_STARTS, max_steps=SCOUT_STEPS)
    n_basins = int(scout["n_basins"])

    if n_basins == 1:
        n_is = 400
        pf = prim_pathfinder_is(target, k2, scout["modes"][0], scout["inv_hess_diag"], n_draws=n_is)
        ksd = float(prim_stein_audit(target, pf["draws"], pf["log_w"])["ksd"])

        # Stage 1 early exit: unimodal and the IS proposal audits clean.
        if _audit_ok(pf, n_is) and np.isfinite(ksd) and ksd <= MAX_KSD:
            return {
                "draws": np.asarray(pf["draws"], dtype=np.float64),
                "log_w": np.asarray(pf["log_w"], dtype=np.float64),
                "log_Z": float(pf["log_Z"]),
                "stage_used": 1,
            }

        # --- Stage 2: surgical tail repair for heavy-tailed targets ----------
        if np.isfinite(float(pf["k_hat"])) and float(pf["k_hat"]) >= MAX_KHAT:
            tokens["stage2"].consume()
            n_tr = 500
            tr = prim_tail_repair(target, k3, pf["mean"], pf["cov"], n_draws=n_tr)
            tr_ksd = float(prim_stein_audit(target, tr["draws"], tr["log_w"])["ksd"])
            if _audit_ok(tr, n_tr) and np.isfinite(tr_ksd) and tr_ksd <= MAX_KSD:
                return {
                    "draws": np.asarray(tr["draws"], dtype=np.float64),
                    "log_w": np.asarray(tr["log_w"], dtype=np.float64),
                    "log_Z": float(tr["log_Z"]),
                    "stage_used": 2,
                }

    # --- Stage 3: escalation (tempered SMC for multimodal, HMC otherwise) ----
    tokens["stage3"].consume()
    if n_basins > 1 and float(scout["grad_norm"]) < 1.2:
        # The scout already supplies mode-centred proposals, so one MH
        # rejuvenation step per tempering stage is sufficient.
        res = prim_global_smc(target, k3, init_modes=scout["modes"], n_mh_steps=1)
    else:
        res = prim_geom_hmc(
            target,
            k3,
            init_pos=scout["modes"][0],
            inv_hess_diag=scout["inv_hess_diag"],
            **_hmc_budget(scout),
        )

    return {
        "draws": np.asarray(res["draws"], dtype=np.float64),
        "log_w": np.asarray(res["log_w"], dtype=np.float64),
        "log_Z": float(res["log_Z"]),
        "stage_used": 3,
    }
