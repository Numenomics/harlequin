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

Before either early exit is allowed, two cheap *independent soundness audits*
guard against false confidence: a dispersed multiscale basin audit (short
ascents from local and far-tail shells, with a stricter merge rule than the
greedy scout) and an outer-shell log-density envelope audit against the
IS-weighted Gaussian.  A target that fails either is escalated to tempered SMC
rather than being reported from a local Laplace proposal; this removes the
Gen-2 hidden-minor-mode / rotated-skew false-confidence failure modes.

Each stage consumes its own single-use ``ExecToken`` at the stage boundary, so
no adaptive-bias information is carried across stages.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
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

# --- Independent basin audit (Gen-2 false-confidence hardening) -------------
# A single-basin scout verdict is not sufficient evidence for a Stage-1/2 early
# exit: the greedy scout merges distinct stationary points that are separated by
# less than a ~4-nat barrier, and its absolute gradient-norm filter can discard a
# narrow secondary mode.  Before trusting an early exit we therefore run a cheap
# *independent* multiscale ascent from dispersed starts (local -> far tail) and
# refuse the exit if it exposes a competing near-stationary basin or an outright
# denser peak.  Suspicious targets are escalated to tempered SMC, which is far
# more robust to missed mass / skew than a warm-started local HMC chain.
AUDIT_STARTS = 8
AUDIT_STEPS = 25
AUDIT_LR = 0.20
AUDIT_SCALES = (1.0, 2.5, 6.0, 14.0)  # radial start shells, in local-sd units
AUDIT_LP_MARGIN = 5.0   # competitor within this many nats of the scout's mode
AUDIT_DIST_MIN = 1.5    # ... and at least this far away (RMS local-sd units)
AUDIT_GRAD_MAX = 1.5    # ... and near-stationary (whitened gradient norm)
AUDIT_PEAK_MARGIN = 0.3  # or outright denser than the scout's chosen mode

# Outer-shell log-density envelope audit: probe along random whitened directions
# at AUDIT_TAIL_RADIUS (in units of the IS-weighted empirical sd) and compare the
# observed log density with the Gaussian envelope anchored at the weighted mean.
# Heavy tails, skew and unmodelled secondary mass all show up as a large positive
# excess; a well-specified Gaussian/Laplace target stays near zero.
AUDIT_TAIL_RADIUS = 6.0
AUDIT_TAIL_DIRS = 10
AUDIT_TAIL_EXCESS = 6.0  # nats above the Gaussian envelope that count as a miss
SUSPECT_PARTICLES = 128  # cheaper SMC for audit-flagged (usually low-dim) targets
SUSPECT_DIM_SPLIT = 6    # above this dimension double the particle count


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


def _dispersed_basin_audit(
    target: MeteredTarget,
    key: jax.Array,
    mode: np.ndarray,
    inv_hess_diag: np.ndarray,
) -> dict[str, Any]:
    """Independent multiscale basin audit around the scout's best mode.

    Runs short Adam ascents from ``AUDIT_STARTS`` dispersed starts spread over
    ``AUDIT_SCALES`` radial shells (in units of the scout's local diagonal
    scale).  A converged local mode can only be trusted for an early exit if no
    dispersed start reaches a *different* near-stationary basin that is almost as
    dense as the reported mode (or denser than it).  This catches hidden narrow
    minor modes that the greedy 24-start scout merged into the main basin, as
    well as heavy-tailed/skewed targets whose far shells do not relax back to
    the mode.
    """
    dim = target.dim
    scales = np.asarray(AUDIT_SCALES, dtype=np.float64)
    per = max(1, AUDIT_STARTS // len(scales))
    shell = np.repeat(scales, per)[:AUDIT_STARTS]
    if len(shell) < AUDIT_STARTS:  # keep the start count fixed
        shell = np.resize(shell, AUDIT_STARTS)

    loc = np.asarray(mode, dtype=np.float64).ravel()
    sd = np.sqrt(np.clip(np.asarray(inv_hess_diag, dtype=np.float64).ravel(), 1e-3, 100.0))

    k_dir, k_jit = jax.random.split(key)
    u = np.array(jax.random.normal(k_dir, (AUDIT_STARTS, dim), dtype=jnp.float64))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    jitter = np.asarray(jax.random.uniform(k_jit, (AUDIT_STARTS,), minval=0.85, maxval=1.18,
                                           dtype=jnp.float64))
    x0 = loc[None, :] + u * (shell * jitter)[:, None] * sd[None, :]

    def _run(starts: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _step(carry: tuple[jax.Array, jax.Array, jax.Array], t: jax.Array):
            x, m, v = carry
            grads = jax.vmap(target.grad_log_prob)(x)
            g_norm = jnp.linalg.norm(grads, axis=-1, keepdims=True)
            g = jnp.where(g_norm > 50.0, grads * (50.0 / (g_norm + 1e-12)), grads)
            b1, b2, eps = 0.9, 0.99, 1e-8
            m_new = b1 * m + (1.0 - b1) * g
            v_new = b2 * v + (1.0 - b2) * (g**2)
            m_hat = m_new / (1.0 - b1 ** (t + 1.0))
            v_hat = v_new / (1.0 - b2 ** (t + 1.0))
            lr_t = AUDIT_LR * 0.5 * (1.0 + jnp.cos(jnp.pi * t / float(AUDIT_STEPS)))
            return (x + lr_t * m_hat / (jnp.sqrt(v_hat) + eps), m_new, v_new), None

        (x_fin, _, _), _ = jax.lax.scan(
            _step,
            (starts, jnp.zeros_like(starts), jnp.zeros_like(starts)),
            jnp.arange(AUDIT_STEPS, dtype=jnp.float64),
        )
        lps, grads = jax.vmap(target.value_and_grad)(x_fin)
        return x_fin, lps, grads

    x_fin, lps, grads = jax.jit(_run)(jnp.asarray(x0))
    x_fin = np.asarray(x_fin, dtype=np.float64)
    lps = np.asarray(lps, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64).reshape(AUDIT_STARTS, dim)

    lp_mode = float(target.log_prob(jnp.asarray(loc)))
    if not np.isfinite(lp_mode):
        return {"suspect": False, "n_extra": 0, "n_denser": 0}

    finite = np.isfinite(lps) & np.all(np.isfinite(x_fin), axis=1)
    if not np.any(finite):
        return {"suspect": True, "n_extra": AUDIT_STARTS, "n_denser": 0}

    dist = np.sqrt(np.mean(((x_fin - loc[None, :]) / sd[None, :]) ** 2, axis=1))
    wgrad = np.linalg.norm(grads * sd[None, :], axis=1)
    competing = finite & (lps > lp_mode - AUDIT_LP_MARGIN) & (dist > AUDIT_DIST_MIN) \
        & (wgrad < AUDIT_GRAD_MAX)
    denser = finite & (lps > lp_mode + AUDIT_PEAK_MARGIN)
    n_extra = int(np.sum(competing))
    n_denser = int(np.sum(denser))
    return {"suspect": bool(n_extra > 0 or n_denser > 0),
            "n_extra": n_extra, "n_denser": n_denser}


def _tail_envelope_audit(
    target: MeteredTarget,
    key: jax.Array,
    mean: np.ndarray,
    cov: np.ndarray,
) -> dict[str, Any]:
    """Outer-shell log-density audit against the empirical Gaussian envelope.

    Samples ``AUDIT_TAIL_DIRS`` whitened directions at ``AUDIT_TAIL_RADIUS``
    standard deviations from the IS-weighted mean and compares the target log
    density with the Gaussian prediction ``lp(mean) - r^2 / 2``.  A large positive
    excess means there is non-Gaussian mass (heavy tail / skew / a second lobe)
    that a diagonal Laplace early exit cannot represent.
    """
    dim = target.dim
    loc = np.asarray(mean, dtype=np.float64).ravel()
    sd = np.sqrt(np.clip(np.asarray(cov, dtype=np.float64).ravel(), 1e-4, 200.0))

    u = np.array(jax.random.normal(key, (AUDIT_TAIL_DIRS, dim), dtype=jnp.float64))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    pts = loc[None, :] + (AUDIT_TAIL_RADIUS * u) * sd[None, :]
    # Only a few points: eager evaluation avoids a per-target JIT compile.
    lps = np.asarray([float(target.log_prob(jnp.asarray(p))) for p in pts], dtype=np.float64)
    lp_mean = float(target.log_prob(jnp.asarray(loc)))
    if not np.isfinite(lp_mean):
        return {"suspect": True, "excess": float("inf")}
    gauss = lp_mean - 0.5 * AUDIT_TAIL_RADIUS**2
    finite = np.isfinite(lps)
    excess = float(np.max(lps[finite] - gauss)) if np.any(finite) else float("inf")
    return {"suspect": bool(excess > AUDIT_TAIL_EXCESS), "excess": excess}


def solve_bayessort(
    target: MeteredTarget,
    key: jax.Array,
    tokens: dict[str, ExecToken],
) -> dict[str, Any]:
    """Route ``target`` through the 3-stage BayesSort escalation cascade.

    Strict ``plan_key`` vs ``exec_key`` separation: all scouting, diagnostic IS
    probes, and soundness audits consume keys split from ``plan_key``.  Once the
    routing decision is finalized, the single terminal estimator consumes the
    disjoint ``exec_key`` (and ``tokens['exec']`` when provided) on the frozen
    proposal or preconditioner, so returned draws are never conditioned on the
    early-exit decision.
    """
    plan_key, exec_key = jax.random.split(key, 2)
    k_scout, k_pf_plan, k_tr_plan, k_audit_tail, k_audit_basin = jax.random.split(plan_key, 5)

    def _consume_exec() -> None:
        if "exec" in tokens:
            tokens["exec"].consume()

    # --- Stage 1: fast mode & curvature scout + importance-sampling probe -----
    tokens["stage1"].consume()
    scout = prim_scout_lbfgs(target, k_scout, n_starts=SCOUT_STARTS, max_steps=SCOUT_STEPS)
    n_basins = int(scout["n_basins"])
    suspect = False
    audit_done = False

    def _audit_suspect(mean: np.ndarray, cov: np.ndarray) -> bool:
        """Lazily run (and memoise) the independent soundness audits."""
        nonlocal suspect, audit_done
        if not audit_done:
            # The cheap outer-shell check runs first: if it already exposes
            # non-Gaussian mass there is no need to pay for the ascent audit.
            tail = _tail_envelope_audit(target, k_audit_tail, mean, cov)
            if tail["suspect"]:
                suspect = True
            else:
                basin = _dispersed_basin_audit(
                    target, k_audit_basin, scout["modes"][0], scout["inv_hess_diag"]
                )
                suspect = bool(basin["suspect"])
            audit_done = True
        return suspect

    if n_basins == 1:
        n_plan_is = 300
        n_exec_is = 400
        pf = prim_pathfinder_is(
            target, k_pf_plan, scout["modes"][0], scout["inv_hess_diag"], n_draws=n_plan_is
        )
        ksd = float(prim_stein_audit(target, pf["draws"], pf["log_w"])["ksd"])

        # Stage 1 early exit: unimodal, the IS proposal audits clean, *and* an
        # independent dispersed-start audit confirms no missed basin.  Draw a
        # fresh terminal IS batch with ``exec_key`` from the frozen proposal.
        if _audit_ok(pf, n_plan_is) and np.isfinite(ksd) and ksd <= MAX_KSD:
            if not _audit_suspect(pf["mean"], pf["cov"]):
                _consume_exec()
                pf_exec = prim_pathfinder_is(
                    target, exec_key, scout["modes"][0], scout["inv_hess_diag"], n_draws=n_exec_is
                )
                return {
                    "draws": np.asarray(pf_exec["draws"], dtype=np.float64),
                    "log_w": np.asarray(pf_exec["log_w"], dtype=np.float64),
                    "log_Z": float(pf_exec["log_Z"]),
                    "stage_used": 1,
                }

        # --- Stage 2: surgical tail repair for heavy-tailed targets ----------
        if np.isfinite(float(pf["k_hat"])) and float(pf["k_hat"]) >= MAX_KHAT:
            tokens["stage2"].consume()
            n_plan_tr = 300
            n_exec_tr = 500
            tr = prim_tail_repair(target, k_tr_plan, pf["mean"], pf["cov"], n_draws=n_plan_tr)
            tr_ksd = float(prim_stein_audit(target, tr["draws"], tr["log_w"])["ksd"])
            if _audit_ok(tr, n_plan_tr) and np.isfinite(tr_ksd) and tr_ksd <= MAX_KSD:
                if not _audit_suspect(pf["mean"], pf["cov"]):
                    _consume_exec()
                    tr_exec = prim_tail_repair(
                        target, exec_key, pf["mean"], pf["cov"], n_draws=n_exec_tr
                    )
                    return {
                        "draws": np.asarray(tr_exec["draws"], dtype=np.float64),
                        "log_w": np.asarray(tr_exec["log_w"], dtype=np.float64),
                        "log_Z": float(tr_exec["log_Z"]),
                        "stage_used": 2,
                    }

    # --- Stage 3: escalation (tempered SMC for multimodal, HMC otherwise) ----
    tokens["stage3"].consume()
    _consume_exec()
    if n_basins > 1 and float(scout["grad_norm"]) < 1.2:
        # The scout already supplies mode-centred proposals, so one MH
        # rejuvenation step per tempering stage is sufficient.
        res = prim_global_smc(target, exec_key, init_modes=scout["modes"], n_mh_steps=1)
    elif suspect:
        # The local scout may have locked onto a narrow spurious peak or missed
        # heavy tails: tempered SMC with a broad prior component is the safe
        # escalation.  Low-dim traps get a cheap particle count (they dominate
        # the fuzz budget); higher dimensions keep a safer resolution.
        n_particles = SUSPECT_PARTICLES * (1 if target.dim <= SUSPECT_DIM_SPLIT else 2)
        res = prim_global_smc(
            target,
            exec_key,
            init_modes=scout["modes"],
            n_mh_steps=1,
            n_particles=n_particles,
        )
    else:
        res = prim_geom_hmc(
            target,
            exec_key,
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
