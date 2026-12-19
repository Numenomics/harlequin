"""White-Box Pauli-Compiled Posterior Engine (wbpce): compile -> scout -> factorize -> polish.

``run_wbpce(log_prob, theta0, key)`` returns a :class:`core.WBPCEResult`. Every cost
is counted in gradient equivalents of the original ``log_prob`` (see ``ir_compiler``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from auditor_router import gate, ksd_ratio, pareto_khat  # noqa: F401
from core import WBPCEResult
from fermi_stein import Meter, ScoutConfig, scout, value_and_grad_batch
from ir_compiler import compile_target, u_init
from simd_polish import PolishConfig, run_polish
from sobolev_tt import TTConfig, fit_born_tt


@dataclass
class WBPCEConfig:
    white_box: bool = True
    scout: ScoutConfig = field(default_factory=ScoutConfig)
    tt: TTConfig = field(default_factory=TTConfig)
    polish: PolishConfig = field(default_factory=PolishConfig)
    n_gate: int = 1024
    n_out: int = 2048  # i.i.d. draws returned at T1 (the gate draws are reused)
    # None: the sample-size threshold min(1 - 1/log10(S), 0.7) of Vehtari et al. (2024,
    # "Pareto smoothed importance sampling", JMLR), about 0.70 for S = 2048. Spec: 0.5.
    khat_max: float | None = None
    ksd_ratio_max: float = 5.0
    ksd_points: int = 256
    force_polish: bool = False
    skip_polish: bool = False

    @classmethod
    def spec(cls, **kw) -> "WBPCEConfig":
        """The settings exactly as written in issue #59, without the later extensions."""
        cfg = cls(khat_max=0.5, **kw)
        cfg.scout.lse_scout = False
        cfg.tt.basin_eps = 0.0
        cfg.tt.defensive_eps = 0.02
        cfg.polish.pool_only_max_dim = 0
        return cfg


def run_wbpce(log_prob, theta0, key, cfg: WBPCEConfig | None = None, lower=None, upper=None) -> WBPCEResult:
    cfg = cfg or WBPCEConfig()
    t_start = time.perf_counter()
    timings = {}
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    rng = np.random.default_rng(int(np.asarray(jax.random.key_data(k6)).ravel()[-1]))

    # Stage 1
    t0 = time.perf_counter()
    ct, rep = compile_target(log_prob, theta0, k1, lower=lower, upper=upper, white_box=cfg.white_box)
    meter = Meter(rep.eval_cost)
    meter.add(rep.probe_evals, "compile", unit=1)
    u0 = np.asarray(u_init(ct, theta0))
    timings["compile"] = time.perf_counter() - t0

    # Stage 2
    t0 = time.perf_counter()
    sd, sinfo = scout(ct.log_prob_u, u0, k2, meter, cfg.scout)
    timings["scout"] = time.perf_counter() - t0

    # Stage 3
    t0 = time.perf_counter()
    q, tinfo = fit_born_tt(ct.log_prob_u, sd, sinfo, k3, meter, cfg.tt)
    timings["tt"] = time.perf_counter() - t0

    # Gate
    t0 = time.perf_counter()
    vg = value_and_grad_batch(ct.log_prob_u)
    n_draw = max(cfg.n_gate, cfg.n_out)
    U = np.asarray(q.sample(k4, n_draw))
    lp, G = vg(U)
    meter.add(n_draw, "gate")
    lq = np.asarray(jax.vmap(q.log_q)(jnp.asarray(U)))
    logw = np.where(np.isfinite(lp), lp - lq, -np.inf)
    log_z = float(logsumexp(logw) - np.log(n_draw))
    khat_max = cfg.khat_max if cfg.khat_max is not None else min(1.0 - 1.0 / np.log10(n_draw), 0.7)
    passed, k_hat, ksd = gate(U, G, logw, np.asarray(sd.sigma_diag), rng, khat_max, cfg.ksd_ratio_max, cfg.ksd_points)
    timings["gate"] = time.perf_counter() - t0
    restore = jax.jit(jax.vmap(ct.sample_collapsed))

    info = {
        "d_total": ct.dim_total,
        "d_reduced": ct.dim_reduced,
        "collapsed": np.asarray(ct.collapsed_idx).tolist(),
        "funnels": rep.funnels,
        "n_factors": rep.n_factors,
        "chromatic_number": rep.chromatic_number,
        "eval_cost_per_call": rep.eval_cost,
        "scout": {k: v for k, v in sinfo.items() if k != "pool"},
        "tt": tinfo,
        "gate_khat": k_hat,
        "gate_khat_max": khat_max,
        "gate_ksd_ratio": ksd,
        "gate_ess": float(np.exp(2 * logsumexp(logw) - logsumexp(2 * logw))),
        "gate_draws_u": U,
        "gate_logw": logw,
        "gate_logq": lq,
    }

    if (passed and not cfg.force_polish) or cfg.skip_polish:
        theta = np.asarray(restore(jnp.asarray(U), jax.random.split(k5, n_draw)))
        lw = logw - logsumexp(logw)
        info["evals_by_stage"] = dict(meter.by_stage)
        info["timings"] = timings
        info["wall"] = time.perf_counter() - t_start
        return WBPCEResult(theta, lw, log_z, k_hat, ksd, "T1_COMPILED_IID" if passed else "T1_UNCERTIFIED", meter.n, None, info)

    # Stage 4: resample K chains from the importance draws and polish
    info["is_samples"] = np.asarray(restore(jnp.asarray(U), jax.random.split(k5, n_draw)))
    info["is_log_weights"] = logw - logsumexp(logw)
    info["is_evals"] = int(meter.n)
    t0 = time.perf_counter()
    K = cfg.polish.n_chains
    w = np.exp(logw - logsumexp(logw))
    pos = (rng.random() + np.arange(K)) / K
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), n_draw - 1)
    chains_u, pinfo = run_polish(ct.log_prob_u, q, sd, ct.color_groups, U[idx], k5, meter, cfg.polish, khat=k_hat)
    timings["polish"] = time.perf_counter() - t0
    Kc, T, d = chains_u.shape
    flat = chains_u.reshape(Kc * T, d)
    theta = np.asarray(restore(jnp.asarray(flat), jax.random.split(k6, Kc * T)))
    info["polish"] = pinfo
    info["evals_by_stage"] = dict(meter.by_stage)
    info["timings"] = timings
    info["wall"] = time.perf_counter() - t_start
    return WBPCEResult(
        theta,
        np.full(Kc * T, -np.log(Kc * T)),
        log_z,
        k_hat,
        ksd,
        "T0_SIMD_POLISHED",
        meter.n,
        theta.reshape(Kc, T, -1),
        info,
    )
