"""Radon-Nikodym Measure Compiler (rnc): one weighted ensemble, exact Delta log w per operator.

    run_rnc(log_prob, theta_init, key, cfg) -> RNCResult

The state is (Phi, log w, log Z, aux) on the reduced coordinates phi. Each operator returns
an exact log-weight increment:

* ``ImplicitFiberPullback`` (fiber.py, Shift A): replaces theta by phi when the Hessian
  graph has conditionally independent latent blocks. ``lift`` emits the block-factorised
  debiasing weight and draws z | phi.
* ``SylvesterSteinPoissonStep`` (transport.py, Shift B): moves beta -> beta + dbeta on the
  geometric path from the defensive-mixture reference pi_0 (reference.py). Its weight is
  log pi_{beta'}(f(x)) - log pi_beta(x) + log|det J_f(x)|, which is exact for any fitted
  field because f is a certified global diffeomorphism.
* ``FisherSPDWhiten`` + ``WarmMAMSPolish`` (transport.py, mams.py, Shift C): Fisher
  geometric-mean preconditioning and pi_beta-invariant MAMS moves (Delta log w = 0) after
  each resampling; LAPS warm-up only when the swarm arrives degenerate at beta = 1.

log Z accumulates the exact (unbiased in Z) per-step normaliser ratios.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from fiber import DenseReduction, FiberReduction, discover_fibers
from reference import Reference, scout_modes
from mams import Tempered, laps_warmup, mams_sweep
from transport import fisher_metric, systematic, transport_step

jax.config.update("jax_enable_x64", True)


@dataclass
class RNCConfig:
    n_particles: int | None = None  # default: 256 for reduced dim <= 4, else 512
    s0: float = 5.0  # broad component of pi_0: N(theta_init, s0^2 I) on phi
    scout: bool = True  # add Laplace components at scouted modes to pi_0
    n_scout: int = 32
    ref_mode_mass: float = 0.5
    fiber: bool = True
    transport: bool = False  # Shift B off by default (falsified empirically; see README)
    cess_target: float = 0.5  # conditional ESS of the *untransported* reweighting per slice
    resample_ess: float = 0.5
    rank: int = 8
    n_landmarks: int = 48
    ridge: float = 1e-3
    contraction: float = 0.8
    max_disp: float = 1.0  # transport trust region, Fisher-metric units per step
    reaction: bool = True  # per-basin Feynman-Kac reaction constants in the Liouville fit
    mams_traj_slice: int = 2
    mams_traj_final: int = 8  # draws kept = n_particles * mams_traj_final
    acc_target: float = 0.9
    laps_ess_trigger: float = 0.1
    max_slices: int = 200
    on_slice: object = None  # optional callback(X, logw, beta) for diagnostics


@dataclass
class RNCResult:
    samples: np.ndarray  # (S, D) equally weighted draws (after lifting)
    log_weights: np.ndarray  # (S,) normalised debiasing weights (zero when the lift is exact)
    log_z: float
    n_evals: float  # gradient equivalents of the original log_prob
    wall: float
    chains: np.ndarray  # (K, T, D) final MAMS window
    info: dict = field(default_factory=dict)


def _cess(logw, inc):
    a = logw + inc
    return float(np.exp(2 * logsumexp(a) - logsumexp(logw) - logsumexp(logw + 2 * inc)))


def _choose_dbeta(logw, dl, room, target):
    if _cess(logw, room * dl) >= target:
        return room
    lo, hi = 0.0, room
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _cess(logw, mid * dl) >= target else (lo, mid)
    return max(lo, 1e-12)


def run_rnc(log_prob, theta_init, key, cfg: RNCConfig | None = None) -> RNCResult:
    cfg = cfg or RNCConfig()
    t0 = time.time()
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    theta_init = np.asarray(theta_init, float)
    D = theta_init.size
    cost = 0.0
    info: dict = {"slices": []}

    # ---- Shift A: structure discovery and pullback
    plan = discover_fibers(log_prob, theta_init, key) if cfg.fiber else None
    if plan is not None:
        cost += plan.discovery_cost
        red = FiberReduction(log_prob, plan, D)
        m0 = theta_init[plan.glob]
        info.update(fiber_glob=plan.glob.tolist(), n_blocks=len(plan.blocks), gaussian_fiber=plan.gaussian)
    else:
        red = DenseReduction(log_prob, D)
        m0 = theta_init
        info.update(fiber_glob=None)
    d = red.dim
    K = cfg.n_particles or (256 if d <= 4 else 512)
    info["reduced_dim"] = d

    ref = Reference(m0, cfg.s0)

    def vg(X, aux, warm=True):
        nonlocal cost
        lt, gt, aux, c = red.value_and_grad(jnp.asarray(X), aux, warm=warm)
        cost += c
        lt, gt = np.asarray(lt), np.asarray(gt)
        bad = ~np.isfinite(lt) | ~np.all(np.isfinite(gt), 1)
        return np.where(bad, -np.inf, lt), np.where(bad[:, None], 0.0, gt), aux

    X = ref.sample(K, rng)
    lt, gt, aux = vg(X, red.init_aux(K), warm=False)
    if cfg.scout:
        # ---- mode scout: Laplace components of the reference keep narrow basins alive
        n_sc = min(cfg.n_scout, K)

        def _add_cost(c):
            nonlocal cost
            cost += c

        modes, covs = scout_modes(
            lambda Z, A: vg(Z, A),
            X[:n_sc],
            aux[:n_sc],
            log_prob=log_prob if plan is None else None,
            on_cost=_add_cost,
        )
        info["n_modes_scouted"] = len(modes)
        if modes:
            ref = Reference(m0, cfg.s0, modes, covs, a=cfg.ref_mode_mass)
            X = ref.sample(K, rng)
            lt, gt, aux = vg(X, red.init_aux(K), warm=False)
    logw = np.where(np.isfinite(lt), 0.0, -np.inf)
    logw -= logsumexp(logw)
    log_z, beta, eps = 0.0, 0.0, 0.5 * np.sqrt(max(d, 4))

    def metric(X, lt, gt, beta, w):
        S = (1 - beta) * ref(X)[1] + beta * gt
        return fisher_metric(X, S, w), S

    while beta < 1.0 and len(info["slices"]) < cfg.max_slices:
        lp0, g0 = ref(X)
        dl = np.where(np.isfinite(lt), lt - lp0, -np.inf)
        dbeta = _choose_dbeta(logw, np.where(np.isfinite(dl), dl, -1e300), 1.0 - beta, cfg.cess_target)
        nb = 1.0 if beta + dbeta >= 1.0 - 1e-12 else beta + dbeta
        w = np.exp(logw)
        sl = {"beta": nb}
        if cfg.transport:
            ok = w > 0
            M, S = metric(X[ok], lt[ok], gt[ok], beta, w[ok] / w[ok].sum())
            Sfull = (1 - beta) * g0 + beta * gt
            Y, logdet, tinfo = transport_step(
                np.where(ok[:, None], X, X[ok][0]), np.where(ok[:, None], Sfull, 0.0), np.where(ok, dl, 0.0),
                w, M, nb - beta, rng, r=cfg.rank, P=cfg.n_landmarks, ridge=cfg.ridge, contraction=cfg.contraction, max_disp=cfg.max_disp, reaction=cfg.reaction,
            )
            lt_y, gt_y, aux_y = vg(Y, aux)
            lp0_y, _ = ref(Y)
            inc = (nb * lt_y + (1 - nb) * lp0_y) - (beta * lt + (1 - beta) * lp0) + logdet
            inc = np.where(np.isfinite(inc) & ok, inc, -np.inf)
            sl.update(tinfo, naive_cess=_cess(logw, (nb - beta) * np.where(np.isfinite(dl), dl, -1e300)))
            X, lt, gt, aux = Y, lt_y, gt_y, aux_y
        else:
            inc = (nb - beta) * dl
        new = logw + inc
        log_z += float(logsumexp(new))
        logw = new - logsumexp(new)
        beta = nb
        ess = float(1.0 / np.sum(np.exp(2 * logw)))
        sl["ess"] = ess / K
        if cfg.on_slice is not None:
            cfg.on_slice(X, logw, beta)
        if ess < cfg.resample_ess * K or beta >= 1.0:
            idx = systematic(np.exp(logw), K, rng)
            X, lt, gt, aux = X[idx], lt[idx], gt[idx], aux[jnp.asarray(idx)]
            logw = np.full(K, -np.log(K))
            M, _ = metric(X, lt, gt, beta, np.full(K, 1.0 / K))
            C = np.linalg.cholesky(np.linalg.inv(M))
            tp = Tempered(red, beta, ref, X.mean(0), C)
            if beta >= 1.0 and ess < cfg.laps_ess_trigger * K:
                X, lt, gt, aux, eps, n_laps = laps_warmup(X, lt, gt, aux, tp, eps, rng)
                sl["laps_steps"] = n_laps
            if beta < 1.0:
                X, lt, gt, aux, eps, acc, _ = mams_sweep(X, lt, gt, aux, tp, eps, cfg.mams_traj_slice, rng, acc_target=cfg.acc_target)
                sl.update(mams_acc=acc, eps=eps)
            cost += tp.cost
        info["slices"].append(sl)

    # ---- final MAMS window at beta = 1 (exactly invariant: Delta log w = 0)
    M, _ = metric(X, lt, gt, 1.0, np.full(K, 1.0 / K))
    C = np.linalg.cholesky(np.linalg.inv(M))
    tp = Tempered(red, 1.0, ref, X.mean(0), C)
    X, lt, gt, aux, eps, acc, _ = mams_sweep(X, lt, gt, aux, tp, eps, 2, rng, acc_target=cfg.acc_target)  # re-tune
    draws, auxs = [], []
    for _ in range(cfg.mams_traj_final):
        X, lt, gt, aux, eps, acc_f, _ = mams_sweep(X, lt, gt, aux, tp, eps, 1, rng, acc_target=cfg.acc_target, adapt=False)
        draws.append(X.copy())
        auxs.append(aux)
    cost += tp.cost
    info.update(final_acc=acc_f, final_eps=eps)

    # ---- lift phi -> theta with the block debiasing weights
    Phi = np.concatenate(draws)
    Aux = jnp.concatenate(auxs)
    theta, dlogw, c = red.lift(jnp.asarray(Phi), Aux, jax.random.fold_in(key, 7))
    cost += c
    theta, dlogw = np.asarray(theta), np.asarray(dlogw)
    log_z += float(logsumexp(dlogw) - np.log(len(dlogw)))
    lw = dlogw - logsumexp(dlogw)
    info["debias_ess"] = float(1.0 / np.sum(np.exp(2 * lw)) / len(lw))
    T = cfg.mams_traj_final
    chains = theta.reshape(T, K, D).transpose(1, 0, 2)
    if np.any(dlogw != 0.0):
        samples = theta[systematic(np.exp(lw), len(lw), rng)]
    else:
        samples = theta
    return RNCResult(samples, lw, log_z, cost, time.time() - t0, chains, info)
