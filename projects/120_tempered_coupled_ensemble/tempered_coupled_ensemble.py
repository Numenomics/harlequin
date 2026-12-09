"""TCE: Tempered Coupled Ensemble (project 120).

A single ensemble engine controlled by parallel width ``W`` and a continuous
temperature path ``lambda in [0, 1]``:

1. **Free width / kernel law** - measure the batched gradient cost ``c(B)`` and
   pick ``W = argmax_B B / c(B)`` under the candidate set.
2. **Adaptive tempering warmup** - ``W`` particles start from a normalized
   reference ``q0`` and walk the geometric path
   ``pi_lambda(x) ∝ q0(x)^(1-lambda) p(x)^lambda`` with an ESS-controlled ladder,
   cross-fitted metric adaptation, and HMC rejuvenation.
3. **StateGraph readout** - MBAR over every rung's particles gives
   ``log Z_lambda``, the pooled ``T2`` weights and mode masses, plus a
   forward/reverse cycle-residual chi-square diagnostic.
4. **T0 coupled tail** - pairs of chains run a maximally reflection-coupled
   MALA kernel with a shared Metropolis uniform; the Glynn-Rhee / Jacob-O'Leary-
   Atchade estimator is finite-sample unbiased and the meeting time yields a
   total-variation bound ``TV(law(X_t), pi) <= P(tau > t)``.

The module is written for float64 (``import shared`` enables it) and all target
access goes through a ``MeteredTarget``-compatible object with a single-particle
``value_and_grad``.  The ensemble is vectorized with ``jax.vmap`` and the coupled
tail with ``jax.vmap`` + ``jax.lax.scan``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import shared  # noqa: F401  # enables jax_enable_x64

Array = jax.Array

assert jax.config.jax_enable_x64, "TCE requires jax_enable_x64=True (import shared first)."


# ---------------------------------------------------------------------------
# Reference / path description
# ---------------------------------------------------------------------------


@dataclass
class PathSpec:
    """Normalized reference ``q0`` plus helpers for the geometric path."""

    log_q0: Callable[[Array], Array]
    grad_log_q0: Callable[[Array], Array]
    sample_q0: Callable[[Array, int], Array]


@dataclass
class TCEConfig:
    width: int = 128
    ess_target: float = 0.5
    n_hmc_steps: int = 3
    n_leapfrog: int = 8
    target_accept: float = 0.7
    init_step: float = 0.25
    metric_every: int = 1
    ridge: float = 1e-4
    shrink: float = 0.5
    cross_fold: bool = True
    max_rungs: int = 400
    seed: int = 0


@dataclass
class TCEResult:
    log_z_mbar: np.ndarray
    log_z_smc: float
    mbar_weights: np.ndarray
    final_particles: np.ndarray
    ladder: np.ndarray
    ess: np.ndarray
    chi2: float
    chi2_dof: int
    mode_masses: np.ndarray
    mean: np.ndarray
    acc_rate: float
    step_size: float
    n_target_evals: int
    samples: np.ndarray
    u_a: np.ndarray
    u_b: np.ndarray
    sample_rung: np.ndarray
    extras: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small linear-algebra helpers
# ---------------------------------------------------------------------------


def _shrink_cov(x: np.ndarray, ridge: float, shrink: float) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    mu = np.mean(x, axis=0)
    xc = x - mu
    cov = (xc.T @ xc) / max(n - 1, 1)
    diag = np.diag(np.diag(cov))
    cov = (1.0 - shrink) * cov + shrink * diag
    scale = np.trace(cov) / max(d, 1)
    cov = cov + ridge * max(scale, 1e-8) * np.eye(d)
    return mu, cov


def _chol_with_jitter(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = cov.shape[0]
    jitter = 0.0
    for _ in range(8):
        try:
            L = np.linalg.cholesky(cov + jitter * np.eye(d))
            return L, np.linalg.inv(L)
        except np.linalg.LinAlgError:
            jitter = max(10.0 * jitter, 1e-8)
    L = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-8, None)))
    return L, np.linalg.inv(L)


def _metric(x: np.ndarray, cfg: TCEConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, cov = _shrink_cov(x, cfg.ridge, cfg.shrink)
    L, Linv = _chol_with_jitter(cov)
    return mu, L, Linv


def _ess_from_log_weights(log_w: np.ndarray) -> float:
    lw = np.asarray(log_w, dtype=np.float64)
    lw = lw - logsumexp(lw)
    return float(1.0 / np.sum(np.exp(2.0 * lw)))


def _systematic_resample(log_w: np.ndarray, key: np.random.Generator) -> np.ndarray:
    w = np.exp(log_w - logsumexp(log_w))
    n = len(w)
    positions = (key.random() + np.arange(n)) / n
    cs = np.cumsum(w)
    cs[-1] = 1.0
    return np.searchsorted(cs, positions, side="left").clip(0, n - 1)


# ---------------------------------------------------------------------------
# HMC rejuvenation (whitened coordinates, identity mass)
# ---------------------------------------------------------------------------


def _make_vag_path(metered: Any, path: PathSpec) -> Callable[[Array, Array], tuple[Array, Array]]:
    def vag_path(x: Array, lam: Array) -> tuple[Array, Array]:
        lp, gp = metered.value_and_grad(x)
        lq = path.log_q0(x)
        gq = path.grad_log_q0(x)
        return (1.0 - lam) * lq + lam * lp, (1.0 - lam) * gq + lam * gp

    return vag_path


def _make_hmc_move(vag_path: Callable, n_leapfrog: int) -> Callable:
    """Return a jitted, vmapped HMC move over a batch of whitened particles."""

    def single(z0: Array, key: Array, eps: Array, lam: Array, mean: Array, L: Array) -> tuple[Array, Array]:
        def ug(z: Array) -> tuple[Array, Array]:
            lp, g = vag_path(mean + L @ z, lam)
            return lp, L.T @ g

        kp, ka = jax.random.split(key)
        p0 = jax.random.normal(kp, z0.shape, dtype=jnp.float64)
        lp0, g = ug(z0)
        z = z0
        p = p0 + 0.5 * eps * g
        for i in range(n_leapfrog):
            z = z + eps * p
            lp, g = ug(z)
            if i < n_leapfrog - 1:
                p = p + eps * g
        p = p + 0.5 * eps * g
        h0 = -lp0 + 0.5 * jnp.sum(p0**2)
        h1 = -lp + 0.5 * jnp.sum(p**2)
        log_acc = jnp.minimum(0.0, h0 - h1)
        log_u = jnp.log(jax.random.uniform(ka, dtype=jnp.float64))
        accept = log_u < log_acc
        return jnp.where(accept, z, z0), accept

    move = jax.jit(jax.vmap(single, in_axes=(0, 0, None, None, None, None)))
    return move


def _rejuvenate(
    move: Callable,
    x: np.ndarray,
    key: Array,
    eps: float,
    lam: float,
    mu: np.ndarray,
    L: np.ndarray,
    Linv: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, float, Array]:
    z = (x - mu) @ Linv.T
    z_j = jnp.asarray(z)
    acc_total = 0.0
    for _ in range(n_steps):
        key, ks = jax.random.split(key)
        keys = jax.random.split(ks, x.shape[0])
        z_j, acc = move(z_j, keys, jnp.asarray(eps), jnp.asarray(lam), jnp.asarray(mu), jnp.asarray(L))
        acc_total += float(jnp.mean(acc))
    out = np.asarray(z_j) @ L.T + mu
    return out, acc_total / max(n_steps, 1), key


# ---------------------------------------------------------------------------
# Width selection
# ---------------------------------------------------------------------------


def select_width(
    metered: Any,
    candidates: tuple[int, ...] = (8, 16, 32, 64, 128),
    repeats: int = 5,
    seed: int = 0,
) -> tuple[int, list[dict[str, float]]]:
    """Measure batched gradient wall time ``c(B)`` and maximize ``B / c(B)``."""
    d = int(metered.dim)
    key = jax.random.PRNGKey(seed)
    rows: list[dict[str, float]] = []
    for b in candidates:
        key, kb = jax.random.split(key)
        pts = jax.random.normal(kb, (b, d), dtype=jnp.float64)
        fn = jax.jit(jax.vmap(metered.value_and_grad))
        fn(pts)[0].block_until_ready()  # compile / warmup
        times = []
        for _ in range(repeats):
            t0 = __import__("time").perf_counter()
            out = fn(pts)[0]
            out.block_until_ready()
            times.append(__import__("time").perf_counter() - t0)
        c = float(np.min(times))
        rows.append({"width": float(b), "cost_sec": c, "per_sample_sec": c / b, "throughput": b / max(c, 1e-12)})
    best = max(rows, key=lambda r: r["throughput"])
    return int(best["width"]), rows


# ---------------------------------------------------------------------------
# Adaptive tempering SMC
# ---------------------------------------------------------------------------


def _bisect_dlam(log_w: np.ndarray, du: np.ndarray, ess_target: float, max_dlam: float) -> float:
    if max_dlam <= 0.0:
        return 0.0
    if _ess_from_log_weights(log_w - max_dlam * du) >= ess_target * len(log_w):
        return max_dlam
    lo, hi = 0.0, float(max_dlam)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _ess_from_log_weights(log_w - mid * du) >= ess_target * len(log_w):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_tempering(
    path: PathSpec,
    cfg: TCEConfig,
    metered: Any,
    ladder: np.ndarray | None = None,
) -> TCEResult:
    """Run the tempered ensemble and return the MBAR readout."""
    key = jax.random.PRNGKey(cfg.seed)
    key, k0 = jax.random.split(key)
    x = np.asarray(path.sample_q0(k0, cfg.width), dtype=np.float64)
    w = x.shape[0]
    d = x.shape[1]
    vag_path = _make_vag_path(metered, path)
    move = _make_hmc_move(vag_path, cfg.n_leapfrog)

    def energies(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lq = np.asarray(jax.vmap(path.log_q0)(jnp.asarray(xx)), dtype=np.float64)
        lp = np.asarray(jax.vmap(metered.log_prob)(jnp.asarray(xx)), dtype=np.float64)
        return -lq, -lp  # (u_A, u_B)

    lam = 0.0
    log_w = np.full(w, -np.log(w), dtype=np.float64)
    eps = float(cfg.init_step)
    mu, L, Linv = _metric(x, cfg)

    samples: list[np.ndarray] = []
    u_a_list: list[np.ndarray] = []
    u_b_list: list[np.ndarray] = []
    rung_list: list[int] = []
    ladder_list: list[float] = [0.0]
    ess_list: list[float] = [float(w)]
    acc_list: list[float] = []
    log_z_smc = 0.0

    u_a, u_b = energies(x)
    samples.append(x.copy())
    u_a_list.append(u_a)
    u_b_list.append(u_b)
    rung_list.append(np.full(w, 0, dtype=np.int64))

    rung_idx = 0
    while lam < 1.0 - 1e-12 and rung_idx < cfg.max_rungs:
        rung_idx += 1
        du = u_b - u_a
        if ladder is not None and rung_idx < len(ladder):
            lam_new = float(ladder[rung_idx])
        elif ladder is not None:
            lam_new = 1.0
        else:
            dlam = _bisect_dlam(log_w, du, cfg.ess_target, 1.0 - lam)
            lam_new = min(1.0, lam + dlam)
        dlam = lam_new - lam
        log_w = log_w - dlam * du
        inc = float(logsumexp(log_w))
        log_z_smc += inc
        log_w = log_w - inc
        ess = _ess_from_log_weights(log_w)
        ess_list.append(ess)

        if ess < max(0.6 * w, 1.0):
            idx = _systematic_resample(log_w, np.random.default_rng(cfg.seed * 100_003 + rung_idx))
            x = x[idx]
            log_w = np.full(w, -np.log(w), dtype=np.float64)

        lam = lam_new
        if cfg.metric_every and (rung_idx % cfg.metric_every == 0):
            mu, L, Linv = _metric(x, cfg)
        if cfg.cross_fold and w >= 8:
            half = w // 2
            mu_a, L_a, Linv_a = _metric(x[:half], cfg)
            mu_b, L_b, Linv_b = _metric(x[half:], cfg)
            key, k_a, k_b = jax.random.split(key, 3)
            xa, acc_a, _ = _rejuvenate(move, x[:half], k_a, eps, lam, mu_b, L_b, Linv_b, cfg.n_hmc_steps)
            xb, acc_b, _ = _rejuvenate(move, x[half:], k_b, eps, lam, mu_a, L_a, Linv_a, cfg.n_hmc_steps)
            x = np.concatenate([xa, xb], axis=0)
            acc = 0.5 * (acc_a + acc_b)
        else:
            key, kk = jax.random.split(key)
            x, acc, _ = _rejuvenate(move, x, kk, eps, lam, mu, L, Linv, cfg.n_hmc_steps)
        acc_list.append(acc)
        eps = float(np.clip(eps * np.exp(0.3 * (acc - cfg.target_accept)), 0.01, 1.5))

        u_a, u_b = energies(x)
        samples.append(x.copy())
        u_a_list.append(u_a)
        u_b_list.append(u_b)
        rung_list.append(np.full(w, rung_idx, dtype=np.int64))
        ladder_list.append(lam)

    # ------------------------------------------------------------------
    # MBAR readout over all rung samples
    # ------------------------------------------------------------------
    u_a_all = np.concatenate(u_a_list)
    u_b_all = np.concatenate(u_b_list)
    rung_all = np.concatenate(rung_list)
    x_all = np.concatenate(samples, axis=0)
    lam_arr = np.asarray(ladder_list, dtype=np.float64)
    n_rungs = len(lam_arr)
    counts = np.bincount(rung_all, minlength=n_rungs).astype(np.float64)

    # u_nk[n, k] = (1-lam_k) u_A[n] + lam_k u_B[n]
    u_nk = (1.0 - lam_arr)[None, :] * u_a_all[:, None] + lam_arr[None, :] * u_b_all[:, None]

    f = np.zeros(n_rungs, dtype=np.float64)
    log_counts = np.log(np.maximum(counts, 1.0))
    for _ in range(4000):
        log_denom = logsumexp(log_counts[None, :] + f[None, :] - u_nk, axis=1)
        f_new = logsumexp(-u_nk - log_denom[:, None], axis=0)
        f_new = f_new - f_new[0]
        if np.max(np.abs(f_new - f)) < 1e-11:
            f = f_new
            break
        f = 0.5 * f + 0.5 * f_new
    log_z_mbar = f  # anchored at Z_0 = 1

    log_denom = logsumexp(log_counts[None, :] + f[None, :] - u_nk, axis=1)
    log_unnorm = -u_nk[:, -1] - log_denom
    log_z1 = logsumexp(log_unnorm)
    mbar_w = np.exp(log_unnorm - log_z1)

    # cycle-residual chi-square: forward vs reverse exponential averaging
    chi2 = 0.0
    dof = 0
    for k in range(n_rungs - 1):
        mask_k = rung_all == k
        mask_k1 = rung_all == k + 1
        if not np.any(mask_k) or not np.any(mask_k1):
            continue
        d_u = u_nk[:, k + 1] - u_nk[:, k]
        a = np.exp(-d_u[mask_k])
        b = np.exp(d_u[mask_k1])
        df = float(np.log(np.mean(a)))
        dr = float(-np.log(np.mean(b)))
        var_f = float(np.var(a, ddof=1) / (len(a) * max(np.mean(a) ** 2, 1e-30))) if len(a) > 1 else 0.0
        var_r = float(np.var(b, ddof=1) / (len(b) * max(np.mean(b) ** 2, 1e-30))) if len(b) > 1 else 0.0
        denom = var_f + var_r
        if denom > 1e-12:
            chi2 += (df - dr) ** 2 / denom
            dof += 1

    # mode masses are filled in by the harness through the pooled weights
    mean = np.sum(mbar_w[:, None] * x_all, axis=0)

    return TCEResult(
        log_z_mbar=log_z_mbar,
        log_z_smc=float(log_z_smc),
        mbar_weights=mbar_w,
        final_particles=samples[-1],
        ladder=lam_arr,
        ess=np.asarray(ess_list),
        chi2=float(chi2),
        chi2_dof=int(max(dof, 1)),
        mode_masses=np.zeros(0),
        mean=mean,
        acc_rate=float(np.mean(acc_list)) if acc_list else 0.0,
        step_size=eps,
        n_target_evals=int(getattr(metered, "total_calls", 0)),
        samples=x_all,
        u_a=u_a_all,
        u_b=u_b_all,
        sample_rung=rung_all,
    )


# ---------------------------------------------------------------------------
# T0 coupled tail: maximally reflection-coupled MALA
# ---------------------------------------------------------------------------


@dataclass
class CoupledConfig:
    n_replicates: int = 48
    max_steps: int = 500
    sigma: float = 0.35
    kappa: float = 1.5
    seed: int = 0
    burn_in: int = 0
    p_hmc: float = 0.5
    hmc_eps: float = 0.3
    hmc_leapfrog: int = 5


def _drift(g: Array, sigma: Array, kappa: float) -> Array:
    d = 0.5 * sigma**2 * g
    cap = kappa * sigma
    return jnp.clip(d, -cap, cap)


def _log_q_mala(x_from: Array, x_to: Array, d_from: Array, sigma: Array, L: Array, Linv: Array) -> Array:
    z = (Linv @ (x_to - x_from) - d_from) / sigma
    return -0.5 * jnp.sum(z**2)


def _make_coupled_step(vag_pi: Callable, kappa: float, hmc_eps: float, hmc_leapfrog: int) -> Callable:
    def mala_pair(
        x: Array, y: Array, key: Array, sigma: Array, L: Array, Linv: Array, lp_x: Array, g_x: Array,
        lp_y: Array, g_y: Array,
    ) -> tuple[Array, Array, Array]:
        k1, k2, k3 = jax.random.split(key, 3)
        d_x = _drift(g_x, sigma, kappa)
        d_y = _drift(g_y, sigma, kappa)
        beta = (Linv @ (x - y) + (d_x - d_y)) / sigma
        beta_norm = jnp.linalg.norm(beta)

        u = jax.random.normal(k1, x.shape, dtype=jnp.float64)
        x_prop = x + L @ (d_x + sigma * u)

        log_ratio = -0.5 * jnp.sum((u + beta) ** 2) + 0.5 * jnp.sum(u**2)
        coupled_prop = jnp.log(jax.random.uniform(k2, dtype=jnp.float64)) < log_ratio
        e = beta / jnp.maximum(beta_norm, 1e-12)
        u_ref = u - 2.0 * jnp.dot(e, u) * e
        y_prop_ref = y + L @ (d_y + sigma * u_ref)
        y_prop = jnp.where(coupled_prop, x_prop, y_prop_ref)

        lp_xp, g_xp = vag_pi(x_prop)
        d_xp = _drift(g_xp, sigma, kappa)
        lp_yp, g_yp = vag_pi(y_prop)
        d_yp = _drift(g_yp, sigma, kappa)

        log_u = jnp.log(jax.random.uniform(k3, dtype=jnp.float64))
        log_acc_x = lp_xp + _log_q_mala(x_prop, x, d_xp, sigma, L, Linv) - lp_x - _log_q_mala(
            x, x_prop, d_x, sigma, L, Linv
        )
        log_acc_y = lp_yp + _log_q_mala(y_prop, y, d_yp, sigma, L, Linv) - lp_y - _log_q_mala(
            y, y_prop, d_y, sigma, L, Linv
        )
        acc_x = log_u < log_acc_x
        acc_y = log_u < log_acc_y
        return jnp.where(acc_x, x_prop, x), jnp.where(acc_y, y_prop, y), jnp.all(x == y)

    def hmc_pair(
        x: Array, y: Array, key: Array, L: Array, Linv: Array, lp_x: Array, g_x: Array, lp_y: Array,
        g_y: Array,
    ) -> tuple[Array, Array, Array]:
        """Synchronously coupled preconditioned HMC: shared momentum and MH uniform."""
        kp, ka = jax.random.split(key)
        p0 = jax.random.normal(kp, x.shape, dtype=jnp.float64)
        zx = Linv @ x
        zy = Linv @ y
        gzx = L.T @ g_x
        gzy = L.T @ g_y
        px = p0 + 0.5 * hmc_eps * gzx
        py = p0 + 0.5 * hmc_eps * gzy
        zx_n, zy_n = zx, zy
        lpzx = lp_x
        lpzy = lp_y
        for i in range(hmc_leapfrog):
            zx_n = zx_n + hmc_eps * px
            zy_n = zy_n + hmc_eps * py
            lx, gx = vag_pi(L @ zx_n)
            ly, gy = vag_pi(L @ zy_n)
            lpzx, lpzy = lx, ly
            gzx = L.T @ gx
            gzy = L.T @ gy
            if i < hmc_leapfrog - 1:
                px = px + hmc_eps * gzx
                py = py + hmc_eps * gzy
        px = px + 0.5 * hmc_eps * gzx
        py = py + 0.5 * hmc_eps * gzy
        h0x = -lp_x + 0.5 * jnp.sum(p0**2)
        h1x = -lpzx + 0.5 * jnp.sum(px**2)
        h0y = -lp_y + 0.5 * jnp.sum(p0**2)
        h1y = -lpzy + 0.5 * jnp.sum(py**2)
        log_u = jnp.log(jax.random.uniform(ka, dtype=jnp.float64))
        acc_x = log_u < jnp.minimum(0.0, h0x - h1x)
        acc_y = log_u < jnp.minimum(0.0, h0y - h1y)
        x_new = jnp.where(acc_x, L @ zx_n, x)
        y_new = jnp.where(acc_y, L @ zy_n, y)
        return x_new, y_new, jnp.all(x_new == y_new)

    def single(
        x: Array, y: Array, key: Array, sigma: Array, L: Array, Linv: Array
    ) -> tuple[Array, Array, Array]:
        lp_x, g_x = vag_pi(x)
        lp_y, g_y = vag_pi(y)
        k_hmc, k_mala = jax.random.split(key)
        x1, y1, _ = hmc_pair(x, y, k_hmc, L, Linv, lp_x, g_x, lp_y, g_y)
        lp1, g1 = vag_pi(x1)
        lp2, g2 = vag_pi(y1)
        return mala_pair(x1, y1, k_mala, sigma, L, Linv, lp1, g1, lp2, g2)

    return jax.jit(jax.vmap(single, in_axes=(0, 0, 0, None, None, None)))



def coupled_tail(
    metered: Any,
    x0: np.ndarray,
    y0: np.ndarray,
    cfg: CoupledConfig,
) -> dict[str, Any]:
    """Run ``R`` coupled MALA chains and return trajectories and meeting times."""
    r, d = x0.shape
    mu, cov = _shrink_cov(np.concatenate([x0, y0], axis=0), 1e-4, 0.5)
    L, Linv = _chol_with_jitter(cov)
    vag_pi = metered.value_and_grad
    step = _make_coupled_step(vag_pi, cfg.kappa, cfg.hmc_eps, cfg.hmc_leapfrog)

    key = jax.random.PRNGKey(cfg.seed)
    keys = jax.random.split(key, cfg.max_steps * r).reshape(cfg.max_steps, r, 2)

    def body(carry: tuple[Array, Array], key_row: Array) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        x, y = carry
        x_new, y_new, met = step(x, y, key_row, jnp.asarray(cfg.sigma), jnp.asarray(L), jnp.asarray(Linv))
        return (x_new, y_new), (x_new, y_new, met)

    (x_end, y_end), (xs, ys, met) = jax.lax.scan(
        body, (jnp.asarray(x0), jnp.asarray(y0)), keys
    )
    xs = np.asarray(xs)  # (T, R, d): X_t after t steps
    ys = np.asarray(ys)
    met = np.asarray(met)  # (T, R)

    tau = np.full(r, cfg.max_steps + 1, dtype=np.int64)
    for t in range(cfg.max_steps):
        newly = met[t] & (tau == cfg.max_steps + 1)
        tau[newly] = t + 1
    return {
        "xs": np.concatenate([np.asarray(x0)[None], xs], axis=0),
        "ys": np.concatenate([np.asarray(y0)[None], ys], axis=0),
        "tau": tau,
        "met_fraction": met.mean(axis=1),
        "L": L,
        "sigma": cfg.sigma,
        "x_end": np.asarray(x_end),
    }


def t0_estimates(
    tail: dict[str, Any],
    h_fn: Callable[[np.ndarray], np.ndarray],
    k: int = 5,
    m: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Glynn-Rhee estimator from lag-1 coupled trajectories.

    ``est_r = mean_{t=k..m} H(X_t)
       + sum_{s=k+1}^{tau_r-1} min(1, (s-k)/(m-k+1)) (H(X_s) - H(Y_{s-1}))``.

    ``h_fn`` receives a ``(R, d)`` batch and must return ``(R,)``.
    Returns ``(estimates, taus)``; a replicate that never met is marked with
    ``tau = max_steps + 1`` and excluded by the caller.
    """
    xs, ys, tau = tail["xs"], tail["ys"], tail["tau"]
    t_max, r, d = xs.shape
    hx = np.array([h_fn(xs[t]) for t in range(t_max)])  # (T, R)
    hy = np.array([h_fn(ys[t]) for t in range(t_max)])
    denom = float(m - k + 1)
    est = np.mean(hx[k : m + 1], axis=0)
    for s in range(k + 1, t_max):
        active = tau > s
        if not np.any(active):
            break
        weight = min(1.0, (s - k) / denom)
        est[active] += weight * (hx[s][active] - hy[s - 1][active])
    return est, tau
