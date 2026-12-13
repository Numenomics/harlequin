"""TCE: Tempered Coupled Ensemble (project 120).

A single ensemble engine controlled by parallel width ``W`` and a continuous
temperature path ``lambda in [0, 1]``:

1. **Free width** - measure the batched gradient cost ``c(B)`` and pick
   ``W = argmax_B B / c(B)`` over the candidate set.
2. **Adaptive tempering warmup** - ``W`` particles start from a normalized
   reference ``q0`` and walk the geometric path
   ``pi_lambda(x) ∝ q0(x)^(1-lambda) p(x)^lambda``.  Each rung's increment is set
   by ESS bisection, followed by systematic resampling and HMC rejuvenation
   under a cross-fitted metric.
3. **StateGraph readout** - MBAR over every rung's particles gives
   ``log Z_lambda`` and pooled weights at ``lambda = 1``; a forward/reverse
   exponential-averaging residual per edge gives a chi-square diagnostic.
4. **T0 coupled tail** - lag-1 coupled chains (synchronous HMC composed with
   reflection-maximal MALA) give the Jacob-O'Leary-Atchade unbiased estimator
   and the Biswas-Jacob-Vanetti total-variation bound
   ``TV(law(X_t), pi) <= E[max(0, tau - 1 - t)]``.

Everything runs in float64 (``import shared`` enables it).  Target access goes
through a ``MeteredTarget`` with a single-particle ``value_and_grad``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

import shared  # noqa: F401  # enables jax_enable_x64

Array = jax.Array


@dataclass
class PathSpec:
    """Normalized reference ``q0`` of the geometric path."""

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
    ridge: float = 1e-4
    shrink: float = 0.5
    cross_fold: bool = True
    max_rungs: int = 400
    seed: int = 0


@dataclass
class TCEResult:
    log_z: np.ndarray  # MBAR log Z_lambda per rung, log Z_0 = 0
    log_z_smc: float  # product of SMC incremental weights (cross-check)
    weights: np.ndarray  # pooled MBAR weights of ``samples`` at lambda = 1
    samples: np.ndarray  # every rung's particles, stacked
    final_particles: np.ndarray
    ladder: np.ndarray
    ess: np.ndarray  # ESS after each reweighting, before resampling
    chi2: float
    chi2_dof: int
    acc_rate: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shrink_cov(x: np.ndarray, ridge: float, shrink: float) -> tuple[np.ndarray, np.ndarray]:
    d = x.shape[1]
    mu = np.mean(x, axis=0)
    cov = np.cov(x, rowvar=False).reshape(d, d)
    cov = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))
    cov = cov + ridge * max(np.trace(cov) / d, 1e-8) * np.eye(d)
    return mu, cov


def _metric(x: np.ndarray, cfg: TCEConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, cov = _shrink_cov(x, cfg.ridge, cfg.shrink)
    L = np.linalg.cholesky(cov)
    return mu, L, np.linalg.inv(L)


def _ess(log_w: np.ndarray) -> float:
    lw = log_w - logsumexp(log_w)
    return float(1.0 / np.sum(np.exp(2.0 * lw)))


def _systematic_resample(log_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(log_w)
    cs = np.cumsum(np.exp(log_w - logsumexp(log_w)))
    cs[-1] = 1.0
    return np.searchsorted(cs, (rng.random() + np.arange(n)) / n, side="left")


def _bisect_dlam(du: np.ndarray, ess_min: float, max_dlam: float) -> float:
    """Largest increment whose reweighting keeps ESS >= ess_min."""
    if _ess(-max_dlam * du) >= ess_min:
        return max_dlam
    lo, hi = 0.0, max_dlam
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _ess(-mid * du) >= ess_min else (lo, mid)
    return lo


# ---------------------------------------------------------------------------
# HMC rejuvenation (whitened coordinates, identity mass)
# ---------------------------------------------------------------------------


def _make_hmc_move(metered: Any, path: PathSpec, n_leapfrog: int) -> Callable:
    """Jitted, vmapped HMC move on pi_lambda over a batch of whitened particles."""

    def vag_path(x: Array, lam: Array) -> tuple[Array, Array]:
        lp, gp = metered.value_and_grad(x)
        return (1.0 - lam) * path.log_q0(x) + lam * lp, (1.0 - lam) * path.grad_log_q0(x) + lam * gp

    def single(z0: Array, key: Array, eps: Array, lam: Array, mean: Array, L: Array) -> tuple[Array, Array]:
        def ug(z: Array) -> tuple[Array, Array]:
            lp, g = vag_path(mean + L @ z, lam)
            return lp, L.T @ g

        kp, ka = jax.random.split(key)
        p0 = jax.random.normal(kp, z0.shape, dtype=jnp.float64)
        lp0, g = ug(z0)
        z, p = z0, p0 + 0.5 * eps * g
        for i in range(n_leapfrog):
            z = z + eps * p
            lp, g = ug(z)
            if i < n_leapfrog - 1:
                p = p + eps * g
        p = p + 0.5 * eps * g
        log_acc = (lp - 0.5 * jnp.sum(p**2)) - (lp0 - 0.5 * jnp.sum(p0**2))
        accept = jnp.log(jax.random.uniform(ka, dtype=jnp.float64)) < log_acc
        return jnp.where(accept, z, z0), accept

    return jax.jit(jax.vmap(single, in_axes=(0, 0, None, None, None, None)))


def _rejuvenate(
    move: Callable, x: np.ndarray, key: Array, eps: float, lam: float, metric: tuple, n_steps: int
) -> tuple[np.ndarray, float]:
    mu, L, Linv = metric
    z = jnp.asarray((x - mu) @ Linv.T)
    acc_total = 0.0
    for _ in range(n_steps):
        key, ks = jax.random.split(key)
        z, acc = move(z, jax.random.split(ks, x.shape[0]), eps, lam, jnp.asarray(mu), jnp.asarray(L))
        acc_total += float(jnp.mean(acc))
    return np.asarray(z) @ L.T + mu, acc_total / n_steps


# ---------------------------------------------------------------------------
# Width selection
# ---------------------------------------------------------------------------


def select_width(
    metered: Any, candidates: tuple[int, ...] = (8, 16, 32, 64, 128), repeats: int = 5, seed: int = 0
) -> tuple[int, list[dict[str, float]]]:
    """Measure batched gradient wall time ``c(B)`` and maximize ``B / c(B)``."""
    key = jax.random.PRNGKey(seed)
    fn = jax.jit(jax.vmap(metered.value_and_grad))
    rows: list[dict[str, float]] = []
    for b in candidates:
        key, kb = jax.random.split(key)
        pts = jax.random.normal(kb, (b, int(metered.dim)), dtype=jnp.float64)
        fn(pts)[0].block_until_ready()  # compile / warm up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(pts)[0].block_until_ready()
            times.append(time.perf_counter() - t0)
        c = float(np.min(times))
        rows.append({"width": float(b), "cost_sec": c, "per_sample_sec": c / b, "throughput": b / max(c, 1e-12)})
    best = max(rows, key=lambda r: r["throughput"])
    return int(best["width"]), rows


# ---------------------------------------------------------------------------
# MBAR readout
# ---------------------------------------------------------------------------


def mbar(u_nk: np.ndarray, counts: np.ndarray, n_iter: int = 10_000, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Self-consistent MBAR on reduced energies ``u_nk[n, k] = -log q_k(x_n)``.

    Solves ``Z_k = sum_n exp(-u_nk) / sum_j N_j exp(-u_nj) / Z_j`` with
    ``log Z_0 = 0`` (state 0 is the normalized reference).  Returns
    ``(log_z, log_denom)`` with ``log_denom[n] = log sum_j N_j exp(-u_nj) / Z_j``.
    """
    log_n = np.log(counts)
    log_z = np.zeros(u_nk.shape[1])
    for _ in range(n_iter):
        log_denom = logsumexp(log_n[None, :] - log_z[None, :] - u_nk, axis=1)
        new = logsumexp(-u_nk - log_denom[:, None], axis=0)
        new = new - new[0]
        done = np.max(np.abs(new - log_z)) < tol
        log_z = new
        if done:
            break
    return log_z, logsumexp(log_n[None, :] - log_z[None, :] - u_nk, axis=1)


def _edge_chi2(u_nk: np.ndarray, rung: np.ndarray) -> tuple[float, int]:
    """Sum over adjacent rungs of (forward EXP - reverse EXP)^2 / delta-method variance."""
    chi2, dof = 0.0, 0
    for k in range(u_nk.shape[1] - 1):
        d_u = u_nk[:, k + 1] - u_nk[:, k]
        a, b = -d_u[rung == k], d_u[rung == k + 1]  # log importance ratios
        if len(a) < 2 or len(b) < 2:
            continue
        fwd = logsumexp(a) - np.log(len(a))
        rev = -(logsumexp(b) - np.log(len(b)))
        ra, rb = np.exp(a - logsumexp(a)) * len(a), np.exp(b - logsumexp(b)) * len(b)
        var = np.var(ra, ddof=1) / len(a) + np.var(rb, ddof=1) / len(b)
        if var > 1e-12:
            chi2 += (fwd - rev) ** 2 / var
            dof += 1
    return float(chi2), max(dof, 1)


# ---------------------------------------------------------------------------
# Adaptive tempering SMC
# ---------------------------------------------------------------------------


def run_tempering(path: PathSpec, cfg: TCEConfig, metered: Any) -> TCEResult:
    """Run the tempered ensemble and return the MBAR readout.

    Every rung is resampled, so each rung's particles are an unweighted
    ensemble targeting ``pi_lambda`` (as MBAR assumes).
    """
    key = jax.random.PRNGKey(cfg.seed)
    key, k0 = jax.random.split(key)
    rng = np.random.default_rng(cfg.seed)
    x = np.asarray(path.sample_q0(k0, cfg.width), dtype=np.float64)
    w = x.shape[0]
    move = _make_hmc_move(metered, path, cfg.n_leapfrog)

    def energies(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xj = jnp.asarray(xx)
        return -np.asarray(jax.vmap(path.log_q0)(xj)), -np.asarray(jax.vmap(metered.log_prob)(xj))

    lam, eps, log_z_smc = 0.0, float(cfg.init_step), 0.0
    u_a, u_b = energies(x)
    samples, ua_all, ub_all, ladder, ess_all, acc_all = [x], [u_a], [u_b], [0.0], [], []

    while lam < 1.0 and len(ladder) <= cfg.max_rungs:
        du = u_b - u_a
        dlam = _bisect_dlam(du, cfg.ess_target * w, 1.0 - lam)
        lam = 1.0 if dlam >= 1.0 - lam else lam + dlam
        log_w = -dlam * du
        log_z_smc += float(logsumexp(log_w) - np.log(w))
        ess_all.append(_ess(log_w))
        x = x[_systematic_resample(log_w, rng)]

        if cfg.cross_fold and w >= 8:
            half = w // 2
            key, k_a, k_b = jax.random.split(key, 3)
            xa, acc_a = _rejuvenate(move, x[:half], k_a, eps, lam, _metric(x[half:], cfg), cfg.n_hmc_steps)
            xb, acc_b = _rejuvenate(move, x[half:], k_b, eps, lam, _metric(x[:half], cfg), cfg.n_hmc_steps)
            x, acc = np.concatenate([xa, xb], axis=0), 0.5 * (acc_a + acc_b)
        else:
            key, kk = jax.random.split(key)
            x, acc = _rejuvenate(move, x, kk, eps, lam, _metric(x, cfg), cfg.n_hmc_steps)
        acc_all.append(acc)
        eps = float(np.clip(eps * np.exp(0.3 * (acc - cfg.target_accept)), 0.01, 1.5))

        u_a, u_b = energies(x)
        samples.append(x)
        ua_all.append(u_a)
        ub_all.append(u_b)
        ladder.append(lam)

    lam_arr = np.asarray(ladder)
    u_a_cat, u_b_cat = np.concatenate(ua_all), np.concatenate(ub_all)
    rung = np.repeat(np.arange(len(lam_arr)), w)
    u_nk = (1.0 - lam_arr)[None, :] * u_a_cat[:, None] + lam_arr[None, :] * u_b_cat[:, None]
    log_z, log_denom = mbar(u_nk, np.full(len(lam_arr), float(w)))
    log_w1 = -u_nk[:, -1] - log_denom
    chi2, dof = _edge_chi2(u_nk, rung)

    return TCEResult(
        log_z=log_z,
        log_z_smc=log_z_smc,
        weights=np.exp(log_w1 - logsumexp(log_w1)),
        samples=np.concatenate(samples, axis=0),
        final_particles=samples[-1],
        ladder=lam_arr,
        ess=np.asarray(ess_all),
        chi2=chi2,
        chi2_dof=dof,
        acc_rate=float(np.mean(acc_all)),
    )


# ---------------------------------------------------------------------------
# T0 coupled tail: lag-1 coupling of synchronous HMC + reflection-maximal MALA
# ---------------------------------------------------------------------------


@dataclass
class CoupledConfig:
    max_steps: int = 200
    sigma: float = 0.45
    kappa: float = 1.5  # drift cap in units of sigma (whitened coordinates)
    hmc_eps: float = 0.3
    hmc_leapfrog: int = 5
    seed: int = 0


def _make_coupled_step(vag_pi: Callable, cfg: CoupledConfig) -> Callable:
    """One coupled transition ``(x, y) -> (x', y')``; each margin is the same pi-invariant kernel.

    The kernel is synchronous preconditioned HMC (shared momentum and uniform,
    contracts the gap) followed by MALA whose proposals are reflection-maximally
    coupled (the coupling atom makes the chains meet exactly).  Once ``x == y``
    the two chains stay equal.
    """
    sigma, kappa, eps, n_lf = cfg.sigma, cfg.kappa, cfg.hmc_eps, cfg.hmc_leapfrog

    def drift(g: Array, L: Array) -> Array:  # whitened-coordinate MALA drift, capped
        return jnp.clip(0.5 * sigma**2 * (L.T @ g), -kappa * sigma, kappa * sigma)

    def log_q(x_from: Array, x_to: Array, d_from: Array, Linv: Array) -> Array:
        z = (Linv @ (x_to - x_from) - d_from) / sigma
        return -0.5 * jnp.sum(z**2)

    def hmc(x: Array, p0: Array, log_u: Array, L: Array, Linv: Array) -> Array:
        lp0, g = vag_pi(x)
        z = Linv @ x
        p = p0 + 0.5 * eps * (L.T @ g)
        for i in range(n_lf):
            z = z + eps * p
            lp, g = vag_pi(L @ z)
            if i < n_lf - 1:
                p = p + eps * (L.T @ g)
        p = p + 0.5 * eps * (L.T @ g)
        log_acc = (lp - 0.5 * jnp.sum(p**2)) - (lp0 - 0.5 * jnp.sum(p0**2))
        return jnp.where(log_u < log_acc, L @ z, x)

    def single(x: Array, y: Array, key: Array, L: Array, Linv: Array) -> tuple[Array, Array]:
        kp, ka, k1, k2, k3 = jax.random.split(key, 5)
        p0 = jax.random.normal(kp, x.shape, dtype=jnp.float64)
        log_u = jnp.log(jax.random.uniform(ka, dtype=jnp.float64))
        x, y = hmc(x, p0, log_u, L, Linv), hmc(y, p0, log_u, L, Linv)

        lp_x, g_x = vag_pi(x)
        lp_y, g_y = vag_pi(y)
        d_x, d_y = drift(g_x, L), drift(g_y, L)
        u = jax.random.normal(k1, x.shape, dtype=jnp.float64)
        x_prop = x + L @ (d_x + sigma * u)
        beta = (Linv @ (x - y) + d_x - d_y) / sigma  # y's noise that lands on x_prop is u + beta
        coupled = jnp.log(jax.random.uniform(k2, dtype=jnp.float64)) < 0.5 * jnp.sum(u**2) - 0.5 * jnp.sum((u + beta) ** 2)
        e = beta / jnp.maximum(jnp.linalg.norm(beta), 1e-300)
        y_prop = jnp.where(coupled, x_prop, y + L @ (d_y + sigma * (u - 2.0 * jnp.dot(e, u) * e)))

        lp_xp, g_xp = vag_pi(x_prop)
        lp_yp, g_yp = vag_pi(y_prop)
        log_u = jnp.log(jax.random.uniform(k3, dtype=jnp.float64))
        acc_x = log_u < lp_xp + log_q(x_prop, x, drift(g_xp, L), Linv) - lp_x - log_q(x, x_prop, d_x, Linv)
        acc_y = log_u < lp_yp + log_q(y_prop, y, drift(g_yp, L), Linv) - lp_y - log_q(y, y_prop, d_y, Linv)
        return jnp.where(acc_x, x_prop, x), jnp.where(acc_y, y_prop, y)

    return jax.jit(jax.vmap(single, in_axes=(0, 0, 0, None, None)))


def coupled_tail(metered: Any, x0: np.ndarray, y0: np.ndarray, cfg: CoupledConfig) -> dict[str, Any]:
    """Run ``R`` lag-1 coupled chain pairs from ``X_0, Y_0 ~ pi_0``.

    ``X_1 ~ K(X_0, .)``, then ``(X_{t+1}, Y_t) ~ Kbar((X_t, Y_{t-1}), .)`` for
    ``t = 1..max_steps``.  The meeting time is ``tau = inf{t >= 1 : X_t = Y_{t-1}}``;
    a pair that has not met is marked ``tau = max_steps + 2``.
    Returns ``xs`` with ``X_0..X_{T+1}`` and ``ys`` with ``Y_0..Y_T``.
    """
    r = x0.shape[0]
    _, cov = _shrink_cov(np.concatenate([x0, y0], axis=0), 1e-4, 0.5)
    L = jnp.asarray(np.linalg.cholesky(cov))
    Linv = jnp.asarray(np.linalg.inv(np.asarray(L)))
    step = _make_coupled_step(metered.value_and_grad, cfg)

    k_first, k_scan = jax.random.split(jax.random.PRNGKey(cfg.seed))
    x1, _ = step(jnp.asarray(x0), jnp.asarray(x0), jax.random.split(k_first, r), L, Linv)  # marginal kernel
    keys = jax.random.split(k_scan, cfg.max_steps * r).reshape(cfg.max_steps, r, -1)

    def body(carry: tuple[Array, Array], key_row: Array) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        x_new, y_new = step(carry[0], carry[1], key_row, L, Linv)
        return (x_new, y_new), (x_new, y_new)

    _, (xs, ys) = jax.lax.scan(body, (x1, jnp.asarray(y0)), keys)
    xs = np.concatenate([np.asarray(x0)[None], np.asarray(x1)[None], np.asarray(xs)], axis=0)
    ys = np.concatenate([np.asarray(y0)[None], np.asarray(ys)], axis=0)

    met = np.all(xs[1:] == ys, axis=-1)  # met[t - 1]: X_t == Y_{t-1}
    tau = np.where(met.any(axis=0), np.argmax(met, axis=0) + 1, cfg.max_steps + 2)
    return {"xs": xs, "ys": ys, "tau": tau}


def t0_estimates(tail: dict[str, Any], h_fn: Callable[[np.ndarray], np.ndarray], k: int, m: int) -> np.ndarray:
    """Time-averaged unbiased estimator (Jacob, O'Leary & Atchade 2020), lag 1.

    ``H_{k:m} = mean_{l=k..m} h(X_l)
              + sum_{l=k+1}^{tau-1} min(1, (l-k)/(m-k+1)) (h(X_l) - h(Y_{l-1}))``.
    ``h_fn`` maps an ``(R, d)`` batch to ``(R,)``.  Pairs that never met get an
    incomplete (biased) estimate; the caller must check ``tail["tau"]``.
    """
    xs, ys, tau = tail["xs"], tail["ys"], tail["tau"]
    hx = np.stack([h_fn(x) for x in xs])  # (T+2, R)
    hy = np.stack([h_fn(y) for y in ys])  # (T+1, R)
    est = np.mean(hx[k : m + 1], axis=0)
    for l in range(k + 1, len(hy) + 1):
        active = tau > l
        if not np.any(active):
            break
        est = est + np.where(active, min(1.0, (l - k) / (m - k + 1)) * (hx[l] - hy[l - 1]), 0.0)
    return est
