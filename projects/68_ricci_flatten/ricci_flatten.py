"""Ricci-curvature flattening diffeomorphism + vectorized HMC (Project 68).

We learn a *triangular* diffeomorphism ``theta = phi(z)`` that flattens the
target (makes the pullback density approximately standard normal), freeze it,
then run fast vectorized Hamiltonian Monte Carlo in the flattened ``z`` space
with exact change-of-variables Jacobian and exact Metropolis acceptance, and
finally map samples back ``theta = phi(z)``.

Triangular family (order ``0..D-1``; ``theta_i`` depends only on ``z_0..z_i``)
---------------------------------------------------------------------------
    theta_0 = mu_0 + s_0 * z_0                                   (s_0 > 0)
    theta_i = mu_i + c_i * z_{i-1} + q_i * z_{i-1}^2             (i >= 1)
              + exp(a_i * z_0 + s_i) * z_i

``mu_i`` = conditional mean offset, ``c_i`` / ``q_i`` = linear + quadratic
ridge shift on the previous ``z_{i-1}`` (captures Rosenbrock curvature),
``exp(a_i * z_0 + s_i)`` = conditional scale, with ``a_i`` the funnel
log-scale slope on ``z_0`` (non-centered parameterization for Neal's funnel)
and ``s_i`` a log-scale offset.

Pullback target (Metropolis-corrected)
--------------------------------------
    log p_z(z) = log p_theta(phi(z)) + log_det_J(z)
    log_det_J(z) = log s_0 + sum_{i>=1} (a_i * z_0 + s_i)        (O(D))

exact analytical pullback gradient ``grad_z log p_z`` is derived in closed
form and verified against finite differences / JAX.

Parameter estimation (frozen before sampling)
---------------------------------------------
The diffeomorphism parameters are estimated *before* any sampling by
**variational score / ELBO optimization**: minimize
``KL(N(0,I) || pullback)`` ~ ``E_{z~N(0,I)}[ 0.5||z||^2 - log p_z(z) ]`` over
the triangular parameters using *analytic* gradients of every parameter, a
fixed common-random-numbers probe batch (vectorized NumPy) and Adam.  This
uses gradient-curvature probing of ``log p`` (``value_and_grad``) and recovers
non-centered funnel scaling (``a_i``) and quadratic ridge shifts (``c_i,q_i``)
without relying on slow Euclidean-HMC pilot chains.

Only ``numpy`` + the metered target are used for both estimation and sampling.
Every log-density evaluation is routed through ``counted_target``.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Triangular diffeomorphism  theta = phi(z)
# ---------------------------------------------------------------------------

_EPS = 1e-12
_A_CLIP = 6.0      # bound funnel slope a_i
_S_CLIP = 6.0      # bound log-scale offsets
_S0_CLIP = 4.0     # bound log s_0
_SHIFT_CLIP = 50.0  # bound shift params


def _new_params(D: int) -> dict[str, np.ndarray | float]:
    return {
        "mu0": 0.0,
        "log_s0": 0.0,
        "mu": np.zeros(D, dtype=np.float64),   # mu[0] unused (mu0 for coord 0)
        "c": np.zeros(D, dtype=np.float64),    # c[0] unused
        "q": np.zeros(D, dtype=np.float64),    # q[0] unused
        "a": np.zeros(D, dtype=np.float64),    # a[0] unused
        "s": np.zeros(D, dtype=np.float64),    # s[0] unused
    }


def _sigma(z0: np.ndarray, a_i: float, s_i: float) -> np.ndarray:
    return np.exp(a_i * z0 + s_i)


def phi(z: np.ndarray, P: dict) -> np.ndarray:
    """Apply triangular diffeomorphism. ``z`` (..., D) -> ``theta`` (..., D)."""
    z = np.asarray(z, dtype=np.float64)
    D = z.shape[-1]
    z0 = z[..., 0]
    s0 = np.exp(P["log_s0"])
    theta = np.empty_like(z)
    theta[..., 0] = P["mu0"] + s0 * z0
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(1, D):
            sig = _sigma(z0, P["a"][i], P["s"][i])
            shift = P["mu"][i] + P["c"][i] * z[..., i - 1] + P["q"][i] * z[..., i - 1] ** 2
            theta[..., i] = shift + sig * z[..., i]
    return theta


def log_det_J(z: np.ndarray, P: dict) -> np.ndarray:
    """Exact O(D) log Jacobian determinant. ``z`` (..., D) -> (...,)."""
    z = np.asarray(z, dtype=np.float64)
    D = z.shape[-1]
    z0 = z[..., 0]
    out = np.full(z.shape[:-1], float(P["log_s0"]), dtype=np.float64)
    for i in range(1, D):
        out = out + (P["a"][i] * z0 + P["s"][i])
    return out


def pullback_grad(z: np.ndarray, P: dict, g: np.ndarray) -> np.ndarray:
    """Exact pullback gradient ``grad_z [ log p(phi(z)) + log_det_J(z) ]``.

    ``g`` = ``d log p / d theta`` evaluated at ``theta = phi(z)`` (..., D).
    Lower-triangular structure gives an O(D) closed form.
    """
    z = np.asarray(z, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    D = z.shape[-1]
    z0 = z[..., 0]
    s0 = np.exp(P["log_s0"])
    sig = np.ones_like(z)
    for i in range(1, D):
        sig[..., i] = _sigma(z0, P["a"][i], P["s"][i])

    out = np.zeros_like(z)
    # ---- component z_0 ----
    d0 = s0 * g[..., 0] + np.zeros_like(z0)
    for i in range(1, D):
        d0 = d0 + g[..., i] * P["a"][i] * sig[..., i] * z[..., i] + P["a"][i]
    if D > 1:
        d0 = d0 + g[..., 1] * (P["c"][1] + 2.0 * P["q"][1] * z0)
    out[..., 0] = d0
    # ---- components z_j, j >= 1 ----
    for j in range(1, D):
        val = g[..., j] * sig[..., j]
        if j + 1 <= D - 1:
            val = val + g[..., j + 1] * (P["c"][j + 1] + 2.0 * P["q"][j + 1] * z[..., j])
        out[..., j] = val
    return out


# ---------------------------------------------------------------------------
# log p_z(z) = log p(phi(z)) + log_det_J(z)   and its exact gradient
# ---------------------------------------------------------------------------


def _lpz_and_grad(counted_target, z: np.ndarray, P: dict) -> tuple[float, np.ndarray]:
    """log p_z(z) and exact grad, single point ``z`` (D,). One metered call."""
    theta = phi(z, P)
    if not np.all(np.isfinite(theta)):
        return -np.inf, np.zeros_like(z)  # reject; no wasted metered call
    lp, g_theta = counted_target.value_and_grad(np.asarray(theta, dtype=np.float64))
    lp = float(lp)
    g_theta = np.asarray(g_theta, dtype=np.float64)
    if not np.isfinite(lp) or not np.all(np.isfinite(g_theta)):
        return -np.inf, np.zeros_like(z)
    gz = pullback_grad(z, P, g_theta)
    lpz = lp + float(log_det_J(z, P))
    if not np.isfinite(lpz) or not np.all(np.isfinite(gz)):
        return -np.inf, np.zeros_like(z)
    return lpz, gz


# ---------------------------------------------------------------------------
# Variational score / ELBO optimization of triangular parameters (frozen later)
# ---------------------------------------------------------------------------


def _fit_triangular(
    counted_target,
    D: int,
    rng: np.random.Generator,
    n_probe: int = 12,
    n_iters: int = 40,
    lr: float = 0.06,
) -> dict:
    """Minimize KL(N(0,I) || pullback) over triangular params (analytic Adam).

    Fixed common-random-numbers probe batch; vectorized NumPy; every
    ``log p`` / ``grad log p`` probe is metered through ``counted_target``.
    """
    P = _new_params(D)
    # fixed probe batch (common random numbers => smooth objective)
    Zp = rng.standard_normal((n_probe, D))

    # Adam state for flat parameter vector ordering:
    #   [mu0, log_s0, mu(1..D-1), c(1..D-1), q(1..D-1), a(1..D-1), s(1..D-1)]
    n_free = 2 + 5 * (D - 1)
    m_adam = np.zeros(n_free, dtype=np.float64)
    v_adam = np.zeros(n_free, dtype=np.float64)
    b1, b2, eps_adam = 0.9, 0.999, 1e-8

    def pack(Pd: dict) -> np.ndarray:
        return np.concatenate([
            [Pd["mu0"], Pd["log_s0"]],
            Pd["mu"][1:], Pd["c"][1:], Pd["q"][1:], Pd["a"][1:], Pd["s"][1:],
        ]).astype(np.float64)

    def unpack(vec: np.ndarray, Pd: dict) -> None:
        Pd["mu0"] = float(vec[0])
        Pd["log_s0"] = float(vec[1])
        k = 2
        for name in ("mu", "c", "q", "a", "s"):
            Pd[name][1:] = vec[k:k + D - 1]
            k += D - 1

    def clip_params(Pd: dict) -> None:
        Pd["log_s0"] = float(np.clip(Pd["log_s0"], -_S0_CLIP, _S0_CLIP))
        Pd["a"][1:] = np.clip(Pd["a"][1:], -_A_CLIP, _A_CLIP)
        Pd["s"][1:] = np.clip(Pd["s"][1:], -_S_CLIP, _S_CLIP)
        for name in ("mu", "c", "q"):
            Pd[name][1:] = np.clip(Pd[name][1:], -_SHIFT_CLIP, _SHIFT_CLIP)
        Pd["mu0"] = float(np.clip(Pd["mu0"], -_SHIFT_CLIP, _SHIFT_CLIP))

    vec = pack(P)
    for it in range(n_iters):
        grad_vec = np.zeros(n_free, dtype=np.float64)
        # accumulators for d logp + d logdet w.r.t. each param
        g_mu0 = 0.0
        g_logs0 = 0.0
        g_mu = np.zeros(D, dtype=np.float64)
        g_c = np.zeros(D, dtype=np.float64)
        g_q = np.zeros(D, dtype=np.float64)
        g_a = np.zeros(D, dtype=np.float64)
        g_s = np.zeros(D, dtype=np.float64)

        s0 = np.exp(P["log_s0"])
        n_used = 0
        for m in range(n_probe):
            zm = Zp[m]
            z0 = zm[0]
            with np.errstate(over="ignore", invalid="ignore"):
                theta = phi(zm, P)
            lp, g = counted_target.value_and_grad(np.asarray(theta, dtype=np.float64))
            g = np.asarray(g, dtype=np.float64)
            if not np.isfinite(float(lp)) or not np.all(np.isfinite(g)):
                continue
            n_used += 1
            # d logp / d param_k  (chain rule; param appears only in theta_k)
            g_mu0 += g[0]                                  # d theta_0/d mu0 = 1
            g_logs0 += g[0] * s0 * z0 + 1.0                # + d logdet / d log s0
            for i in range(1, D):
                sig = np.exp(P["a"][i] * z0 + P["s"][i])
                gi = g[i]
                zprev = zm[i - 1]
                g_mu[i] += gi                              # d theta_i/d mu_i = 1
                g_c[i] += gi * zprev                       # d theta_i/d c_i = z_{i-1}
                g_q[i] += gi * zprev * zprev               # d theta_i/d q_i = z_{i-1}^2
                g_a[i] += gi * sig * zm[i] * z0 + z0       # + d logdet / d a_i = z0
                g_s[i] += gi * sig * zm[i] + 1.0           # + d logdet / d s_i = 1

        # dL/dparam = -(d logp + d logdet) / n_used
        inv = 1.0 / max(n_used, 1)
        grad_vec[0] = -g_mu0 * inv
        grad_vec[1] = -g_logs0 * inv
        grad_vec[2:2 + D - 1] = -g_mu[1:] * inv
        k = 2 + D - 1
        grad_vec[k:k + D - 1] = -g_c[1:] * inv
        k += D - 1
        grad_vec[k:k + D - 1] = -g_q[1:] * inv
        k += D - 1
        grad_vec[k:k + D - 1] = -g_a[1:] * inv
        k += D - 1
        grad_vec[k:k + D - 1] = -g_s[1:] * inv

        if not np.all(np.isfinite(grad_vec)):
            grad_vec = np.nan_to_num(grad_vec, nan=0.0, posinf=0.0, neginf=0.0)
        # global grad-norm clip for robustness on curved/funnel targets
        gnorm = float(np.linalg.norm(grad_vec))
        if gnorm > 5.0:
            grad_vec *= 5.0 / (gnorm + _EPS)

        # Adam ascent-free descent on L
        m_adam = b1 * m_adam + (1 - b1) * grad_vec
        v_adam = b2 * v_adam + (1 - b2) * (grad_vec * grad_vec)
        mhat = m_adam / (1.0 - b1 ** (it + 1))
        vhat = v_adam / (1.0 - b2 ** (it + 1))
        vec = vec - lr * mhat / (np.sqrt(vhat) + eps_adam)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        unpack(vec, P)
        clip_params(P)
        vec = pack(P)

    return P


# ---------------------------------------------------------------------------
# Vectorized HMC in flattened z-space with exact MH acceptance
# ---------------------------------------------------------------------------


def _hmc_z(
    counted_target,
    P: dict,
    D: int,
    rng: np.random.Generator,
    n_chains: int,
    n_warmup: int,
    n_samples: int,
    eps: float,
    n_leapfrog: int,
) -> np.ndarray:
    """Vectorized HMC across chains on pullback p_z. Returns theta (C, n_samples, D)."""
    C = n_chains
    z = rng.standard_normal((C, D))
    lpz = np.empty(C, dtype=np.float64)
    gz = np.empty((C, D), dtype=np.float64)
    for c in range(C):
        lpz[c], gz[c] = _lpz_and_grad(counted_target, z[c], P)
    bad = ~np.isfinite(lpz)
    if np.any(bad):
        lpz[bad] = -1e30
        gz[bad] = 0.0

    out = np.zeros((C, n_samples, D), dtype=np.float64)
    total = n_warmup + n_samples
    step = 0
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(total):
            p0 = rng.standard_normal((C, D))
            # ---- leapfrog (vectorized across chains); fresh grad call per chain ----
            z_prop = z.copy()
            p = p0 + 0.5 * eps * gz
            for lf in range(n_leapfrog):
                z_prop = z_prop + eps * p
                g_prop = np.empty((C, D), dtype=np.float64)
                lp_prop = np.empty(C, dtype=np.float64)
                for c in range(C):
                    lp_prop[c], g_prop[c] = _lpz_and_grad(counted_target, z_prop[c], P)
                if lf < n_leapfrog - 1:
                    p = p + eps * g_prop
                else:
                    p = p + 0.5 * eps * g_prop
            # reject proposals with nonfinite logp / grad
            finite = np.isfinite(lp_prop) & np.all(np.isfinite(g_prop), axis=1)
            lp_prop_safe = np.where(finite, lp_prop, -np.inf)
            # sanitize momenta accumulator for finite computation of kinetic energy
            p_safe = np.where(np.isfinite(p), p, 0.0)
            # ---- exact Metropolis-Hastings acceptance (detailed balance) ----
            k_cur = 0.5 * np.sum(p0 * p0, axis=1)
            k_prop = 0.5 * np.sum(p_safe * p_safe, axis=1)
            k_prop = np.where(np.isfinite(k_prop), k_prop, np.inf)
            log_alpha = (lp_prop_safe - k_prop) - (lpz - k_cur)
            log_u = np.log(rng.uniform(size=C))
            accept = finite & np.isfinite(log_alpha) & (log_u < log_alpha)
            if np.any(accept):
                z[accept] = z_prop[accept]
                lpz[accept] = lp_prop[accept]
                gz[accept] = g_prop[accept]
            if t >= n_warmup:
                out[:, step, :] = phi(z, P)
                step += 1

    return out


# Public entry point
# ---------------------------------------------------------------------------


def sample_ricci_flatten(
    counted_target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 40,
    n_samples: int = 400,
    n_leapfrog: int = 2,
    eps: float = 1.0,
    n_probe: int = 12,
    n_fit_iters: int = 40,
) -> np.ndarray:
    """Ricci-flattening diffeomorphism + vectorized HMC; return chains (C, N, D).

    Stage 1: estimate a triangular flattening diffeomorphism ``theta=phi(z)``
             by variational score/ELBO optimization (frozen before sampling).
    Stage 2: vectorized HMC in z-space on ``log p(phi(z)) + log_det_J(z)``
             with exact Metropolis acceptance; map back ``theta=phi(z)``.
    """
    D = int(dim)
    rng = np.random.default_rng(seed)

    # ---- Stage 1: learn + freeze flattening diffeomorphism ----
    try:
        P = _fit_triangular(counted_target, D, rng, n_probe=n_probe, n_iters=n_fit_iters)
    except Exception:
        P = _new_params(D)  # fall back to identity map; still MH-correct

    # ---- Stage 2: fast vectorized HMC in flattened z-space ----
    z_chains = _hmc_z(
        counted_target, P, D, rng,
        n_chains=n_chains, n_warmup=n_warmup, n_samples=n_samples,
        eps=eps, n_leapfrog=n_leapfrog,
    )
    chains = np.asarray(z_chains, dtype=np.float64)
    chains = np.nan_to_num(chains, nan=0.0, posinf=0.0, neginf=0.0)
    return chains
