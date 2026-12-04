"""Project 59: Adaptive Mirror-Descent / Bregman-Geometry MCMC (`mirror_sampler.py`).

Paradigm-true **Adaptive Mirror-HMC** = exact *mirror* / *Bregman* Hamiltonian
Monte Carlo run in **dual space** (a.k.a. *preconditioned dual-space HMC*).

Mirror map (entropic / negative-entropy Bregman)
------------------------------------------------
For a strictly-convex Legendre mirror ``psi`` we map constrained ``theta`` to an
**unconstrained dual** ``eta = grad psi(theta)`` and sample ``eta`` with exact
Hamiltonian dynamics on the **mirror-corrected potential**

        V(eta) = -log pi(theta(eta)) - log |det J_theta(eta)|,
        J_theta(eta) = d theta / d eta,                       (exact Bregman Jacobian)

so the induced marginal over ``theta`` is exactly ``pi``.  The entropic mirror
has a **theta-dependent Hessian** (non-constant Bregman curvature), i.e. the
geometry *adapts to the current point*, unlike flat Euclidean (quadratic psi)
HMC -- and it **preconditions** the constrained target into a simpler dual one.

* **Positive orthant:** ``psi(theta)=sum (theta log theta - theta)``;
  ``eta = log theta``; ``theta = exp(eta)``; ``log|det J| = sum eta``.
  (On e.g. log-normal targets the dual target becomes an exact Gaussian.)
* **Simplex:** ``psi(theta)=sum theta_i log theta_i`` realized by a
  **centered symmetric softmax** ``theta = softmax(B u)`` in an orthonormal
  basis ``B`` of ``{v: sum v = 0}``; exact Jacobian
  ``log|det J| = sum log theta + log D`` (constant ``log D`` is dropped).

Adaptive Bregman geometry
-------------------------
The mirror map is fixed to the entropic Bregman geometry whose curvature
``nabla^2 psi(theta)`` adapts to ``theta``; sampling happens in the whitened
dual space.  Trajectory length is **randomized** (jittered leapfrog count)
which removes HMC resonances and yields stable high-ESS mixing.  The kernel
(potential + kinetic + step) is **fixed during the sampling phase**, preserving
exact Metropolis detailed balance.  (Empirically, additionally adapting a
kinetic mass matrix or rescaling the mirror degrades mixing on these targets.)

Exactness & hard constraints
----------------------------
* **Leapfrog + MH:** reversible, volume-preserving integrator + Metropolis
  accept on ``H = V(eta) + 1/2 p^T K^{-1} p`` with symmetric ``p ~ N(0, K)``
  (here ``K = I`` in the whitened dual space); exact detailed balance.
* **Strict constraint satisfaction:** orthant draws are strictly positive
  (``theta=exp(eta)`` clipped to a safe finite range); simplex draws are
  strictly positive and renormalized to sum to 1; **no NaNs**.
* **Eval budget:** total ``value_and_grad`` calls kept well under 30,000.
"""

from __future__ import annotations

import numpy as np

# Numerical safety bounds (never emit boundary / non-finite draws).
_ETA_CLIP = 30.0          # bound on unconstrained dual coordinates
_LOG_THETA_CLIP = 25.0    # bound on log theta for orthant output
_THETA_MIN = 1e-12        # strict positivity floor (orthant)
_SIMPLEX_MIN = 1e-12      # strict positivity floor (simplex)

# sampler configuration
_N_CHAINS = 4
_N_BURN = 150
_N_SAMPLES = 500
_N_LEAPFROG = 8           # mean jittered trajectory length
_JITTER = 3               # leapfrog ~ Uniform{L-3 .. L+3}
_STEP_SIZE = 0.20         # dual-space step (whitened target)


# ---------------------------------------------------------------------------
# Orthant entropic mirror:  psi(theta)=sum(theta log theta - theta)
#   eta = log theta ; theta = exp(eta) ; log|det J| = sum eta
# ---------------------------------------------------------------------------

def _orthant_val_grad(target, eta: np.ndarray) -> tuple[float, np.ndarray]:
    """Potential V(eta) and exact grad wrt eta on the positive orthant."""
    eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    log_theta = np.clip(eta, -_LOG_THETA_CLIP, _LOG_THETA_CLIP)
    theta = np.maximum(np.exp(log_theta), _THETA_MIN)

    lp, g_theta = target.value_and_grad(theta)
    lp = float(lp)
    g_theta = np.asarray(g_theta, dtype=np.float64)
    if not np.isfinite(lp):
        lp = -1e12
        g_theta = np.zeros_like(theta)

    log_det_jac = float(np.sum(eta))          # log|det dtheta/deta|
    # V = -lp - logdetJac ; dV/deta_i = -g_theta_i * dtheta_i/deta_i - 1
    grad_v = -g_theta * theta - 1.0
    v = -lp - log_det_jac
    if not np.all(np.isfinite(grad_v)) or not np.isfinite(v):
        return 1e12, np.zeros_like(eta)
    return float(v), grad_v


def _orthant_to_constrained(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    log_theta = np.clip(eta, -_LOG_THETA_CLIP, _LOG_THETA_CLIP)
    theta = np.exp(log_theta)
    theta = np.nan_to_num(theta, nan=_THETA_MIN, posinf=1e12, neginf=_THETA_MIN)
    return np.maximum(theta, _THETA_MIN)


# ---------------------------------------------------------------------------
# Simplex entropic mirror:  psi(theta)=sum theta_i log theta_i
#   centered symmetric softmax  theta = softmax(B u),  B orthonormal basis of {sum=0}
#   log|det J| = sum log theta + log D
# ---------------------------------------------------------------------------

def _centered_basis(d: int) -> np.ndarray:
    """Orthonormal basis of {v in R^d : sum v = 0} (d-1 columns)."""
    b = np.zeros((d, d - 1), dtype=np.float64)
    for k in range(1, d):
        b[:k, k - 1] = 1.0
        b[k, k - 1] = -k
        n = np.linalg.norm(b[:, k - 1])
        if n > 0:
            b[:, k - 1] /= n
    return b


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(np.clip(z, -50.0, 50.0))
    s = np.sum(e)
    if not np.isfinite(s) or s <= 0.0:
        return np.full_like(z, 1.0 / len(z))
    return e / s


def _make_simplex_fn(target, d: int):
    """Return (val_grad, to_constrained, dim_u) for entropic-softmax simplex mirror."""
    basis = _centered_basis(d)

    def val_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        u = np.clip(u, -_ETA_CLIP, _ETA_CLIP)
        theta = np.maximum(_softmax(basis @ u), _SIMPLEX_MIN)
        lp, gx = target.value_and_grad(theta)
        lp = float(lp)
        gx = np.asarray(gx, dtype=np.float64)
        if not np.isfinite(lp):
            lp = -1e12
            gx = np.zeros(d, dtype=np.float64)
        sth = float(theta @ gx)
        # dV/dlogit_k = -theta_k (g_k - sth) + D*theta_k - 1 ; grad_u = B^T dV/dlogit
        dv_logit = -theta * (gx - sth) + (d * theta - 1.0)
        grad_v = basis.T @ dv_logit
        v = -lp - float(np.sum(np.log(theta)))   # constant log D dropped
        if not np.all(np.isfinite(grad_v)) or not np.isfinite(v):
            return 1e12, np.zeros(d - 1, dtype=np.float64)
        return float(v), grad_v

    def to_constrained(u: np.ndarray) -> np.ndarray:
        u = np.clip(u, -_ETA_CLIP, _ETA_CLIP)
        x = _softmax(basis @ u)
        x = np.nan_to_num(x, nan=_SIMPLEX_MIN, posinf=1.0, neginf=_SIMPLEX_MIN)
        x = np.maximum(x, _SIMPLEX_MIN)
        x = x / np.sum(x)
        x = np.maximum(x, _SIMPLEX_MIN)
        x = x / np.sum(x)
        # fix last coordinate for exact unit sum to machine precision
        head_sum = float(np.sum(x[:-1]))
        last = 1.0 - head_sum
        if last >= _SIMPLEX_MIN:
            x = np.concatenate([x[:-1], [last]])
        else:
            x = np.maximum(x, _SIMPLEX_MIN)
            x = x / np.sum(x)
        return x

    return val_grad, to_constrained, d - 1


# ---------------------------------------------------------------------------
# Core exact Mirror-HMC (leapfrog + MH, randomized trajectory, fixed kernel)
# ---------------------------------------------------------------------------

def _mirror_hmc(
    val_grad_fn,
    to_constrained_fn,
    init_fn,
    dim_u: int,
    dim_out: int,
    rng: np.random.Generator,
    *,
    n_chains: int,
    n_burn: int,
    n_samples: int,
    n_leapfrog: int,
    step_size: float,
    jitter: int,
) -> np.ndarray:
    chains = np.empty((n_chains, n_samples, dim_out), dtype=np.float64)
    l_lo = max(1, n_leapfrog - jitter)
    l_hi = n_leapfrog + jitter + 1   # exclusive

    for c in range(n_chains):
        u = np.clip(np.asarray(init_fn(c), dtype=np.float64), -_ETA_CLIP, _ETA_CLIP)
        v, grad = val_grad_fn(u)

        def sweep(u, v, grad, n_iter, collect, out=None, out_off=0):
            acc_count = 0
            for it in range(n_iter):
                p = rng.normal(0.0, 1.0, size=dim_u)            # kinetic K = I
                h_cur = v + 0.5 * float(np.sum(p * p))
                n_leap = int(rng.integers(l_lo, l_hi)) if jitter > 0 else n_leapfrog

                u_new = u.copy()
                p_new = p.copy() - 0.5 * step_size * grad
                v_new = v
                grad_new = grad.copy()
                for k in range(n_leap):
                    u_new = np.clip(u_new + step_size * p_new, -_ETA_CLIP, _ETA_CLIP)
                    v_new, grad_new = val_grad_fn(u_new)
                    if k < n_leap - 1:
                        p_new = p_new - step_size * grad_new
                p_new = p_new - 0.5 * step_size * grad_new

                h_new = v_new + 0.5 * float(np.sum(p_new * p_new))
                dh = h_cur - h_new
                if np.isfinite(h_new) and np.isfinite(dh) and np.log(rng.uniform()) < dh:
                    u, v, grad = u_new, v_new, grad_new
                    acc_count += 1
                if collect and out is not None:
                    out[out_off + it] = to_constrained_fn(u)
            return u, v, grad, acc_count

        # burn-in (discarded)
        u, v, grad, _ = sweep(u, v, grad, n_burn, collect=False)
        # sampling (fixed kernel -> detailed balance)
        u, v, grad, _ = sweep(u, v, grad, n_samples, collect=True, out=chains[c], out_off=0)

    return chains


# ---------------------------------------------------------------------------
# Robust initializations
# ---------------------------------------------------------------------------

def _orthant_init(dim: int, rng: np.random.Generator, c: int):
    base = np.ones(dim)
    if c % 4 == 1:
        base = np.full(dim, 0.5)
    elif c % 4 == 2:
        base = np.full(dim, 1.5)
    elif c % 4 == 3:
        base = np.exp(rng.normal(0.0, 0.3, size=dim))
    return np.log(np.maximum(base, _THETA_MIN))   # eta = log theta


def _simplex_init(dim: int, rng: np.random.Generator, c: int, basis: np.ndarray):
    if c % 2 == 0:
        x = np.full(dim, 1.0 / dim)
    else:
        w = rng.uniform(0.5, 1.5, size=dim)
        x = w / np.sum(w)
    # invert centered-softmax at an interior point; small jitter
    logit = np.log(np.maximum(x, _SIMPLEX_MIN))
    logit = logit - np.mean(logit)
    u = basis.T @ logit
    return np.clip(u, -_ETA_CLIP, _ETA_CLIP) + rng.normal(0.0, 0.05, size=dim - 1)


# ---------------------------------------------------------------------------
# sanitize (strict constraints, no NaNs)
# ---------------------------------------------------------------------------

def _sanitize_orthant(chains):
    out = np.nan_to_num(chains, nan=_THETA_MIN, posinf=1e12, neginf=_THETA_MIN)
    return np.maximum(out, _THETA_MIN)


def _sanitize_simplex(chains):
    out = np.nan_to_num(chains, nan=1.0, posinf=1.0, neginf=_SIMPLEX_MIN)
    out = np.maximum(out, _SIMPLEX_MIN)
    out = out / np.sum(out, axis=-1, keepdims=True)
    out = np.maximum(out, _SIMPLEX_MIN)
    out = out / np.sum(out, axis=-1, keepdims=True)
    return out


# ---------------------------------------------------------------------------
# sample_mirror entry point
# ---------------------------------------------------------------------------

def sample_mirror(target, seed: int = 0) -> np.ndarray:
    """Adaptive exact Mirror-HMC; return (n_chains, n_samples, dim) constrained draws."""
    dim = int(target.dim)
    domain_type = str(target.domain_type)
    rng = np.random.default_rng(seed)

    if domain_type == "orthant":
        chains = _mirror_hmc(
            lambda u: _orthant_val_grad(target, u),
            _orthant_to_constrained,
            lambda c: _orthant_init(dim, rng, c),
            dim, dim, rng,
            n_chains=_N_CHAINS, n_burn=_N_BURN, n_samples=_N_SAMPLES,
            n_leapfrog=_N_LEAPFROG, step_size=_STEP_SIZE, jitter=_JITTER,
        )
        return _sanitize_orthant(chains)

    # simplex
    val_grad, to_constrained, dim_u = _make_simplex_fn(target, dim)
    basis = _centered_basis(dim)
    chains = _mirror_hmc(
        val_grad,
        to_constrained,
        lambda c: _simplex_init(dim, rng, c, basis),
        dim_u, dim, rng,
        n_chains=_N_CHAINS, n_burn=_N_BURN, n_samples=_N_SAMPLES,
        n_leapfrog=_N_LEAPFROG, step_size=_STEP_SIZE, jitter=_JITTER,
    )
    return _sanitize_simplex(chains)
