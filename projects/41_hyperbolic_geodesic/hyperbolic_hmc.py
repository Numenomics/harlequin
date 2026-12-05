"""[MUTABLE] Hyperbolic / geometric HMC sampler for 41_hyperbolic_geodesic.

Adaptive HMC on a **learned hyperbolic-scale warp** of the target, with exact
Metropolis-Hastings detailed balance:

* **Hyperbolic-scale diffeomorphism** (learned during warmup, target-agnostic):
  hierarchical funnels induce constant negative curvature because a location
  coordinate's scale is log-coupled to upstream scale coordinates,
  ``Var(x_i | x_{<i}) ~ exp(2 w_i . x_{<i})``.  We fit ``w`` online from warmup
  draws (per-coordinate ridge regression of ``log x_i^2`` on standardised
  predecessors, R^2-gated) and define the lower-triangular diffeomorphism
  ``u_i = x_i * exp(-w_i . x_{<i})``.  Its log-Jacobian is exact and analytic:
  ``log|det dx/du| = s(u) = sum_i w_i . x_{<i}(u)``, so the warped density is
  ``lp_u(u) = lp_x(x(u)) + s(u)``.  For a funnel this straightens the
  exponential scale bands into a flat chart where HMC mixes freely.
* **Dual-averaging step size** (Nesterov / Hoffman-Gelman), re-initialised
  after the warp/metric update and calibrated at the sampling trajectory length.
* **Diagonal metric adaptation** in the warped chart, computed from the
  *exactly transformed* warmup draws (no extra target evaluations).
* **Fixed-length leapfrog trajectories**: deterministic cost, keeping gradient
  evaluations far below the 120k/target budget.

All target log-density evaluations flow through ``CountedTarget``; the warp and
its Jacobian are analytic JAX on our own coordinates (never applied around
target calls).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from shared.gates import CountedTarget

# ---------------------------- tunables ----------------------------
N_INIT_BUFFER = 75       # step-size-only warmup iterations before draw collection
N_MID_UPDATE = 150       # mid-stage-1 metric update iteration (better stage-1 mixing)
N_TERM_BUFFER = 100      # post-warp iterations (step size calibrated at L_SAMPLE)
L_WARMUP = 16            # leapfrog steps during stage-1 (warp learning) phase
L_SAMPLE = 7             # leapfrog steps during term phase and sampling
TARGET_ACCEPT = 0.85     # dual-averaging accept-stat target
EPS_INIT = 0.10

# warp-learning hyperparameters (single-anchor log-scale coupling per coordinate)
WARP_R2_LO = 0.05        # shrinkage gate: no warp below this R^2
WARP_R2_HI = 0.30        # full warp at or above this R^2
WARP_BETA_CLIP = 2.0     # bound on regression coefficients (exponent safety)
WARP_SAFETY = 0.90       # scale-down factor: undershoot beats overshoot
W_W_MAX = 0.45           # cap below the critical 0.5 overshoot of scale couplings

_DA_GAMMA = 0.05
_DA_T0 = 10.0
_DA_KAPPA = 0.75
_LOG_EPS_LO, _LOG_EPS_HI = -12.0, 6.0

# Compiled-chain cache: key -> (strong ref to target so id() is never reused, fn)
_CACHE: dict[int, tuple[object, Callable[[jax.Array], jax.Array]]] = {}


def _build_chain(
    lp_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    dim: int,
    n_warmup: int,
    n_samples: int,
) -> Callable[[jax.Array], jax.Array]:
    n_stage1 = n_warmup - N_TERM_BUFFER          # init buffer + collect window
    n_init = N_INIT_BUFFER
    n_collect = n_stage1 - n_init

    # ---------------- metric representation ----------------
    def momentum(z, m_inv):
        p = z / jnp.sqrt(m_inv)
        return p, 0.5 * jnp.sum(m_inv * p**2)

    def kinetic(p, m_inv):
        return 0.5 * jnp.sum(m_inv * p**2)

    def drift(p, m_inv, eps):
        return eps * m_inv * p

    init_mass = jnp.ones((dim,), dtype=jnp.float64)

    def wf_init():
        return (0.0, jnp.zeros((dim,), dtype=jnp.float64), jnp.zeros((dim,), dtype=jnp.float64))

    def wf_update(wf, q, active):
        n, mean, m2 = wf
        n1 = n + active
        delta = q - mean
        mean1 = mean + active * delta / jnp.maximum(n1, 1.0)
        m2 = m2 + active * (q - mean1) * delta
        return (n1, mean1, m2)

    def finalize_mass(wf):
        """Regularised diagonal metric (Stan-style shrinkage toward 1e-3)."""
        n, _, m2 = wf
        n_safe = jnp.maximum(n, 2.0)
        var = m2 / (n_safe - 1.0)
        var = (n_safe / (n_safe + 5.0)) * var + (5.0 / (n_safe + 5.0)) * 1e-3
        return jnp.maximum(var, 1e-8)

    # ---------------- dual averaging ----------------
    def da_init(eps):
        return (0.0, 0.0, jnp.log(eps), jnp.log(10.0 * eps), jnp.log(eps))

    def da_update(state, a_prob):
        m, h_bar, log_eps_bar, mu, log_eps = state
        m1 = m + 1.0
        w = 1.0 / (m1 + _DA_T0)
        h_bar1 = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - a_prob)
        log_eps1 = mu - jnp.sqrt(m1) / _DA_GAMMA * h_bar1
        log_eps1 = jnp.clip(log_eps1, _LOG_EPS_LO, _LOG_EPS_HI)
        eta = m1 ** (-_DA_KAPPA)
        log_eps_bar1 = eta * log_eps1 + (1.0 - eta) * log_eps_bar
        return (m1, h_bar1, log_eps_bar1, mu, log_eps1)

    # ---------------- HMC transition (exact MH) ----------------
    def transition(logp_fn, q, lp, g, eps, mass, key, n_steps):
        k_mom, k_mh = jax.random.split(key)
        z0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        p0, kin0 = momentum(z0, mass)

        def body(i, carry):
            qc, pc, lpc, gc = carry
            p_half = pc + 0.5 * eps * gc
            qn = qc + drift(p_half, mass, eps)
            lpn, gn = logp_fn(qn)
            pn = p_half + 0.5 * eps * gn
            return qn, pn, lpn, gn

        q1, p1, lp1, g1 = jax.lax.fori_loop(0, n_steps, body, (q, p0, lp, g))
        log_a = (lp1 - kinetic(p1, mass)) - (lp - kin0)
        log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_a
        a_prob = jnp.exp(jnp.minimum(log_a, 0.0))
        return (
            jnp.where(accept, q1, q),
            jnp.where(accept, lp1, lp),
            jnp.where(accept, g1, g),
            a_prob,
        )

    # ---------------- warp learning (DAG-permuted single-anchor log-scale coupling) ----------------
    def learn_warp(buf: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Learn coordinate permutation ``perm`` (scale anchors first) and strictly
        lower-triangular single-anchor warp ``w`` in permuted order from warmup
        draws ``(n_collect, dim)``.
        """
        n_pts = buf.shape[0]
        mean_x = jnp.mean(buf, axis=0)
        sd_x = jnp.std(buf, axis=0) + 1e-8
        zeta = (buf - mean_x) / sd_x                                   # (n, dim)
        var_x = jnp.var(buf, axis=0)
        y_all = jnp.log(buf**2 + var_x * 1e-6 + 1e-12)                 # log second moment
        mean_y = jnp.mean(y_all, axis=0)
        sd_y = jnp.std(y_all, axis=0) + 1e-8
        y_hat = (y_all - mean_y) / sd_y

        # Pairwise R^2 of x_j predicting log(x_i^2), zeroing diagonal
        corr_raw = (zeta.T @ y_hat) / n_pts                            # (dim, dim)
        off_diag = 1.0 - jnp.eye(dim, dtype=buf.dtype)
        r2_raw = (corr_raw**2) * off_diag
        excess = jnp.maximum(r2_raw - WARP_R2_LO, 0.0)
        anchor_score = jnp.sum(excess, axis=1) - jnp.sum(excess, axis=0)
        perm = jnp.argsort(-anchor_score)                              # scale anchors first
        inv_perm = jnp.argsort(perm)

        sd_x_p = sd_x[perm]
        sd_y_p = sd_y[perm]
        corr_p = corr_raw[perm][:, perm]
        r2_p = corr_p**2

        rows = [jnp.zeros((dim,), dtype=buf.dtype)]
        for i in range(1, dim):
            r2_row = r2_p[:i, i]
            j_star = jnp.argmax(r2_row)
            r2_star = r2_row[j_star]
            slope = corr_p[j_star, i] * sd_y_p[i] / sd_x_p[j_star]
            shrink = jnp.clip((r2_star - WARP_R2_LO) / (WARP_R2_HI - WARP_R2_LO), 0.0, 1.0)
            beta = jnp.clip(slope, -WARP_BETA_CLIP, WARP_BETA_CLIP) * WARP_SAFETY
            w1 = jnp.clip(0.5 * shrink * beta, -W_W_MAX, W_W_MAX)
            rows.append(jnp.zeros((dim,), dtype=buf.dtype).at[j_star].set(w1))
        return jnp.stack(rows, axis=0), perm, inv_perm

    # ---------------- warp maps (analytic, exact, permutation-equivariant) ----------------
    def _x_and_s(u_ord, w, inv_perm):
        """Inverse diffeomorphism: u_ord -> x, plus s = log|det dx/du_ord| (exact)."""

        def body(i, carry):
            x_ord, s = carry
            coeff = jnp.dot(w[i], x_ord)           # w[i] is zero for j >= i
            xi = u_ord[i] * jnp.exp(coeff)
            s = s + coeff
            x_ord = x_ord.at[i].set(xi)
            return x_ord, s

        x0 = jnp.zeros((dim,), dtype=u_ord.dtype)
        x_ord, s = jax.lax.fori_loop(0, dim, body, (x0, 0.0))
        return x_ord[inv_perm], s

    def _u_forward(x, w, perm):
        """Forward diffeomorphism: x -> u_ord (used to enter the warped chart)."""
        x_ord = x[perm]

        def body(i, carry):
            u_ord, s = carry
            coeff = jnp.dot(w[i], x_ord)           # w[i] is zero for j >= i
            ui = x_ord[i] * jnp.exp(-coeff)
            s = s + coeff
            u_ord = u_ord.at[i].set(ui)
            return u_ord, s

        u0 = jnp.zeros((dim,), dtype=x.dtype)
        u_ord, s = jax.lax.fori_loop(0, dim, body, (u0, 0.0))
        return u_ord, s

    def make_warped_logp(w, inv_perm):
        jac_fn = jax.jacfwd(lambda uu: _x_and_s(uu, w, inv_perm))

        def warped_logp(u_ord):
            x, s = _x_and_s(u_ord, w, inv_perm)
            jac_x, grad_s = jac_fn(u_ord)
            lp_x, g_x = lp_grad(x)                 # counted: 1 evaluation
            lp_u = lp_x + s                        # exact log|det dx/du_ord| correction
            g_u = jac_x.T @ g_x + grad_s
            return lp_u, g_u

        return warped_logp

    def warp_draws(draws, w, inv_perm):
        """Map (n, dim) u_ord-draws back to x-space exactly (pure function)."""
        return jax.vmap(lambda uu: _x_and_s(uu, w, inv_perm)[0])(draws)

    def forward_draws(draws, w, perm):
        """Map (n, dim) x-draws into the warped chart (pure function)."""
        return jax.vmap(lambda xx: _u_forward(xx, w, perm)[0])(draws)

    # ---------------- warmup stage 1a (x-space) -> 1b (u1-space) -> stage 2 (u2-space) ----------------
    n_stage1a = 150
    n_init_a = 50
    n_collect_a = n_stage1a - n_init_a
    n_stage1b = n_stage1 - n_stage1a  # 150

    def stage1a_body(carry, key):
        q, lp, g, da, wf, mass, buf, i = carry
        eps = jnp.exp(da[4])
        q1, lp1, g1, a = transition(lp_grad, q, lp, g, eps, mass, key, L_WARMUP)
        da1 = da_update(da, a)
        wf1 = wf_update(wf, q1, jnp.where(i >= n_init_a, 1.0, 0.0))
        mass1 = jnp.where(i == n_init_a + 40, finalize_mass(wf1), mass)
        idx = jnp.clip(i - n_init_a, 0, n_collect_a - 1).astype(jnp.int32)
        buf_new = buf.at[idx].set(q1)
        buf1 = jnp.where(i >= n_init_a, buf_new, buf)
        return (q1, lp1, g1, da1, wf1, mass1, buf1, i + 1.0), None

    def chain(key: jax.Array) -> jax.Array:
        k_init, k_run = jax.random.split(key)
        q0 = 0.2 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        lp0, g0 = lp_grad(q0)
        keys = jax.random.split(k_run, n_warmup + n_samples)

        # Stage 1a: x-space warmup to learn initial DAG permutation and coarse warp
        buf_a0 = jnp.zeros((n_collect_a, dim), dtype=jnp.float64)
        c1a = (q0, lp0, g0, da_init(EPS_INIT), wf_init(), init_mass, buf_a0, 0.0)
        (q1a, lp1a, g1a, da1a, _, _, buf_a, _), _ = jax.lax.scan(stage1a_body, c1a, keys[:n_stage1a])

        w1, perm1, inv_perm1 = learn_warp(buf_a)
        warped_logp1 = make_warped_logp(w1, inv_perm1)
        u_buf1 = forward_draws(buf_a, w1, perm1)
        var_u1 = jnp.var(u_buf1, axis=0)
        m_inv1 = finalize_mass((jnp.asarray(u_buf1.shape[0], dtype=jnp.float64),
                                jnp.zeros((dim,), dtype=jnp.float64),
                                var_u1 * (u_buf1.shape[0] - 1)))
        m_inv1 = jnp.maximum(m_inv1, 1e-8)

        # Stage 1b: explore full neck/mouth in coarse warped chart u1, collect x draws
        def stage1b_body(carry, key):
            q, lp, g, da, mass = carry
            eps = jnp.exp(da[4])
            q1, lp1, g1, a = transition(warped_logp1, q, lp, g, eps, mass, key, L_WARMUP)
            da1 = da_update(da, a)
            return (q1, lp1, g1, da1, mass), q1

        u1_start, _ = _u_forward(q1a, w1, perm1)
        lp1_start, g1_start = warped_logp1(u1_start)
        c1b = (u1_start, lp1_start, g1_start, da_init(jnp.exp(da1a[4])), m_inv1)
        (q1b_u, _, _, da1b, _), u1_draws = jax.lax.scan(stage1b_body, c1b, keys[n_stage1a:n_stage1])
        x_buf_b = warp_draws(u1_draws, w1, inv_perm1)
        q1b_x = x_buf_b[-1]

        # Refine warp & DAG permutation on well-mixed Stage-1b draws, then freeze
        w, perm, inv_perm = learn_warp(x_buf_b)
        warped_logp = make_warped_logp(w, inv_perm)
        u_buf = forward_draws(x_buf_b, w, perm)
        var_u = jnp.var(u_buf, axis=0)
        m_inv = finalize_mass((jnp.asarray(u_buf.shape[0], dtype=jnp.float64),
                               jnp.zeros((dim,), dtype=jnp.float64),
                               var_u * (u_buf.shape[0] - 1)))
        m_inv = jnp.maximum(m_inv, 1e-8)

        def stage2_body(carry, key):
            q, lp, g, da, mass = carry
            eps = jnp.exp(da[4])
            q1, lp1, g1, a = transition(warped_logp, q, lp, g, eps, mass, key, L_SAMPLE)
            da1 = da_update(da, a)
            return (q1, lp1, g1, da1, mass), None

        def sample_body(carry, key):
            q, lp, g, eps, mass = carry
            q1, lp1, g1, _ = transition(warped_logp, q, lp, g, eps, mass, key, L_SAMPLE)
            return (q1, lp1, g1, eps, mass), q1

        u_start, _ = _u_forward(q1b_x, w, perm)
        lp_start, g_start = warped_logp(u_start)

        # Stage 2: recalibrate step size in final u-space at the sampling length
        eps_reset = jnp.exp(da1b[4])
        c2 = (u_start, lp_start, g_start, da_init(eps_reset), m_inv)
        (q2, lp2, g2, da3, _), _ = jax.lax.scan(stage2_body, c2, keys[n_stage1:n_warmup])
        eps_final = jnp.exp(da3[2])

        # Sampling in frozen u-space, then exact map back to x-space
        c3 = (q2, lp2, g2, eps_final, m_inv)
        _, u_draws = jax.lax.scan(sample_body, c3, keys[n_warmup:])
        return warp_draws(u_draws, w, inv_perm)

    return chain


def run_chain(
    target: CountedTarget,
    dim: int,
    rng_key: jax.Array,
    n_warmup: int,
    n_samples: int,
) -> jax.Array:
    """Run a single HMC chain and return samples of shape ``(n_samples, dim)``."""
    entry = _CACHE.get(id(target))
    if entry is None or entry[0] is not target:
        fn = jax.jit(lambda key: _build_chain(target.value_and_grad, dim, n_warmup, n_samples)(key))
        # Strong ref keeps `target` alive so id() cannot be recycled onto it.
        _CACHE[id(target)] = (target, fn)
        entry = (target, fn)
    return entry[1](rng_key)
