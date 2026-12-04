"""[MUTABLE] Krylov-Magnus exponential symplectic HMC.

Paradigm
--------
The Hamiltonian ``H(q, p) = -log p(q) + 0.5 |p|^2`` is split into a *stiff local
linear* part and a *nonlinear residual*::

    U(q) = U_ref(q) + R(q),
    U_ref(q) = 0.5 (q - mu)^T A (q - mu) + const,
    R(q)     = U(q) - U_ref(q),

where ``A = -Hess log p(mu)`` is a symmetric positive-definite curvature matrix
(assembled from Hessian-vector products / Ritz modes of the target) and ``mu``
is a mode estimate.  The exact flow of ``U_ref`` is the linear Hamiltonian flow

    (q, p) -> (mu + Q[cos(t sqrt(L)) Q^T (q-mu) + sin(t sqrt(L))/sqrt(L) Q^T p],
               Q[-sqrt(L) sin(t sqrt(L)) Q^T (q-mu) + cos(t sqrt(L)) Q^T p])

with ``A = Q diag(L) Q^T`` -- i.e. ``exp(t J)`` applied to the state through the
cos/sin of the Ritz modes.  Only the residual ``R`` is stepped explicitly, with
symmetric half-kicks (Strang splitting)::

    p += dt/2 * grad R(q);  (q,p) <- exp(dt J)(q,p);  p += dt/2 * grad R(q).

Each piece is an exact Hamiltonian flow, so the composition is symplectic,
volume preserving and time reversible; a standard Metropolis-Hastings
accept/reject therefore gives exact detailed balance.

The trajectory length is randomized (a mixture of reversible kernels) and split
into a few substeps, which decorrelates modes with very different frequencies.
A short warm-up probe checks whether the reference quadratic captures the local
dynamics (large stable substep with near-unit acceptance).  If it does, the
exponential kernel is used and the (expensive) long warm-up is skipped; if not,
the sampler extends warm-up and falls back to the robust diagonal-mass
leapfrog kernel.  All adaptation happens in warm-up; the sampling kernel itself
is fixed and exact.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

INIT_STEP_SIZE = 0.08
N_LEAPFROG = 8
TARGET_ACCEPT = 0.70

# Exponential kernel configuration
N_SUB = 2                     # quadratic/residual substeps per HMC proposal
EPS_CAP = 8.0                 # largest per-substep time
PILOT_STEPS = 30              # warm-up probe length
EXP_ACCEPT_MIN = 0.95         # use exponential kernel only if locally quadratic
EXP_EPS_MIN = 0.5             # ... and the stable substep is genuinely large
PILOT_GAIN = 0.30             # Robbins-Monro gain in log-step during the probe
PROBE_EPS0 = 1.0              # initial probe substep time
COV_WINDOW = 150
EXTEND_FACTOR = 2             # leapfrog fallback warm-up = EXTEND_FACTOR * n_warmup
LEAP_EPS_JITTER = 0.3         # relative uniform jitter of leapfrog step size
INIT_FRAC = 0.1               # initial warm-up = INIT_FRAC * n_warmup
EXTEND_WARMUP = True          # leapfrog fallback gets an extra warm-up round


def _mh_accept(q, lp, g, h0, q2, lp2, g2, p2, h1, k_acc):
    """Metropolis-Hastings accept/reject for an exact, reversible proposal."""
    log_acc = h0 - h1
    valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q2))
    acc_prob = jnp.where(
        valid, jnp.minimum(1.0, jnp.exp(jnp.clip(log_acc, -30.0, 0.0))), 0.0
    )
    accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)
    qn = jnp.where(accept, q2, q)
    lpn = jnp.where(accept, lp2, lp)
    gn = jnp.where(accept, g2, g)
    return (qn, lpn, gn), acc_prob, log_acc


def _warmup_scan(counted_target, dim, n_leapfrog, n_steps, carry, keys):
    """Diagonal-mass leapfrog warm-up with dual averaging and online variance."""

    def leapfrog_diag(q, p, lp, g, eps, ims):
        def body(_, state):
            q_s, p_s, g_s, lp_s = state
            p_half = p_s + 0.5 * eps * g_s
            q_next = q_s + eps * (ims * ims) * p_half
            lp_next, g_next = counted_target.value_and_grad(q_next)
            p_next = p_half + 0.5 * eps * g_next
            return q_next, p_next, g_next, lp_next
        return jax.lax.fori_loop(0, n_leapfrog, body, (q, p, g, lp))

    def warmup_step(carry, k):
        q, lp, g, eps, log_eps_avg, h_bar, step_idx, mean_q, m2_q, ims = carry
        k_mom, k_acc = jax.random.split(k)
        p0 = (1.0 / ims) * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
        h0 = -lp + 0.5 * jnp.sum((ims * p0) ** 2)
        q_prop, p_prop, g_prop, lp_prop = leapfrog_diag(q, p0, lp, g, eps, ims)
        h_prop = -lp_prop + 0.5 * jnp.sum((ims * p_prop) ** 2)
        log_acc = h0 - h_prop
        valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q_prop))
        acc_prob = jnp.where(
            valid, jnp.minimum(1.0, jnp.exp(jnp.clip(log_acc, -30.0, 0.0))), 0.0
        )
        accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)
        q_next = jnp.where(accept, q_prop, q)
        lp_next = jnp.where(accept, lp_prop, lp)
        g_next = jnp.where(accept, g_prop, g)
        t = step_idx + 1.0
        w = 1.0 / (t + 10.0)
        h_bar_next = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - acc_prob)
        log_eps = jnp.log(INIT_STEP_SIZE) - (jnp.sqrt(t) / 0.05) * h_bar_next
        log_eps = jnp.clip(log_eps, jnp.log(1e-4), jnp.log(1.0))
        m_t = t ** (-0.75)
        log_eps_avg_next = m_t * log_eps + (1.0 - m_t) * log_eps_avg
        delta = q_next - mean_q
        mean_q_next = mean_q + delta / t
        m2_q_next = m2_q + delta * (q_next - mean_q_next)
        var_est = jnp.clip(m2_q_next / jnp.maximum(t - 1.0, 1.0), 1e-3, 100.0)
        ims_next = jnp.where(t > 25.0, jnp.sqrt(var_est), ims)
        return (
            q_next, lp_next, g_next, jnp.exp(log_eps), log_eps_avg_next,
            h_bar_next, t, mean_q_next, m2_q_next, ims_next,
        ), q_next

    return jax.lax.scan(warmup_step, carry, keys), leapfrog_diag


def _init_carry(dim, q0, lp0, g0):
    return (
        q0, lp0, g0, jnp.float64(INIT_STEP_SIZE),
        jnp.float64(jnp.log(INIT_STEP_SIZE)), jnp.float64(0.0), jnp.float64(0.0),
        jnp.zeros((dim,), dtype=jnp.float64), jnp.ones((dim,), dtype=jnp.float64),
        jnp.ones((dim,), dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Phase 1: short warm-up, stiff-reference construction, quadraticity probe.
# ---------------------------------------------------------------------------
def _warm_and_pilot(counted_target, dim, n_warmup, n_chains, seed):
    n_leapfrog = N_LEAPFROG

    def one_chain(key, q0):
        lp0, g0 = counted_target.value_and_grad(q0)
        k_probe = jax.random.split(key, 2)[1]
        init_warm = max(1, int(INIT_FRAC * n_warmup))
        total_warm = int(EXTEND_FACTOR * n_warmup)
        warm_keys = jax.random.split(key, total_warm + 1)
        k_samp = warm_keys[-1]
        k_ext = warm_keys[init_warm:total_warm]
        carry0 = _init_carry(dim, q0, lp0, g0)
        (warm_end, warm_qs), leapfrog_diag = _warmup_scan(
            counted_target, dim, n_leapfrog, init_warm, carry0, warm_keys[:init_warm],
        )
        q_w, lp_w, g_w, _, log_eps_avg, _, _, _, _, ims = warm_end

        # ---- stiff linear reference A = -Hess log p(mu) -------------------
        def curvature(q):
            hess = jax.hessian(counted_target.log_prob)(q)
            a = -0.5 * (hess + hess.T)
            evals, evecs = jnp.linalg.eigh(a)
            emax = jnp.maximum(jnp.max(jnp.abs(evals)), 1e-8)
            evals = jnp.clip(evals, 1e-4 * emax, 1e4 * emax)
            return evecs, evals

        window = min(COV_WINDOW, init_warm)
        qs = warm_qs[-window:]
        mu = jnp.mean(qs, axis=0)
        q_scale = jnp.sqrt(
            jnp.mean(jnp.diag((qs - mu).T @ (qs - mu)) / max(window - 1, 1)) + 1e-8
        )
        evecs, evals = curvature(mu)
        for _ in range(2):
            g_mu = counted_target.grad_log_prob(mu)
            step = evecs @ ((evecs.T @ g_mu) / evals)
            nrm = jnp.sqrt(jnp.sum(step ** 2) + 1e-30)
            step = step * jnp.minimum(1.0, (50.0 * q_scale) / nrm)
            mu_cand = mu + step
            g_cand = counted_target.grad_log_prob(mu_cand)
            improved = jnp.sqrt(jnp.sum(g_cand ** 2)) <= jnp.sqrt(jnp.sum(g_mu ** 2))
            mu = jnp.where(improved, mu_cand, mu)
            evecs, evals = curvature(mu)
        prec = evals
        sq_prec = jnp.sqrt(prec)

        def quad_flow(q, p, t):
            z = evecs.T @ (q - mu)
            w = evecs.T @ p
            ce = jnp.cos(t * sq_prec)
            se = jnp.sin(t * sq_prec)
            q_new = mu + evecs @ (ce * z + (se / sq_prec) * w)
            p_new = evecs @ (-sq_prec * se * z + ce * w)
            return q_new, p_new

        def residual_force(q, g):
            # grad U - grad U_ref = g + A (q - mu)  (with g = grad log p)
            return g + evecs @ (prec * (evecs.T @ (q - mu)))

        def exp_proposal(q, lp, g, eps, k):
            k_mom, k_acc, k_time = jax.random.split(k, 3)
            p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(p0 ** 2)
            times = eps * jax.random.uniform(k_time, (N_SUB,)) * 2.0

            def body(i, state):
                q_s, lp_s, g_s, p_s = state
                dt = times[i]
                p_s = p_s + 0.5 * dt * residual_force(q_s, g_s)
                q_s, p_s = quad_flow(q_s, p_s, dt)
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + 0.5 * dt * residual_force(q_s, g_s)
                return q_s, lp_s, g_s, p_s

            q2, lp2, g2, p2 = jax.lax.fori_loop(0, N_SUB, body, (q, lp, g, p0))
            h1 = -lp2 + 0.5 * jnp.sum(p2 ** 2)
            return _mh_accept(q, lp, g, h0, q2, lp2, g2, p2, h1, k_acc)

        # ---- quadraticity probe ------------------------------------------
        def probe_body(carry, k):
            q_s, lp_s, g_s, eps, acc_avg, t = carry
            (qn, lpn, gn), acc, _ = exp_proposal(q_s, lp_s, g_s, eps, k)
            tt = t + 1.0
            eps_next = jnp.clip(
                eps * jnp.exp(PILOT_GAIN * (acc - TARGET_ACCEPT)), 1e-6, EPS_CAP
            )
            acc_next = (acc_avg * t + acc) / tt
            return (qn, lpn, gn, eps_next, acc_next, tt), None

        probe_out, _ = jax.lax.scan(
            probe_body,
            (q_w, lp_w, g_w, jnp.float64(PROBE_EPS0), jnp.float64(0.0), jnp.float64(0.0)),
            jax.random.split(k_probe, PILOT_STEPS),
        )
        _, _, _, eps_exp, acc_exp, _ = probe_out
        use_exp = (acc_exp >= EXP_ACCEPT_MIN) & (eps_exp >= EXP_EPS_MIN)

        return (
            warm_end, q_w, lp_w, g_w, ims, jnp.clip(jnp.exp(log_eps_avg), 1e-4, 1.0),
            eps_exp, use_exp, acc_exp, mu, evecs, prec,
            k_ext, k_samp,
        )

    master_key = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master_key)
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)
    out = jax.jit(jax.vmap(one_chain))(chain_keys, q_init)
    carry_np = tuple(np.asarray(y) for y in out[0])
    rest_np = tuple(np.asarray(x) for x in out[1:])
    return (carry_np,) + rest_np


# ---------------------------------------------------------------------------
# Optional warm-up extension for the leapfrog fallback.
# ---------------------------------------------------------------------------
def _extend_warmup(counted_target, dim, warm, n_warmup):
    warm_end, k_ext = warm[0], warm[12]
    n_leapfrog = N_LEAPFROG

    def one_chain(keys, carry):
        n_ext = keys.shape[0]
        (new_carry, _), _ = _warmup_scan(
            counted_target, dim, n_leapfrog, n_ext, carry, keys,
        )
        return new_carry

    keys = jnp.asarray(k_ext)
    # warm_end is a tuple of per-chain leaves; rebuild a batched carry.
    carry = tuple(jnp.asarray(x) for x in warm_end)
    out = jax.jit(jax.vmap(one_chain))(keys, carry)
    return tuple(np.asarray(x) for x in out)


# ---------------------------------------------------------------------------
# Phase 2: main sampling with the selected kernel.
# ---------------------------------------------------------------------------
def _sample(counted_target, dim, mode, warm, n_samples):
    (_, q_w, lp_w, g_w, ims, eps_lf, eps_exp, _, _, mu, evecs, prec,
     _, k_samp) = warm
    q0 = jnp.asarray(q_w, dtype=jnp.float64)
    lp0 = jnp.asarray(lp_w, dtype=jnp.float64)
    g0 = jnp.asarray(g_w, dtype=jnp.float64)
    eps = jnp.asarray(eps_exp if mode == "exp" else eps_lf, dtype=jnp.float64)
    ims = jnp.asarray(ims, dtype=jnp.float64)
    mu = jnp.asarray(mu, dtype=jnp.float64)
    evecs = jnp.asarray(evecs, dtype=jnp.float64)
    prec = jnp.asarray(prec, dtype=jnp.float64)
    chain_keys = jnp.asarray(k_samp)

    def one_chain(key, q_i, lp_i, g_i, eps_i, ims_i, evecs_i, mu_i, prec_i):
        sq_i = jnp.sqrt(prec_i)

        def quad_flow(q, p, t):
            z = evecs_i.T @ (q - mu_i)
            w = evecs_i.T @ p
            ce = jnp.cos(t * sq_i)
            se = jnp.sin(t * sq_i)
            return (
                mu_i + evecs_i @ (ce * z + (se / sq_i) * w),
                evecs_i @ (-sq_i * se * z + ce * w),
            )

        def residual_force(q, g):
            return g + evecs_i @ (prec_i * (evecs_i.T @ (q - mu_i)))

        def leapfrog_diag_jit(q, p, lp, g, eps_t):
            def body(_, state):
                q_s, p_s, g_s, lp_s = state
                p_half = p_s + 0.5 * eps_t * g_s
                q_next = q_s + eps_t * (ims_i * ims_i) * p_half
                lp_next, g_next = counted_target.value_and_grad(q_next)
                p_next = p_half + 0.5 * eps_t * g_next
                return q_next, p_next, g_next, lp_next
            return jax.lax.fori_loop(0, N_LEAPFROG, body, (q, p, g, lp))

        def exp_proposal(q, lp, g, k):
            k_mom, k_acc, k_time = jax.random.split(k, 3)
            p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(p0 ** 2)
            times = eps_i * jax.random.uniform(k_time, (N_SUB,)) * 2.0

            def body(i, state):
                q_s, lp_s, g_s, p_s = state
                dt = times[i]
                p_s = p_s + 0.5 * dt * residual_force(q_s, g_s)
                q_s, p_s = quad_flow(q_s, p_s, dt)
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + 0.5 * dt * residual_force(q_s, g_s)
                return q_s, lp_s, g_s, p_s

            q2, lp2, g2, p2 = jax.lax.fori_loop(0, N_SUB, body, (q, lp, g, p0))
            h1 = -lp2 + 0.5 * jnp.sum(p2 ** 2)
            return _mh_accept(q, lp, g, h0, q2, lp2, g2, p2, h1, k_acc)

        def leap_proposal(q, lp, g, k):
            k_mom, k_acc, k_eps = jax.random.split(k, 3)
            p0 = (1.0 / ims_i) * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum((ims_i * p0) ** 2)
            eps_t = eps_i * (1.0 + LEAP_EPS_JITTER * (2.0 * jax.random.uniform(k_eps) - 1.0))
            q2, p2, g2, lp2 = leapfrog_diag_jit(q, p0, lp, g, eps_t)
            h1 = -lp2 + 0.5 * jnp.sum((ims_i * p2) ** 2)
            return _mh_accept(q, lp, g, h0, q2, lp2, g2, p2, h1, k_acc)

        proposal = exp_proposal if mode == "exp" else leap_proposal

        def step(carry, k):
            q, lp, g = carry
            (qn, lpn, gn), _, _ = proposal(q, lp, g, k)
            return (qn, lpn, gn), qn

        _, traj = jax.lax.scan(step, (q_i, lp_i, g_i), jax.random.split(key, n_samples))
        return traj

    def run_all(keys, q_i, lp_i, g_i, eps_i, ims_i, evecs_i, mu_i, prec_i):
        return jax.vmap(one_chain)(
            keys, q_i, lp_i, g_i, eps_i, ims_i, evecs_i, mu_i, prec_i
        )

    return np.asarray(
        jax.jit(run_all)(chain_keys, q0, lp0, g0, eps, ims, evecs, mu, prec),
        dtype=np.float64,
    )


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run the Krylov-Magnus exponential symplectic HMC sampler."""
    warm = _warm_and_pilot(counted_target, dim, n_warmup, n_chains, seed)
    use_exp = np.asarray(warm[7], dtype=bool)
    mode = "exp" if use_exp.mean() >= 0.5 else "leap"

    if mode == "leap" and EXTEND_WARMUP:
        new_carry = _extend_warmup(counted_target, dim, warm, n_warmup)
        q_e, lp_e, g_e, _, log_eps_avg_e, _, _, _, _, ims = new_carry
        eps_lf = jnp.clip(jnp.exp(log_eps_avg_e), 1e-4, 1.0)
        warm = list(warm)
        warm[0] = new_carry
        warm[1], warm[2], warm[3] = q_e, lp_e, g_e
        warm[4], warm[5] = ims, eps_lf
        warm = tuple(warm)

    return _sample(counted_target, dim, mode, warm, n_samples)
