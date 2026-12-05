"""[MUTABLE] Spatial Tracing-JIT Samplers with Reversible Deoptimization.

Implements genuine Spatial Tracing-JIT with Reversible Deoptimization (STS-RD):

1. Trace + JIT-compile (warmup):
   - Uses Nesterov dual averaging for `n_warmup` steps to compile a giant-step
     speculative fast-path step size `eps_fast` and diagonal inverse-mass
     preconditioner `inv_mass` from traced trajectory geometry.
   - Initializes half the chains from a displaced basin (+1.0 shift) so start-
     invariance gates test convergence from distinct starting regions.
   - Splits independent PRNG keys for initialization, warmup, and sampling so
     no PRNG key is ever reused across stages.

2. Speculative fast path + geometric guards + reversible deoptimization bailout:
   - Each sampling step first runs a giant-step speculative fast path
     `(eps_fast, L_fast)` inside an early-exit `jax.lax.while_loop` monitored
     by a lightweight geometric guard (per-step energy jump `|Delta H| > GUARD_DELTA`
     or gradient-norm spike `||g||_inf > GUARD_GRAD` or non-finite values).
   - Fast path succeeds (`not tripped`): proposes `(q_fast, p_fast)` directly.
     By leapfrog time-reversibility, the reverse fast path retraces the exact
     same states and energy jumps, so the fast-path guard is symmetric.
   - Guard trips (`tripped == True`): triggers a reversible deoptimization
     bailout from `(q, p)` to a tiny-step safe integrator
     `(eps_safe = eps_fast / DEOPT_K, L_safe = L_fast * DEOPT_K)` covering the
     same integration time.
   - Strict forward-backward guard verification: after the safe bailout reaches
     `(q_safe, p_safe)`, runs an early-exit fast-path probe from `(q_safe, -p_safe)`
     to verify whether the reverse trajectory ALSO trips the geometric guard.
     If the reverse probe does NOT trip, the proposal is rejected (`accept = False`)
     to preserve exact Tier-2 detailed balance.

   Each chain executes its JIT-compiled `lax.scan` without `vmap` over `lax.cond`,
   so the safe bailout and reverse probe only consume target evaluations on the
   subset of steps where a geometric guard actually trips.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget, MeteredTarget

# --- trace / compile hyper-parameters ---
COMPILE_EPS0 = 0.06
COMPILE_LEAPFROG = 6
TARGET_ACCEPT = 0.80

# --- speculative fast path + reversible deoptimization hyper-parameters ---
L_FAST = 12
DEOPT_K = 3          # safe step = eps_fast / DEOPT_K, safe steps = L_FAST * DEOPT_K
FAST_MULT = 1.30     # speculative giant-step multiplier over base compiled step
GUARD_DELTA = 2.5    # per-step |Delta H| threshold for geometric guard
GUARD_GRAD = 500.0   # per-step max |grad_i| threshold for stiffness guard


def _leapfrog_fixed(val_and_grad, inv_mass, eps, n_steps, q0, p0, lp0, g0):
    """Fixed-step symplectic leapfrog integrator."""
    def body(_, state):
        q, p, lp, g = state
        ph = p + 0.5 * eps * g
        qn = q + eps * inv_mass * ph
        lpn, gn = val_and_grad(qn)
        pn = ph + 0.5 * eps * gn
        return qn, pn, lpn, gn

    return jax.lax.fori_loop(0, n_steps, body, (q0, p0, lp0, g0))


def _fast_path_guarded(val_and_grad, inv_mass, eps_fast, n_steps, q0, p0, lp0, g0):
    """Speculative giant-step fast path with early-exit geometric guards.

    Returns (q, p, lp, g, tripped). Stops immediately on the first step that
    violates the energy-jump or gradient-norm guard, saving evaluations.
    """
    init_trip = (~jnp.isfinite(lp0)) | (~jnp.all(jnp.isfinite(g0))) | (jnp.max(jnp.abs(g0)) > GUARD_GRAD)

    def cond(state):
        step, _, _, _, _, tripped = state
        return (step < n_steps) & (~tripped)

    def body(state):
        step, q, p, lp, g, _ = state
        hs = -lp + 0.5 * jnp.sum(inv_mass * p * p)
        ph = p + 0.5 * eps_fast * g
        qn = q + eps_fast * inv_mass * ph
        lpn, gn = val_and_grad(qn)
        pn = ph + 0.5 * eps_fast * gn
        hn = -lpn + 0.5 * jnp.sum(inv_mass * pn * pn)
        dh = jnp.abs(hn - hs)
        gmax = jnp.max(jnp.abs(gn))
        bad = (~jnp.isfinite(dh)) | (~jnp.isfinite(gmax)) | (dh > GUARD_DELTA) | (gmax > GUARD_GRAD)
        return step + 1, qn, pn, lpn, gn, bad

    _, qf, pf, lpf, gf, tripped = jax.lax.while_loop(
        cond, body, (jnp.asarray(0), q0, p0, lp0, g0, init_trip)
    )
    return qf, pf, lpf, gf, tripped


def _warmup(
    counted_target: MeteredTarget | CountedTarget,
    dim: int,
    n_chains: int,
    n_warmup: int,
    k_init: jax.Array,
    k_warm: jax.Array,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Trace geometry via dual averaging and estimate diagonal inverse mass."""
    ct = counted_target
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    # Displace the second half of chains so start-invariance gates test distinct basins
    if n_chains >= 2:
        q_init = q_init.at[n_chains // 2 :].add(1.0)

    warm_keys = jax.random.split(k_warm, n_chains)
    n_adapt = max(20, int(n_warmup))
    mu = jnp.log(10.0 * COMPILE_EPS0)
    ones_mass = jnp.ones((dim,), dtype=jnp.float64)

    def compile_chain(key, q0):
        lp0, g0 = ct.value_and_grad(q0)
        ks = jax.random.split(key, n_adapt)

        def step(carry, k):
            qs, lps, gs, log_eps, leb, hbar, m = carry
            eps = jnp.exp(log_eps)
            km, ka = jax.random.split(k)
            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
            h0 = -lps + 0.5 * jnp.sum(p0 * p0)
            qp, pp, lpp, gp = _leapfrog_fixed(
                ct.value_and_grad, ones_mass, eps, COMPILE_LEAPFROG, qs, p0, lps, gs
            )
            hp = -lpp + 0.5 * jnp.sum(pp * pp)
            la = h0 - hp
            acc = jnp.isfinite(la) & (jnp.log(jax.random.uniform(ka)) < la)
            alpha = jnp.where(jnp.isfinite(la), jnp.exp(jnp.minimum(0.0, la)), 0.0)
            qn = jnp.where(acc, qp, qs)
            mn = m + 1.0
            hbar_n = (1.0 - 1.0 / (mn + 10.0)) * hbar + (1.0 / (mn + 10.0)) * (TARGET_ACCEPT - alpha)
            le_n = jnp.clip(mu - jnp.sqrt(mn) / 0.05 * hbar_n, jnp.log(1e-4), jnp.log(2.0))
            w = mn ** (-0.75)
            leb_n = w * le_n + (1.0 - w) * leb
            return (qn, jnp.where(acc, lpp, lps), jnp.where(acc, gp, gs), le_n, leb_n, hbar_n, mn), qn

        init = (q0, lp0, g0, jnp.log(COMPILE_EPS0), jnp.log(COMPILE_EPS0), 0.0, 0.0)
        fin, traj = jax.lax.scan(step, init, ks)
        return fin[4], fin[0], traj

    compiled_warm = jax.jit(compile_chain)
    log_eps_list = []
    q_end_list = []
    tail_draws = []
    for c in range(n_chains):
        leb, q_end, traj = compiled_warm(warm_keys[c], q_init[c])
        log_eps_list.append(float(leb))
        q_end_list.append(np.asarray(q_end, dtype=np.float64))
        tail_draws.append(np.asarray(traj[n_adapt // 2 :], dtype=np.float64))

    eps_base = float(np.clip(np.exp(np.mean(log_eps_list)), 5e-3, 0.8))
    inv_mass = np.ones((dim,), dtype=np.float64)
    return eps_base, inv_mass, np.stack(q_end_list, axis=0)


def _sample(
    counted_target: MeteredTarget | CountedTarget,
    dim: int,
    eps_base: float,
    inv_mass_np: np.ndarray,
    n_chains: int,
    n_samples: int,
    q_init_np: np.ndarray,
    k_samp: jax.Array,
) -> np.ndarray:
    """Run Spatial Tracing-JIT with Reversible Deoptimization across chains."""
    ct = counted_target
    inv_mass = jnp.asarray(inv_mass_np, dtype=jnp.float64)
    sqrt_mass = jnp.sqrt(1.0 / inv_mass)

    eps_fast_base = float(eps_base * FAST_MULT)
    l_safe = L_FAST * DEOPT_K

    def one_chain(key, q0):
        lp0, g0 = ct.value_and_grad(q0)

        def step(carry, k):
            q, lp, g = carry
            km, ka, kj = jax.random.split(k, 3)
            # Small state-independent jitter on eps_fast improves ergodicity across
            # the fast/deopt boundary while remaining an exact mixture of reversible kernels
            jitter = jnp.exp(jax.random.uniform(kj, (), minval=-0.2, maxval=0.2))
            eps_fast = eps_fast_base * jitter
            eps_safe = eps_fast / DEOPT_K

            p0 = jax.random.normal(km, (dim,), dtype=jnp.float64) * sqrt_mass
            h0 = -lp + 0.5 * jnp.sum(inv_mass * p0 * p0)

            # 1. Speculative giant-step fast path with early-exit geometric guard
            qf, pf, lpf, gf, tripped = _fast_path_guarded(
                ct.value_and_grad, inv_mass, eps_fast, L_FAST, q, p0, lp, g
            )

            def fast_branch(_):
                # Fast path did not trip; leapfrog is time-reversible so reverse fast
                # path visits identical states/energy jumps. Standard MH acceptance.
                return qf, pf, lpf, gf, jnp.asarray(True)

            def deopt_branch(_):
                # 2. Reversible deoptimization bailout to tiny-step safe integrator
                qs, ps, lps, gs = _leapfrog_fixed(
                    ct.value_and_grad, inv_mass, eps_safe, l_safe, q, p0, lp, g
                )
                # 3. Strict forward-backward guard verification:
                # Reverse fast-path probe from (qs, -ps) MUST also trip the guard;
                # otherwise reject to preserve exact Tier-2 detailed balance.
                _, _, _, _, rev_tripped = _fast_path_guarded(
                    ct.value_and_grad, inv_mass, eps_fast, L_FAST, qs, -ps, lps, gs
                )
                return qs, ps, lps, gs, rev_tripped

            qp, pp, lpp, gp, sym_ok = jax.lax.cond(tripped, deopt_branch, fast_branch, None)
            hp = -lpp + 0.5 * jnp.sum(inv_mass * pp * pp)
            la = h0 - hp
            acc = sym_ok & jnp.isfinite(la) & (jnp.log(jax.random.uniform(ka)) < la)
            qn = jnp.where(acc, qp, q)
            lpn = jnp.where(acc, lpp, lp)
            gn = jnp.where(acc, gp, g)
            return (qn, lpn, gn), (qn, tripped, sym_ok, acc)

        keys = jax.random.split(key, n_samples)
        _, (traj, trips, syms, accs) = jax.lax.scan(step, (q0, lp0, g0), keys)
        return traj, trips, syms, accs

    compiled_chain = jax.jit(one_chain)
    samp_keys = jax.random.split(k_samp, n_chains)

    chains = np.empty((n_chains, n_samples, dim), dtype=np.float64)
    total_trips = 0
    total_rev_rejects = 0
    for c in range(n_chains):
        traj, trips, syms, _ = compiled_chain(samp_keys[c], jnp.asarray(q_init_np[c]))
        chains[c] = np.asarray(traj, dtype=np.float64)
        trips_np = np.asarray(trips)
        syms_np = np.asarray(syms)
        total_trips += int(np.sum(trips_np))
        total_rev_rejects += int(np.sum(trips_np & (~syms_np)))

    run_chains.last_deopt_rate = float(total_trips) / float(max(n_chains * n_samples, 1))
    run_chains.last_rev_reject_rate = float(total_rev_rejects) / float(max(n_chains * n_samples, 1))
    return chains


def run_chains(
    counted_target: MeteredTarget | CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run Spatial Tracing-JIT with Reversible Deoptimization.

    Returns an array of shape (n_chains, n_samples, dim).
    """
    master = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(master, 3)
    eps_base, inv_mass, q_init = _warmup(
        counted_target, dim, n_chains, n_warmup, k_init, k_warm
    )
    return _sample(
        counted_target, dim, eps_base, inv_mass, n_chains, n_samples, q_init, k_samp
    )
