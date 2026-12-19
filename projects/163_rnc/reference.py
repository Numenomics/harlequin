"""Reference measure pi_0 for the tempering path: a defensive Gaussian mixture.

pi_0 = (1 - a) N(m0, s0^2 I) + a/K sum_k N(mu_k, c^2 H_k^{-1}), where mu_k are distinct
local modes found by a batched ascent scout and H_k is the negative Hessian there.

Geometric tempering from a broad Gaussian loses narrow modes: a mode of scale s keeps
relative mass ~ s^{d (1 - beta)} along the path, so it is extinct long before beta = 1. Laplace
components keep particles in every scouted basin for the whole path. pi_0 is a normalised
density, so every weight stays exact. The scout is the opposite of wbpce's MAP collapse:
modes seed the *reference*, while the typical set is still reached by tempering and MAMS.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore
from scipy.special import logsumexp

LOG_2PI = np.log(2.0 * np.pi)


# ----------------------------------------------------------------------------- intra-logsumexp jaxpr scouting


def _detect_lse_eqn(eqn):
    """Identify mixture logsumexp / logaddexp equations (skipping softplus = logaddexp(x, 0))."""
    if eqn.primitive.name != "custom_jvp_call":
        return None
    cj = eqn.params["call_jaxpr"].jaxpr
    prims = [e.primitive.name for e in cj.eqns]
    if len(eqn.invars) == 1 and "reduce_max" in prims and "exp" in prims and "reduce_sum" in prims and "log" in prims:
        axes = None
        for e in cj.eqns:
            if e.primitive.name == "reduce_max":
                axes = e.params.get("axes", None)
                break
        return ("logsumexp", axes)
    if len(eqn.invars) == 2 and "max" in prims and "exp" in prims and "log1p" in prims:
        for v in eqn.invars:
            if isinstance(v, jcore.Literal) and float(v.val) == 0.0:
                return None
        return ("logaddexp", None)
    return None


def _detect_inline_lse(eqns):
    """Detect inline m = reduce_max(q); s = sub(q, m); t = exp(s); u = reduce_sum(t); v = log(u); w = add(m, v).

    Returns a dict mapping the final `add` eqn index -> (input_var, axes, span_start_idx).
    """
    found = {}
    for i in range(len(eqns) - 5):
        e0, e1, e2, e3, e4, e5 = eqns[i : i + 6]
        if (
            e0.primitive.name == "reduce_max"
            and e1.primitive.name == "sub"
            and e2.primitive.name == "exp"
            and e3.primitive.name == "reduce_sum"
            and e4.primitive.name == "log"
            and e5.primitive.name == "add"
        ):
            q, m = e0.invars[0], e0.outvars[0]
            if (
                e1.invars == [q, m]
                and e2.invars == [e1.outvars[0]]
                and e3.invars == [e2.outvars[0]]
                and e4.invars == [e3.outvars[0]]
                and set(e5.invars) == {m, e4.outvars[0]}
            ):
                found[i + 5] = (q, e0.params.get("axes", None), i)
    return found


def _bind_eqn(e, vals):
    out = e.primitive.bind(*vals, **e.params)
    return out if e.primitive.multiple_results else [out]


def inspect_lse(log_prob, x0):
    """Inspect log_prob's jaxpr for mixture logsumexp/logaddexp nodes.

    Returns ``(make_tempered, branches_fn)`` where:
      - ``make_tempered(beta_in)`` rewrites mixture logsumexp(a) -> logsumexp(beta_in * a) / beta_in
        (lifting softmax weights out of float64 underflow while keeping gradient magnitudes O(1)).
      - ``branches_fn(x)`` returns the (C,) vector of branch log-densities when the top-level
        output is a single mixture logsumexp/logaddexp over 2 <= C <= 32 branches (else None).
    Returns ``(None, None)`` if no mixture logsumexp/logaddexp node is found.
    """
    try:
        closed = jax.make_jaxpr(log_prob)(jnp.asarray(x0, dtype=jnp.float64))
    except Exception:
        return None, None
    jaxpr, consts = closed.jaxpr, closed.consts
    eqns = jaxpr.eqns
    inline = _detect_inline_lse(eqns)
    has_custom = any(_detect_lse_eqn(e) is not None for e in eqns)
    if not has_custom and not inline:
        return None, None

    # Explicit top-level mixture over <= 32 branches
    branches_fn = None
    last_idx = len(eqns) - 1
    last = eqns[last_idx]
    if last.outvars[0] == jaxpr.outvars[0]:
        kind = _detect_lse_eqn(last)
        if kind is not None and kind[0] == "logsumexp":
            shp = last.invars[0].aval.shape
            if len(shp) == 1 and 2 <= shp[0] <= 32:
                def branches_fn(x):
                    env = dict(zip(jaxpr.constvars, consts))
                    env[jaxpr.invars[0]] = x
                    for e in eqns[:-1]:
                        vals = [v.val if isinstance(v, jcore.Literal) else env[v] for v in e.invars]
                        for ov, val in zip(e.outvars, _bind_eqn(e, vals)):
                            env[ov] = val
                    v = last.invars[0]
                    return v.val if isinstance(v, jcore.Literal) else env[v]
        elif kind is not None and kind[0] == "logaddexp" and last.outvars[0].aval.shape == ():
            def branches_fn(x):
                env = dict(zip(jaxpr.constvars, consts))
                env[jaxpr.invars[0]] = x
                for e in eqns[:-1]:
                    vals = [v.val if isinstance(v, jcore.Literal) else env[v] for v in e.invars]
                    for ov, val in zip(e.outvars, _bind_eqn(e, vals)):
                        env[ov] = val
                a = last.invars[0].val if isinstance(last.invars[0], jcore.Literal) else env[last.invars[0]]
                b = last.invars[1].val if isinstance(last.invars[1], jcore.Literal) else env[last.invars[1]]
                return jnp.stack([a, b])
        elif last_idx in inline:
            q_var, _, start_idx = inline[last_idx]
            shp = q_var.aval.shape
            if len(shp) == 1 and 2 <= shp[0] <= 32:
                def branches_fn(x):
                    env = dict(zip(jaxpr.constvars, consts))
                    env[jaxpr.invars[0]] = x
                    for e in eqns[:start_idx]:
                        vals = [v.val if isinstance(v, jcore.Literal) else env[v] for v in e.invars]
                        for ov, val in zip(e.outvars, _bind_eqn(e, vals)):
                            env[ov] = val
                    return q_var.val if isinstance(q_var, jcore.Literal) else env[q_var]

    # Map inline span start -> (q_var, axes, end_idx, out_var)
    inline_by_start = {st: (qv, ax, end_i, eqns[end_i].outvars[0]) for end_i, (qv, ax, st) in inline.items()}

    def make_tempered(beta_in: float):
        b_in = float(beta_in)

        def fn(x):
            env = dict(zip(jaxpr.constvars, consts))
            env[jaxpr.invars[0]] = x
            i = 0
            while i < len(eqns):
                if i in inline_by_start:
                    qv, ax, end_i, out_v = inline_by_start[i]
                    a_val = qv.val if isinstance(qv, jcore.Literal) else env[qv]
                    env[out_v] = jax.scipy.special.logsumexp(b_in * a_val, axis=ax) / b_in
                    i = end_i + 1
                    continue
                e = eqns[i]
                vals = [v.val if isinstance(v, jcore.Literal) else env[v] for v in e.invars]
                k = _detect_lse_eqn(e)
                if k is not None:
                    if k[0] == "logsumexp":
                        env[e.outvars[0]] = jax.scipy.special.logsumexp(b_in * vals[0], axis=k[1]) / b_in
                    else:
                        env[e.outvars[0]] = jnp.logaddexp(b_in * vals[0], b_in * vals[1]) / b_in
                else:
                    for ov, val in zip(e.outvars, _bind_eqn(e, vals)):
                        env[ov] = val
                i += 1
            return env[jaxpr.outvars[0]]

        return fn

    return make_tempered, branches_fn


class Reference:
    def __init__(self, m0, s0, modes=(), covs=(), a=0.5):
        self.d = len(m0)
        self.means = [np.asarray(m0, float)] + [np.asarray(m) for m in modes]
        covs = [s0**2 * np.eye(self.d)] + [np.asarray(c) for c in covs]
        self.chols = [np.linalg.cholesky(c) for c in covs]
        self.precs = [np.linalg.inv(c) for c in covs]
        k = len(modes)
        self.logw = np.log(np.array([1.0 - a] + [a / k] * k)) if k else np.zeros(1)
        self.logdets = [2 * np.sum(np.log(np.diag(L))) for L in self.chols]

    @property
    def n_modes(self):
        return len(self.means) - 1

    def sample(self, n, rng):
        comp = rng.choice(len(self.means), size=n, p=np.exp(self.logw))
        z = rng.standard_normal((n, self.d))
        out = np.empty((n, self.d))
        for k in range(len(self.means)):
            m = comp == k
            out[m] = self.means[k] + z[m] @ self.chols[k].T
        return out

    def __call__(self, X):
        """(log pi_0(X), grad log pi_0(X))."""
        lps, grads = [], []
        for m, P, ld, lw in zip(self.means, self.precs, self.logdets, self.logw):
            r = X - m
            Pr = r @ P
            lps.append(lw - 0.5 * np.sum(r * Pr, 1) - 0.5 * ld - 0.5 * self.d * LOG_2PI)
            grads.append(-Pr)
        lps = np.stack(lps)
        lp = logsumexp(lps, 0)
        resp = np.exp(lps - lp)
        return lp, np.einsum("kn,knd->nd", resp, np.stack(grads))


def _batched_ascent(vg_plain, X0, n_iter=80):
    """Adaptive-step batched gradient ascent on a plain (lp, g) = vg_plain(X) callable."""
    X = X0.copy()
    lp, g = vg_plain(X)
    step = np.full(len(X), 0.1 / (np.linalg.norm(g, axis=1) + 1e-12))
    stall = 0
    evals = len(X)
    for _ in range(n_iter):
        Xn = X + step[:, None] * g
        lpn, gn = vg_plain(Xn)
        evals += len(X)
        ok = np.isfinite(lpn) & np.all(np.isfinite(gn), 1) & (lpn > lp)
        lp_old = lp
        X = np.where(ok[:, None], Xn, X)
        lp, g = np.where(ok, lpn, lp), np.where(ok[:, None], gn, g)
        gain = np.where(ok, lpn - lp_old, 0.0)
        step = np.where(ok, step * 1.3, step * 0.4)
        stall = stall + 1 if np.nanmax(gain) < 1e-8 else 0
        if stall >= 3:
            break
    return X, lp, evals


def scout_modes(
    vg,
    X0,
    aux0,
    n_iter=150,
    tol_grad=1e-4,
    merge_maha=3.0,
    inflate=1.2,
    log_prob=None,
    beta_in_ladder=(0.1, 0.01, 0.001),
    on_cost=None,
):
    """Batched ascent with per-point adaptive steps, then finite-difference Laplace fits.

    When ``log_prob`` is supplied and its jaxpr contains mixture ``logsumexp``/``logaddexp``
    nodes, also scouts via intra-logsumexp tempering (and explicit per-branch ascent when a
    top-level mixture over <= 32 branches is exposed) before polishing all candidates at
    beta_in = 1.0. This prevents narrow high-density needle modes from vanishing to float64
    underflow outside their small basin of attraction.

    ``vg(X, aux) -> (lp, grad, aux)`` counts its own cost. Returns (modes, covs).
    """
    X_seeds = X0.copy()
    aux_seeds = np.asarray(aux0).copy()

    # White-box intra-logsumexp scouting: recover narrow mixture modes hidden by float64
    # watershed underflow, then feed their peaks into the main beta_in=1.0 polish.
    if log_prob is not None:
        make_tempered, branches_fn = inspect_lse(log_prob, X0[0])
        extra_pts = []
        extra_cost = 0.0
        if branches_fn is not None:
            n_br = int(jnp.asarray(branches_fn(jnp.asarray(X0[0]))).shape[0])
            for c in range(n_br):
                vg_c = jax.jit(jax.vmap(jax.value_and_grad(lambda x, cc=c: branches_fn(x)[cc])))

                def _vg_c(Z, fn=vg_c):
                    lv, gv = fn(jnp.asarray(Z))
                    lv, gv = np.asarray(lv), np.asarray(gv)
                    bad = ~np.isfinite(lv) | ~np.all(np.isfinite(gv), 1)
                    return np.where(bad, -np.inf, lv), np.where(bad[:, None], 0.0, gv)

                Xc, _, ev = _batched_ascent(_vg_c, X0[: min(4, len(X0))], n_iter=60)
                extra_pts.append(Xc)
                extra_cost += ev
        elif make_tempered is not None:
            n_sub = min(8, len(X0))
            for b_in in beta_in_ladder:
                fn_b = make_tempered(b_in)
                vg_b = jax.jit(jax.vmap(jax.value_and_grad(fn_b)))

                def _vg_b(Z, fn=vg_b):
                    lv, gv = fn(jnp.asarray(Z))
                    lv, gv = np.asarray(lv), np.asarray(gv)
                    bad = ~np.isfinite(lv) | ~np.all(np.isfinite(gv), 1)
                    return np.where(bad, -np.inf, lv), np.where(bad[:, None], 0.0, gv)

                Xb, _, ev = _batched_ascent(_vg_b, X0[:n_sub], n_iter=60)
                extra_pts.append(Xb)
                extra_cost += ev
        if extra_pts:
            extra_arr = np.concatenate(extra_pts, axis=0)
            X_seeds = np.concatenate([X_seeds, extra_arr], axis=0)
            pad_aux = np.zeros((len(extra_arr), aux_seeds.shape[1]), dtype=aux_seeds.dtype)
            aux_seeds = np.concatenate([aux_seeds, pad_aux], axis=0)
            if on_cost is not None:
                on_cost(extra_cost)

    X, aux = X_seeds, aux_seeds
    lp, g, aux = vg(X, aux)
    step = np.full(len(X), 0.1 / (np.linalg.norm(g, axis=1) + 1e-12))
    stall = 0
    for _ in range(n_iter):
        Xn = X + step[:, None] * g
        lpn, gn, auxn = vg(Xn, aux)
        ok = lpn > lp
        lp_old = lp
        X = np.where(ok[:, None], Xn, X)
        lp, g = np.where(ok, lpn, lp), np.where(ok[:, None], gn, g)
        aux = np.where(ok[:, None], np.asarray(auxn), np.asarray(aux))
        gain = np.where(ok, lpn - lp_old, 0.0)
        step = np.where(ok, step * 1.3, step * 0.4)
        stall = stall + 1 if np.nanmax(gain) < 1e-8 else 0
        if stall >= 3:  # every chain has stopped improving
            break
    d = X.shape[1]
    order = np.argsort(-lp)
    modes, covs, precs = [], [], []
    for i in order:
        if not np.isfinite(lp[i]):
            continue
        # central finite-difference Hessian from gradients
        hstep = 1e-4 * (1.0 + np.abs(X[i]))
        E = np.diag(hstep)
        P = np.concatenate([X[i] + E, X[i] - E])
        _, gp, _ = vg(P, np.repeat(np.asarray(aux)[i : i + 1], 2 * d, 0))
        H = (gp[:d] - gp[d:]) / (2 * hstep[:, None])
        negH = -0.5 * (H + H.T)
        lam = np.linalg.eigvalsh(negH)
        if lam.min() <= 0:  # saddle or flat: not a usable Laplace component
            continue
        if any((X[i] - m) @ Pm @ (X[i] - m) < merge_maha**2 for m, Pm in zip(modes, precs)):
            continue
        modes.append(X[i].copy())
        precs.append(negH)
        covs.append(inflate**2 * np.linalg.inv(negH))
    return modes, covs
