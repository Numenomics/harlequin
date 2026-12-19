"""Stage 1: white-box jaxpr pass (factor DAG, Schur leaf collapse, funnel straightening).

The pass turns an opaque ``log_prob(theta)`` into a :class:`CompiledTarget` on a
reduced, straightened coordinate ``u``:

1. Trace the jaxpr, propagate per-element input dependencies through it and split
   the additive output into factors ``l_f(theta_{S_f})``. The factor cliques are
   unioned with a Hessian-probe sparsity pattern so fused primitives cannot hide a
   coupling.
2. Find the largest block ``B`` whose conditional ``theta_B | theta_rest`` is exactly
   Gaussian (block Hessian constant in ``theta_B``, negative definite) and integrate
   it out with a Schur complement. The block Hessian is read with one Hessian-vector
   product per colour of ``B``'s interaction graph (Curtis-Powell-Reid compression),
   so a diagonal block costs a single HVP.
3. Detect scale funnels ``log|d^2_c log p| ~ alpha_c - 2 gamma theta_p`` on the
   reduced target and non-centre them with a triangular map.
4. Greedy-colour the reduced interaction graph for chromatic sweeps.

Cost accounting: every number in ``CompileReport`` is in *gradient equivalents* of
the original target (a value-and-gradient call or a Hessian-vector product each
count one).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from core import CompiledTarget

# ----------------------------------------------------------------------------- jaxpr dependency analysis

_ELEMENTWISE = {
    "add", "sub", "mul", "div", "neg", "exp", "log", "log1p", "expm1", "sqrt", "rsqrt", "pow",
    "integer_pow", "square", "abs", "sign", "tanh", "logistic", "sin", "cos", "tan", "max", "min",
    "convert_element_type", "select_n", "erf", "erfc", "erf_inv", "lgamma", "digamma", "atan2",
    "exp2", "cbrt", "rem", "floor", "ceil", "round", "is_finite", "eq", "ne", "lt", "le", "gt", "ge",
    "and", "or", "not", "stop_gradient", "copy", "copy_p", "nextafter", "clamp", "add_any", "asinh",
    "acosh", "atanh", "asin", "acos", "atan", "sinh", "cosh", "logaddexp", "reduce_precision",
}
_REDUCE = {"reduce_sum", "reduce_max", "reduce_min", "reduce_prod", "argmax", "argmin", "reduce_and", "reduce_or"}


def _is_literal(v) -> bool:
    return hasattr(v, "val") and not hasattr(v, "count")


def _sub_jaxpr(eqn):
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in eqn.params:
            j = eqn.params[key]
            return j.jaxpr if hasattr(j, "jaxpr") else j, getattr(j, "consts", [])
    return None, None


def _shape(v):
    return tuple(v.aval.shape)


class _DepTracer:
    """Propagates boolean dependency masks ``var.shape + (d,)`` through a jaxpr."""

    def __init__(self, d: int):
        self.d = d

    def empty(self, shape):
        return np.zeros(tuple(shape) + (self.d,), dtype=bool)

    def full_union(self, masks, out_shape):
        u = np.zeros(self.d, dtype=bool)
        for m in masks:
            u |= m.reshape(-1, self.d).any(axis=0)
        return np.broadcast_to(u, tuple(out_shape) + (self.d,)).copy()

    def run(self, jaxpr, in_masks):
        env = {}

        def read(v):
            if _is_literal(v):
                return self.empty(np.shape(v.val))
            return env[v]

        for v, m in zip(jaxpr.invars, in_masks):
            env[v] = m
        for v in jaxpr.constvars:
            env[v] = self.empty(_shape(v))
        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            outs = self.rule(eqn, ins)
            for v, m in zip(eqn.outvars, outs):
                env[v] = m
        return [read(v) for v in jaxpr.outvars], env

    def rule(self, eqn, ins):  # noqa: C901 - one branch per primitive family
        name = eqn.primitive.name
        out_shapes = [_shape(v) for v in eqn.outvars]
        p = eqn.params
        try:
            if name in _ELEMENTWISE and len(eqn.outvars) == 1:
                shp = out_shapes[0]
                acc = self.empty(shp)
                for m in ins:
                    acc = acc | np.broadcast_to(m, shp + (self.d,)) if m.shape[:-1] in ((), shp) else acc | self.full_union([m], shp)
                return [acc]
            if name in _REDUCE:
                return [ins[0].any(axis=tuple(p["axes"]))]
            if name == "broadcast_in_dim":
                shp = tuple(p["shape"])
                m = ins[0]
                exp_shape = [1] * len(shp)
                for i, bd in enumerate(p["broadcast_dimensions"]):
                    exp_shape[bd] = m.shape[i]
                return [np.broadcast_to(m.reshape(tuple(exp_shape) + (self.d,)), shp + (self.d,)).copy()]
            if name == "reshape":
                return [ins[0].reshape(out_shapes[0] + (self.d,))]
            if name == "squeeze":
                return [np.squeeze(ins[0], axis=tuple(p["dimensions"]))]
            if name == "expand_dims":
                return [np.expand_dims(ins[0], axis=tuple(p["dimensions"]))]
            if name == "transpose":
                perm = tuple(p["permutation"]) + (len(p["permutation"]),)
                return [np.transpose(ins[0], perm)]
            if name == "slice":
                sl = tuple(
                    slice(s, e, st)
                    for s, e, st in zip(p["start_indices"], p["limit_indices"], p["strides"] or [1] * len(p["start_indices"]))
                )
                return [ins[0][sl]]
            if name == "concatenate":
                return [np.concatenate(ins, axis=p["dimension"])]
            if name == "dot_general":
                return [self._dot_general(eqn, ins)]
            if name in ("iota",):
                return [self.empty(out_shapes[0])]
            sub, _ = _sub_jaxpr(eqn)
            if sub is not None and len(sub.invars) == len(ins):
                outs, _ = self.run(sub, ins)
                return outs
        except Exception:  # pragma: no cover - fall back to the conservative rule
            pass
        return [self.full_union(ins, s) for s in out_shapes]

    def _dot_general(self, eqn, ins):
        (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
        lm, rm = ins
        letters = iter("abcdefghijklmnopqrstuvwxy")
        l_idx = [None] * (lm.ndim - 1)
        r_idx = [None] * (rm.ndim - 1)
        for a, b in zip(lb, rb):
            c = next(letters)
            l_idx[a] = r_idx[b] = c
        for a, b in zip(lc, rc):
            c = next(letters)
            l_idx[a] = r_idx[b] = c
        for i in range(len(l_idx)):
            if l_idx[i] is None:
                l_idx[i] = next(letters)
        for i in range(len(r_idx)):
            if r_idx[i] is None:
                r_idx[i] = next(letters)
        out = [l_idx[a] for a in lb] + [l_idx[i] for i in range(len(l_idx)) if i not in lb and i not in lc]
        out += [r_idx[i] for i in range(len(r_idx)) if i not in rb and i not in rc]
        ls, rs, os_ = "".join(l_idx), "".join(r_idx), "".join(out)
        l_any = lm.any(-1).astype(float)
        r_any = rm.any(-1).astype(float)
        # Constant operands with structural zeros do not create dependencies.
        lit_l, lit_r = eqn.invars
        l_nz = np.ones(l_any.shape) if not _is_literal(lit_l) else (np.asarray(lit_l.val) != 0).astype(float)
        r_nz = np.ones(r_any.shape) if not _is_literal(lit_r) else (np.asarray(lit_r.val) != 0).astype(float)
        a = np.einsum(f"{ls}z,{rs}->{os_}z", lm.astype(float), r_nz)
        b = np.einsum(f"{ls},{rs}z->{os_}z", l_nz, rm.astype(float))
        return (a + b) > 0


def extract_factor_supports(log_prob: Callable, theta0: np.ndarray) -> list[np.ndarray]:
    """Split ``log_prob`` into additive factors and return each factor's input support."""
    d = theta0.shape[0]
    closed = jax.make_jaxpr(log_prob)(jnp.asarray(theta0))
    jaxpr = closed.jaxpr
    tracer = _DepTracer(d)
    in_mask = np.eye(d, dtype=bool)
    _, env = tracer.run(jaxpr, [in_mask])
    producer = {}
    for eqn in jaxpr.eqns:
        for v in eqn.outvars:
            producer[v] = eqn

    supports: list[np.ndarray] = []

    def mask(v):
        return tracer.empty(np.shape(v.val)) if _is_literal(v) else env[v]

    def walk(v, depth=0):
        """``v`` is (an array whose elements are) summed into the log density."""
        if _is_literal(v) or depth > 200:
            return
        eqn = producer.get(v)
        m = mask(v)
        if eqn is not None:
            name = eqn.primitive.name
            ins = eqn.invars
            if name in ("add", "sub", "add_any") and all(
                _is_literal(x) or _shape(x) in ((), _shape(v)) for x in ins
            ):
                for x in ins:
                    if not _is_literal(x) and _shape(x) == _shape(v):
                        walk(x, depth + 1)
                    elif not _is_literal(x):
                        supports.append(mask(x).reshape(-1, d).any(axis=0))
                return
            if name in ("neg", "convert_element_type", "copy", "copy_p"):
                walk(ins[0], depth + 1)
                return
            if name == "reduce_sum":
                walk(ins[0], depth + 1)
                return
            if name == "mul" and len(ins) == 2:
                const = [x for x in ins if _is_literal(x) or not mask(x).any()]
                var = [x for x in ins if not (_is_literal(x) or not mask(x).any())]
                if len(const) == 1 and len(var) == 1 and _shape(var[0]) == _shape(v):
                    walk(var[0], depth + 1)
                    return
        for row in m.reshape(-1, d):
            if row.any():
                supports.append(row.copy())

    walk(jaxpr.outvars[0])
    uniq = {tuple(np.flatnonzero(s)) for s in supports}
    out = []
    for t in sorted(uniq, key=lambda t: (len(t), t)):
        s = np.zeros(d, dtype=bool)
        s[list(t)] = True
        out.append(s)
    return out


def clique_adjacency(supports: list[np.ndarray], d: int) -> np.ndarray:
    a = np.zeros((d, d), dtype=bool)
    for s in supports:
        idx = np.flatnonzero(s)
        a[np.ix_(idx, idx)] = True
    np.fill_diagonal(a, False)
    return a


def greedy_color(adj: np.ndarray) -> np.ndarray:
    """Largest-degree-first greedy colouring; returns a colour per vertex."""
    d = adj.shape[0]
    order = np.argsort(-adj.sum(1), kind="stable")
    color = -np.ones(d, dtype=int)
    for i in order:
        used = set(color[adj[i]].tolist())
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return color


# ----------------------------------------------------------------------------- compile report


@dataclass
class CompileReport:
    n_factors: int = 0
    factor_supports: list = field(default_factory=list)
    adjacency: np.ndarray | None = None
    collapsed_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    collapse_colors: int = 0
    funnels: list = field(default_factory=list)  # (parent, child, gamma, alpha, r2)
    chromatic_number: int = 0
    probe_evals: int = 0  # gradient equivalents spent compiling
    eval_cost: int = 1  # gradient equivalents per log_prob_u value-and-gradient


# ----------------------------------------------------------------------------- Schur collapse


def _hessian_cost(d: int) -> int:
    return d  # jacfwd(grad): d Hessian-vector products


def find_gaussian_block(log_prob, theta0, key, n_probes=3, n_perturb=3, tol=1e-8, spread=1.0):
    """Largest block ``B`` in which ``log_prob`` is exactly quadratic.

    A coordinate first has to keep its own curvature ``H_ii`` when it alone moves
    (``d`` Hessian-vector products per perturbation). The survivors are then moved
    jointly; the coordinate whose Hessian row changes most is dropped until the block
    Hessian is constant across all probes and negative definite.
    """
    d = theta0.shape[0]
    hess = jax.jit(jax.hessian(log_prob))
    grad = jax.grad(log_prob)

    @jax.jit
    def own_curv(t, delta):
        def one(i):
            e = jnp.zeros(d).at[i].set(1.0)
            return jax.jvp(grad, (t + delta[i] * e,), (e,))[1][i]
        return jax.vmap(one)(jnp.arange(d))

    cost = 0
    k_probe, k_pert, k_own = jax.random.split(key, 3)
    probes = np.asarray(theta0)[None, :] + spread * np.asarray(jax.random.normal(k_probe, (n_probes, d)))
    base_h = []
    for t in probes:
        base_h.append(np.asarray(hess(jnp.asarray(t))))
        cost += _hessian_cost(d)
    # (a) per-coordinate screen
    keep = np.ones(d, dtype=bool)
    own_keys = jax.random.split(k_own, n_probes * n_perturb)
    for m, t in enumerate(probes):
        h0 = np.diag(base_h[m])
        for r in range(n_perturb):
            delta = spread * jax.random.normal(own_keys[m * n_perturb + r], (d,))
            hp = np.asarray(own_curv(jnp.asarray(t), delta))
            cost += d
            rel = np.abs(hp - h0) / (np.abs(h0) + 1e-300)
            keep &= np.isfinite(rel) & (rel <= tol) & (h0 < 0)
    B = np.flatnonzero(keep)
    # (b) joint check, dropping one offender at a time
    pert_keys = jax.random.split(k_pert, n_probes * n_perturb)
    while B.size > 0:
        var = np.zeros(d)
        pd_ok = True
        for m, t in enumerate(probes):
            hbb0 = base_h[m][np.ix_(B, B)]
            scale = np.linalg.norm(hbb0) + 1e-300
            if not np.all(np.isfinite(hbb0)) or np.linalg.eigvalsh(-0.5 * (hbb0 + hbb0.T)).min() <= 0:
                pd_ok = False
            for r in range(n_perturb):
                tp = t.copy()
                tp[B] = tp[B] + spread * np.asarray(jax.random.normal(pert_keys[m * n_perturb + r], (B.size,)))
                hbb = np.asarray(hess(jnp.asarray(tp)))[np.ix_(B, B)]
                cost += _hessian_cost(d)
                rowdiff = np.linalg.norm(hbb - hbb0, axis=1) / scale
                var[B] = np.maximum(var[B], np.where(np.isfinite(rowdiff), rowdiff, np.inf))
        if not (var[B] > tol).any():
            return (B if pd_ok else np.zeros(0, int)), probes, base_h, cost
        B = np.delete(B, int(np.argmax(var[B])))
    return B, probes, base_h, cost


def distance2_colors(adj_BB):
    nb = adj_BB.shape[0]
    if nb == 0:
        return 0
    a1 = (adj_BB | np.eye(nb, dtype=bool)).astype(int)
    adj2 = (a1 @ a1) > 0
    np.fill_diagonal(adj2, False)
    return int(greedy_color(adj2).max()) + 1


def prune_hubs(B, adj):
    """Drop hub coordinates from ``B`` while that at least halves the HVP colour count.

    A hub (e.g. a group mean shared by every leaf) puts all its neighbours at distance
    two of each other and forces one HVP per leaf; keeping it sampled instead leaves a
    diagonal block that one HVP reads.
    """
    B = np.asarray(B)
    while B.size > 1:
        chi = distance2_colors(adj[np.ix_(B, B)])
        deg = adj[np.ix_(B, B)].sum(1)
        h = int(np.argmax(deg))
        B2 = np.delete(B, h)
        chi2 = distance2_colors(adj[np.ix_(B2, B2)])
        if 1 + chi2 <= 0.5 * (1 + chi):
            B = B2
        else:
            break
    return B


def make_schur_collapse(log_prob, d_total, B, adj_BB):
    """Return (log_marg(theta_rest), sample_B(theta_rest, key), n_colors)."""
    R = np.setdiff1d(np.arange(d_total), B)
    B_j, R_j = jnp.asarray(B), jnp.asarray(R)
    nb = B.size
    # Curtis-Powell-Reid compression needs a distance-2 colouring: two columns may share
    # a colour only if no row has a nonzero in both.
    a1 = (adj_BB | np.eye(nb, dtype=bool)).astype(int)
    adj2 = (a1 @ a1) > 0
    np.fill_diagonal(adj2, False)
    colors = greedy_color(adj2) if nb > 0 else np.zeros(0, int)
    n_col = int(colors.max()) + 1 if nb else 0
    col_mask = np.stack([(colors == c) for c in range(n_col)]).astype(float) if nb else np.zeros((0, 0))
    # entry (i, j) of H_BB is read from the HVP with the colour of j, at row i
    pattern = adj_BB | np.eye(nb, dtype=bool)
    col_of = colors

    def full(theta_r, theta_b):
        return jnp.zeros(d_total).at[R_j].set(theta_r).at[B_j].set(theta_b)

    def lp_b(theta_b, theta_r):
        return log_prob(full(theta_r, theta_b))

    grad_b = jax.grad(lp_b)

    def gaussian_params(theta_r):
        zero = jnp.zeros(nb)
        g = grad_b(zero, theta_r)
        hv = jnp.stack(
            [jax.jvp(lambda tb: grad_b(tb, theta_r), (zero,), (jnp.asarray(col_mask[c]),))[1] for c in range(n_col)]
        )  # (n_col, nb): hv[c, i] = sum_{j in colour c} H[i, j]
        H = jnp.where(jnp.asarray(pattern), hv[jnp.asarray(col_of)].T, 0.0)  # H[i, j] = hv[colour(j), i]
        Q = -0.5 * (H + H.T)
        L = jnp.linalg.cholesky(Q)
        return g, Q, L

    def log_marg(theta_r):
        # Evaluate at the exact conditional mode (one Newton step is exact for a
        # quadratic block). Using the anchor value plus g^T Q^{-1} g / 2 instead
        # cancels two huge terms when the anchor sits far from the mode.
        g, Q, L = gaussian_params(theta_r)
        mode = jax.scipy.linalg.cho_solve((L, True), g)
        return lp_b(mode, theta_r) - jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * nb * jnp.log(2.0 * jnp.pi)

    def sample_b(theta_r, key):
        g, Q, L = gaussian_params(theta_r)
        mean = jax.scipy.linalg.cho_solve((L, True), g)
        z = jax.random.normal(key, (nb,))
        return mean + jax.scipy.linalg.solve_triangular(L.T, z, lower=False)

    return log_marg, sample_b, R, n_col


# ----------------------------------------------------------------------------- funnel detection


def detect_funnels(log_prob, theta0, adj, key, n_probes=16, spread=1.5, min_gamma=0.15, min_r2=0.85):
    d = theta0.shape[0]
    hess = jax.jit(jax.vmap(jax.hessian(log_prob)))
    probes = np.asarray(theta0)[None, :] + spread * np.asarray(jax.random.normal(key, (n_probes, d)))
    H = np.asarray(hess(jnp.asarray(probes)))
    cost = n_probes * d
    diag = np.abs(np.diagonal(H, axis1=1, axis2=2))
    y = np.log(np.maximum(diag, 1e-300))
    cand = []
    for c in range(d):
        best = None
        for p in np.flatnonzero(adj[c]):
            x = probes[:, p]
            X = np.column_stack([np.ones(n_probes), x])
            coef, *_ = np.linalg.lstsq(X, y[:, c], rcond=None)
            resid = y[:, c] - X @ coef
            ss = np.sum((y[:, c] - y[:, c].mean()) ** 2)
            r2 = 1.0 - resid @ resid / ss if ss > 1e-12 else 0.0
            gamma = -0.5 * coef[1]
            if abs(gamma) > min_gamma and r2 > min_r2 and (best is None or r2 > best[4]):
                best = (int(p), c, float(gamma), float(coef[0]), float(r2))
        if best is not None:
            cand.append(best)
    # keep an acyclic two-level forest: a parent is never itself straightened
    funnels, children = [], set()
    for f in sorted(cand, key=lambda f: -f[4]):
        p, c = f[0], f[1]
        if p in children or c in {g[0] for g in funnels}:
            continue
        funnels.append(f)
        children.add(c)
    return funnels, cost


# ----------------------------------------------------------------------------- compiler entry point


def compile_target(
    log_prob: Callable,
    theta0,
    key,
    *,
    lower=None,
    upper=None,
    collapse: bool = True,
    straighten: bool = True,
    white_box: bool = True,
) -> tuple[CompiledTarget, CompileReport]:
    """Run Stage 1. With ``white_box=False`` the result is the identity compilation."""
    theta0 = np.asarray(theta0, dtype=float)
    d_total = theta0.size
    rep = CompileReport()
    k_hess, k_fun, k_adj = jax.random.split(key, 3)

    # 0. boundary maps (folded into the density before anything else)
    lower = np.full(d_total, -np.inf) if lower is None else np.asarray(lower, float)
    upper = np.full(d_total, np.inf) if upper is None else np.asarray(upper, float)
    has_lo, has_hi = np.isfinite(lower), np.isfinite(upper)
    bounded = has_lo | has_hi

    def to_constrained(t):
        lo_only = jnp.asarray(lower) + jnp.exp(t)
        hi_only = jnp.asarray(upper) - jnp.exp(t)
        both = jnp.asarray(lower) + (jnp.asarray(upper) - jnp.asarray(lower)) * jax.nn.sigmoid(t)
        x = jnp.where(has_lo & has_hi, both, jnp.where(has_lo, lo_only, jnp.where(has_hi, hi_only, t)))
        lj_both = jnp.log(jnp.asarray(upper) - jnp.asarray(lower)) + jax.nn.log_sigmoid(t) + jax.nn.log_sigmoid(-t)
        lj = jnp.where(has_lo & has_hi, lj_both, jnp.where(bounded, t, 0.0))
        return x, jnp.sum(jnp.where(bounded, lj, 0.0))

    def to_unconstrained(x):
        x = jnp.asarray(x)
        lo_only = jnp.log(x - jnp.asarray(lower))
        hi_only = jnp.log(jnp.asarray(upper) - x)
        r = (x - jnp.asarray(lower)) / (jnp.asarray(upper) - jnp.asarray(lower))
        both = jnp.log(r) - jnp.log1p(-r)
        return jnp.where(has_lo & has_hi, both, jnp.where(has_lo, lo_only, jnp.where(has_hi, hi_only, x)))

    if bounded.any():
        def lp_unc(t):
            x, lj = to_constrained(t)
            return log_prob(x) + lj
        t0 = np.asarray(to_unconstrained(np.clip(theta0, lower + 1e-6, upper - 1e-6)))
    else:
        lp_unc = log_prob
        t0 = theta0

    # 1. factor supports + Hessian-probe sparsity
    if white_box:
        supports = extract_factor_supports(lp_unc, t0)
        rep.n_factors = len(supports)
        rep.factor_supports = supports
        adj = clique_adjacency(supports, d_total)
    else:
        adj = np.ones((d_total, d_total), dtype=bool)
        np.fill_diagonal(adj, False)

    B = np.zeros(0, int)
    if white_box and collapse:
        B, probes, base_h, cost = find_gaussian_block(lp_unc, t0, k_hess)
        rep.probe_evals += cost
        hp = np.zeros((d_total, d_total), dtype=bool)
        for h in base_h:
            hp |= np.abs(h) > 1e-10
        np.fill_diagonal(hp, False)
        adj |= hp
        B = B[~bounded[B]] if B.size else B
        # a block that is the whole problem has nothing left to condition on: keep it
        if B.size == d_total:
            B = np.zeros(0, int)
    rep.adjacency = adj

    if B.size > 0:
        B = prune_hubs(B, adj)
        log_marg, sample_b, R, n_col = make_schur_collapse(lp_unc, d_total, B, adj[np.ix_(B, B)])
        rep.collapsed_idx = B
        rep.collapse_colors = n_col
        rep.eval_cost = 2 + n_col  # gradient at the anchor, n_col HVPs, value at the mode
    else:
        R = np.arange(d_total)
        log_marg = lp_unc
        sample_b = None
    d_red = R.size
    adj_r = adj[np.ix_(R, R)].copy()
    # integrating B couples every pair of its neighbours
    for i in range(d_red):
        for j in range(d_red):
            if i != j and B.size and adj[R[i], B].any() and adj[R[j], B].any():
                adj_r[i, j] = True
    r0 = jnp.asarray(t0[R])

    # 2. funnel straightening on the reduced target
    funnels = []
    if white_box and straighten and d_red > 1:
        funnels, cost = detect_funnels(log_marg, np.asarray(r0), adj_r, k_fun)
        rep.probe_evals += cost * rep.eval_cost
    rep.funnels = funnels
    par = np.array([f[0] for f in funnels], dtype=int)
    chi = np.array([f[1] for f in funnels], dtype=int)
    gam = np.array([f[2] for f in funnels])
    alp = np.array([f[3] for f in funnels])

    def forward(u):
        if len(funnels) == 0:
            return u, jnp.asarray(0.0)
        log_sd = jnp.asarray(gam) * u[jnp.asarray(par)] - 0.5 * jnp.asarray(alp)
        th = u.at[jnp.asarray(chi)].set(u[jnp.asarray(chi)] * jnp.exp(log_sd))
        return th, jnp.sum(log_sd)

    def inverse(th):
        if len(funnels) == 0:
            return th
        log_sd = jnp.asarray(gam) * th[jnp.asarray(par)] - 0.5 * jnp.asarray(alp)
        return th.at[jnp.asarray(chi)].set(th[jnp.asarray(chi)] * jnp.exp(-log_sd))

    def log_prob_u(u):
        th, ld = forward(u)
        return log_marg(th) + ld

    def sample_collapsed(u, key):
        th_r, _ = forward(u)
        t_full = jnp.zeros(d_total).at[jnp.asarray(R)].set(th_r)
        if sample_b is not None:
            t_full = t_full.at[jnp.asarray(B)].set(sample_b(th_r, key))
        x, _ = to_constrained(t_full) if bounded.any() else (t_full, 0.0)
        return x

    # 3. chromatic colouring of the reduced graph
    colors = greedy_color(adj_r) if d_red > 0 else np.zeros(0, int)
    n_colors = int(colors.max()) + 1 if d_red else 0
    rep.chromatic_number = n_colors
    groups = tuple(jnp.asarray(np.flatnonzero(colors == c)) for c in range(n_colors))
    # The partial-DAG blanket of a colour is evaluated with the full reduced density.
    # This is exact (only the cost differs) because Schur collapse and funnel maps merge
    # factors, and re-slicing the jaxpr after those transforms is not implemented.
    blankets = tuple(log_prob_u for _ in groups)

    ct = CompiledTarget(
        dim_total=d_total,
        dim_reduced=d_red,
        active_idx=jnp.asarray(R),
        collapsed_idx=jnp.asarray(B),
        forward_bijection=forward,
        inverse_bijection=inverse,
        log_prob_u=log_prob_u,
        sample_collapsed=sample_collapsed,
        color_groups=groups,
        blanket_log_probs=blankets,
    )
    return ct, rep


def u_init(ct: CompiledTarget, theta0) -> jnp.ndarray:
    return ct.inverse_bijection(jnp.asarray(np.asarray(theta0, float))[ct.active_idx])
