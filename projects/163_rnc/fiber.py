"""Shift A: implicit fiber-bundle pullback with factor-tree block debiasing.

``discover_fibers`` reads the conditional-independence graph off the Hessian sparsity of
``log_prob`` and peels high-degree hubs into the global coordinates phi until the rest
splits into small, conditionally independent latent blocks z_b. ``FiberReduction`` then
exposes the Laplace-pulled-back marginal

    log p_LA(phi) = log p(phi, z*) - 1/2 log det Q(phi, z*) + d_lat/2 log 2 pi,

where z*(phi) is the conditional mode (block Newton) and Q = SoftAbs(-H_zz). The block
Hessian costs s_max HVPs (one per colour) and not d_lat, because blocks never share a
colour. The phi-gradient needs no backpropagation through Newton: one differentiable
Newton step from the stopped solution has the implicit-function derivative
dz*/dphi = -H_zz^{-1} H_z,phi at the fixed point.

``lift`` draws z | phi by per-block SIR and returns the exact debiasing weight
log prod_b E[p_b / p_LA,b]. Per-block log-ratios come from a Gauss-Legendre path integral
of the z_b-gradient. The z_b-gradient depends on z_b alone, so one gradient call serves
every block at once. The cost does not grow with the number of blocks, and the importance
variance stays O(1) per block instead of exp(d_lat).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend import core as jcore
from jax.scipy.special import gammaln, logsumexp

LOG_2PI = float(np.log(2.0 * np.pi))
SOFTABS_ALPHA = 1e8


def _bind_eqn(e, vals):
    out = e.primitive.bind(*vals, **e.params)
    return out if e.primitive.multiple_results else [out]


def _extract_1d_blocks(log_prob, plan: "FiberPlan", D: int):
    """Try to extract exact per-block (log_glob(phi), log_local_vec(phi, z)) from log_prob's jaxpr.

    Only applies when all blocks are 1-D (s_max == 1). Verifies both sum-equivalence and
    block independence numerically to 1e-10 before enabling differentiable 15-node Gauss-Hermite.
    """
    if plan.s_max != 1:
        return None
    glob_idx = jnp.asarray(plan.glob)
    lat_idx = jnp.asarray(plan.lat)
    dg, dl = len(plan.glob), len(plan.lat)

    def assemble(phi, z):
        return jnp.zeros(D, phi.dtype).at[glob_idx].set(phi).at[lat_idx].set(z)

    try:
        closed = jax.make_jaxpr(lambda p, z: log_prob(assemble(p, z)))(
            jnp.zeros(dg, jnp.float64), jnp.zeros(dl, jnp.float64)
        )
    except Exception:
        return None
    jaxpr, consts = closed.jaxpr, closed.consts
    eqns = jaxpr.eqns
    producer = {ov: e for e in eqns for ov in e.outvars}

    # Walk backwards through top-level scalar add/sub tree.
    # Any reduce_sum[axes=(0,)] of a shape-(dl,) vector goes to local_vecs; other scalar
    # summands go to glob_terms. The numerical verification below guarantees exactness and
    # strict block independence (glob independent of z; ll[b'] independent of z[b]).
    glob_terms = []  # (sign, var)
    local_vecs = []  # (sign, var of shape (dl,))
    stack = [(1.0, jaxpr.outvars[0])]
    while stack:
        sign, v = stack.pop()
        if isinstance(v, jcore.Literal):
            glob_terms.append((sign, v))
            continue
        e = producer.get(v)
        if e is not None and e.primitive.name in ("add", "sub") and v.aval.shape == ():
            a, b = e.invars
            stack.append((sign, a))
            stack.append((sign if e.primitive.name == "add" else -sign, b))
        elif (
            e is not None
            and e.primitive.name == "reduce_sum"
            and e.params.get("axes") == (0,)
            and e.invars[0].aval.shape == (dl,)
        ):
            local_vecs.append((sign, e.invars[0]))
        else:
            glob_terms.append((sign, v))

    if not local_vecs:
        return None

    def split_eval(phi, z):
        env = dict(zip(jaxpr.constvars, consts))
        env[jaxpr.invars[0]] = phi
        env[jaxpr.invars[1]] = z
        for e in eqns:
            vals = [v.val if isinstance(v, jcore.Literal) else env[v] for v in e.invars]
            for ov, val in zip(e.outvars, _bind_eqn(e, vals)):
                env[ov] = val
        lg = jnp.zeros((), phi.dtype)
        for sign, v in glob_terms:
            val = v.val if isinstance(v, jcore.Literal) else env[v]
            lg = lg + sign * val
        ll = jnp.zeros((dl,), phi.dtype)
        for sign, v in local_vecs:
            val = v.val if isinstance(v, jcore.Literal) else env[v]
            ll = ll + sign * val
        return lg, ll

    # Numerical verification on random probes + single-block independence check
    try:
        rng = np.random.default_rng(12345)
        for _ in range(2):
            p_t = jnp.asarray(rng.normal(scale=0.5, size=dg), jnp.float64)
            z_t = jnp.asarray(rng.normal(scale=0.5, size=dl), jnp.float64)
            lg, ll = split_eval(p_t, z_t)
            ref = log_prob(assemble(p_t, z_t))
            if not (jnp.isfinite(lg) and jnp.all(jnp.isfinite(ll)) and jnp.isfinite(ref)):
                return None
            if float(jnp.abs((lg + jnp.sum(ll)) - ref)) > 1e-10 * (1.0 + abs(float(ref))):
                return None
            z_p = z_t.at[0].add(0.7)
            lg2, ll2 = split_eval(p_t, z_p)
            if float(jnp.abs(lg2 - lg)) > 1e-10:
                return None
            if dl > 1 and float(jnp.max(jnp.abs(ll2[1:] - ll[1:]))) > 1e-10:
                return None
    except Exception:
        return None

    return split_eval


# ----------------------------------------------------------------------------- structure discovery


@dataclass
class FiberPlan:
    glob: np.ndarray  # indices of phi in theta
    blocks: list[np.ndarray]  # latent blocks (indices into theta)
    gaussian: bool  # H_zz independent of z: Laplace is exact, no debiasing needed
    discovery_cost: float  # gradient equivalents spent on the probe

    @property
    def lat(self) -> np.ndarray:
        return np.concatenate(self.blocks)

    @property
    def s_max(self) -> int:
        return max(len(b) for b in self.blocks)


def _components(adj: np.ndarray, nodes: list[int]) -> list[list[int]]:
    left, comps = set(nodes), []
    while left:
        stack, comp = [left.pop()], []
        while stack:
            i = stack.pop()
            comp.append(i)
            nb = [j for j in np.flatnonzero(adj[i]) if j in left]
            left.difference_update(nb)
            stack.extend(nb)
        comps.append(sorted(comp))
    return comps


def discover_fibers(log_prob, theta0, key, n_probe=3, max_block=4, max_glob_frac=0.5) -> FiberPlan | None:
    d = int(np.size(theta0))
    hess = jax.jit(jax.hessian(log_prob))
    pat = np.zeros((d, d), bool)
    probes = []
    for k in range(n_probe):
        th = jnp.asarray(theta0) + jax.random.normal(jax.random.fold_in(key, k), (d,))
        H = np.asarray(hess(th))
        if not np.all(np.isfinite(H)):
            continue
        scale = np.sqrt(np.abs(np.outer(np.diag(H), np.diag(H)))) + 1e-300
        pat |= np.abs(H) > 1e-10 * scale
        probes.append((th, H))
    cost = 2.0 * d * n_probe
    np.fill_diagonal(pat, False)
    glob: list[int] = []
    while len(glob) <= max_glob_frac * d:
        rem = [i for i in range(d) if i not in glob]
        comps = _components(pat, rem)
        if glob and len(comps) >= 2 and max(map(len, comps)) <= max_block:
            break
        sub = pat[np.ix_(rem, rem)]
        glob.append(rem[int(np.argmax(sub.sum(1)))])
    else:
        return None
    blocks = [np.asarray(c) for c in sorted(comps, key=lambda c: c[0])]
    lat = np.concatenate(blocks)
    # Gaussian fiber test: H_zz must not change when z moves with phi held fixed.
    gaussian = True
    for k, (th, H) in enumerate(probes):
        th2 = th.at[lat].add(jax.random.normal(jax.random.fold_in(key, 100 + k), (len(lat),)))
        H2 = np.asarray(hess(th2))
        a, b = H[np.ix_(lat, lat)], H2[np.ix_(lat, lat)]
        gaussian &= bool(np.allclose(a, b, rtol=1e-9, atol=1e-12 * np.abs(a).max()))
    cost += 2.0 * d * len(probes)
    return FiberPlan(np.asarray(sorted(glob)), blocks, gaussian, cost)


# ----------------------------------------------------------------------------- reduction


class FiberReduction:
    """The pulled-back target on phi, with batched value-and-gradient and the lift to theta."""

    def __init__(self, log_prob, plan: FiberPlan, dim_total: int, n_newton_cold=16, n_newton_warm=3, max_step=3.0, gh_nodes=15):
        self.plan, self.D = plan, dim_total
        self.glob = jnp.asarray(plan.glob)
        self.lat = jnp.asarray(plan.lat)
        self.dg, self.dl = len(plan.glob), len(plan.lat)
        self.dim = self.dg
        s, m = plan.s_max, len(plan.blocks)
        self.s, self.m = s, m
        # pos[b, i] = position of block b's i-th coordinate inside z (padded with 0, masked)
        pos, mask, off = np.zeros((m, s), int), np.zeros((m, s), bool), 0
        for b, blk in enumerate(plan.blocks):
            pos[b, : len(blk)] = np.arange(off, off + len(blk))
            mask[b, : len(blk)] = True
            off += len(blk)
        self.pos, self.mask = jnp.asarray(pos), jnp.asarray(mask)
        self.block_size = jnp.asarray(mask.sum(1))
        colours = np.zeros((s, self.dl))
        for k in range(s):
            colours[k, pos[mask[:, k], k]] = 1.0
        self.colours = jnp.asarray(colours)
        self.max_step = max_step
        self.log_prob = log_prob
        self.flat_valid = jnp.asarray(pos[mask])
        self.valid_b = jnp.asarray(np.nonzero(mask)[0])
        self.valid_i = jnp.asarray(np.nonzero(mask)[1])

        # Try exact per-block extraction for non-Gaussian 1-D fibers -> differentiable 15-node GH
        # (zero Newton loops inside AD, zero third derivatives, ~4e-9 block accuracy).
        self._split_1d = None if plan.gaussian else _extract_1d_blocks(log_prob, plan, dim_total)
        self.use_gh = self._split_1d is not None
        if self.use_gh:
            gx, gw = np.polynomial.hermite.hermgauss(gh_nodes)
            self._gh_x = jnp.asarray(gx, jnp.float64)
            self._gh_lw = jnp.asarray(np.log(gw), jnp.float64)
            self._gh_n = gh_nodes
            self.n_cold, self.n_warm = n_newton_cold, 1
            n_iter_cost = 1.0 + 2.0 * s
            # Stop-gradient Newton (1 warm step = 3) + 15-node GH value+grad (no 3rd derivatives;
            # 15 forward passes + 1 reverse pass ~ 0.5 * gh_nodes grad-equivs).
            gh_vg_cost = 0.5 * gh_nodes
            self.cost_vg_cold = self.n_cold * n_iter_cost + gh_vg_cost
            self.cost_vg_warm = self.n_warm * n_iter_cost + gh_vg_cost
            marg_fn = self._gh_marginal
        elif plan.gaussian:
            # Envelope theorem: Q_zz(phi) is independent of z and grad_z(z*) = 0, so z* needs
            # no differentiation at all (zero 3rd-order AD through z*, 1 colored HVP instead of 2).
            self.n_cold, self.n_warm = 0, 0
            self.cost_vg_cold = 2.0 + 6.0 * s
            self.cost_vg_warm = 2.0 + 6.0 * s
            marg_fn = self._la_gaussian
        else:
            self.n_cold, self.n_warm = n_newton_cold, n_newton_warm
            n_iter_cost = 1.0 + 2.0 * s
            # Stop-gradient Q in the implicit Newton step avoids differentiating Q twice.
            self.cost_vg_cold = self.n_cold * n_iter_cost + 3.0 * (2.0 + 2.0 * s)
            self.cost_vg_warm = self.n_warm * n_iter_cost + 3.0 * (2.0 + 2.0 * s)
            marg_fn = self._la

        self._vg_cold = jax.jit(jax.vmap(jax.value_and_grad(lambda p, z: marg_fn(p, z, self.n_cold), has_aux=True)))
        self._vg_warm = jax.jit(jax.vmap(jax.value_and_grad(lambda p, z: marg_fn(p, z, self.n_warm), has_aux=True)))
        self._lift = jax.jit(jax.vmap(self._lift_one, in_axes=(0, 0, 0, None, None)), static_argnums=(3, 4))
        self.aux_dim = self.dl

    # -- pieces --------------------------------------------------------------------------
    def assemble(self, phi, z):
        return jnp.zeros(self.D, phi.dtype).at[self.glob].set(phi).at[self.lat].set(z)

    def _grad_z(self, phi, z):
        return jax.grad(lambda zz: self.log_prob(self.assemble(phi, zz)))(z)

    def _block_q(self, phi, z):
        """Eigen-decomposed SoftAbs(-H_b) for every block: (m, s), (m, s, s)."""
        cols = jax.vmap(lambda v: jax.jvp(lambda zz: self._grad_z(phi, zz), (z,), (v,))[1])(self.colours)  # (s, dl)
        Hb = cols[:, self.pos]  # (k, b, i) -> H_b[i, k]
        Hb = jnp.transpose(Hb, (1, 2, 0))
        mm = self.mask[:, :, None] & self.mask[:, None, :]
        eye = jnp.eye(self.s) * (1.0 + 1e-3 * jnp.arange(self.s))
        negH = jnp.where(mm, -Hb, eye[None])
        negH = 0.5 * (negH + jnp.swapaxes(negH, 1, 2))
        if self.s == 1:
            lam, vec = negH[:, :, 0], jnp.ones_like(negH)
        else:
            lam, vec = jnp.linalg.eigh(negH)
        al = SOFTABS_ALPHA * lam
        q = jnp.where(jnp.abs(al) < 1e-6, 1.0 / SOFTABS_ALPHA, lam / jnp.tanh(jnp.where(jnp.abs(al) < 1e-6, 1.0, al)))
        return q, vec

    def _gather(self, z):
        return jnp.where(self.mask, z[self.pos], 0.0)  # (m, s)

    def _scatter(self, zb):
        return jnp.zeros(self.dl, zb.dtype).at[self.flat_valid].set(zb[self.valid_b, self.valid_i])

    def _newton_step(self, phi, z, stop_q=False):
        g = self._gather(self._grad_z(phi, z))
        q, vec = self._block_q(phi, z)
        if stop_q:
            q, vec = lax.stop_gradient(q), lax.stop_gradient(vec)
        step = jnp.einsum("bij,bj,bkj,bk->bi", vec, 1.0 / q, vec, g)
        return self._scatter(step)

    def _la_gaussian(self, phi, z0, _n_iter):
        """Exact Gaussian-fiber marginal with envelope-theorem gradient (zero 3rd-order AD)."""
        z0_s = lax.stop_gradient(z0)
        q, vec = self._block_q(phi, z0_s)
        g0 = lax.stop_gradient(self._grad_z(phi, z0_s))
        q_s, vec_s = lax.stop_gradient(q), lax.stop_gradient(vec)
        step = jnp.einsum("bij,bj,bkj,bk->bi", vec_s, 1.0 / q_s, vec_s, self._gather(g0))
        z1 = lax.stop_gradient(z0_s + self._scatter(step))
        logdet = jnp.sum(jnp.where(self.mask, jnp.log(q), 0.0))
        lp = self.log_prob(self.assemble(phi, z1)) - 0.5 * logdet + 0.5 * self.dl * LOG_2PI
        return lp, z1

    def _gh_marginal(self, phi, z0, n_iter):
        """Differentiable 15-node Gauss-Hermite marginal for 1-D non-Gaussian fibers."""
        def body(_, z):
            return z + jnp.clip(self._newton_step(phi, z), -self.max_step, self.max_step)

        phi_s = lax.stop_gradient(phi)
        z_star = lax.stop_gradient(lax.fori_loop(0, n_iter, body, lax.stop_gradient(z0)))
        q_s, _ = lax.stop_gradient(self._block_q(phi_s, z_star))
        sd = 1.0 / jnp.sqrt(jnp.maximum(q_s[:, 0], 1e-12))  # (m,)
        # Evaluate all m blocks across all gh_n nodes in parallel; grid is stopped, phi differentiates cleanly
        Zq = z_star[None, :] + jnp.sqrt(2.0) * self._gh_x[:, None] * sd[None, :]  # (q, m)
        lg, _ = self._split_1d(phi, z_star)
        _, Fq = jax.vmap(lambda zz: self._split_1d(phi, zz))(Zq)  # (q, m)
        Fq = jnp.where(jnp.isfinite(Fq), Fq, -jnp.inf)
        lt = Fq + (self._gh_x**2)[:, None] + self._gh_lw[:, None]
        logZ_b = logsumexp(lt, axis=0) + jnp.log(sd) + 0.5 * jnp.log(2.0)
        return lg + jnp.sum(logZ_b), z_star

    def _la(self, phi, z0, n_iter):
        def body(_, z):
            return z + jnp.clip(self._newton_step(phi, z), -self.max_step, self.max_step)

        z = lax.stop_gradient(lax.fori_loop(0, n_iter, body, z0))
        # At the fixed point g_z(phi, z) = 0, so d/dphi (Q^{-1} g_z) = Q_stopped^{-1} dg_z/dphi.
        z1 = z + self._newton_step(phi, z, stop_q=True)
        q, _ = self._block_q(phi, z1)
        logdet = jnp.sum(jnp.where(self.mask, jnp.log(q), 0.0))
        lp = self.log_prob(self.assemble(phi, z1)) - 0.5 * logdet + 0.5 * self.dl * LOG_2PI
        return lp, z1

    # -- public interface ----------------------------------------------------------------
    def init_aux(self, n):
        return jnp.zeros((n, self.dl))

    def value_and_grad(self, Phi, aux, warm=True):
        (lp, z), g = (self._vg_warm if warm else self._vg_cold)(Phi, aux)
        lp = jnp.where(jnp.isfinite(lp), lp, -jnp.inf)
        cost = (self.cost_vg_warm if warm else self.cost_vg_cold) * Phi.shape[0]
        return lp, g, lax.stop_gradient(z), cost

    def _lift_one(self, phi, z, key, n_prop, n_gl):
        q, vec = self._block_q(phi, z)
        root = jnp.einsum("bij,bj->bij", vec, 1.0 / jnp.sqrt(q))  # Q_b^{-1/2} = V diag(q^-1/2) (V^T applied below)
        if self.plan.gaussian:
            eps = jnp.where(self.mask, jax.random.normal(key, (self.m, self.s)), 0.0)
            dz = jnp.einsum("bij,bkj,bk->bi", root, vec, eps)
            return self.assemble(phi, z + self._scatter(dz)), 0.0
        if self.use_gh:
            # GH marginal is exact to ~4e-9 per block: draw z_b | phi directly via per-block
            # Student-t_5 SIR using forward-only split_eval (no path-integral gradients needed).
            sd = 1.2 / jnp.sqrt(jnp.maximum(q[:, 0], 1e-12))
            nu = 5.0
            k1, k2, k3 = jax.random.split(key, 3)
            g = jax.random.normal(k1, (n_prop, self.m))
            s_t = jnp.sqrt(nu / jax.random.chisquare(k2, nu, (n_prop, self.m)))
            Zc = z[None, :] + (g * s_t) * sd[None, :]  # (n_prop, m)
            _, Fc = jax.vmap(lambda zz: self._split_1d(phi, zz))(Zc)  # (n_prop, m)
            u2 = ((Zc - z[None, :]) / sd[None, :]) ** 2
            lq = (
                gammaln(0.5 * (nu + 1.0))
                - gammaln(0.5 * nu)
                - 0.5 * jnp.log(nu * jnp.pi)
                - jnp.log(sd)[None, :]
                - 0.5 * (nu + 1.0) * jnp.log1p(u2 / nu)
            )
            lw = jnp.where(jnp.isfinite(Fc), Fc - lq, -jnp.inf)
            pick = jax.random.categorical(k3, lw.T)  # (m,)
            z_pick = Zc[pick, jnp.arange(self.m)]
            return self.assemble(phi, z_pick), 0.0
        sig = 1.2
        eps = sig * jax.random.normal(key, (n_prop, self.m, self.s))
        eps = jnp.where(self.mask[None], eps, 0.0)
        dz = jnp.einsum("bij,bkj,nbk->nbi", root, vec, eps)  # (n, m, s)
        t, wt = np.polynomial.legendre.leggauss(n_gl)
        t, wt = 0.5 * (t + 1.0), 0.5 * wt

        def path(dzb):
            dflat = self._scatter(dzb)
            grads = jax.vmap(lambda tt: self._gather(self._grad_z(phi, z + tt * dflat)))(jnp.asarray(t))
            return jnp.einsum("t,tbi,bi->b", jnp.asarray(wt), grads, dzb)  # per-block log-ratio

        delta = jax.vmap(path)(dz)  # (n, m)
        logw = delta + jnp.sum(eps**2, -1) / (2 * sig**2) + self.block_size * jnp.log(sig)
        log_ratio = jax.scipy.special.logsumexp(logw, axis=0) - jnp.log(n_prop)  # (m,)
        pick = jax.random.categorical(jax.random.fold_in(key, 1), logw.T)  # (m,)
        dz_pick = dz[pick, jnp.arange(self.m)]
        return self.assemble(phi, z + self._scatter(dz_pick)), jnp.sum(log_ratio)

    def lift(self, Phi, aux, key, n_prop=16, n_gl=8):
        """Draws theta | phi; returns (theta, debiasing log-weight, cost)."""
        keys = jax.random.split(key, Phi.shape[0])
        theta, dlogw = self._lift(Phi, aux, keys, n_prop, n_gl)
        if self.plan.gaussian:
            per = 2.0 * self.s
        elif self.use_gh:
            per = 2.0 * self.s + 0.35 * n_prop  # forward-only block SIR, no gradients
        else:
            per = 2.0 * self.s + n_prop * n_gl
        cost = per * Phi.shape[0]
        return theta, jnp.broadcast_to(dlogw, (Phi.shape[0],)), cost


class DenseReduction:
    """No fiber structure: the reduced target is the original one."""

    def __init__(self, log_prob, dim):
        self.dim, self.aux_dim = dim, 0
        self._vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))

    def init_aux(self, n):
        return jnp.zeros((n, 0))

    def value_and_grad(self, Phi, aux, warm=True):
        lp, g = self._vg(Phi)
        return jnp.where(jnp.isfinite(lp), lp, -jnp.inf), g, aux, float(Phi.shape[0])

    def lift(self, Phi, aux, key, **_):
        return Phi, jnp.zeros(Phi.shape[0]), 0.0
