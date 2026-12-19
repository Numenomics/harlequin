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

LOG_2PI = float(np.log(2.0 * np.pi))
SOFTABS_ALPHA = 1e8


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

    def __init__(self, log_prob, plan: FiberPlan, dim_total: int, n_newton_cold=40, n_newton_warm=6, max_step=3.0):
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
        self.n_cold, self.n_warm = (0, 0) if plan.gaussian else (n_newton_cold, n_newton_warm)  # Gaussian: the differentiable step is exact
        self.max_step = max_step
        self.log_prob = log_prob
        self.flat_valid = jnp.asarray(pos[mask])
        self.valid_b = jnp.asarray(np.nonzero(mask)[0])
        self.valid_i = jnp.asarray(np.nonzero(mask)[1])

        n_iter_cost = 1.0 + 2.0 * s
        self.cost_vg_cold = self.n_cold * n_iter_cost + 3.0 * (2.0 + 4.0 * s)
        self.cost_vg_warm = self.n_warm * n_iter_cost + 3.0 * (2.0 + 4.0 * s)
        self._vg_cold = jax.jit(jax.vmap(jax.value_and_grad(lambda p, z: self._la(p, z, self.n_cold), has_aux=True)))
        self._vg_warm = jax.jit(jax.vmap(jax.value_and_grad(lambda p, z: self._la(p, z, self.n_warm), has_aux=True)))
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

    def _newton_step(self, phi, z):
        g = self._gather(self._grad_z(phi, z))
        q, vec = self._block_q(phi, z)
        step = jnp.einsum("bij,bj,bkj,bk->bi", vec, 1.0 / q, vec, g)
        return self._scatter(step)

    def _la(self, phi, z0, n_iter):
        def body(_, z):
            return z + jnp.clip(self._newton_step(phi, z), -self.max_step, self.max_step)

        z = lax.stop_gradient(lax.fori_loop(0, n_iter, body, z0))
        z1 = z + self._newton_step(phi, z)  # implicit-function derivative at the fixed point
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
        cost = (2.0 * self.s + (0.0 if self.plan.gaussian else n_prop * n_gl)) * Phi.shape[0]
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
