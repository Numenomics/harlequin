"""
projects/110_model_fep_graph/model_fep_graph.py
Project #110: FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes.
Strict plan_key / exec_key separation preserves Tier 2 exactness across
dimension-lifting bridges and holonomy-triggered edge refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.metrics import pareto_khat

assert jax.config.jax_enable_x64, (
    "model_fep_graph.py requires jax_enable_x64=True for stable bridge & Laplacian solves."
)


# =============================================================================
# 1. Model Registry, Edge Schema Diff & Conditional Student-t Pseudo-Priors
# =============================================================================


@dataclass(frozen=True)
class ModelSpec:
    name: str
    param_names: tuple[str, ...]
    log_prob: Callable[[jax.Array], jax.Array]

    @property
    def dim(self) -> int:
        return len(self.param_names)


@dataclass(frozen=True)
class EdgeSchema:
    src: int
    dst: int
    shared_src_idx: tuple[int, ...]
    shared_dst_idx: tuple[int, ...]
    priv_src_idx: tuple[int, ...]
    priv_dst_idx: tuple[int, ...]
    reconstruct_src_idx: tuple[int, ...]
    reconstruct_dst_idx: tuple[int, ...]
    d_shared: int
    d_priv_src: int
    d_priv_dst: int

    @property
    def d_lifted(self) -> int:
        return self.d_shared + self.d_priv_src + self.d_priv_dst


def build_edge_schema(m_i: ModelSpec, m_j: ModelSpec, src: int, dst: int) -> EdgeSchema:
    map_i = {p: k for k, p in enumerate(m_i.param_names)}
    map_j = {p: k for k, p in enumerate(m_j.param_names)}
    shared_p = [p for p in m_i.param_names if p in map_j]
    priv_i = [p for p in m_i.param_names if p not in map_j]
    priv_j = [p for p in m_j.param_names if p not in map_i]

    lifted_names = shared_p + priv_i + priv_j
    lifted_pos = {p: k for k, p in enumerate(lifted_names)}

    return EdgeSchema(
        src=src,
        dst=dst,
        shared_src_idx=tuple(map_i[p] for p in shared_p),
        shared_dst_idx=tuple(map_j[p] for p in shared_p),
        priv_src_idx=tuple(map_i[p] for p in priv_i),
        priv_dst_idx=tuple(map_j[p] for p in priv_j),
        reconstruct_src_idx=tuple(lifted_pos[p] for p in m_i.param_names),
        reconstruct_dst_idx=tuple(lifted_pos[p] for p in m_j.param_names),
        d_shared=len(shared_p),
        d_priv_src=len(priv_i),
        d_priv_dst=len(priv_j),
    )


@dataclass(frozen=True)
class ConditionalPseudoPrior:
    """
    Strictly normalized conditional Multivariate Student-t(df):
        theta_P | theta_S ~ t_df(mu_P + A @ (theta_S - mu_S), L L^T)
    Integrates to identically 1 over theta_P for EVERY theta_S (zero bias).
    """

    d_priv: int
    d_shared: int
    mu_s: jax.Array
    mu_p: jax.Array
    A: jax.Array
    L: jax.Array
    L_inv: jax.Array
    log_det_L: jax.Array
    df: float = 5.0

    def log_prob(self, theta_p: jax.Array, theta_s: jax.Array) -> jax.Array:
        if self.d_priv == 0:
            return jnp.zeros(theta_p.shape[:-1], dtype=jnp.float64)
        mean_p = self.mu_p if self.d_shared == 0 else (self.mu_p + (theta_s - self.mu_s) @ self.A.T)
        z = (theta_p - mean_p) @ self.L_inv.T
        quad = jnp.sum(z**2, axis=-1)
        d = self.d_priv
        nu = self.df
        c = gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu) - 0.5 * d * jnp.log(nu * jnp.pi) - self.log_det_L
        return c - 0.5 * (nu + d) * jnp.log1p(quad / nu)

    def sample(self, key: jax.Array, theta_s: jax.Array) -> jax.Array:
        batch_shape = theta_s.shape[:-1]
        if self.d_priv == 0:
            return jnp.zeros(batch_shape + (0,), dtype=jnp.float64)
        k_g, k_c = jax.random.split(key)
        g = jax.random.normal(k_g, batch_shape + (self.d_priv,), dtype=jnp.float64)
        chi2 = 2.0 * jax.random.gamma(k_c, 0.5 * self.df, shape=batch_shape + (1,), dtype=jnp.float64)
        z = g / jnp.sqrt(chi2 / self.df)
        mean_p = self.mu_p if self.d_shared == 0 else (self.mu_p + (theta_s - self.mu_s) @ self.A.T)
        return mean_p + z @ self.L.T


def fit_conditional_pseudo_prior(
    pilot_draws: jax.Array,
    shared_idx: tuple[int, ...],
    priv_idx: tuple[int, ...],
    df: float = 5.0,
    ridge: float = 1e-3,
    scale_inflate: float = 1.15,
) -> ConditionalPseudoPrior:
    d_s, d_p = len(shared_idx), len(priv_idx)
    if d_p == 0:
        empty = jnp.zeros((0,), dtype=jnp.float64)
        return ConditionalPseudoPrior(
            0,
            d_s,
            jnp.zeros((d_s,), dtype=jnp.float64),
            empty,
            jnp.zeros((0, d_s), dtype=jnp.float64),
            jnp.zeros((0, 0), dtype=jnp.float64),
            jnp.zeros((0, 0), dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            df,
        )

    p_draws = pilot_draws[:, jnp.asarray(priv_idx)]
    mu_p = jnp.mean(p_draws, axis=0)
    dp = p_draws - mu_p[None, :]
    n = pilot_draws.shape[0]

    if d_s > 0:
        s_draws = pilot_draws[:, jnp.asarray(shared_idx)]
        mu_s = jnp.mean(s_draws, axis=0)
        ds = s_draws - mu_s[None, :]
        cov_ss = (ds.T @ ds) / max(n - 1, 1) + ridge * jnp.eye(d_s)
        cov_ps = (dp.T @ ds) / max(n - 1, 1)
        A = jnp.linalg.solve(cov_ss, cov_ps.T).T
        resid = dp - ds @ A.T
    else:
        mu_s = jnp.zeros((0,), dtype=jnp.float64)
        A = jnp.zeros((d_p, 0), dtype=jnp.float64)
        resid = dp

    cov_cond = (resid.T @ resid) / max(n - 1, 1)
    cov_cond = 0.5 * (cov_cond + cov_cond.T) * ((df - 2.0) / df) * (scale_inflate**2)
    cov_cond = cov_cond + 1e-4 * jnp.eye(d_p)
    L = jnp.linalg.cholesky(cov_cond)
    L_inv = jnp.linalg.inv(L)
    log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
    return ConditionalPseudoPrior(d_p, d_s, mu_s, mu_p, A, L, L_inv, log_det_L, df)


def make_lifted_pair(
    m_i: ModelSpec,
    m_j: ModelSpec,
    schema: EdgeSchema,
    q_priv_j: ConditionalPseudoPrior,
    q_priv_i: ConditionalPseudoPrior,
    lp_i_vmap: Callable[[jax.Array], jax.Array] | None = None,
    lp_j_vmap: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Returns vectorized (log_P_i_lifted, log_P_j_lifted) on unified R^{d_lifted}."""
    idx_i = jnp.asarray(schema.reconstruct_src_idx)
    idx_j = jnp.asarray(schema.reconstruct_dst_idx)
    ds, dpi = schema.d_shared, schema.d_priv_src
    if lp_i_vmap is None:
        lp_i_vmap = jax.jit(jax.vmap(m_i.log_prob))
    if lp_j_vmap is None:
        lp_j_vmap = jax.jit(jax.vmap(m_j.log_prob))

    def log_P_i(theta_ij: jax.Array) -> jax.Array:
        th_s = theta_ij[..., :ds]
        th_pj = theta_ij[..., ds + dpi :]
        th_i = theta_ij[..., idx_i]
        return lp_i_vmap(th_i) + q_priv_j.log_prob(th_pj, th_s)

    def log_P_j(theta_ij: jax.Array) -> jax.Array:
        th_s = theta_ij[..., :ds]
        th_pi = theta_ij[..., ds : ds + dpi]
        th_j = theta_ij[..., idx_j]
        return lp_j_vmap(th_j) + q_priv_i.log_prob(th_pi, th_s)

    return log_P_i, log_P_j


def lift_node_draws(
    key: jax.Array,
    draws_node: jax.Array,
    schema: EdgeSchema,
    q_other_priv: ConditionalPseudoPrior,
    is_src: bool,
) -> jax.Array:
    """Lifts endpoint draws (N, d_node) into unified edge coordinates (N, d_lifted)."""
    s_idx = jnp.asarray(schema.shared_src_idx if is_src else schema.shared_dst_idx)
    p_idx = jnp.asarray(schema.priv_src_idx if is_src else schema.priv_dst_idx)
    n = draws_node.shape[0]
    th_s = draws_node[:, s_idx] if schema.d_shared > 0 else jnp.zeros((n, 0), dtype=jnp.float64)
    th_own = draws_node[:, p_idx] if p_idx.size > 0 else jnp.zeros((n, 0), dtype=jnp.float64)
    th_other = q_other_priv.sample(key, th_s)
    return jnp.concatenate([th_s, th_own, th_other] if is_src else [th_s, th_other, th_own], axis=-1)


# =============================================================================
# 2. Sparse 2-Edge-Connected Perturbation Graph Builder
# =============================================================================


def _bhattacharyya_gaussian(mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray) -> float:
    d = mu1.shape[0]
    if d == 0:
        return 0.0
    reg = 1e-4 * np.eye(d)
    s1, s2 = cov1 + reg, cov2 + reg
    sm = 0.5 * (s1 + s2)
    diff = mu1 - mu2
    quad = 0.125 * float(diff @ np.linalg.solve(sm, diff))
    _, ld_m = np.linalg.slogdet(sm)
    _, ld_1 = np.linalg.slogdet(s1)
    _, ld_2 = np.linalg.slogdet(s2)
    return max(0.0, quad + 0.5 * (ld_m - 0.5 * (ld_1 + ld_2)))


def _tree_path_edges(adj: dict[int, list[tuple[int, int, int]]], u: int, v: int) -> list[tuple[int, int]]:
    """BFS path in spanning tree returning list of (edge_idx, sign) from u to v."""
    queue: list[tuple[int, list[tuple[int, int]]]] = [(u, [])]
    visited = {u}
    while queue:
        cur, path = queue.pop(0)
        if cur == v:
            return path
        for nxt, e_idx, sgn in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [(e_idx, sgn)]))
    return []


def build_2connected_perturbation_graph(
    models: list[ModelSpec],
    pilot_draws: list[jax.Array],
    lift_penalty: float = 0.35,
    extra_chords_ratio: float = 0.65,
) -> tuple[list[tuple[int, int]], list[int], list[list[tuple[int, int]]]]:
    """
    Constructs a sparse 2-edge-connected perturbation graph:
      1. Kruskal MST (M-1 edges) minimizing shared-param Bhattacharyya + lift penalty.
      2. Greedy chord augmentation ensuring every tree edge lies in >= 1 cycle,
         plus extra low-cost chords for multi-cycle GLS blame localization.
    Returns (edges[(i, j)], tree_edge_indices, fundamental_cycles).
    """
    M = len(models)
    means = [np.asarray(jnp.mean(d, axis=0)) for d in pilot_draws]
    covs = [np.atleast_2d(np.cov(np.asarray(d).T)) for d in pilot_draws]

    cand_edges: list[tuple[float, int, int]] = []
    for i in range(M):
        for j in range(i + 1, M):
            sch = build_edge_schema(models[i], models[j], i, j)
            if sch.d_shared > 0:
                si = list(sch.shared_src_idx)
                sj = list(sch.shared_dst_idx)
                db = _bhattacharyya_gaussian(
                    means[i][si],
                    covs[i][np.ix_(si, si)],
                    means[j][sj],
                    covs[j][np.ix_(sj, sj)],
                )
            else:
                db = 5.0
            cost = db + lift_penalty * (sch.d_priv_src + sch.d_priv_dst)
            cand_edges.append((cost, i, j))
    cand_edges.sort(key=lambda t: t[0])

    # 1. Kruskal MST
    parent = list(range(M))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges: list[tuple[int, int]] = []
    non_tree: list[tuple[float, int, int]] = []
    tree_adj: dict[int, list[tuple[int, int, int]]] = {m: [] for m in range(M)}

    for cost, i, j in cand_edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            e_idx = len(edges)
            edges.append((i, j))
            tree_adj[i].append((j, e_idx, +1))
            tree_adj[j].append((i, e_idx, -1))
        else:
            non_tree.append((cost, i, j))

    tree_indices = list(range(len(edges)))
    tree_cov_count = np.zeros(len(tree_indices), dtype=int)
    cycles: list[list[tuple[int, int]]] = []
    target_chords = max(2, int(np.ceil(extra_chords_ratio * M)))
    used_chords: set[tuple[int, int]] = set()

    # 2. Pass A: Cover every tree edge inside at least one cycle (2-edge-connectivity)
    while np.any(tree_cov_count == 0) and non_tree:
        best_score, best_item, best_path = -1.0, None, []
        for cost, u, v in non_tree:
            if (u, v) in used_chords:
                continue
            path = _tree_path_edges(tree_adj, u, v)
            uncovered = sum(1 for e_idx, _ in path if tree_cov_count[e_idx] == 0)
            if uncovered == 0:
                continue
            # Prefer short, low-cost chords covering uncovered tree edges
            score = float(uncovered) / (1.0 + cost + 0.15 * len(path))
            if score > best_score:
                best_score, best_item, best_path = score, (cost, u, v), path
        if best_item is None:
            break
        _, u, v = best_item
        used_chords.add((u, v))
        chord_idx = len(edges)
        edges.append((u, v))
        # Path from u -> v plus chord (v -> u) with sign -1 closes the cycle
        cyc = list(best_path) + [(chord_idx, -1)]
        cycles.append(cyc)
        for e_idx, _ in best_path:
            tree_cov_count[e_idx] += 1

    # 3. Pass B: Add extra low-cost chords for overlapping-cycle GLS blame localization
    for cost, u, v in non_tree:
        if len(used_chords) >= target_chords:
            break
        if (u, v) in used_chords:
            continue
        path = _tree_path_edges(tree_adj, u, v)
        if not path:
            continue
        used_chords.add((u, v))
        chord_idx = len(edges)
        edges.append((u, v))
        cycles.append(list(path) + [(chord_idx, -1)])
        for e_idx, _ in path:
            tree_cov_count[e_idx] += 1

    return edges, tree_indices, cycles


# =============================================================================
# 3. Fast Node Posterior Sampler & 3-Tier Adaptive Edge Estimators
# =============================================================================


def _sample_node_posterior(
    model: ModelSpec,
    key: jax.Array,
    lp_vmap: Callable[[jax.Array], jax.Array] | None = None,
    n_particles: int = 192,
    n_temps: int = 8,
    n_rwm_steps: int = 2,
    ref_sd: float = 1.2,
) -> tuple[jax.Array, jax.Array]:
    """Fast tempered SMC returning posterior draws (n_particles, d) and their log_prob."""
    d = model.dim
    betas = np.linspace(0.0, 1.0, n_temps + 1) ** 2
    inv_2s2 = 0.5 / (ref_sd**2)
    c_ref = -0.5 * d * np.log(2.0 * np.pi * (ref_sd**2))

    def log_q0(x: jax.Array) -> jax.Array:
        return c_ref - inv_2s2 * jnp.sum(x**2, axis=-1)

    if lp_vmap is None:
        lp_vmap = jax.jit(jax.vmap(model.log_prob))
    key, k0 = jax.random.split(key)
    x = ref_sd * jax.random.normal(k0, (n_particles, d), dtype=jnp.float64)
    lp_cur = lp_vmap(x)
    lq_cur = log_q0(x)

    for t in range(n_temps):
        db = float(betas[t + 1] - betas[t])
        log_inc = db * (lp_cur - lq_cur)
        lse = float(logsumexp(log_inc))
        w = np.exp(np.asarray(log_inc) - lse)

        key, k_res = jax.random.split(key)
        u0 = float(jax.random.uniform(k_res))
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx = jnp.asarray(np.searchsorted(cdf, (u0 + np.arange(n_particles)) / n_particles))
        x, lp_cur, lq_cur = x[idx], lp_cur[idx], lq_cur[idx]

        b_next = float(betas[t + 1])
        # Covariance-adapted RWM step for rapid mixing on correlated covariates
        x_np = np.asarray(x)
        cov = np.atleast_2d(np.cov(x_np.T)) + 1e-4 * np.eye(d)
        chol = jnp.asarray(np.linalg.cholesky(cov) * (2.38 / np.sqrt(max(d, 1))), dtype=jnp.float64)

        for _ in range(n_rwm_steps):
            key, k_prop, k_acc = jax.random.split(key, 3)
            z = jax.random.normal(k_prop, (n_particles, d), dtype=jnp.float64)
            x_prop = x + z @ chol.T
            lp_prop = lp_vmap(x_prop)
            lq_prop = log_q0(x_prop)
            cur_e = b_next * lp_cur + (1.0 - b_next) * lq_cur
            prop_e = b_next * lp_prop + (1.0 - b_next) * lq_prop
            acc = jnp.log(jax.random.uniform(k_acc, (n_particles,), dtype=jnp.float64)) < (prop_e - cur_e)
            x = jnp.where(acc[:, None], x_prop, x)
            lp_cur = jnp.where(acc, lp_prop, lp_cur)
            lq_cur = jnp.where(acc, lq_prop, lq_cur)

    return x, lp_cur


def _tier_a_direct_is(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    lifted_i: jax.Array,
) -> tuple[float, float, float]:
    """Tier A: Direct Importance Sampling i -> j with Pareto k_hat diagnostic."""
    log_w = np.asarray(log_P_j(lifted_i) - log_P_i(lifted_i), dtype=np.float64)
    k_hat = float(pareto_khat(log_w)) if log_w.size >= 20 else 1.0
    m = float(np.max(log_w))
    w = np.exp(log_w - m)
    mean_w = float(np.mean(w))
    delta = float(m + np.log(max(mean_w, 1e-300)))
    var_w = float(np.var(w, ddof=1))
    var_delta = float(var_w / max(len(w) * (mean_w**2), 1e-12))
    return delta, max(var_delta, 1e-6), k_hat


def _tier_b_meng_wong_bar(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    lifted_i: jax.Array,
    lifted_j: jax.Array,
    n_iter: int = 30,
) -> tuple[float, float, float]:
    """Tier B: Optimal Meng-Wong Bridge Sampling (BAR) in log space with overlap diagnostic."""
    l1 = np.asarray(log_P_j(lifted_i) - log_P_i(lifted_i), dtype=np.float64)  # samples from i
    l2 = np.asarray(log_P_j(lifted_j) - log_P_i(lifted_j), dtype=np.float64)  # samples from j
    n1, n2 = len(l1), len(l2)
    s1, s2 = n1 / (n1 + n2), n2 / (n1 + n2)
    log_s1, log_s2 = np.log(s1), np.log(s2)

    # Initialize r with symmetric midpoint of forward/reverse IS
    r_fwd = float(logsumexp(l1) - np.log(n1))
    r_rev = float(-(logsumexp(-l2) - np.log(n2)))
    r = 0.5 * (r_fwd + r_rev)

    for _ in range(n_iter):
        # log f1 = -log(s1 * exp(r - l1) + s2) = -logaddexp(log_s1 + r - l1, log_s2)
        log_f1 = -np.logaddexp(log_s1 + r - l1, log_s2)
        # log f2 = -log(s1 + s2 * exp(l2 - r)) = -logaddexp(log_s1, log_s2 + l2 - r)
        log_f2 = -np.logaddexp(log_s1, log_s2 + l2 - r)
        num = float(logsumexp(log_f1) - np.log(n1))
        den = float(logsumexp(log_f2) - np.log(n2))
        r_new = r + (num - den)
        if abs(r_new - r) < 1e-10:
            r = r_new
            break
        r = r_new

    f1 = np.exp(-np.logaddexp(log_s1 + r - l1, log_s2))
    f2 = np.exp(-np.logaddexp(log_s1, log_s2 + l2 - r))
    bar_f1 = float(np.mean(f1))
    bar_f2 = float(np.mean(f2))
    # Overlap factor I_ij in [0, 1]
    overlap = float(np.clip(min(bar_f1, bar_f2), 0.0, 1.0))
    var_bar = float(
        np.var(f1, ddof=1) / max(n1 * (bar_f1**2), 1e-12)
        + np.var(f2, ddof=1) / max(n2 * (bar_f2**2), 1e-12)
    )
    return float(r), max(var_bar, 1e-6), overlap


def _tier_c_replicated_smc_bridge(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    lifted_i: jax.Array,
    key: jax.Array,
    n_replicates: int = 4,
    n_temps: int = 6,
) -> tuple[float, float]:
    """Tier C: Replicated geometric-bridge Tempered SMC from lifted P_i to lifted P_j."""
    n_total, d = lifted_i.shape
    n_rep_p = max(32, n_total // n_replicates)
    betas = np.linspace(0.0, 1.0, n_temps + 1)
    rep_deltas: list[float] = []

    for r_idx in range(n_replicates):
        key, k_rep = jax.random.split(key)
        start = (r_idx * n_rep_p) % n_total
        idx0 = (np.arange(n_rep_p) + start) % n_total
        x = lifted_i[jnp.asarray(idx0)]
        lpi = log_P_i(x)
        lpj = log_P_j(x)
        delta_r = 0.0

        for t in range(n_temps):
            db = float(betas[t + 1] - betas[t])
            log_inc = db * (lpj - lpi)
            lse = float(logsumexp(log_inc))
            delta_r += lse - np.log(n_rep_p)

            w = np.exp(np.asarray(log_inc) - lse)
            k_rep, k_res, k_prop, k_acc = jax.random.split(k_rep, 4)
            u0 = float(jax.random.uniform(k_res))
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = jnp.asarray(np.searchsorted(cdf, (u0 + np.arange(n_rep_p)) / n_rep_p))
            x, lpi, lpj = x[idx], lpi[idx], lpj[idx]

            b_next = float(betas[t + 1])
            x_np = np.asarray(x)
            cov = np.atleast_2d(np.cov(x_np.T)) + 1e-4 * np.eye(d)
            chol = jnp.asarray(np.linalg.cholesky(cov) * (2.38 / np.sqrt(max(d, 1))), dtype=jnp.float64)
            x_prop = x + jax.random.normal(k_prop, x.shape, dtype=jnp.float64) @ chol.T
            lpi_p = log_P_i(x_prop)
            lpj_p = log_P_j(x_prop)
            cur_e = (1.0 - b_next) * lpi + b_next * lpj
            prop_e = (1.0 - b_next) * lpi_p + b_next * lpj_p
            acc = jnp.log(jax.random.uniform(k_acc, (n_rep_p,), dtype=jnp.float64)) < (prop_e - cur_e)
            x = jnp.where(acc[:, None], x_prop, x)
            lpi = jnp.where(acc, lpi_p, lpi)
            lpj = jnp.where(acc, lpj_p, lpj)

        rep_deltas.append(float(delta_r))

    arr = np.array(rep_deltas, dtype=np.float64)
    m = float(np.max(arr))
    pooled = float(m + np.log(np.mean(np.exp(arr - m))))
    var_est = float(np.var(arr, ddof=1) / max(n_replicates, 1))
    return pooled, max(var_est, 1e-5)


# =============================================================================
# 4. Weighted Sheaf/Graph Laplacian MLE & GLS Blame Localization
# =============================================================================


def solve_weighted_laplacian(
    n_models: int,
    edges: list[tuple[int, int]],
    delta_hat: np.ndarray,
    var_hat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    GLS cycle-consistent relative log-evidences:
        z_rel = L^+ B^T W_E delta_hat,  L = B^T W_E B.
    Returns (z_rel, B, w_e, L_pinv).
    """
    n_edges = len(edges)
    B = np.zeros((n_edges, n_models), dtype=np.float64)
    for e_idx, (i, j) in enumerate(edges):
        B[e_idx, i] = -1.0
        B[e_idx, j] = +1.0

    w_e = 1.0 / np.maximum(np.asarray(var_hat, dtype=np.float64), 1e-8)
    L = (B.T * w_e[None, :]) @ B
    eigvals, eigvecs = np.linalg.eigh(L)
    inv_eigs = np.where(eigvals > 1e-10 * max(float(np.max(eigvals)), 1.0), 1.0 / np.maximum(eigvals, 1e-12), 0.0)
    L_pinv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
    z_rel = L_pinv @ (B.T @ (w_e * delta_hat))
    return z_rel, B, w_e, L_pinv


def diagnose_cycle_closure(
    edges: list[tuple[int, int]],
    tree_indices: list[int],
    cycles: list[list[tuple[int, int]]],
    delta_hat: np.ndarray,
    var_hat: np.ndarray,
    holonomy_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Zero-ground-truth cycle-closure failure diagnostics:
      - Global Q_cycle = r^T W_E r
      - Fundamental cycle holonomy z-scores h_C
      - Exact Sherman-Morrison Leave-One-Edge-Out blame z-scores t_e^blame
    """
    if not edges or not cycles:
        return {
            "alarm": False,
            "max_holonomy": 0.0,
            "q_cycle": 0.0,
            "cycle_holonomies": np.zeros(0, dtype=np.float64),
            "blame_scores": np.zeros(len(edges), dtype=np.float64),
        }

    n_models = max(max(i, j) for i, j in edges) + 1
    z_rel, B, w_e, L_pinv = solve_weighted_laplacian(n_models, edges, delta_hat, var_hat)
    resid = np.asarray(delta_hat, dtype=np.float64) - (B @ z_rel)
    q_cycle = float(np.sum(w_e * (resid**2)))

    # Hat matrix diagonal H_ee = w_e * (B L^+ B^T)_ee = w_e * R_eff(e)
    BLp = B @ L_pinv
    h_diag = w_e * np.sum(BLp * B, axis=1)
    one_minus_h = np.maximum(1.0 - h_diag, 1e-8)
    blame_scores = np.abs(resid) / np.sqrt(np.maximum(var_hat, 1e-8) * one_minus_h)

    hols = []
    for cyc in cycles:
        c_sum = sum(sgn * float(delta_hat[e_idx]) for e_idx, sgn in cyc)
        c_var = sum(float(var_hat[e_idx]) for e_idx, _ in cyc)
        hols.append(abs(c_sum) / np.sqrt(max(c_var, 1e-12)))

    hol_arr = np.array(hols, dtype=np.float64)
    max_h = float(np.max(hol_arr))
    return {
        "alarm": bool(max_h > holonomy_threshold),
        "max_holonomy": max_h,
        "q_cycle": q_cycle,
        "cycle_holonomies": hol_arr,
        "blame_scores": blame_scores,
    }


# =============================================================================
# 5. Two-Phase Holonomy-Refined Multi-Model Estimator (plan_key / exec_key)
# =============================================================================


def _run_edge(
    tier: str,
    m_i: ModelSpec,
    m_j: ModelSpec,
    schema: EdgeSchema,
    q_priv_j: ConditionalPseudoPrior,
    q_priv_i: ConditionalPseudoPrior,
    draws_i: jax.Array,
    draws_j: jax.Array,
    key: jax.Array,
    lp_i_vmap: Callable[[jax.Array], jax.Array] | None = None,
    lp_j_vmap: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[float, float, dict[str, float]]:
    k1, k2, k3 = jax.random.split(key, 3)
    log_P_i, log_P_j = make_lifted_pair(m_i, m_j, schema, q_priv_j, q_priv_i, lp_i_vmap, lp_j_vmap)
    lifted_i = lift_node_draws(k1, draws_i, schema, q_priv_j, is_src=True)

    if tier == "A":
        delta, var, k_hat = _tier_a_direct_is(log_P_i, log_P_j, lifted_i)
        return delta, var, {"k_hat": k_hat}

    lifted_j = lift_node_draws(k2, draws_j, schema, q_priv_i, is_src=False)
    if tier == "B":
        delta, var, overlap = _tier_b_meng_wong_bar(log_P_i, log_P_j, lifted_i, lifted_j)
        return delta, var, {"overlap": overlap}

    n_temps = 6 if tier == "C" else 12
    delta, var = _tier_c_replicated_smc_bridge(log_P_i, log_P_j, lifted_i, k3, n_replicates=4, n_temps=n_temps)
    return delta, var, {}


def _escalate_tier(tier: str) -> str:
    return {"A": "B", "B": "C", "C": "C2", "C2": "C2"}[tier]


def estimate_model_family(
    models: list[ModelSpec],
    plan_key: jax.Array,
    exec_key: jax.Array,
    holonomy_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Two-phase FEP-style cycle-closure perturbation graph estimator:
      Phase 1 (plan_key): pilot draws, 2-connected graph, conditional Student-t
        pseudo-priors, adaptive edge-tier routing & holonomy refinement.
      Phase 2 (exec_key): fresh independent draws & frozen-plan execution +
        weighted Graph Laplacian MLE for unbiased pairwise log-Bayes factors.
    """
    M = len(models)
    lp_vmaps = [jax.jit(jax.vmap(m.log_prob)) for m in models]

    # -------------------------------------------------------------------------
    # Phase 1 (plan_key ONLY): Pilot, Topology, Pseudo-Priors, Holonomy Plan
    # -------------------------------------------------------------------------
    k_p_nodes, k_p_edges = jax.random.split(plan_key)
    p_node_keys = jax.random.split(k_p_nodes, M)
    pilot_draws: list[jax.Array] = []
    for m_idx, model in enumerate(models):
        draws_m, _ = _sample_node_posterior(
            model, p_node_keys[m_idx], lp_vmap=lp_vmaps[m_idx], n_particles=96, n_temps=6, n_rwm_steps=2
        )
        pilot_draws.append(draws_m)

    edges, tree_indices, cycles = build_2connected_perturbation_graph(models, pilot_draws)
    n_edges = len(edges)

    schemas: list[EdgeSchema] = []
    q_priv_dst_list: list[ConditionalPseudoPrior] = []
    q_priv_src_list: list[ConditionalPseudoPrior] = []
    edge_tiers: list[str] = []

    for i, j in edges:
        sch = build_edge_schema(models[i], models[j], i, j)
        q_pj = fit_conditional_pseudo_prior(pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx)
        q_pi = fit_conditional_pseudo_prior(pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx)
        schemas.append(sch)
        q_priv_dst_list.append(q_pj)
        q_priv_src_list.append(q_pi)
        # Initial tier: Tier A if nested with d_priv_dst == 0, else Tier B (BAR)
        edge_tiers.append("A" if sch.d_priv_dst == 0 else "B")

    # Pilot pass to verify overlap & holonomy, escalating broken edges before freezing plan
    p_edge_keys = jax.random.split(k_p_edges, n_edges)
    p_deltas = np.zeros(n_edges, dtype=np.float64)
    p_vars = np.zeros(n_edges, dtype=np.float64)
    for e_idx, (i, j) in enumerate(edges):
        delta, var, info = _run_edge(
            edge_tiers[e_idx],
            models[i],
            models[j],
            schemas[e_idx],
            q_priv_dst_list[e_idx],
            q_priv_src_list[e_idx],
            pilot_draws[i],
            pilot_draws[j],
            p_edge_keys[e_idx],
            lp_vmaps[i],
            lp_vmaps[j],
        )
        # Auto-escalate on pilot diagnostic failure (k_hat >= 0.5 or overlap < 0.05)
        if edge_tiers[e_idx] == "A" and info.get("k_hat", 0.0) >= 0.5:
            edge_tiers[e_idx] = "B"
            delta, var, info = _run_edge(
                "B",
                models[i],
                models[j],
                schemas[e_idx],
                q_priv_dst_list[e_idx],
                q_priv_src_list[e_idx],
                pilot_draws[i],
                pilot_draws[j],
                jax.random.fold_in(p_edge_keys[e_idx], 1),
                lp_vmaps[i],
                lp_vmaps[j],
            )
        if edge_tiers[e_idx] == "B" and info.get("overlap", 1.0) < 0.05:
            edge_tiers[e_idx] = "C"
            delta, var, _ = _run_edge(
                "C",
                models[i],
                models[j],
                schemas[e_idx],
                q_priv_dst_list[e_idx],
                q_priv_src_list[e_idx],
                pilot_draws[i],
                pilot_draws[j],
                jax.random.fold_in(p_edge_keys[e_idx], 2),
                lp_vmaps[i],
                lp_vmaps[j],
            )
        p_deltas[e_idx], p_vars[e_idx] = delta, var

    # Holonomy-driven edge refinement on pilot (up to 2 rounds)
    for r_round in range(2):
        diag = diagnose_cycle_closure(edges, tree_indices, cycles, p_deltas, p_vars, holonomy_threshold)
        if not diag["alarm"]:
            break
        blame = diag["blame_scores"]
        top_e = int(np.argmax(blame))
        new_tier = _escalate_tier(edge_tiers[top_e])
        if new_tier == edge_tiers[top_e]:
            break
        edge_tiers[top_e] = new_tier
        i, j = edges[top_e]
        p_deltas[top_e], p_vars[top_e], _ = _run_edge(
            new_tier,
            models[i],
            models[j],
            schemas[top_e],
            q_priv_dst_list[top_e],
            q_priv_src_list[top_e],
            pilot_draws[i],
            pilot_draws[j],
            jax.random.fold_in(p_edge_keys[top_e], 10 + r_round),
            lp_vmaps[i],
            lp_vmaps[j],
        )

    # -------------------------------------------------------------------------
    # Phase 2 (exec_key ONLY): Frozen Plan Execution + Weighted Laplacian MLE
    # -------------------------------------------------------------------------
    k_e_nodes, k_e_edges = jax.random.split(exec_key)
    e_node_keys = jax.random.split(k_e_nodes, M)
    exec_draws: list[jax.Array] = []
    for m_idx, model in enumerate(models):
        draws_m, _ = _sample_node_posterior(
            model, e_node_keys[m_idx], lp_vmap=lp_vmaps[m_idx], n_particles=192, n_temps=10, n_rwm_steps=2
        )
        exec_draws.append(draws_m)

    e_edge_keys = jax.random.split(k_e_edges, n_edges)
    delta_hat = np.zeros(n_edges, dtype=np.float64)
    var_hat = np.zeros(n_edges, dtype=np.float64)
    for e_idx, (i, j) in enumerate(edges):
        delta_hat[e_idx], var_hat[e_idx], _ = _run_edge(
            edge_tiers[e_idx],
            models[i],
            models[j],
            schemas[e_idx],
            q_priv_dst_list[e_idx],
            q_priv_src_list[e_idx],
            exec_draws[i],
            exec_draws[j],
            e_edge_keys[e_idx],
            lp_vmaps[i],
            lp_vmaps[j],
        )

    z_rel, _, _, _ = solve_weighted_laplacian(M, edges, delta_hat, var_hat)
    final_diag = diagnose_cycle_closure(edges, tree_indices, cycles, delta_hat, var_hat, holonomy_threshold)

    return {
        "log_z": z_rel,
        "graph": {
            "edges": edges,
            "tree_indices": tree_indices,
            "cycles": cycles,
            "delta_hat": delta_hat,
            "var_hat": var_hat,
            "edge_tiers": edge_tiers,
            "diagnostics": final_diag,
        },
    }
