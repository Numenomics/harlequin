"""DAG-aware Gibbs sampler using Markov-blanket exact conditionals (Project 43).

Exploits the exposed DAG adjacency / parent-child structure to compute
closed-form Gaussian full conditionals (Markov blanket of each node).
This is a Gibbs-style conditional proposal with exact detailed balance.
"""
from __future__ import annotations

import numpy as np


def _build_markov_blanket(target):
    """Precompute Markov-blanket conditionals from DAG structure."""
    dim = target.dim
    W = np.asarray(target.weights_mat, dtype=np.float64)  # W[i,j] = weight of parent j -> i
    adj = np.asarray(target.adj, dtype=np.float64)
    sigma = np.asarray(target.sigma_node, dtype=np.float64)
    obs_idx = np.asarray(target.obs_idx, dtype=np.int64)
    y = np.asarray(target.y, dtype=np.float64)
    sigma_y = float(target.sigma_y)

    # Observation map: node -> observed value (or None)
    obs_map = {int(obs_idx[k]): float(y[k]) for k in range(len(obs_idx))}

    parents = [np.where(adj[i] > 0)[0].astype(np.int64) for i in range(dim)]
    children = [np.where(adj[:, i] > 0)[0].astype(np.int64) for i in range(dim)]

    # Precompute static precision contributions for each node
    # prec_i = 1/sigma_i^2 + sum_{k child} w_{ki}^2/sigma_k^2 + obs_term
    base_prec = np.zeros(dim, dtype=np.float64)
    base_mean_num = np.zeros(dim, dtype=np.float64)  # terms independent of current x (only obs)
    for i in range(dim):
        prec = 1.0 / (sigma[i] ** 2)
        mnum = 0.0
        if i in obs_map:
            prec += 1.0 / (sigma_y ** 2)
            mnum += obs_map[i] / (sigma_y ** 2)
        for k in children[i]:
            w_ki = float(W[k, i])
            prec += (w_ki * w_ki) / (sigma[k] ** 2)
        base_prec[i] = prec
        base_mean_num[i] = mnum

    return {
        "dim": dim,
        "W": W,
        "sigma": sigma,
        "sigma_y": sigma_y,
        "obs_map": obs_map,
        "parents": parents,
        "children": children,
        "base_prec": base_prec,
        "base_mean_num": base_mean_num,
    }


def _gibbs_sweep(x: np.ndarray, info: dict, order: np.ndarray, rng: np.random.Generator) -> None:
    """One in-place Gibbs sweep over nodes in given order."""
    W = info["W"]
    sigma = info["sigma"]
    obs_map = info["obs_map"]
    parents = info["parents"]
    children = info["children"]
    base_prec = info["base_prec"]
    base_mean_num = info["base_mean_num"]

    for i in order:
        i = int(i)
        # prior mean contribution: mu_i^prior = sum_j W[i,j]*x_j
        mu_prior = float(W[i] @ x)
        mnum = base_mean_num[i] + mu_prior / (sigma[i] ** 2)

        # children contributions
        for k in children[i]:
            k = int(k)
            w_ki = float(W[k, i])
            # b_{k,-i} = sum_{j!=i} W[k,j]*x_j = (W[k]@x - w_ki*x_i)
            b_k_minus_i = float(W[k] @ x) - w_ki * x[i]
            mnum += w_ki * (x[k] - b_k_minus_i) / (sigma[k] ** 2)

        prec = base_prec[i]
        mean = mnum / prec
        std = 1.0 / np.sqrt(prec)
        x[i] = mean + std * rng.normal()


def run_dag_sampler(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_burnin: int = 100,
    step_size: float = 0.25,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run DAG-aware Markov-blanket Gibbs sampler.

    Uses exact Gaussian full conditionals derived from the DAG structure
    (adjacency/weights/noise/observations), preserving exact detailed balance.
    Signature keeps baseline args for harness compatibility.
    """
    rng = np.random.default_rng(seed)
    dim = target.dim
    info = _build_markov_blanket(target)

    topo_order = np.arange(dim, dtype=np.int64)
    rev_order = topo_order[::-1]

    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        x = rng.normal(0.0, 1.0, size=dim).astype(np.float64)
        # Burnin: alternate topological and reverse-topological sweeps
        for t in range(n_burnin):
            order = topo_order if (t % 2 == 0) else rev_order
            _gibbs_sweep(x, info, order, rng)

        for t in range(n_samples):
            # Multiple alternating sweeps per kept sample to reduce autocorrelation
            for s in range(10):
                order = topo_order if (s % 2 == 0) else rev_order
                _gibbs_sweep(x, info, order, rng)
            chains[c, t] = x

    return chains
