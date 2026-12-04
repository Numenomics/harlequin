"""Generate all pre-computed reference posteriors and Wave 1 caches on CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from shared import get_cache_dir
from shared.metrics import min_ess, pareto_khat
from shared.targets import TARGETS, Target


def run_nuts_chains(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 2000,
    n_samples: int = 5000,
    init_scale: float = 0.5,
) -> np.ndarray:
    """Run vectorized multi-chain BlackJAX NUTS on CPU. Returns shape (n_chains, n_samples, dim)."""
    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_samp = jax.random.split(key, 3)
    init_pos = init_scale * jax.random.normal(k_init, (n_chains, dim))

    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob_fn)

    def _run_single(pos0: jax.Array, kw: jax.Array, ks: jax.Array) -> jax.Array:
        (state, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
        kernel = blackjax.nuts(log_prob_fn, **params).step

        def _step(st, k):
            st, _ = kernel(k, st)
            return st, st.position

        keys = jax.random.split(ks, n_samples)
        _, draws = jax.lax.scan(_step, state, keys)
        return draws

    warm_keys = jax.random.split(k_warm, n_chains)
    samp_keys = jax.random.split(k_samp, n_chains)
    chains = jax.jit(jax.vmap(_run_single))(init_pos, warm_keys, samp_keys)
    chains.block_until_ready()
    return np.asarray(chains, dtype=np.float64)


def build_target_references(cache_dir: Path) -> dict[str, np.ndarray]:
    """Generate reference posterior draws for all 12 targets."""
    t0 = time.perf_counter()
    out_dir = cache_dir / "targets"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs: dict[str, np.ndarray] = {}

    for idx, (name, target) in enumerate(TARGETS.items()):
        t_start = time.perf_counter()
        if target.exact_sample is not None:
            key = jax.random.PRNGKey(1000 + idx)
            samples = np.asarray(target.exact_sample(key, 50_000), dtype=np.float64)
            ess_str = "exact"
        else:
            chains = run_nuts_chains(
                target.log_prob,
                dim=target.dim,
                seed=2000 + idx,
                n_chains=4,
                n_warmup=2000,
                n_samples=5000,
                init_scale=0.3,
            )
            ess_val = min_ess(chains)
            ess_str = f"min_ess={ess_val:.0f}"
            samples = chains.reshape(-1, target.dim)

        payload: dict[str, object] = {
            "samples": samples,
            "dim": np.int64(target.dim),
            "split": np.array(target.split),
        }
        if target.mode_centers is not None:
            payload["mode_centers"] = target.mode_centers
        if target.true_weights is not None:
            payload["true_weights"] = target.true_weights

        np.savez(out_dir / f"{name}.npz", **payload)
        refs[name] = samples
        print(
            f"  [target] {name:24s} shape={samples.shape} ({ess_str}) "
            f"in {time.perf_counter() - t_start:.2f}s"
        )

    print(f"Targets cache complete in {time.perf_counter() - t0:.2f}s")
    return refs


def build_p14_fusion_cache(cache_dir: Path) -> None:
    """Build p14_fusion shard subposteriors (K=8, 16, 32) and full-data references."""
    t0 = time.perf_counter()
    out_dir = cache_dir / "p14_fusion"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6 problems: 3 held_in, 3 held_out across K=8, 16, 32 and skewed/heavy-tailed types
    configs = [
        ("p14_hi_k8_skewed", "held_in", 8, "skewed_logistic", 8, 1000),
        ("p14_hi_k16_heavy", "held_in", 16, "heavy_tailed_reg", 8, 1016),
        ("p14_hi_k32_skewed", "held_in", 32, "skewed_logistic", 6, 1032),
        ("p14_ho_k8_heavy", "held_out", 8, "heavy_tailed_reg", 8, 2008),
        ("p14_ho_k16_skewed", "held_out", 16, "skewed_logistic", 8, 2016),
        ("p14_ho_k32_heavy", "held_out", 32, "heavy_tailed_reg", 6, 2032),
    ]

    manifest = []
    for prob_id, split, k_shards, prob_type, dim, seed in configs:
        tp = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_per_shard = 80
        n_total = k_shards * n_per_shard
        prior_std = 2.0

        # Non-IID shard assignment: sort or cluster covariates by latent group
        x_np = rng.normal(0.0, 1.0, size=(n_total, dim))
        if prob_type == "skewed_logistic":
            # Sort by first feature so shards have heterogeneous covariate shifts
            order = np.argsort(x_np[:, 0] + 0.5 * rng.normal(0.0, 1.0, size=n_total))
            x_np = x_np[order]
            beta_true = rng.normal(0.0, 0.8, size=dim)
            logits = x_np @ beta_true
            y_np = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
        else:
            # Heavy-tailed Student-t (nu=3) regression with non-IID shard scales
            order = np.argsort(x_np[:, 0])
            x_np = x_np[order]
            beta_true = rng.normal(0.0, 1.0, size=dim)
            noise = rng.standard_t(df=3.0, size=n_total) * 0.8
            y_np = x_np @ beta_true + noise

        x_shards = jnp.asarray(x_np.reshape(k_shards, n_per_shard, dim), dtype=jnp.float64)
        y_shards = jnp.asarray(y_np.reshape(k_shards, n_per_shard), dtype=jnp.float64)
        x_full = jnp.asarray(x_np, dtype=jnp.float64)
        y_full = jnp.asarray(y_np, dtype=jnp.float64)

        def _make_shard_lp(xs: jax.Array, ys: jax.Array, k_factor: float):
            def lp(theta: jax.Array) -> jax.Array:
                prior = (-0.5 * jnp.sum((theta / prior_std) ** 2)) / k_factor
                if prob_type == "skewed_logistic":
                    logits = xs @ theta
                    lik = jnp.sum(ys * logits - jnp.logaddexp(0.0, logits))
                else:
                    resid = ys - xs @ theta
                    nu = 3.0
                    lik = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((resid / 0.8) ** 2 / nu))
                return lik + prior

            return lp

        # Sample all K shards in parallel via vmap (1000 warmup, 2000 draws each)
        def _sample_one_shard(xs: jax.Array, ys: jax.Array, key: jax.Array) -> jax.Array:
            lp_fn = _make_shard_lp(xs, ys, float(k_shards))
            kw, ks = jax.random.split(key)
            warmup = blackjax.window_adaptation(blackjax.nuts, lp_fn)
            (state, params), _ = warmup.run(kw, jnp.zeros(dim), num_steps=1000)
            kernel = blackjax.nuts(lp_fn, **params).step

            def _step(st, k):
                st, _ = kernel(k, st)
                return st, st.position

            _, draws = jax.lax.scan(_step, state, jax.random.split(ks, 2000))
            return draws

        shard_keys = jax.random.split(jax.random.PRNGKey(seed + 1), k_shards)
        shard_samples = jax.jit(jax.vmap(_sample_one_shard))(x_shards, y_shards, shard_keys)
        shard_samples.block_until_ready()

        # Full-data reference (4 chains x 3000 draws = 12000)
        full_lp = _make_shard_lp(x_full, y_full, 1.0)
        full_chains = run_nuts_chains(
            full_lp, dim=dim, seed=seed + 2, n_chains=4, n_warmup=1500, n_samples=3000
        )
        full_samples = full_chains.reshape(-1, dim)

        np.savez(
            out_dir / f"{prob_id}.npz",
            shard_samples=np.asarray(shard_samples, dtype=np.float64),
            full_samples=full_samples,
            X=x_np,
            y=y_np,
            K=np.int64(k_shards),
            dim=np.int64(dim),
            prior_std=np.float64(prior_std),
            split=np.array(split),
            problem_type=np.array(prob_type),
        )
        manifest.append(
            {
                "id": prob_id,
                "split": split,
                "K": k_shards,
                "dim": dim,
                "problem_type": prob_type,
                "file": f"{prob_id}.npz",
            }
        )
        print(
            f"  [p14_fusion] {prob_id:20s} K={k_shards:2d} D={dim} "
            f"in {time.perf_counter() - tp:.2f}s"
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"p14_fusion cache complete in {time.perf_counter() - t0:.2f}s")


def build_p19_distill_cache(cache_dir: Path, refs: dict[str, np.ndarray]) -> None:
    """Build p19_distill cache: 20 chains of 20,000 draws across held-in & held-out targets."""
    t0 = time.perf_counter()
    out_dir = cache_dir / "p19_distill"
    out_dir.mkdir(parents=True, exist_ok=True)

    held_in_names = [n for n, t in TARGETS.items() if t.split == "held_in"]
    held_out_names = [n for n, t in TARGETS.items() if t.split == "held_out"]

    # 12 held-in + 8 held-out = 20 chains
    schedule = [(held_in_names[i % len(held_in_names)], i) for i in range(12)] + [
        (held_out_names[i % len(held_out_names)], 12 + i) for i in range(8)
    ]

    manifest = []
    for tname, cid in schedule:
        target = TARGETS[tname]
        rng = np.random.default_rng(5000 + cid)
        pool = refs[tname]
        if len(pool) >= 20_000:
            idx = rng.choice(len(pool), size=20_000, replace=False)
            draws = pool[idx]
        else:
            draws = pool

        lp_fn = jax.jit(jax.vmap(target.log_prob))
        log_probs = np.asarray(lp_fn(jnp.asarray(draws, dtype=jnp.float64)), dtype=np.float64)

        fname = f"chain_{cid:02d}_{tname}.npz"
        np.savez(
            out_dir / fname,
            samples=draws,
            log_prob=log_probs,
            target_name=np.array(tname),
            split=np.array(target.split),
            dim=np.int64(target.dim),
        )
        manifest.append(
            {
                "chain_id": cid,
                "target_name": tname,
                "split": target.split,
                "dim": target.dim,
                "n_draws": int(len(draws)),
                "file": fname,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"p19_distill cache complete (20 chains) in {time.perf_counter() - t0:.2f}s")


def _fit_laplace_approx(target: Target, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Find a local mode (with mild L2 stabilization for funnel targets) and covariance."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 0.3, size=target.dim)

    # Scale-aware L2 regularizer prevents BFGS from diverging to v -> -inf on Neal's funnel
    reg = 0.1 * target.dim if "funnel" in target.name else 0.0
    neg_lp = jax.jit(lambda th: -target.log_prob(th) + 0.5 * reg * jnp.sum(th**2))
    neg_lp_vg = jax.jit(jax.value_and_grad(neg_lp))

    def _obj(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = neg_lp_vg(jnp.asarray(x_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(_obj, x0, jac=True, method="BFGS", options={"maxiter": 200})
    mean = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(mean)) or np.linalg.norm(mean) > 50.0:
        mean = np.zeros(target.dim, dtype=np.float64)

    hess = np.asarray(jax.hessian(neg_lp)(jnp.asarray(mean, dtype=jnp.float64)), dtype=np.float64)
    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals = np.maximum(eigvals, 1e-3)
    cov = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    return mean, cov


def build_p23_repair_cache(cache_dir: Path) -> None:
    """Build p23_repair cache: 30 broken Gaussian approximations with baseline k_hat > 0.9."""
    t0 = time.perf_counter()
    out_dir = cache_dir / "p23_repair"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Targets where Laplace / underdispersed ADVI naturally exhibits k_hat > 0.9
    hi_targets = [
        "neals_funnel_10d",
        "neals_funnel_50d",
        "rosenbrock_10d",
        "gmm_4mode_10d",
        "ill_cond_gaussian_100d",
        "eight_schools",
    ]
    ho_targets = [
        "neals_funnel_20d",
        "gmm_8mode_20d",
        "student_t_10d",
        "horseshoe_regression",
    ]

    # 18 held-in + 12 held-out = 30 problems
    schedule = [(hi_targets[i % len(hi_targets)], i) for i in range(18)] + [
        (ho_targets[i % len(ho_targets)], 18 + i) for i in range(12)
    ]

    manifest = []
    for tname, pid in schedule:
        target = TARGETS[tname]
        mean, cov = _fit_laplace_approx(target, seed=7000 + pid)
        if pid % 2 == 1:
            # Mean-field ADVI style (diagonal only)
            cov = np.diag(np.diag(cov))

        # Ensure baseline_khat > 0.9 by scaling covariance down if needed
        rng = np.random.default_rng(8000 + pid)
        lp_vmap = jax.jit(jax.vmap(target.log_prob))
        scale_factor = 0.7 if pid % 3 == 0 else 0.85

        k_hat = 0.0
        for _ in range(8):
            cov_try = cov * (scale_factor**2) + 1e-6 * np.eye(target.dim)
            scale_tril = np.linalg.cholesky(cov_try)
            z = rng.standard_normal((4000, target.dim))
            q_samples = mean[None, :] + z @ scale_tril.T

            log_q = (
                -0.5 * np.sum(z**2, axis=1)
                - np.sum(np.log(np.diag(scale_tril)))
                - 0.5 * target.dim * np.log(2.0 * np.pi)
            )
            log_p = np.asarray(
                lp_vmap(jnp.asarray(q_samples, dtype=jnp.float64)), dtype=np.float64
            )
            lw = log_p - log_q
            k_hat = pareto_khat(lw)
            if np.isfinite(k_hat) and k_hat > 0.9:
                cov = cov_try
                break
            scale_factor *= 0.7

        if not np.isfinite(k_hat) or k_hat <= 0.9:
            # Fallback: stronger under-dispersion
            cov = cov * 0.25 + 1e-6 * np.eye(target.dim)
            scale_tril = np.linalg.cholesky(cov)
            z = rng.standard_normal((4000, target.dim))
            q_samples = mean[None, :] + z @ scale_tril.T
            log_q = (
                -0.5 * np.sum(z**2, axis=1)
                - np.sum(np.log(np.diag(scale_tril)))
                - 0.5 * target.dim * np.log(2.0 * np.pi)
            )
            log_p = np.asarray(
                lp_vmap(jnp.asarray(q_samples, dtype=jnp.float64)), dtype=np.float64
            )
            k_hat = pareto_khat(log_p - log_q)

        approx_type = "advi_mf_broken" if pid % 2 == 1 else "laplace_broken"
        fname = f"prob_{pid:02d}_{tname}.npz"
        np.savez(
            out_dir / fname,
            mean=mean,
            cov=cov,
            scale_tril=scale_tril,
            baseline_khat=np.float64(k_hat),
            target_name=np.array(tname),
            split=np.array(target.split),
            approx_type=np.array(approx_type),
        )
        manifest.append(
            {
                "prob_id": pid,
                "target_name": tname,
                "split": target.split,
                "approx_type": approx_type,
                "baseline_khat": float(k_hat),
                "file": fname,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    min_k = min(m["baseline_khat"] for m in manifest)
    print(f"p23_repair cache complete (30 probs, min baseline k_hat={min_k:.3f}) in {time.perf_counter() - t0:.2f}s")


def build_p50_auditor_cache(cache_dir: Path, refs: dict[str, np.ndarray]) -> None:
    """Build p50_auditor cache: 100 labeled chains (60 held_in, 40 held_out)."""
    t0 = time.perf_counter()
    out_dir = cache_dir / "p50_auditor"
    out_dir.mkdir(parents=True, exist_ok=True)

    held_in_names = [n for n, t in TARGETS.items() if t.split == "held_in"]
    held_out_names = [n for n, t in TARGETS.items() if t.split == "held_out"]

    failure_modes = ["missing_mode", "variance_collapse", "mean_shift", "truncated_tails"]

    # 60 held-in (30 converged, 30 broken) + 40 held-out (20 converged, 20 broken)
    specs: list[tuple[int, str, int, str]] = []
    cid = 0
    for split_names, n_total in [(held_in_names, 60), (held_out_names, 40)]:
        n_half = n_total // 2
        for i in range(n_half):
            specs.append((cid, split_names[i % len(split_names)], 0, "none"))
            cid += 1
        for i in range(n_half):
            tname = split_names[i % len(split_names)]
            ftype = failure_modes[i % len(failure_modes)]
            # Only use missing_mode on multimodal targets; otherwise variance_collapse
            if ftype == "missing_mode" and TARGETS[tname].mode_centers is None:
                ftype = "variance_collapse"
            specs.append((cid, tname, 1, ftype))
            cid += 1

    manifest = []
    dup_rates: dict[int, list[float]] = {0: [], 1: []}
    for cid, tname, label, ftype in specs:
        target = TARGETS[tname]
        rng = np.random.default_rng(9000 + cid)
        pool = refs[tname]
        n_chains, n_per_chain = 4, 1000
        n_total = n_chains * n_per_chain

        if label == 1 and ftype == "missing_mode" and target.mode_centers is not None:
            # Filter full reference pool to drop mode 0, then sample without replacement
            centers = target.mode_centers
            dists = np.linalg.norm(pool[:, None, :] - centers[None, :, :], axis=-1)
            nearest = np.argmin(dists, axis=1)
            keep = pool[nearest != 0]
            if len(keep) < n_total:
                raise ValueError(
                    f"Pool after missing_mode filter for {tname} has {len(keep)} < {n_total} rows"
                )
            idx = rng.choice(len(keep), size=n_total, replace=False)
            draws = keep[idx].copy()
        elif label == 1 and ftype == "truncated_tails":
            # Filter full reference pool to drop outer 15% tails, then sample without replacement
            center = np.median(pool, axis=0, keepdims=True)
            norms = np.linalg.norm(pool - center, axis=1)
            thresh = np.quantile(norms, 0.85)
            keep = pool[norms <= thresh]
            if len(keep) < n_total:
                raise ValueError(
                    f"Pool after truncated_tails filter for {tname} has {len(keep)} < {n_total} rows"
                )
            idx = rng.choice(len(keep), size=n_total, replace=False)
            draws = keep[idx].copy()
        else:
            idx = rng.choice(len(pool), size=n_total, replace=False)
            draws = pool[idx].copy()
            if label == 1:
                if ftype == "variance_collapse":
                    mean = np.mean(draws, axis=0, keepdims=True)
                    scale = rng.uniform(0.65, 0.80)
                    draws = mean + scale * (draws - mean)
                elif ftype == "mean_shift":
                    std = np.std(draws, axis=0, keepdims=True)
                    direction = rng.standard_normal((1, target.dim))
                    direction /= np.linalg.norm(direction) + 1e-12
                    draws = draws + 0.45 * std * direction

        n_unique = len(np.unique(draws, axis=0))
        dup_rates[label].append(1.0 - n_unique / len(draws))

        chains = draws.reshape(n_chains, n_per_chain, target.dim)
        fname = f"chain_{cid:03d}_{tname}.npz"
        np.savez(
            out_dir / fname,
            samples=chains,
            label=np.int64(label),
            failure_type=np.array(ftype),
            target_name=np.array(tname),
            split=np.array(target.split),
        )
        manifest.append(
            {
                "chain_id": cid,
                "target_name": tname,
                "split": target.split,
                "label": label,
                "failure_type": ftype,
                "file": fname,
            }
        )

    healthy_dup = float(np.mean(dup_rates[0]))
    broken_dup = float(np.mean(dup_rates[1]))
    assert abs(healthy_dup - broken_dup) < 0.01, (
        f"Duplicate-row leakage detected: healthy={healthy_dup:.4f}, broken={broken_dup:.4f}"
    )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"p50_auditor cache complete (100 chains, dup_rate healthy={healthy_dup:.4f} "
        f"broken={broken_dup:.4f}) in {time.perf_counter() - t0:.2f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared reference and project caches.")
    parser.add_argument(
        "--only-p50",
        action="store_true",
        help="Only rebuild p50_auditor cache from existing target references.",
    )
    args = parser.parse_args()

    t_total = time.perf_counter()
    cache_dir = get_cache_dir(create=True)
    print(f"Building cache in: {cache_dir}")

    if args.only_p50:
        refs = {
            name: np.load(cache_dir / "targets" / f"{name}.npz")["samples"]
            for name in TARGETS
        }
        build_p50_auditor_cache(cache_dir, refs)
    else:
        refs = build_target_references(cache_dir)
        build_p14_fusion_cache(cache_dir)
        build_p19_distill_cache(cache_dir, refs)
        build_p23_repair_cache(cache_dir)
        build_p50_auditor_cache(cache_dir, refs)

    print(f"\nAll caches built successfully in {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
