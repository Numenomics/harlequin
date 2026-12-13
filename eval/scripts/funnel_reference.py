#!/usr/bin/env python3
"""Independent NumPyro NUTS and exact draws on the development funnel."""

import argparse
import json
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from run_benchmarks import ROOT, TIMEOUT, digest, revision, run_worker, validate

METHODS = ("centered", "noncentered", "iid")
SEEDS = (0, 1, 2)
CHAINS = 4
WARMUP = 500
DRAWS = 500
TARGET = "nutpie_neals_funnel_10d"


def worker(method, seed, path):
    import numpy as np

    start = time.monotonic()
    divs = None
    if method == "iid":
        draws = np.random.default_rng(seed).standard_normal((CHAINS, DRAWS, 10))
        draws[:, :, 0] *= 3.0
        draws[:, :, 1:] *= np.exp(draws[:, :, :1] / 2.0)
    else:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS

        jax.config.update("jax_enable_x64", True)

        def model():
            v = numpyro.sample("v", dist.Normal(0.0, 3.0))
            scale = jnp.exp(v / 2.0) if method == "centered" else 1.0
            numpyro.sample("z", dist.Normal(0.0, scale).expand((9,)).to_event(1))

        sampler = MCMC(
            NUTS(model, target_accept_prob=0.8),
            num_chains=CHAINS,
            num_warmup=WARMUP,
            num_samples=DRAWS,
            chain_method="vectorized",
            progress_bar=False,
        )
        sampler.run(jax.random.PRNGKey(seed))
        samples = sampler.get_samples(group_by_chain=True)
        v = np.asarray(samples["v"])[..., None]
        z = np.asarray(samples["z"])
        if method == "noncentered":
            z = z * np.exp(v / 2.0)
        draws = np.concatenate((v, z), axis=-1)
        divs = int(np.asarray(sampler.get_extra_fields()["diverging"]).sum())
    elapsed = time.monotonic() - start
    if draws.shape != (CHAINS, DRAWS, 10) or not np.isfinite(draws).all():
        raise ValueError("Invalid draws")
    np.save(path, draws, allow_pickle=False)
    flat = draws.reshape(-1, 10)
    sigma = np.array([3.0] + [math.exp(2.25)] * 9)
    print(
        json.dumps(
            {
                "suite": "nutpie",
                "target": TARGET,
                "method": method,
                "dim": 10,
                "seed": seed,
                "locked_ood": False,
                "status": "ok",
                "draws": len(flat),
                "time_s": elapsed,
                "divs": divs,
                "mean_err": float(np.max(np.abs(flat.mean(axis=0)) / sigma)),
                "sd_err": float(np.max(np.abs(flat.std(axis=0, ddof=1) / sigma - 1))),
                "v_below_minus_three": float(np.mean(flat[:, 0] < -3)),
            },
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.seed, args.output)
        return
    folder = args.output
    meta = {
        "harness": revision(ROOT.parent),
        "source_sha256": digest(Path(__file__)),
        "lock_sha256": digest(ROOT.parent / "uv.lock"),
        "device": "cpu",
        "threads": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "packages": {
            name: version(name) for name in ("numpyro", "jax", "jaxlib", "numpy")
        },
        "seeds": SEEDS,
        "methods": METHODS,
        "chains": CHAINS,
        "draws_per_chain": DRAWS,
        "nuts_warmup": WARMUP,
        "target_accept": 0.8,
        "timeout_s": TIMEOUT,
    }
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    path = folder / "records.jsonl"
    jobs = [("nutpie", TARGET, method, seed) for seed in SEEDS for method in METHODS]
    rows = []
    with path.open("x") as stream:
        for job in jobs:
            _, _, method, seed = job
            artifact = folder / f"{method}-{seed}.npy"
            command = [
                sys.executable,
                __file__,
                str(artifact),
                "--worker",
                method,
                "--seed",
                str(seed),
            ]
            row = run_worker(
                job,
                command,
                {
                    **os.environ,
                    "JAX_PLATFORMS": "cpu",
                    "JAX_ENABLE_COMPILATION_CACHE": "false",
                },
            )
            if row["completed"]:
                row["chains_sha256"] = digest(artifact)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            rows.append(row)
    validate(rows, jobs)
    meta["records_sha256"] = digest(path)
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Validated {len(rows)} runs in {folder}")


if __name__ == "__main__":
    main()
