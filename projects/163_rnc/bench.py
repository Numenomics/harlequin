"""rnc vs Cascade v0.5 on the seven benchmark targets.

    uv run python projects/163_rnc/bench.py [--targets a,b] [--seeds 0,1,2] [--methods rnc,rnc_notransport,cascade]

Metrics, all against exact gold draws:
  swd_ratio   sliced-Wasserstein(method, gold) / sliced-Wasserstein(gold subsample of the same
              size, rest of gold). ~1 means indistinguishable from exact draws at that n.
  zmean       max_k |mean_k - gold_mean_k| / gold_sd_k
  sd_lo/hi    min/max over coordinates of sd_k / gold_sd_k
  mode_tvd    total-variation distance of nearest-mean mode assignments (mixtures only)
  logz_err    |log Z_hat - log Z| (rnc only; Cascade reports none)
  evals       gradient equivalents of the original log_prob
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from rnc import RNCConfig, run_rnc  # noqa: E402
from targets_rnc import ALL_TARGETS  # noqa: E402

from shared.metrics import sliced_wasserstein_distance  # noqa: E402

CASCADE_BIN = HERE / "cascade_baseline" / "target" / "release" / "rnc-cascade-baseline"

METHODS = {
    "rnc": {},
    "rnc_transport": {"transport": True},
    "rnc_notransport": {"transport": False},
    "rnc_nofiber": {"fiber": False},
}


def load_target(name):
    t = ALL_TARGETS[name]()
    return t


def metrics(t, draws, seed):
    g = t.gold
    rng = np.random.default_rng(seed)
    n = min(len(draws), len(g) // 2)
    d = draws[rng.choice(len(draws), n, replace=False)] if len(draws) > n else draws
    perm = rng.permutation(len(g))
    swd = sliced_wasserstein_distance(d, g[perm[n:]], seed=seed)
    swd_ref = sliced_wasserstein_distance(g[perm[:n]], g[perm[n:]], seed=seed)
    sd = g.std(0)
    out = {
        "swd": swd,
        "swd_ratio": swd / swd_ref,
        "zmean": float(np.max(np.abs(draws.mean(0) - g.mean(0)) / sd)),
        "sd_lo": float(np.min(draws.std(0) / sd)),
        "sd_hi": float(np.max(draws.std(0) / sd)),
        "n_draws": len(draws),
    }
    if t.mode_means is not None:
        k = np.argmin(((draws[:, None] - t.mode_means[None]) ** 2).sum(-1), 1)
        frac = np.bincount(k, minlength=len(t.mode_weights)) / len(k)
        out["mode_tvd"] = float(0.5 * np.abs(frac - t.mode_weights).sum())
        out["mode_frac"] = frac.round(4).tolist()
    return out


def run_cascade(t, seed):
    with tempfile.TemporaryDirectory() as td:
        spec, out = Path(td) / "spec.json", Path(td) / "out.json"
        spec.write_text(json.dumps(t.spec))
        t0 = time.time()
        subprocess.run([str(CASCADE_BIN), str(spec), str(seed), str(out)], check=True, capture_output=True)
        wall = time.time() - t0
        res = json.loads(out.read_text())
    draws = np.asarray(res["draws"])
    if res.get("log_weights"):
        lw = np.asarray(res["log_weights"])
        p = np.exp(lw - lw.max())
        draws = draws[np.random.default_rng(seed).choice(len(draws), len(draws), p=p / p.sum())]
    return draws, {
        "evals": res["counted_values"] + res["counted_grads"],
        "wall": wall,
        "abstained": res["abstained"],
        "log_z_err": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(ALL_TARGETS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--methods", default="rnc,rnc_notransport,cascade")
    ap.add_argument("--out", default=str(HERE / "results" / "bench.json"))
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["target"], r["method"], r["seed"]) for r in rows}
    for name in args.targets.split(","):
        t = load_target(name)
        for method in args.methods.split(","):
            for seed in map(int, args.seeds.split(",")):
                if (name, method, seed) in done:
                    continue
                if method == "cascade":
                    draws, extra = run_cascade(t, seed)
                else:
                    r = run_rnc(t.log_prob, t.theta_init, jax.random.PRNGKey(seed), RNCConfig(**METHODS[method]))
                    draws = r.samples
                    extra = {
                        "evals": r.n_evals,
                        "wall": r.wall,
                        "log_z_err": abs(r.log_z - t.log_z),
                        "reduced_dim": r.info["reduced_dim"],
                        "n_slices": len(r.info["slices"]),
                    }
                row = {"target": name, "method": method, "seed": seed, **extra, **metrics(t, draws, seed)}
                rows.append(row)
                print(json.dumps(row), flush=True)
                out_path.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
