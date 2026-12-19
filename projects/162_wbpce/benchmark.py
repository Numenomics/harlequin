"""Head-to-head: wbpce (white-box and black-box) against Cascade v0.5 on exact references.

    uv run python projects/162_wbpce/benchmark.py --seeds 5
    uv run python projects/162_wbpce/benchmark.py --targets mixture_3mode_10d --seeds 2

Cascade runs through ``cascade_baseline`` (Rust, numenomics afbb3ee = v0.5.3) with its
default ``CascadeRunConfig`` (4 chains x 500 draws, 100k evaluation cap). Both engines
see the same log density; the driver checks this to 1e-9 before running.

Cost is counted in target calls (one value-and-gradient call or one Hessian-vector
product = 1). Wall times compare a Python/JAX-on-CPU prototype with compiled Rust and
are reported for completeness only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import core  # noqa: E402,F401
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from targets import ALL_TARGETS  # noqa: E402
from wbpce import WBPCEConfig, run_wbpce  # noqa: E402

CASCADE_BIN = HERE / "cascade_baseline" / "target" / "release" / "wbpce-cascade-baseline"
QS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


# ----------------------------------------------------------------------------- metrics


def _wquantile(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return np.interp(qs, cw - 0.5 * w[o] / w.sum(), x[o])


def _resample(x, w, n, rng):
    pos = (rng.random() + np.arange(n)) / n
    idx = np.minimum(np.searchsorted(np.cumsum(w) / w.sum(), pos), len(w) - 1)
    return x[idx]


def score(target, draws, log_w=None, chains=None, log_z=None):
    """Accuracy metrics against the exact gold reference."""
    x = np.asarray(draws, float)
    w = np.ones(len(x)) if log_w is None else np.exp(np.asarray(log_w) - np.max(log_w))
    w = w / w.sum()
    g = target.gold
    gm, gs = g.mean(0), g.std(0)
    giqr = np.subtract(*np.percentile(g, [75, 25], axis=0)) / 1.349
    m = w @ x
    s = np.sqrt(w @ (x - m) ** 2)
    q_err = 0.0
    for j in range(x.shape[1]):
        qh = _wquantile(x[:, j], w, QS)
        qg = np.quantile(g[:, j], QS)
        q_err = max(q_err, float(np.max(np.abs(qh - qg)) / giqr[j]))
    rng = np.random.default_rng(0)
    xr = _resample(x, w, 2000, rng) if log_w is not None else x[rng.choice(len(x), min(len(x), 4000), replace=False)]
    out = {
        "mean_err_z": float(np.max(np.abs(m - gm) / gs)),
        "sd_rel_err": float(np.max(np.abs(s / gs - 1))),
        "quantile_err": q_err,
        "swd": sliced_wasserstein_distance(xr, g[:4000], seed=1) / float(np.mean(gs)),
        "n_draws": int(len(x)),
        "kish_ess": float(1.0 / np.sum(w**2)),
        "finite": bool(np.all(np.isfinite(x))),
    }
    if chains is not None:
        out["min_ess"] = float(min_ess(np.asarray(chains)))
    if target.mode_means is not None:
        dist = ((x[:, None, :] - target.mode_means[None]) ** 2).sum(-1)
        lab = np.argmin(dist, 1)
        masses = np.array([w[lab == k].sum() for k in range(len(target.mode_means))])
        out["mode_masses"] = masses.tolist()
        out["mode_mass_err"] = float(np.max(np.abs(masses - target.mode_weights)))
    if log_z is not None:
        out["log_z_err"] = float(abs(log_z - target.log_z))
    return out


# ----------------------------------------------------------------------------- engines


def run_cascade(target, seed, max_evals=None):
    with tempfile.TemporaryDirectory() as td:
        spec = dict(target.spec)
        spec["check_points"] = target.gold[:5].tolist()
        sp = Path(td) / "spec.json"
        op = Path(td) / "out.json"
        sp.write_text(json.dumps(spec))
        cmd = [str(CASCADE_BIN), str(sp), str(seed), str(op)] + ([str(max_evals)] if max_evals is not None else [])
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, capture_output=True)
        wall = time.perf_counter() - t0
        res = json.loads(op.read_text())
    lp_jax = np.asarray(jax.vmap(target.log_prob)(jnp.asarray(target.gold[:5])))
    gap = float(np.max(np.abs(lp_jax - np.asarray(res["check_lp"]))))
    assert gap < 1e-9 * max(1.0, float(np.max(np.abs(lp_jax)))), f"Rust/JAX targets differ by {gap}"
    if res["abstained"] or not res["draws"]:
        return {"engine": "cascade_v05", "seed": seed, "abstained": True, "reason": res["abstain_reason"]}
    draws = np.asarray(res["draws"])
    C, N = res["n_chains"], res["draws_per_chain"]
    met = score(target, draws, res["log_weights"], chains=None if res["log_weights"] else draws.reshape(C, N, -1))
    diag = res["diagnostics"]
    met.update(
        engine="cascade_v05",
        seed=seed,
        abstained=False,
        evals=int(res["counted_values"] + res["counted_grads"]),
        evals_reported=int(diag.get("total_evals", -1)),
        wall=float(res["wall_seconds"]),
        wall_process=wall,
        kernel=diag.get("kernel"),
        n_basins=diag.get("n_basins"),
    )
    return met


BLACKBOX_TARGETS = {"eight_schools_centered", "neals_funnel_10d"}  # where Stage 1 finds structure


def run_engine(target, seed, engine="wbpce"):
    """engine: "wbpce" (defaults), "wbpce_spec" (issue #59 as written), "*_blackbox" (no Stage 1)."""
    white_box = not engine.endswith("_blackbox")
    cfg = WBPCEConfig.spec(white_box=white_box) if engine.startswith("wbpce_spec") else WBPCEConfig(white_box=white_box)
    t0 = time.perf_counter()
    r = run_wbpce(target.log_prob, target.theta_init, jax.random.PRNGKey(seed), cfg)
    wall = time.perf_counter() - t0
    met = score(
        target,
        r.samples,
        None if r.tier_reached == "T0_SIMD_POLISHED" else r.log_weights,
        chains=r.chains,
        log_z=r.log_Z_est,
    )
    info = r.info
    met.update(
        engine=engine,
        seed=seed,
        abstained=False,
        tier=r.tier_reached,
        evals=int(r.n_evals),
        wall=wall,
        khat=float(r.pareto_k),
        ksd_ratio=float(r.ksd_stat),
        gate_ess=info["gate_ess"],
        d_reduced=info["d_reduced"],
        d_act=info["scout"]["d_act"],
        eval_cost_per_call=info["eval_cost_per_call"],
        evals_by_stage=info["evals_by_stage"],
        polish=info.get("polish"),
    )
    rows = [met]
    if "is_samples" in info:  # the Stage-3 importance draws the polish started from
        pre = score(target, info["is_samples"], info["is_log_weights"], log_z=r.log_Z_est)
        pre.update(engine=met["engine"] + "[pre-polish IS]", seed=seed, abstained=False, tier="T1_UNCERTIFIED",
                   evals=info["is_evals"], khat=float(r.pareto_k), wall=wall)
        rows.append(pre)
    return rows


# ----------------------------------------------------------------------------- driver


def summarize(rows):
    """Median over seeds per (target, engine); tiers as counts."""
    keys = ["evals", "mean_err_z", "sd_rel_err", "quantile_err", "swd", "mode_mass_err", "log_z_err"]
    groups = {}
    for r in rows:
        groups.setdefault((r["target"], r["engine"]), []).append(r)
    head = "| target | engine | outcome | " + " | ".join(keys) + " |"
    lines = [head, "|" + "---|" * (len(keys) + 3)]
    for (t, e), rs in groups.items():
        ok = [r for r in rs if not r.get("abstained")]
        if not ok:
            lines.append(f"| {t} | {e} | failed {len(rs)}/{len(rs)} |" + " — |" * len(keys))
            continue
        tiers = {}
        for r in ok:
            tag = r.get("tier") or r.get("kernel") or "?"
            tag = {"T1_COMPILED_IID": "T1", "T0_SIMD_POLISHED": "T0", "T1_UNCERTIFIED": "IS"}.get(tag, tag)
            tiers[tag] = tiers.get(tag, 0) + 1
        outcome = ", ".join(f"{k} {v}/{len(rs)}" for k, v in sorted(tiers.items()))
        cells = []
        for k in keys:
            v = [r[k] for r in ok if r.get(k) is not None]
            cells.append("—" if not v else (f"{np.median(v) / 1000:.1f}k" if k == "evals" else f"{np.median(v):.3f}"))
        lines.append(f"| {t} | {e} | {outcome} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(ALL_TARGETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--engines", nargs="*", default=["cascade", "wbpce", "wbpce_spec", "wbpce_spec_blackbox"])
    ap.add_argument("--merge", nargs="*", help="merge result JSON files and print the summary")
    ap.add_argument("--out", default=str(HERE / "results" / "benchmark.json"))
    args = ap.parse_args()
    if args.merge:
        rows = [r for f in args.merge for r in json.loads(Path(f).read_text())]
        Path(args.out).write_text(json.dumps(rows, indent=1, default=str))
        print(summarize(rows))
        Path(args.out).with_suffix(".md").write_text(summarize(rows) + "\n")
        return
    rows = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.targets:
        target = ALL_TARGETS[name]()
        for seed in range(args.seeds):
            for eng in args.engines:
                if eng.endswith("_blackbox") and name not in BLACKBOX_TARGETS:
                    continue
                try:
                    if eng == "cascade":
                        rs = [run_cascade(target, seed)]
                    else:
                        rs = run_engine(target, seed, eng)
                except Exception as exc:  # record failures instead of hiding them
                    rs = [{"engine": eng, "seed": seed, "abstained": True, "reason": f"{type(exc).__name__}: {exc}"}]
                for r in rs:
                    r["target"] = name
                    rows.append(r)
                    brief = {k: r.get(k) for k in ("engine", "tier", "kernel", "evals", "mean_err_z", "sd_rel_err", "quantile_err", "mode_mass_err", "log_z_err", "reason")}
                    print(name, seed, json.dumps(brief, default=str), flush=True)
                out.write_text(json.dumps(rows, indent=1, default=str))
    print(summarize(rows))
    (out.with_suffix(".md")).write_text(summarize(rows) + "\n")


if __name__ == "__main__":
    main()
