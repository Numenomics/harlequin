"""Cascade v0.5.3 vs wbpce (162, defaults) vs rnc (163, Shift B off) on posteriordb models.

    uv run python projects/162_wbpce/pdb_bench.py [--models a b] [--seeds 3] [--engines cascade wbpce rnc]

All three engines see the same JAX log density from ``pdb_targets`` (checked against
Stan by ``pdb_check.py``); Cascade evaluates it through the ``pipe`` target of
``cascade_baseline``. Errors are computed on the constrained parameters against the
posteriordb gold draws or apin's certified reference, in reference posterior sds:

  mean_z     max over parameters of |mean - ref mean| / ref sd
  mean_z_med median over parameters of the same
  sd_err     max over parameters of |sd / ref sd - 1|
  q_err      max over parameters and q in {0.05, 0.95} of |q - ref q| / ref sd
  evals      gradient equivalents of the log density
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pdb_targets import ALL_PDB, PdbTarget  # noqa: E402

CASCADE_BIN = HERE / "cascade_baseline" / "target" / "release" / "wbpce-cascade-baseline"
RNC_DIR = HERE.parent / "163_rnc"


def _wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.minimum(np.searchsorted(c, q * c[-1]), len(x) - 1)]


def score(t: PdbTarget, U, log_w=None):
    U = np.asarray(U)
    ok = np.all(np.isfinite(U), 1)
    U = U[ok]
    w = np.ones(len(U)) if log_w is None else np.exp(np.asarray(log_w)[ok] - logsumexp(np.asarray(log_w)[ok]))
    w = w / w.sum()
    X = np.asarray(jax.jit(jax.vmap(t.constrain))(jnp.asarray(U)))
    r = t.ref
    m = w @ X
    s = np.sqrt(w @ (X - m) ** 2)
    z = np.abs(m - r.mean) / r.sd
    q = np.array([[_wq(X[:, j], w, 0.05), _wq(X[:, j], w, 0.95)] for j in range(X.shape[1])])
    qe = np.max(np.abs(q - np.stack([r.q05, r.q95], 1)) / r.sd[:, None], 1)
    return dict(
        mean_z=float(z.max()), mean_z_med=float(np.median(z)), worst=r.names[int(z.argmax())],
        sd_err=float(np.max(np.abs(s / r.sd - 1))), q_err=float(qe.max()),
        kish_ess=float(1.0 / np.sum(w**2)), n_draws=int(len(U)), n_nonfinite=int((~ok).sum()),
    )


# ----------------------------------------------------------------------------- engines


def run_cascade(t: PdbTarget, seed, max_evals=None):
    vg = jax.jit(jax.value_and_grad(t.log_prob))
    vg(jnp.asarray(t.theta_init))
    with tempfile.TemporaryDirectory() as td:
        spec = Path(td) / "spec.json"
        spec.write_text(json.dumps({"family": "pipe", "dim": t.dim}))
        out = Path(td) / "out.json"
        cmd = [str(CASCADE_BIN), str(spec), str(seed), str(out)] + ([str(max_evals)] if max_evals else [])
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, bufsize=1)
        n = 0
        for line in p.stdout:
            x = np.array(line.split(), float)
            lp, g = vg(jnp.asarray(x))
            lp, g = float(lp), np.asarray(g)
            if not (np.isfinite(lp) and np.all(np.isfinite(g))):
                lp, g = float("nan"), np.zeros_like(x)
            p.stdin.write(" ".join(map(repr, [lp] + g.tolist())) + "\n")
            n += 1
        p.wait()
        wall = time.perf_counter() - t0
        if p.returncode != 0:
            raise RuntimeError(f"cascade exited {p.returncode}")
        res = json.loads(out.read_text())
    if res["abstained"] or not res["draws"]:
        return dict(abstained=True, reason=res["abstain_reason"], evals=n, wall=wall)
    met = score(t, np.asarray(res["draws"]), res["log_weights"])
    met.update(evals=int(res["counted_values"] + res["counted_grads"]), wall=wall,
               kernel=res["diagnostics"].get("kernel"))
    return met


def run_wbpce_engine(t: PdbTarget, seed):
    from wbpce import WBPCEConfig, run_wbpce

    t0 = time.perf_counter()
    r = run_wbpce(t.log_prob, t.theta_init, jax.random.PRNGKey(seed), WBPCEConfig())
    wall = time.perf_counter() - t0
    met = score(t, r.samples, None if r.tier_reached == "T0_SIMD_POLISHED" else r.log_weights)
    info = r.info
    met.update(evals=int(r.n_evals), wall=wall, tier=r.tier_reached, khat=float(r.pareto_k),
               d_reduced=info["d_reduced"], d_act=info["scout"]["d_act"], collapsed=len(info["collapsed"]),
               evals_by_stage=info["evals_by_stage"])
    if "is_samples" in info:
        pre = score(t, info["is_samples"], info["is_log_weights"])
        met["pre_polish"] = dict(evals=info["is_evals"], **pre)
    return met


def run_rnc_engine(t: PdbTarget, seed):
    sys.path.insert(0, str(RNC_DIR))
    from rnc import RNCConfig, run_rnc

    t0 = time.perf_counter()
    r = run_rnc(t.log_prob, t.theta_init, jax.random.PRNGKey(seed), RNCConfig(transport=False))
    wall = time.perf_counter() - t0
    lw = np.asarray(r.log_weights)
    met = score(t, r.samples, lw if np.ptp(lw) > 0 else None)
    met.update(evals=int(r.n_evals), wall=wall, log_z=float(r.log_z))
    return met


ENGINES = {"cascade": run_cascade, "wbpce": run_wbpce_engine, "rnc": run_rnc_engine}


def summarize(rows):
    keys = ["evals", "mean_z", "mean_z_med", "sd_err", "q_err"]
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["engine"]), []).append(r)
    lines = ["| model | engine | ok | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 3)]
    for (m, e), rs in groups.items():
        ok = [r for r in rs if not r.get("abstained")]
        cells = []
        for k in keys:
            v = [r[k] for r in ok if r.get(k) is not None]
            cells.append("—" if not v else (f"{np.median(v) / 1000:.1f}k" if k == "evals" else f"{np.median(v):.3f}"))
        tiers = sorted({str(r.get("tier", "")).replace("_COMPILED_IID", "").replace("_SIMD_POLISHED", "") for r in ok} - {""})
        lines.append(f"| {m} | {e} | {len(ok)}/{len(rs)}{' ' + '/'.join(tiers) if tiers else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(ALL_PDB))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--engines", nargs="*", default=list(ENGINES))
    ap.add_argument("--out", default=str(HERE / "results" / "pdb_bench.json"))
    ap.add_argument("--merge", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    if args.merge:
        rows = [r for f in args.merge for r in json.loads(Path(f).read_text())]
        out.write_text(json.dumps(rows, indent=1, default=str))
        out.with_suffix(".md").write_text(summarize(rows) + "\n")
        print(summarize(rows))
        return
    rows = []
    for name in args.models:
        t = ALL_PDB[name]()
        for seed in range(args.seeds):
            for eng in args.engines:
                try:
                    r = ENGINES[eng](t, seed)
                except Exception as exc:  # record failures instead of hiding them
                    traceback.print_exc()
                    r = dict(abstained=True, reason=f"{type(exc).__name__}: {exc}")
                r.update(model=name, engine=eng, seed=seed, family=t.family, dim=t.dim, ref=t.ref.source)
                rows.append(r)
                brief = {k: r.get(k) for k in ("tier", "evals", "mean_z", "sd_err", "q_err", "worst", "wall", "reason")}
                print(name, eng, seed, json.dumps(brief, default=str), flush=True)
                out.write_text(json.dumps(rows, indent=1, default=str))
    out.with_suffix(".md").write_text(summarize(rows) + "\n")
    print(summarize(rows))


if __name__ == "__main__":
    main()
