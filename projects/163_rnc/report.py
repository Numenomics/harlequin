"""Aggregate results/bench_*.json into a Markdown table (median over seeds)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = []
for p in sorted((HERE / "results").glob("bench_*.json")):
    rows += json.loads(p.read_text())
groups = defaultdict(list)
for r in rows:
    groups[(r["target"], r["method"])].append(r)

order = ["cascade", "rnc", "rnc_notransport", "rnc_nofiber", "wbpce"]
targets = list(dict.fromkeys(r["target"] for r in rows))
out = [
    "| target | method | evals | SWD ratio | max z(mean) | sd ratio | mode TVD | log Z err | wall s |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for t in targets:
    for m in order:
        g = groups.get((t, m))
        if not g:
            continue

        def med(k, g=g):
            v = [r[k] for r in g if r.get(k) is not None]
            return float(np.median(v)) if v else None

        sd = f"{min(r['sd_lo'] for r in g):.2f}-{max(r['sd_hi'] for r in g):.2f}"
        tvd = med("mode_tvd")
        lz = med("log_z_err")
        out.append(
            f"| {t} | {m} | {med('evals'):,.0f} | {med('swd_ratio'):.2f} | {med('zmean'):.3f} | {sd} | "
            f"{'' if tvd is None else f'{tvd:.3f}'} | {'' if lz is None else f'{lz:.3f}'} | {med('wall'):.1f} |"
        )
text = "\n".join(out)
print(text)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(text + "\n")
