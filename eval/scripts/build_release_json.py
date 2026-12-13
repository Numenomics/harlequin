#!/usr/bin/env python3
"""Deterministic parser that converts sota_bench_* raw outputs into
versioned JSON files (schema 3) for the Numenomics Eval Dashboard.

Every metric captured in the raw Colab outputs is exported, both as
per-seed arrays and as summary statistics, so the dashboard never has
to hide a column. Schema 3 adds the sampler-judging vocabulary of the
Stan / Vehtari et al. (2021) / Pathfinder / nutpie papers:

  ess_per_kgrad   min bulk ESS per 1,000 gradient evaluations
  rhat_ok         seeds with rank-normalised split-R-hat <= 1.01
  gate            median R-hat <= 1.01 and median divergences == 0
  rel             relative efficiency, vNext / comparator, on
                  MinESS, ESS per 1k grad evals and ESS/s

Usage:
  python3 harlequin/eval/scripts/build_release_json.py --archive-root /path/to/archives
  python3 harlequin/eval/scripts/build_release_json.py \
      --bench-dir /path/to/sota_bench_X --rev abc1234 --date 2026-12-11
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import pathlib
import re
import statistics
from typing import Any, Iterable

from run_benchmarks import read_run

SCHEMA_VERSION = 3

RHAT_GATE = 1.01  # Vehtari, Gelman, Simpson, Carpenter & Buerkner (2021)
REL_METRICS = ["min_ess", "ess_per_kgrad", "ess_per_s"]

EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = EVAL_ROOT / "web" / "data"
RELEASES_DIR = DATA_DIR / "releases"

ORACLE_METHODS = {"crown_os", "teleport"}

ATLAS_TARGET_ORDER = [
    "banana", "funnel", "eight_schools", "two_moons", "four_modes",
    "ring_of_eight", "spike_slab", "student_t", "donut", "stiff_gaussian",
    "logistic", "squiggle", "motorcycle", "bod", "mixture", "comb", "fuzzed",
]

# Raw method name -> dashboard method id, per bench layout.
METHOD_ALIASES_3C = {"cascade": "vnext", "cascade_v02": "cascade_v02"}
METHOD_ALIASES_9 = {"cascade": "cascade_v02", "vnext": "vnext"}

VNEXT_004 = "vnext_eps004"
VNEXT_010 = "vnext"

PAPER_SUITE_ORDER = ["nuts_hmc", "nutpie", "pathfinder", "bayesflow_sbi", "ood_heldout"]
PAPER_METHOD_ORDER = ["Cascade_vNext", "Plain_NUTS", "Nutpie", "MultiPathfinder", "TailFlow_SBI"]
PAPER_METRICS = [
    "time_s", "evals", "divs", "max_rhat", "min_ess", "ess_per_s",
    "mean_err", "sd_err", "sliced_w1", "ess_per_kgrad",
]
PAPER_COMPARATORS = ["Plain_NUTS", "Nutpie"]

HIGHD_RUN_FIELDS = [
    "compile_time_s", "exec_time_s", "total_time_s", "worst_eps", "mean_eps",
    "mean_err_max", "sd_err_max", "tail_err_max", "mode_weight_err",
    "custom_event_err_max", "log_z_err", "bias_ess_worst", "bias_ess_per_s_worst",
    "bias_ess_mean", "bias_ess_per_s_mean", "max_rhat", "rhat_gate", "eps_tol",
    "raw_bulk_min_ess", "raw_tail_min_ess", "gated_bulk_min_ess_per_s",
    "gated_tail_min_ess_per_s", "n_divergences", "time_to_eps_total_s",
    "time_to_eps_exec_s",
]


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------

def num(val: Any) -> float | None:
    """Parse a finite float; NaN, inf, dashes and blanks become None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
    else:
        s = str(val).strip()
        if not s or s.lower() in {"nan", "inf", "-inf", "—", "-", "na", "null", "none"}:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def rnd(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    if val != 0 and abs(val) >= 1e6:
        return round(val, 1)
    return float(f"{val:.{digits}g}")


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile (numpy default, type 7)."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def describe(values: Iterable[float | None]) -> dict[str, Any] | None:
    """median / mean / quartiles / range for the non-null values."""
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    return {
        "median": rnd(statistics.median(clean)),
        "mean": rnd(statistics.fmean(clean)),
        "q25": rnd(quantile(clean, 0.25)),
        "q75": rnd(quantile(clean, 0.75)),
        "min": rnd(clean[0]),
        "max": rnd(clean[-1]),
        "n": len(clean),
    }


def median_or_none(values: Iterable[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return rnd(statistics.median(clean)) if clean else None


def per_kgrad(ess: float | None, evals: float | None) -> float | None:
    """ESS per 1,000 gradient evaluations (hardware-independent efficiency)."""
    if ess is None or evals is None or evals <= 0:
        return None
    return ess / (evals / 1000.0)


def ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return rnd(a / b, 5)


def rel_block(ours: dict[str, Any] | None, theirs: dict[str, Any] | None, metrics: list[str]) -> dict[str, Any] | None:
    if not ours or not theirs:
        return None
    return {m: ratio(ours.get(m), theirs.get(m)) for m in metrics}


def gate_pass(rhat: float | None, divs: float | None) -> bool | None:
    if rhat is None or divs is None:
        return None
    return rhat <= RHAT_GATE and divs == 0


def first_existing(*paths: pathlib.Path) -> pathlib.Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# Atlas: 17 targets x N methods x 10 seeds
# ---------------------------------------------------------------------------

def _read_atlas_rows(path: pathlib.Path, aliases: dict[str, str], force_method: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw_method = row["method"].strip()
            method = force_method or aliases.get(raw_method, raw_method)
            if "ok" in row:
                ok = row["ok"].strip().lower() == "true"
            else:
                ok = row.get("failed", "0").strip() == "0"
            if "time_s" in row:
                time_s = num(row.get("time_s"))
            elif "wall_ms" in row:
                ms = num(row.get("wall_ms"))
                time_s = ms / 1000.0 if ms is not None else None
            else:
                time_s = None
            rows.append({
                "target": row["target"].strip(),
                "method": method,
                "seed": int(float(row.get("seed", 0) or 0)),
                "tv": num(row.get("tv")),
                "ok": ok,
                "draws": num(row.get("draws")),
                "time_s": time_s,
                "ess": num(row.get("ess")),
                "evals": num(row.get("evals")),
            })
    return rows


def _atlas_cell(items: list[dict[str, Any]]) -> dict[str, Any]:
    items = sorted(items, key=lambda r: r["seed"])
    tv = [r["tv"] for r in items]
    times = [r["time_s"] for r in items]
    draws = [r["draws"] for r in items]
    dps = [
        (d / t) if (d is not None and t) else None
        for d, t in zip(draws, times)
    ]
    tv_stats = describe(tv) or {}
    cell: dict[str, Any] = {
        "seeds": {
            "seed": [r["seed"] for r in items],
            "tv": [rnd(v) for v in tv],
            "ok": [r["ok"] for r in items],
            "draws": [None if v is None else int(v) for v in draws],
            "time_s": [rnd(v, 4) for v in times],
        },
        "tv": tv_stats,
        "n": len(items),
        "ok_count": sum(1 for r in items if r["ok"]),
        "median_time_s": median_or_none(times),
        "time": describe(times),
        "median_draws": median_or_none(draws),
        "draws_per_s": median_or_none(dps),
    }
    if "completed" in items[0]:
        for field in ("status", "scored_draws", "has_draws", "diagnostics_pass", "completed"):
            cell["seeds"][field] = [r.get(field) for r in items]
    if any(r["ess"] is not None for r in items):
        cell["seeds"]["ess"] = [rnd(r["ess"], 5) for r in items]
        cell["median_ess"] = median_or_none(r["ess"] for r in items)
    if any(r["evals"] is not None for r in items):
        cell["seeds"]["evals"] = [None if r["evals"] is None else int(r["evals"]) for r in items]
        cell["median_evals"] = median_or_none(r["evals"] for r in items)
    return cell


def parse_atlas(bench_dir: pathlib.Path, is_baseline_3c: bool = False) -> dict[str, Any]:
    raw_path = first_existing(bench_dir / "atlas" / "atlas_raw.tsv", bench_dir / "atlas_sota_results.tsv")
    if raw_path is None:
        raise FileNotFoundError(f"no atlas TSV in {bench_dir}")
    aliases = METHOD_ALIASES_3C if is_baseline_3c else METHOD_ALIASES_9
    rows = _read_atlas_rows(raw_path, aliases)
    eps004_path = bench_dir / "atlas" / "atlas_vnext_eps004_raw.tsv"
    has_004 = eps004_path.exists()
    if has_004:
        rows += _read_atlas_rows(eps004_path, aliases, force_method=VNEXT_004)

    return atlas_summary(rows, has_004)


def atlas_summary(rows, has_004):
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["target"], r["method"]), []).append(r)

    targets = [t for t in ATLAS_TARGET_ORDER if any(k[0] == t for k in grouped)]
    targets += sorted({k[0] for k in grouped} - set(targets))

    present = {k[1] for k in grouped}
    baselines = sorted(present - {VNEXT_004, VNEXT_010})
    methods = ([VNEXT_004] if has_004 else []) + [VNEXT_010] + baselines

    cells: dict[str, dict[str, Any]] = {}
    per_target: dict[str, Any] = {}
    wins = {
        key: {"vs_v02": 0, "vs_general": 0, "vs_all": 0}
        for key in ([VNEXT_004] if has_004 else []) + [VNEXT_010]
    }

    for t in targets:
        row_cells: dict[str, Any] = {}
        for m in methods:
            items = grouped.get((t, m))
            if items:
                row_cells[m] = _atlas_cell(items)

        # rank every method in the row by median TV (1 = lowest TV)
        med = {m: c["tv"].get("median") for m, c in row_cells.items() if c["tv"]}
        # A partial estimate remains inspectable. New releases rank a cell
        # only if the full scheduled sample has completed with finite TV.
        if "completed" in rows[0]:
            med = {m: v for m, v in med.items()
                   if row_cells[m]["ok_count"] == row_cells[m]["n"] == row_cells[m]["tv"]["n"]}
        order = sorted(med.items(), key=lambda kv: kv[1])
        best_val = order[0][1] if order else None
        for m, c in row_cells.items():
            v = med.get(m)
            c["rank"] = (1 + sum(1 for _, o in order if o < v)) if v is not None else None
            c["rel_best"] = rnd(v / best_val, 5) if (v is not None and best_val) else None

        base_order = [(m, v) for m, v in order if m in baselines]
        gen_order = [(m, v) for m, v in base_order if m not in ORACLE_METHODS]
        best_all = base_order[0] if base_order else (None, None)
        best_gen = gen_order[0] if gen_order else (None, None)
        v02 = med.get("cascade_v02")

        for vkey in wins:
            vv = med.get(vkey)
            if vv is None:
                continue
            if v02 is not None and vv <= v02:
                wins[vkey]["vs_v02"] += 1
            if best_gen[1] is not None and vv <= best_gen[1]:
                wins[vkey]["vs_general"] += 1
            if best_all[1] is not None and vv <= best_all[1]:
                wins[vkey]["vs_all"] += 1

        cells[t] = row_cells
        per_target[t] = {
            "best_general": {"method": best_gen[0], "median_tv": best_gen[1]},
            "best_all": {"method": best_all[0], "median_tv": best_all[1]},
            "best_any": {"method": order[0][0] if order else None, "median_tv": best_val},
        }

    n_seeds = max((c["n"] for row in cells.values() for c in row.values()), default=0)
    return {
        "n_targets": len(targets),
        "n_seeds": n_seeds,
        "n_baseline_methods": len(baselines),
        "oracle_methods": sorted(ORACLE_METHODS & set(baselines)),
        "methods": methods,
        "baseline_methods": baselines,
        "targets": targets,
        "per_target": per_target,
        "cells": cells,
        "wins": wins,
        "primary_vnext": VNEXT_004 if has_004 else VNEXT_010,
    }


# ---------------------------------------------------------------------------
# High-D vnext_bakeoff: 7 targets x {vNext, v0.2} x 3 seeds
# ---------------------------------------------------------------------------

def parse_highd(bench_dir: pathlib.Path) -> dict[str, Any]:
    path = first_existing(bench_dir / "vnext_bakeoff" / "vnext_vs_v02.json", bench_dir / "vnext_vs_v02.json")
    if path is None:
        raise FileNotFoundError(f"no vnext_vs_v02.json in {bench_dir}")
    raw = json.loads(path.read_text())

    def mkey(method: str) -> str:
        return "vnext" if method == "Cascade_vNext" else "v02"

    order: list[str] = []
    out: dict[str, dict[str, Any]] = {}
    for s in raw.get("summaries", []):
        t = s["target_name"]
        if t not in out:
            out[t] = {"target": t}
            order.append(t)
        summ = {k: (rnd(num(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                for k, v in s.items() if k not in {"target_name", "claims_summary"}}
        summ["certificates"] = s.get("claims_summary", [])
        out[t][mkey(s["method"])] = {"summary": summ, "runs": []}

    for r in raw.get("runs", []):
        t = r["target_name"]
        k = mkey(r["method"])
        slot = out.setdefault(t, {"target": t}).setdefault(k, {"summary": {}, "runs": []})
        if t not in order:
            order.append(t)
        extra = r.get("extra") or {}
        run = {"seed": r.get("seed")}
        for f in HIGHD_RUN_FIELDS:
            run[f] = rnd(num(r.get(f)))
        run.update({
            "converged": bool(r.get("converged")),
            "censored": bool(r.get("censored")),
            "status": r.get("status"),
            "route": extra.get("route"),
            "evals": extra.get("evals"),
            "completed": extra.get("completed"),
            "timed_out": extra.get("timed_out"),
            "n_claims": len(extra.get("claims") or []),
        })
        slot["runs"].append(run)

    targets = []
    for t in order:
        row = out[t]
        for k in ("vnext", "v02"):
            if k in row:
                runs = row[k]["runs"]
                runs.sort(key=lambda x: x["seed"] if x["seed"] is not None else 0)
                for r in runs:
                    r["bulk_ess_per_kgrad"] = rnd(per_kgrad(r["raw_bulk_min_ess"], num(r["evals"])))
                    r["tail_ess_per_kgrad"] = rnd(per_kgrad(r["raw_tail_min_ess"], num(r["evals"])))
                summ = row[k]["summary"]
                live = [r for r in runs if not r.get("timed_out")]
                rh = [r["max_rhat"] for r in live]
                summ.update({
                    "median_max_rhat": median_or_none(rh),
                    "max_max_rhat": rnd(max((v for v in rh if v is not None), default=None)) if any(v is not None for v in rh) else None,
                    "rhat_ok": sum(1 for v in rh if v is not None and v <= RHAT_GATE),
                    "rhat_n": len(runs),
                    "div_free": sum(1 for r in live if (r["n_divergences"] or 0) == 0),
                    "median_bulk_ess": median_or_none(r["raw_bulk_min_ess"] for r in runs),
                    "median_tail_ess": median_or_none(r["raw_tail_min_ess"] for r in runs),
                    "median_evals": median_or_none(num(r["evals"]) for r in runs),
                    "median_bulk_ess_per_kgrad": median_or_none(r["bulk_ess_per_kgrad"] for r in runs),
                    "median_tail_ess_per_kgrad": median_or_none(r["tail_ess_per_kgrad"] for r in runs),
                    "median_mean_err": median_or_none(r["mean_err_max"] for r in runs),
                    "median_sd_err": median_or_none(r["sd_err_max"] for r in runs),
                })
                summ["gate"] = gate_pass(summ["median_max_rhat"], summ.get("median_divergences"))
        vs, bs = (row.get("vnext") or {}).get("summary"), (row.get("v02") or {}).get("summary")
        row["rel_v02"] = {
            "bulk_ess_per_s": ratio((vs or {}).get("median_gated_bulk_min_ess_per_s"), (bs or {}).get("median_gated_bulk_min_ess_per_s")),
            "tail_ess_per_s": ratio((vs or {}).get("median_gated_tail_min_ess_per_s"), (bs or {}).get("median_gated_tail_min_ess_per_s")),
            "bias_ess_per_s": ratio((vs or {}).get("median_bias_ess_per_s"), (bs or {}).get("median_bias_ess_per_s")),
        } if vs and bs else None
        targets.append(row)

    def s(row: dict[str, Any], k: str, f: str) -> float | None:
        return num(((row.get(k) or {}).get("summary") or {}).get(f))

    wins = sum(1 for row in targets if (s(row, "vnext", "median_bias_ess_per_s") or 0) >= (s(row, "v02", "median_bias_ess_per_s") or 0))
    converged = sum(1 for row in targets if (s(row, "vnext", "converged_rate") or 0) > 0.5)
    wins_bulk = sum(1 for row in targets if (s(row, "vnext", "median_gated_bulk_min_ess_per_s") or 0) >= (s(row, "v02", "median_gated_bulk_min_ess_per_s") or 0) and (s(row, "vnext", "median_gated_bulk_min_ess_per_s") or 0) > 0)
    wins_tail = sum(1 for row in targets if (s(row, "vnext", "median_gated_tail_min_ess_per_s") or 0) >= (s(row, "v02", "median_gated_tail_min_ess_per_s") or 0) and (s(row, "vnext", "median_gated_tail_min_ess_per_s") or 0) > 0)
    gate = {k: sum(1 for row in targets if ((row.get(k) or {}).get("summary") or {}).get("gate")) for k in ("vnext", "v02")}
    return {
        "hardware": raw.get("hardware", "Hardware unspecified"),
        "n_targets": len(targets),
        "n_seeds": max((len((row.get("vnext") or {}).get("runs", [])) for row in targets), default=0),
        "vnext_wins_bias_ess": wins,
        "vnext_converged": converged,
        "vnext_wins_bulk_ess_s": wins_bulk,
        "vnext_wins_tail_ess_s": wins_tail,
        "gate": gate,
        "targets": targets,
    }


# ---------------------------------------------------------------------------
# Friends: 5 classical models + 2 real NN/BNN datasets
# ---------------------------------------------------------------------------

KV_RE = re.compile(r"(\w+)=(\S+)")


def _kv(details: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in KV_RE.findall(details):
        if v in {"true", "false"}:
            out[k] = v == "true"
        else:
            f = num(v)
            out[k] = f if f is not None else v
    return out


def parse_friends(bench_dir: pathlib.Path) -> dict[str, Any]:
    path = first_existing(bench_dir / "friends" / "friends_stdout.txt", bench_dir / "friends_benchmark.txt")
    if path is None:
        raise FileNotFoundError(f"no friends output in {bench_dir}")
    classical: list[dict[str, Any]] = []
    nn: list[dict[str, Any]] = []
    section = None
    for line in path.read_text().splitlines():
        s = line.strip()
        if "=== FRIENDS BENCHMARK SCOREBOARD ===" in s:
            section = "classical"
            continue
        if "=== REAL NEURAL NETWORK BENCHMARKS" in s:
            section = "nn"
            continue
        if not s or s.startswith("Model ") or s.startswith("---") or s.startswith("==="):
            continue
        parts = s.split()
        if section == "classical" and len(parts) >= 8:
            if parts[1] not in {"Cascade_vNext", "Cascade_v02", "Plain_NUTS"}:
                continue
            kv = _kv(" ".join(parts[8:]))
            classical.append({
                "model": parts[0],
                "method": parts[1],
                "time_s": num(parts[2]),
                "evals": num(parts[3]),
                "divs": num(parts[4]),
                "max_rhat": num(parts[5]),
                "min_ess": num(parts[6]),
                "ess_per_s": num(parts[7]),
                "route": kv.get("route"),
                "ok": kv.get("ok"),
                "max_z_err": kv.get("max_z_err"),
                "max_sd_rel": kv.get("max_sd_rel"),
                "low_d_logM_ess": kv.get("low_d_logM_ess"),
                "elpd": kv.get("elpd"),
                "brier": kv.get("brier"),
                "fn_ess": kv.get("fn_ess"),
                "fn_rhat": kv.get("fn_rhat"),
            })
        elif section == "nn" and len(parts) >= 12:
            model = parts[0]
            dataset = "digits_bnn_64_8_10" if model.startswith("digits") else "breast_cancer_bnn"
            details = " ".join(parts[12:])
            timeout = "TIMEOUT" in details
            kv = _kv(details)
            row = {
                "dataset": dataset,
                "dim": 612 if dataset == "digits_bnn_64_8_10" else 259,
                "model": model,
                "method": parts[1],
                "time_s": num(parts[2]),
                "evals": num(parts[3]),
                "divs": num(parts[4]),
                "acc_pct": num(parts[5]),
                "nll": num(parts[6]),
                "elpd": num(parts[7]),
                "ece": num(parts[8]),
                "fn_rhat": num(parts[9]),
                "fn_ess": num(parts[10]),
                "fn_ess_per_s": num(parts[11]),
                "timeout": timeout,
                "lp_map": kv.get("lp_map"),
                "draws": kv.get("draws"),
                "ensemble_k": kv.get("K"),
            }
            if timeout:
                # a timed-out run has no predictive output; 0 % / inf are sentinels
                for k in ("acc_pct", "nll", "elpd", "ece", "fn_rhat", "fn_ess", "fn_ess_per_s"):
                    row[k] = None
            nn.append(row)

    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for r in classical:
        r["ess_per_kgrad"] = rnd(per_kgrad(r["min_ess"] or None, r["evals"]))
        r["gate"] = gate_pass(r["max_rhat"], r["divs"])
        by_model.setdefault(r["model"], {})[r["method"]] = r
    for rows in by_model.values():
        vn = rows.get("Cascade_vNext")
        if vn:
            vn["rel"] = {"Plain_NUTS": rel_block(vn, rows.get("Plain_NUTS"), REL_METRICS)}
    wins_classical = 0
    for rows in by_model.values():
        vn = (rows.get("Cascade_vNext") or {}).get("min_ess") or 0
        if vn > 0 and vn >= max(((r.get("min_ess") or 0) for k, r in rows.items() if k != "Cascade_vNext"), default=0):
            wins_classical += 1

    datasets = list(dict.fromkeys(r["dataset"] for r in nn))
    wins_nn = 0
    for d in datasets:
        rows = [r for r in nn if r["dataset"] == d]
        vn = next((r for r in rows if r["method"] == "Cascade_vNext"), None)
        best = max((r["acc_pct"] for r in rows if r["acc_pct"] is not None), default=None)
        if vn and vn["acc_pct"] is not None and best is not None and vn["acc_pct"] >= best:
            wins_nn += 1

    gate = {m: sum(1 for r in classical if r["method"] == m and r["gate"]) for m in dict.fromkeys(r["method"] for r in classical)}
    return {
        "gate": gate,
        "n_classical": len(by_model),
        "n_nn": len(datasets),
        "classical_models": list(by_model.keys()),
        "nn_datasets": datasets,
        "wins_classical_min_ess": wins_classical,
        "wins_nn_acc": wins_nn,
        "classical": classical,
        "nn_bnn": nn,
    }


# ---------------------------------------------------------------------------
# Paper eval suites + locked held-out OOD: 24 targets x 3 seeds
# ---------------------------------------------------------------------------

def _paper_status(ok: int, timeout: int, incomplete: int, unverified: int, n: int) -> str:
    if n and timeout == n:
        return "timeout"
    if ok == n and unverified == n:
        return "unverified"
    if ok == n:
        return "ok"
    if ok == 0 and timeout:
        return "timeout"
    return "incomplete"


def parse_paper_evals(bench_dir: pathlib.Path) -> dict[str, Any] | None:
    path = first_existing(bench_dir / "paper_evals" / "paper_evals.json", bench_dir / "paper_evals.json")
    if path is None:
        return None
    raw = json.loads(path.read_text())
    if not isinstance(raw, list) or not raw:
        return None

    return posterior_summary(raw)


def posterior_summary(raw):
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in raw:
        key = (str(r["suite"]), str(r["target"]))
        meta.setdefault(key, {
            "suite": key[0], "target": key[1],
            "dim": int(r["dim"]) if r.get("dim") is not None else None,
            "locked_ood": bool(r.get("locked_ood", False)),
            "first_seen": len(meta),
        })
        r = dict(r)
        r["ess_per_kgrad"] = per_kgrad(num(r.get("min_ess")), num(r.get("evals")))
        grouped.setdefault((key[0], key[1], str(r["method"])), []).append(r)

    rank = {s: i for i, s in enumerate(PAPER_SUITE_ORDER)}
    keys = sorted(meta, key=lambda k: (rank.get(k[0], 99), meta[k]["first_seen"]))
    suites = [s for s in PAPER_SUITE_ORDER if any(k[0] == s for k in keys)]
    suites += sorted({k[0] for k in keys} - set(suites))
    methods = [m for m in PAPER_METHOD_ORDER if any(k[2] == m for k in grouped)]
    methods += sorted({k[2] for k in grouped} - set(methods))

    targets = []
    for k in keys:
        mo: dict[str, Any] = {}
        for m in methods:
            items = sorted(grouped.get((k[0], k[1], m), []), key=lambda r: r.get("seed", 0))
            if not items:
                continue
            n = len(items)
            ok = sum(1 for r in items if r.get("status") == "ok")
            to = sum(1 for r in items if r.get("status") == "timeout")
            inc = sum(1 for r in items if r.get("status") == "incomplete")
            unv = sum(1 for r in items if r.get("status") == "ok" and num(r.get("mean_err")) is None)
            cell: dict[str, Any] = {
                "n": n, "ok_count": ok, "timeout_count": to,
                "incomplete_count": inc, "unverified_count": unv,
                "status": _paper_status(ok, to, inc, unv, n),
                "seeds": {
                    "seed": [r.get("seed") for r in items],
                    "status": [r.get("status") for r in items],
                },
            }
            if "completed" in items[0]:
                for field in ("completed", "draws", "has_draws", "diagnostics_pass", "wall_s"):
                    cell["seeds"][field] = [r.get(field) for r in items]
            for f in PAPER_METRICS:
                vals = [num(r.get(f)) for r in items]
                cell[f] = median_or_none(vals)
                # Rounding just above 1.01 can turn a failure into a pass in the viewer.
                if f == "max_rhat" and "completed" in items[0]:
                    cell[f] = statistics.median(v for v in vals if v is not None) if any(v is not None for v in vals) else None
                    cell["seeds"][f] = vals
                else:
                    cell["seeds"][f] = [rnd(v) for v in vals]
            ran = [r for r in items if r.get("status") != "timeout"]
            rh = [num(r.get("max_rhat")) for r in ran]
            cell["rhat_ok"] = sum(1 for v in rh if v is not None and v <= RHAT_GATE)
            cell["div_free"] = sum(1 for r in ran if num(r.get("divs")) == 0)
            cell["ran"] = len(ran)
            cell["gate"] = gate_pass(cell["max_rhat"], cell["divs"]) if ran else False
            mo[m] = cell
        vn = mo.get("Cascade_vNext")
        targets.append({
            "suite": k[0], "target": k[1], "dim": meta[k]["dim"],
            "locked_ood": meta[k]["locked_ood"], "methods": mo,
            "rel": {c: rel_block(vn, mo.get(c), REL_METRICS) for c in PAPER_COMPARATORS if mo.get(c) and vn},
        })

    def wins(subset: list[dict[str, Any]]) -> int:
        w = 0
        for t in subset:
            vn = (t["methods"].get("Cascade_vNext") or {}).get("min_ess")
            others = [c.get("min_ess") for m, c in t["methods"].items() if m != "Cascade_vNext"]
            if vn is not None and vn >= max((o for o in others if o is not None), default=0):
                w += 1
        return w

    paper = [t for t in targets if not t["locked_ood"]]
    ood = [t for t in targets if t["locked_ood"]]
    gate = {m: sum(1 for t in targets if (t["methods"].get(m) or {}).get("gate")) for m in methods}
    present = {m: sum(1 for t in targets if m in t["methods"]) for m in methods}
    rel_summary: dict[str, Any] = {}
    for c in PAPER_COMPARATORS:
        rel_summary[c] = {}
        for f in REL_METRICS:
            vals = [t["rel"][c][f] for t in targets if c in t["rel"] and t["rel"][c] and t["rel"][c][f] is not None]
            rel_summary[c][f] = {
                "median": median_or_none(vals),
                "wins": sum(1 for v in vals if v >= 1.0),
                "n": len(vals),
            }
    kgrad = {m: median_or_none((t["methods"].get(m) or {}).get("ess_per_kgrad") for t in targets) for m in methods}
    return {
        "gate": gate,
        "present": present,
        "rel_summary": rel_summary,
        "median_ess_per_kgrad": kgrad,
        "n_targets": len(targets),
        "n_paper": len(paper),
        "n_ood_targets": len(ood),
        "n_seeds": max((c["n"] for t in targets for c in t["methods"].values()), default=0),
        "suites": suites,
        "suite_counts": {s: sum(1 for t in targets if t["suite"] == s) for s in suites},
        "methods": methods,
        "wins_paper_min_ess": wins(paper),
        "wins_ood_min_ess": wins(ood),
        "targets": targets,
    }


# ---------------------------------------------------------------------------
# release assembly
# ---------------------------------------------------------------------------

def _xfmt(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}×" if v < 10 else f"{v:.0f}×"


def _nfmt(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


def build_summary(atlas: dict[str, Any], highd: dict[str, Any], friends: dict[str, Any], paper: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Five historical scoreboard columns, each in the vocabulary samplers are judged by.

    Convergence, relative ESS and ESS per 1k grad evals pool the Paper & OOD
    targets with the Friends classical models (every benchmark that runs NUTS
    beside vNext). High-D and the 2D Atlas keep their own populations.
    """
    pv = atlas["primary_vnext"]
    p_targets = (paper or {}).get("targets", [])
    fr = friends["classical"]

    # ---- convergence gate: median R-hat <= 1.01 and 0 divergences
    def gate_count(method: str) -> tuple[int, int]:
        cells = [t["methods"][method] for t in p_targets if method in t["methods"]]
        cells += [r for r in fr if r["method"] == method]
        return sum(1 for c in cells if c.get("gate")), len(cells)
    gv, nv = gate_count("Cascade_vNext")
    gn, nn = gate_count("Plain_NUTS")
    gp, np_ = gate_count("Nutpie")
    conv_sub = f"NUTS {gn}/{nn}" + (f" · Nutpie {gp}/{np_}" if np_ else "")

    # ---- relative efficiency vs NUTS, pooled
    rel_rows = [t["rel"].get("Plain_NUTS") for t in p_targets]
    rel_rows += [(r.get("rel") or {}).get("Plain_NUTS") for r in fr if r["method"] == "Cascade_vNext"]
    rel_rows = [r for r in rel_rows if r]

    def rel_med(f: str) -> tuple[float | None, int, int]:
        vals = [r[f] for r in rel_rows if r.get(f) is not None]
        return median_or_none(vals), sum(1 for v in vals if v >= 1.0), len(vals)
    r_ess, w_ess, n_ess = rel_med("min_ess")
    r_kg, w_kg, n_kg = rel_med("ess_per_kgrad")
    r_s, _, _ = rel_med("ess_per_s")
    nutpie_rel = ((paper or {}).get("rel_summary") or {}).get("Nutpie", {}).get("min_ess", {})

    # ---- ESS per 1k grad evals, pooled medians
    def kgrad(method: str) -> float | None:
        vals = [(t["methods"].get(method) or {}).get("ess_per_kgrad") for t in p_targets]
        vals += [r.get("ess_per_kgrad") for r in fr if r["method"] == method]
        return median_or_none(vals)
    k_v, k_n, k_p = kgrad("Cascade_vNext"), kgrad("Plain_NUTS"), kgrad("Nutpie")

    hd_bulk, hd_tail = highd.get("vnext_wins_bulk_ess_s", 0), highd.get("vnext_wins_tail_ess_s", 0)
    pop = f"{len(p_targets)}+{friends['n_classical']}" if p_targets else str(friends["n_classical"])
    return [
        {
            "key": "conv", "tab": "paper", "label": "Convergence",
            "shape": "R̂ ≤ 1.01 · 0 div", "headline": f"{gv}/{nv}",
            "wins": gv, "total": nv, "sub": conv_sub,
            "criterion": f"median rank-normalised R̂ ≤ 1.01 ∧ divs = 0 · {pop} posteriors",
        },
        {
            "key": "rel_nuts", "tab": "paper", "label": "Relative ESS",
            "shape": "Cascade ÷ NUTS", "headline": _xfmt(r_ess), "value": r_ess,
            "wins": w_ess, "total": n_ess,
            "sub": f"≥1× on {w_ess}/{n_ess} · ESS/s {_xfmt(r_s)}" + (f" · ÷Nutpie {_xfmt(nutpie_rel.get('median'))}" if nutpie_rel.get("n") else ""),
            "criterion": f"median MinESS ratio · {pop} posteriors",
        },
        {
            "key": "kgrad", "tab": "paper", "label": "ESS / 1k grad evals",
            "shape": "Cascade median", "headline": _nfmt(k_v), "value": k_v,
            "wins": w_kg, "total": n_kg,
            "sub": f"NUTS {_nfmt(k_n)}" + (f" · Nutpie {_nfmt(k_p)}" if k_p is not None else "") + f" · ratio {_xfmt(r_kg)}",
            "criterion": f"≥ NUTS on {w_kg}/{n_kg} · min bulk ESS ÷ (evals/1000)",
        },
        {
            "key": "highd", "tab": "highd", "label": "High-D",
            "shape": f"{highd['n_targets']} targets", "headline": f"{highd['vnext_converged']}/{highd['n_targets']}",
            "wins": highd["vnext_converged"], "total": highd["n_targets"],
            "sub": f"Bulk ESS/s ≥ v0.2 {hd_bulk}/{highd['n_targets']} · Tail {hd_tail}/{highd['n_targets']}",
            "criterion": "CONVERGED (ε ≤ tol, R̂ gate) · Bulk/Tail ESS/s",
        },
        {
            "key": "atlas", "tab": "atlas", "label": "2D ground truth",
            "shape": "TV = ½∑|p̂ − p|", "headline": f"{atlas['wins'][pv]['vs_general']}/{atlas['n_targets']}",
            "wins": atlas["wins"][pv]["vs_general"], "total": atlas["n_targets"],
            "sub": f"{atlas['n_baseline_methods']} samplers · {atlas['n_seeds']} seeds",
            "criterion": "median TV ≤ best non-oracle sampler",
        },
    ]


def check_auxiliary(highd, friends):
    def exact(actual, expected):
        actual = list(actual)
        if len(set(actual)) != len(actual) or set(actual) != set(expected):
            raise ValueError("Missing, duplicate or unexpected auxiliary results")

    models = ["eight_schools_centered", "rosenbrock_20d", "ill_cond_gauss_100d",
              "bimodal_separated_20d", "motorcycle_hsgp", "birthdays_additive_gp",
              "ddm_hierarchical_N30_M10"]
    methods = ["Cascade_vNext", "Cascade_v02_Rust"]
    exact(((r["target_name"], r["method"], r["seed"]) for r in highd["runs"]),
          itertools.product(models, methods, range(3)))
    exact(((r["target_name"], r["method"]) for r in highd["summaries"]),
          itertools.product(models, methods))
    exact(((r["model"], r["method"]) for r in friends["classical"]),
          itertools.product(["few_group_multilevel_J4", "multilevel_ordinal_J5_K4", "hmetad_crossed_sdt",
                             "gp_lengthscale_funnel", "bnn_2layer_xor_moons"],
                            ["Cascade_vNext", "Cascade_v02", "Plain_NUTS"]))
    exact(((r["dataset"], r["method"]) for r in friends["nn_bnn"]),
          itertools.product(["digits_bnn_64_8_10", "breast_cancer_bnn"],
                            ["Cascade_vNext", "Plain_NUTS", "LBFGS_MAP", "Laplace_Diag", "Deep_Ens_5"]))


def build_release(bench_dir: pathlib.Path, rev: str, label: str, date: str, lean_theorems: int | None, is_baseline_3c: bool = False, *, archived=False) -> dict[str, Any]:
    source = {}
    if archived:
        atlas = parse_atlas(bench_dir, is_baseline_3c=is_baseline_3c)
        paper = parse_paper_evals(bench_dir)
        friends = parse_friends(bench_dir)
    else:
        source["manifest"], rows = read_run(bench_dir, "release", rev)
        friends = parse_friends(bench_dir)
        check_auxiliary(json.loads((bench_dir / "vnext_bakeoff/vnext_vs_v02.json").read_text()), friends)
        atlas = atlas_summary([
            {**r, "method": METHOD_ALIASES_9.get(r["method"], r["method"]),
             "tv": r.get("tv"), "draws": r.get("draws"), "evals": r.get("evals"),
             "ess": None, "ok": r["completed"]}
            for r in rows if r["suite"] == "atlas"], True)
        paper = posterior_summary([r for r in rows if r["suite"] != "atlas"])
    highd = parse_highd(bench_dir)
    return {
        **source,
        "schema": SCHEMA_VERSION,
        "rev": rev,
        "label": label,
        "date": date,
        "hardware": highd["hardware"],
        "hardware_badge": highd["hardware"],
        "lean_theorems": lean_theorems,
        # Legacy consumers still expect five historical columns. Avoid generating
        # new pooled ESS comparisons across incompatible estimators.
        "summary": build_summary(atlas, highd, friends, paper) if archived else [],
        "atlas": atlas,
        "highd": highd,
        "friends": friends,
        "paper_evals": paper,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Numenomics Eval Dashboard release JSONs.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--bench-dir", type=pathlib.Path, help="Single release directory")
    inputs.add_argument("--archive-root", type=pathlib.Path, help="Rebuild the four historical releases")
    parser.add_argument("--rev", type=str, help="Git rev for --bench-dir")
    parser.add_argument("--label", type=str, default="", help="Display label for --rev")
    parser.add_argument("--date", type=str, help="Release date YYYY-MM-DD")
    parser.add_argument("--lean-theorems", type=int, help="Audited Lean 4 theorem count")
    args = parser.parse_args()

    if args.bench_dir and (not args.date or not re.fullmatch(r"[a-fA-F0-9]{7,64}", args.rev or "")):
        parser.error("--bench-dir requires --date and a hexadecimal --rev (7 to 64 characters)")
    RELEASES_DIR.mkdir(parents=True, exist_ok=True)

    if args.bench_dir and args.rev:
        specs = [(args.bench_dir, args.rev, args.label or args.rev, args.date, args.lean_theorems, False)]
    else:
        specs = [
            (args.archive_root / "sota_bench_16", "9ed045a", "Cascade Symmetry-Quotient", "2026-12-11", 295, False),
            (args.archive_root / "sota_bench_13", "3c665b32", "Cascade Shear + ZV + MCI", "2026-12-11", 295, False),
            (args.archive_root / "sota_bench_9", "bcddd967", "Cascade RQMC + DoF", "2026-12-11", 281, False),
            (args.archive_root / "sota_bench_3c", "4527f33", "Cascade Baseline", "2026-12-10", 281, True),
        ]

    index_path = DATA_DIR / "releases.json"
    existing_manifest: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    if index_path.exists():
        existing_manifest = json.loads(index_path.read_text())
        rebuilt_revs = {spec[1] for spec in specs}
        entries = [r for r in existing_manifest.get("releases", []) if r["rev"] not in rebuilt_revs]

    for bench_dir, rev, label, date, lean_n, is_3c in specs:
        payload = build_release(bench_dir, rev, label, date, lean_n, is_baseline_3c=is_3c, archived=bool(args.archive_root))
        if args.archive_root:
            payload["hardware_badge"] = "Colab 8× x86_64 · 50 GiB"
        out_file = RELEASES_DIR / f"{rev}.json"
        out_file.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
        print(f"Wrote {out_file} ({out_file.stat().st_size:,} bytes)")
        entry = {
            "rev": rev, "label": label, "date": date,
            "hardware_badge": payload["hardware_badge"], "lean_theorems": lean_n,
            "summary": payload["summary"],
        }
        entries.insert(0 if args.bench_dir else len(entries), entry)

    revs = {e["rev"] for e in entries}
    prev_default = existing_manifest.get("default_rev")
    prev_baseline = existing_manifest.get("baseline_rev")
    default_rev = (
        prev_default
        if args.archive_root and prev_default in revs
        else entries[0]["rev"]
    )
    baseline_rev = (
        prev_baseline
        if args.archive_root and prev_baseline in revs
        else (entries[1]["rev"] if len(entries) > 1 else entries[0]["rev"])
    )
    manifest = {
        "schema": SCHEMA_VERSION,
        "default_rev": default_rev,
        "baseline_rev": baseline_rev,
        "releases": entries,
    }
    index_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
